"""Large-queue backfill scenario tests.

Covers the requested scenario:

* 10,000 non-pausable jobs queued in front of the pausable shorts, plus
  10,000 already-ended jobs kept for history queries;
* a head dual job waiting behind the non-pausable wall;
* 100 consecutive ticks where exactly one short finishes and the next short
  backfills on the same tick;
* cancellation of the 100 foremost queued shorts midway (between two ticks),
  with later shorts immediately taking their place;
* a hard per-tick budget of 32 task/queue accesses (status queries excluded);
* natural blocker completion preferring the dual, while the other node hands
  over through a valid save-and-stop receipt.
"""

import unittest

from scheduler_core import Scheduler, TICK_ACCESS_BUDGET


class BackfillScenarioTest(unittest.TestCase):
    def setUp(self):
        # One tick advances three steps; short jobs are therefore one tick
        # long (target_steps == steps_per_tick).
        self.s = Scheduler(steps_per_tick=3, save_delay_ticks=2)
        self.info = self.s.seed_demo_scenario(
            n_blocking=10_000,
            n_short=300,
            n_ended=10_000,
            blocker_finish_tick=162,
            long_short_position=260,
            long_short_ticks=4,
        )

    def _run_100_ticks_with_midway_cancel(self):
        per_tick_finished = []
        for tick_no in range(1, 101):
            before = {
                jid
                for jid, job in self.s.jobs.items()
                if job.status == "completed"
            }
            self.s.tick(1)
            finished_now = [
                jid
                for jid, job in self.s.jobs.items()
                if job.status == "completed" and jid not in before
            ]
            per_tick_finished.append(finished_now)
            if tick_no == 50:
                # Between tick 50 and tick 51.
                self.cancel_result = self.s.cancel_front_pausable(100)
        return per_tick_finished

    def test_seed_layout(self):
        self.assertEqual(self.s._queue_size, 10_300)       # dual + wall + shorts
        self.assertEqual(self.s._pausable_queue_size, 299)  # one short already running
        self.assertEqual(self.s.nodes["node-1"].job_id, self.info["long_blocker_id"])
        # node-2 received the earliest pausable short immediately.
        first_short = self.info["short_ids"][0]
        self.assertEqual(self.s.nodes["node-2"].job_id, first_short)
        self.assertEqual(self.s.jobs[first_short].status, "running")
        # The dual stays queued at the head, blocked by the non-pausable lease.
        self.assertEqual(self.s.jobs[self.info["dual_id"]].status, "queued")
        self.assertEqual(next(iter(self.s._iter_queue_ids())), self.info["dual_id"])
        # Ended history is queryable and excluded from the queue.
        ended_page = self.s.query_jobs(status="ended", offset=0, limit=5)
        self.assertEqual(ended_page["total"], 10_000)
        self.assertEqual(len(ended_page["entries"]), 5)

    def test_every_tick_finishes_one_short_and_backfills_next(self):
        # The deliberately long short sits beyond the 100-tick window, so each
        # of the 100 ticks completes exactly one one-tick short and dispatches
        # the next short on the same tick.
        finished = self._run_100_ticks_with_midway_cancel()
        self.assertTrue(all(len(batch) == 1 for batch in finished))
        self.assertEqual(sum(len(batch) for batch in finished), 100)
        # node-2 keeps running a fresh short on every single tick.
        owner = self.s.nodes["node-2"].job_id
        self.assertIsNotNone(owner)
        self.assertEqual(self.s.jobs[owner].kind, "single")
        self.assertTrue(self.s.jobs[owner].pausable)
        # node-1 never abandoned its long blocker, and the dual never jumped
        # the queue while the blocker was alive.
        self.assertEqual(
            self.s.nodes["node-1"].job_id, self.info["long_blocker_id"]
        )
        self.assertEqual(self.s.jobs[self.info["dual_id"]].status, "queued")

    def test_cancelling_100_front_shorts_removes_them_and_keeps_backfill_going(self):
        self._run_100_ticks_with_midway_cancel()
        self.assertEqual(self.cancel_result["canceled_count"], 100)
        canceled = [jid for jid, j in self.s.jobs.items() if j.status == "canceled"]
        self.assertEqual(len(canceled), 100)
        # Canceled jobs leave both queue indexes and never get dispatched.
        for jid in canceled:
            self.assertNotIn(jid, list(self.s._iter_queue_ids()))
            self.assertFalse(self.s.jobs[jid].nodes)
        # Backfill never stalls: 100 shorts completed despite the cancellation.
        completed_shorts = [
            jid for jid, j in self.s.jobs.items() if j.status == "completed"
        ]
        self.assertEqual(len(completed_shorts), 101)  # seeded blocker + 100 shorts
    def test_each_tick_stays_within_32_accesses(self):
        self._run_100_ticks_with_midway_cancel()
        history = self.s.meter.history
        self.assertEqual(len(history), 100)
        self.assertTrue(all(record["total"] <= TICK_ACCESS_BUDGET for record in history))
        self.assertEqual(self.s.meter.exceeded_ticks, 0)
        # Empirical observation for the report: advancement + dispatch stays
        # well below the budget even with 20k+ jobs in the store.
        self.assertLessEqual(self.s.meter.max_seen, TICK_ACCESS_BUDGET)

    def test_queue_length_does_not_grow_per_tick_access(self):
        small = Scheduler(steps_per_tick=3, save_delay_ticks=2)
        small.seed_demo_scenario(n_blocking=100, n_short=30, n_ended=10)
        small.tick(20)
        small_max = small.meter.max_seen

        large = Scheduler(steps_per_tick=3, save_delay_ticks=2)
        large.seed_demo_scenario(n_blocking=10_000, n_short=300, n_ended=10_000)
        large.tick(20)
        large_max = large.meter.max_seen
        self.assertEqual(small_max, large_max)

    def test_status_queries_are_not_charged_to_tick_budget(self):
        self.s.tick(5)
        before = [dict(record) for record in self.s.meter.history]
        # Heavy query activity between ticks must not change metered records.
        self.s.snapshot()
        self.s.query_queue(offset=9_000, limit=500)
        self.s.query_jobs(status="ended", offset=5_000, limit=500)
        self.s.query_jobs(status="completed")
        after = self.s.meter.history
        self.assertEqual(before, after)

    def test_cancel_requires_queued_job(self):
        running = self.s.nodes["node-2"].job_id
        with self.assertRaises(ValueError):
            self.s.cancel_job(running)
        head_short = self.info["short_ids"][1]
        result = self.s.cancel_job(head_short)
        self.assertEqual(result["status"], "canceled")
        self.assertNotIn(head_short, list(self.s._iter_queue_ids()))

    def test_natural_blocker_completion_prefers_dual_and_uses_receipt_handoff(self):
        # Dedicated scenario: the blocker finishes naturally on the very tick
        # when the deliberately long (4-tick) short is still computing on
        # node-2.  Its running window (ticks 79..82 after the midway
        # cancellation) is aligned with blocker_finish_tick=82.
        handoff = Scheduler(steps_per_tick=3, save_delay_ticks=2)
        info = handoff.seed_demo_scenario(
            n_blocking=10_000,
            n_short=300,
            n_ended=10_000,
            blocker_finish_tick=82,
            long_short_position=180,
            long_short_ticks=4,
        )
        long_blocker = info["long_blocker_id"]
        long_short = info["long_short_id"]
        for tick_no in range(1, 51):
            handoff.tick(1)
            if tick_no == 50:
                handoff.cancel_front_pausable(100)
        while handoff.jobs[long_blocker].status == "running":
            handoff.tick(1)
            self.assertLessEqual(handoff.tick_count, 120)

        finish_tick = handoff.jobs[long_blocker].finished_tick
        # On the blocker's natural completion tick: node-1 is reserved for the
        # dual without backfilling a new single, while node-2 is still
        # computing the long short and gets asked to save/stop.
        self.assertEqual(handoff.nodes["node-1"].state, "reserved")
        self.assertEqual(handoff.nodes["node-1"].job_id, info["dual_id"])
        self.assertEqual(handoff.nodes["node-2"].job_id, long_short)
        self.assertEqual(handoff.nodes["node-2"].state, "checkpointing")
        dual = handoff.jobs[info["dual_id"]]
        self.assertEqual(dual.status, "preparing")
        self.assertEqual(handoff.jobs[long_short].status, "stopping")

        # Let the save-stop receipt land and be applied.
        for _ in range(handoff.save_delay_ticks + 2):
            handoff.tick(1)
        self.assertEqual(dual.status, "running")
        for node_id in ("node-1", "node-2"):
            self.assertEqual(handoff.nodes[node_id].state, "dual")
            self.assertEqual(handoff.nodes[node_id].job_id, dual.id)
        # The long short was paused from a confirmed checkpoint, not killed.
        self.assertEqual(handoff.jobs[long_short].status, "paused")
        self.assertGreater(handoff.jobs[long_short].checkpoint_step, 0)
        applied = [
            r
            for r in handoff.receipts.values()
            if r.job_id == long_short and r.kind == "checkpoint_ack"
        ]
        self.assertTrue(applied)
        self.assertEqual(applied[0].status, "applied")
        # No tick in the handoff sequence may exceed the budget either.
        self.assertTrue(
            all(r["total"] <= TICK_ACCESS_BUDGET for r in handoff.meter.history)
        )
        self.assertEqual(finish_tick, 82)


if __name__ == "__main__":
    unittest.main()
