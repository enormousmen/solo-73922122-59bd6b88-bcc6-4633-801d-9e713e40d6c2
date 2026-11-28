#!/usr/bin/env python3
"""HTTP trial for the long-queue backfill scenario.

Verifies over real HTTP that:

* the demo scenario seeds 10k non-pausable wall jobs, 10k ended jobs and the
  head dual, and immediately backfills node-2 with the earliest short;
* 100 ticks each complete one short and dispatch the next, never exceeding the
  32-access per-tick budget;
* cancelling the 100 foremost shorts does not stall backfill;
* paged queue/history queries work against the 20k+ job store;
* when the long blocker finishes naturally, the dual is prepared first and the
  still-computing node hands over through a valid save-stop receipt.

Start the server first:
    SCHEDULER_BACKGROUND=0 SAVE_DELAY_TICKS=2 STEPS_PER_TICK=3 \
    PORT=5050 python app.py
Then run:
    TRIAL_BASE=http://127.0.0.1:5050 python scripts/smoke_backfill.py
"""

from __future__ import annotations

import json
import os
import time
import urllib.request

BASE = os.environ.get("TRIAL_BASE", "http://127.0.0.1:5000")
BUDGET = 32


def request(method: str, path: str, payload=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode())


def wait_ready() -> None:
    last = None
    for _ in range(50):
        try:
            request("GET", "/healthz")
            return
        except Exception as exc:  # noqa: BLE001 - retry until server starts
            last = exc
            time.sleep(0.1)
    raise RuntimeError(f"server not ready at {BASE}: {last}")


def main() -> None:
    wait_ready()
    request("POST", "/api/reset", {})

    # 1) Seed the long-queue scenario.
    seed = request("POST", "/api/scenario/seed", {})["scenario"]
    print("seed queue total:", seed["queue_total"], "pausable:", seed["pausable_queue_total"])
    assert seed["queue_total"] == 10_300
    assert seed["pausable_queue_total"] == 299
    state = request("GET", "/api/state")["state"]
    assert state["nodes"][1]["job_id"] == seed["node2_backfill"]
    assert state["queue_total"] == 10_300
    print("initial node-2 backfill:", seed["node2_backfill"])

    # 2) 100 ticks: exactly one completion per tick, budget always respected.
    completed_per_tick = []
    max_access = 0
    for tick_no in range(1, 101):
        before = {j["id"] for j in request("GET", "/api/state")["state"]["jobs"]
                  if j["status"] == "completed"}
        state = request("POST", "/api/tick", {"count": 1})["state"]
        done = [j["id"] for j in state["jobs"] if j["status"] == "completed" and j["id"] not in before]
        completed_per_tick.append(len(done))
        max_access = max(max_access, state["access"]["max_accesses"])
        assert state["access"]["last_tick"]["total"] <= BUDGET
        if tick_no == 50:
            cancel = request("POST", "/api/scenario/cancel-front", {"count": 100})
            print("cancel result:", cancel["canceled_count"],
                  "queue:", cancel["queue_total"], "pausable:", cancel["pausable_queue_total"])
            assert cancel["canceled_count"] == 100

    assert all(n == 1 for n in completed_per_tick), completed_per_tick
    assert sum(completed_per_tick) == 100
    assert max_access <= BUDGET
    print(f"100 ticks OK: one short per tick, max accesses = {max_access} <= {BUDGET}")

    # 3) Backfill continues after cancellation (next tick still completes one).
    state = request("POST", "/api/tick", {"count": 1})["state"]
    assert state["access"]["last_tick"]["total"] <= BUDGET

    # 4) Paged queue query deep inside the 10k wall.
    page = request("GET", "/api/queue?offset=9000&limit=50")["queue"]
    assert page["total"] > 10_000 and len(page["entries"]) == 50
    assert page["entries"][0]["queue_position"] == 9001
    print("queue paging OK: total", page["total"], "first position", page["entries"][0]["queue_position"])

    # 5) History query: 10k ended jobs plus the canceled shorts.
    ended = request("GET", "/api/jobs/history?status=ended&limit=20")["result"]
    assert ended["total"] == 10_000 and len(ended["entries"]) == 20
    canceled = request("GET", "/api/jobs/history?status=canceled&limit=200")["result"]
    assert canceled["total"] == 100
    print("history paging OK: ended", ended["total"], "canceled", canceled["total"])

    # 6) HTML pages render.
    for path in ("/", "/queue?offset=100&limit=20", "/history?status=canceled"):
        with urllib.request.urlopen(BASE + path, timeout=10) as resp:
            html = resp.read().decode()
        assert resp.status == 200 and "双节点" in html
    print("HTML pages OK: /, /queue, /history")

    # 7) Receipt handoff: dedicated scenario aligned so node-2 is still
    #    computing when the blocker finishes naturally.
    request("POST", "/api/reset", {})
    handoff_seed = request("POST", "/api/scenario/seed", {
        "blocker_finish_tick": 82,
        "long_short_position": 180,
        "long_short_ticks": 4,
    })["scenario"]
    for tick_no in range(1, 51):
        request("POST", "/api/tick", {"count": 1})
        if tick_no == 50:
            request("POST", "/api/scenario/cancel-front", {"count": 100})
    blocker = handoff_seed["long_blocker_id"]
    long_short = handoff_seed["long_short_id"]
    state = request("GET", "/api/state")["state"]
    while next(j for j in state["jobs"] if j["id"] == blocker)["status"] == "running":
        state = request("POST", "/api/tick", {"count": 1})["state"]
    nodes = {n["id"]: n for n in state["nodes"]}
    dual = next(j for j in state["jobs"] if j["id"] == handoff_seed["dual_id"])
    print("blocker finish tick:", next(j for j in state["jobs"] if j["id"] == blocker)["finished_tick"])
    assert nodes["node-1"]["state"] == "reserved"
    assert nodes["node-1"]["job_id"] == dual["id"]
    assert nodes["node-2"]["state"] == "checkpointing"
    assert nodes["node-2"]["job_id"] == long_short
    assert dual["status"] == "preparing"

    # Advance through the save delay; the applied receipt starts the dual.
    for _ in range(4):
        state = request("POST", "/api/tick", {"count": 1})["state"]
    nodes = {n["id"]: n for n in state["nodes"]}
    dual = next(j for j in state["jobs"] if j["id"] == handoff_seed["dual_id"])
    short = next(j for j in state["jobs"] if j["id"] == long_short)
    assert dual["status"] == "running"
    assert all(nodes[nid]["state"] == "dual" for nid in ("node-1", "node-2"))
    assert short["status"] == "paused" and short["checkpoint_step"] > 0
    assert state["access"]["exceeded_ticks"] == 0
    print(
        "receipt handoff OK: dual", dual["id"], "running,",
        long_short, "paused at checkpoint", short["checkpoint_step"],
    )

    print("SMOKE_BACKFILL_OK")


if __name__ == "__main__":
    main()
