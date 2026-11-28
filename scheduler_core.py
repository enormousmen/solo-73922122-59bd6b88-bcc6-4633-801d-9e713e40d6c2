"""Thread-safe scheduling core for two simulated training nodes.

The core is intentionally independent of Flask so the scheduling rules can be
unit-tested without a web server or Docker.

Large-queue design
------------------
The backfill rule ("earliest still-queued pausable single goes to the node that
frees up while the head dual waits behind a non-pausable lease") must stay
bounded even when tens of thousands of jobs exist.  To make every scheduling
decision independent of queue length, queued jobs are kept in two intrusive
linked lists:

* the submission-order list (all queued jobs, used for the head of queue and
  for paged display);
* the pausable-candidate list (only queued pausable singles, FIFO), so picking
  a backfill job is O(1) instead of scanning past the non-pausable wall.

An :class:`AccessMeter` counts every task-store and queue-entry access made
while a tick is being advanced/dispatched.  Display/query code never runs while
the meter is active, so status queries are free of charge by construction.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional


NODE_IDS = ("node-1", "node-2")

# Hard per-tick budget for task/queue accesses (advancement + dispatch).
TICK_ACCESS_BUDGET = 32

# How many finished jobs stay readily visible without an explicit paged query.
RECENT_TERMINAL_LIMIT = 120
# Snapshot windows keep the default page cheap with 20k+ jobs in the store.
SNAPSHOT_QUEUE_WINDOW = 100
SNAPSHOT_TERMINAL_WINDOW = 60

NODE_STATE_LABELS = {
    "idle": "空闲",
    "running": "训练中",
    "checkpointing": "保存并停算中",
    "reserved": "已收回·预留给双机单",
    "dual": "双机训练中",
}

JOB_STATUS_LABELS = {
    "queued": "排队中",
    "preparing": "双机开工准备中",
    "running": "训练中",
    "stopping": "等待保存停算回执",
    "paused": "已暂停·保存点已确认",
    "start_failed": "启动失败",
    "completed": "已完成",
    "ended": "已结束",
    "canceled": "已取消",
}

RECEIPT_STATUS_LABELS = {
    "held": "暂扣中",
    "new": "待处理",
    "applied": "已生效",
    "stale": "旧回执·已拒绝",
    "duplicate": "重复回执·已忽略",
}

RECEIPT_KIND_LABELS = {
    "checkpoint_ack": "保存步数并停算确认",
    "save_failed": "保存失败回执",
}

# Internal link fields; never exposed in API payloads.
_QUEUE_LINK_FIELDS = ("q_next", "q_prev", "p_next", "p_prev")


class AccessMeter:
    """Counts task-store / queue-entry accesses performed inside one tick.

    Only the advancement and the dispatch decision are metered.  Snapshot and
    history queries leave the meter inactive, matching the rule that "status
    queries are counted separately".
    """

    def __init__(self, budget: int = TICK_ACCESS_BUDGET, history_limit: int = 200) -> None:
        self.budget = budget
        self.history_limit = history_limit
        self.active = False
        self.phase = "idle"
        self.tick: Optional[int] = None
        self.current = 0
        self.phase_counts: dict[str, int] = {}
        self.history: list[dict[str, int]] = []
        self.exceeded_ticks = 0
        self.max_seen = 0
        self.over_budget_events: list[str] = []
        self._warned_this_tick = False

    @contextmanager
    def tick_scope(self, tick: int) -> Iterator[None]:
        """Open metering for one whole tick (advancement + dispatch)."""
        self.active = True
        self.tick = tick
        self.current = 0
        self.phase_counts = {"advance": 0, "checkpoint": 0, "dispatch": 0}
        self._warned_this_tick = False
        previous_phase = self.phase
        self.phase = "advance"
        try:
            yield
        finally:
            record = {
                "tick": tick,
                "total": self.current,
                "advance": self.phase_counts.get("advance", 0),
                "checkpoint": self.phase_counts.get("checkpoint", 0),
                "dispatch": self.phase_counts.get("dispatch", 0),
                "budget": self.budget,
                "within_budget": int(self.current <= self.budget),
            }
            self.history.append(record)
            if len(self.history) > self.history_limit:
                del self.history[: len(self.history) - self.history_limit]
            self.max_seen = max(self.max_seen, self.current)
            if self.current > self.budget:
                self.exceeded_ticks += 1
            self.active = False
            self.phase = previous_phase
            self.tick = None
            self.current = 0

    @contextmanager
    def phase_scope(self, phase: str) -> Iterator[None]:
        """Mark a sub-phase inside an active tick scope."""
        if not self.active:
            yield
            return
        previous_phase = self.phase
        self.phase = phase
        try:
            yield
        finally:
            self.phase = previous_phase

    def note(self, kind: str, count: int = 1) -> None:
        if not self.active:
            return
        self.current += count
        self.phase_counts[self.phase] = self.phase_counts.get(self.phase, 0) + count
        if self.current > self.budget and not self._warned_this_tick:
            self._warned_this_tick = True
            self.over_budget_events.append(
                f"tick {self.tick} 阶段 {self.phase} 累计 {self.current} 次，超过预算 {self.budget}"
            )
            del self.over_budget_events[:-20]

    def stats(self) -> dict[str, Any]:
        history = self.history
        totals = [item["total"] for item in history]
        return {
            "budget": self.budget,
            "measured_ticks": len(history),
            "max_accesses": self.max_seen,
            "last_tick": history[-1] if history else None,
            "exceeded_ticks": self.exceeded_ticks,
            "over_budget_events": list(self.over_budget_events[-10:]),
            "average_accesses": round(sum(totals) / len(totals), 2) if totals else 0.0,
        }


class MeteredJobStore(dict):
    """Task dictionary whose reads/writes are charged to the active tick."""

    def __init__(self, meter: AccessMeter) -> None:
        super().__init__()
        self._meter = meter

    def __getitem__(self, key: str) -> "Job":
        self._meter.note("job")
        return super().__getitem__(key)  # type: ignore[return-value]

    def get(self, key: str, default: Any = None) -> Any:
        self._meter.note("job")
        return super().get(key, default)

    def __setitem__(self, key: str, value: "Job") -> None:
        self._meter.note("job")
        super().__setitem__(key, value)

    def __contains__(self, key: object) -> bool:
        self._meter.note("job")
        return super().__contains__(key)

    def pop(self, key: str, default: Any = None) -> Any:
        self._meter.note("job")
        return super().pop(key, default)


@dataclass
class Job:
    id: str
    kind: str  # dual | single
    pausable: bool
    target_steps: int
    status: str = "queued"
    step: int = 0
    checkpoint_step: int = 0
    nodes: list[str] = field(default_factory=list)
    paused_node_id: Optional[str] = None
    paused_for_dual: Optional[str] = None
    resume_count: int = 0
    queue_position: Optional[int] = None
    error: Optional[str] = None
    result: Optional[str] = None
    created_tick: int = 0
    started_tick: Optional[int] = None
    finished_tick: Optional[int] = None

    # Intrusive linked-list links for the two queue indexes.
    q_next: Optional[str] = None
    q_prev: Optional[str] = None
    p_next: Optional[str] = None
    p_prev: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        for link_name in _QUEUE_LINK_FIELDS:
            data.pop(link_name, None)
        data["kind_label"] = "双机单" if self.kind == "dual" else "单机单"
        data["status_label"] = JOB_STATUS_LABELS.get(self.status, self.status)
        data["pausable_label"] = "可暂停" if self.pausable else "不可暂停"
        if self.target_steps > 0:
            data["progress"] = min(100.0, round(100.0 * self.step / self.target_steps, 1))
        else:
            data["progress"] = 0.0
        return data


@dataclass
class Receipt:
    id: str
    node_id: str
    kind: str
    job_id: str
    epoch: int
    step: int
    created_tick: int
    dual_id: Optional[str] = None
    saved_step: Optional[int] = None
    saved: bool = False
    stopped: bool = False
    status: str = "new"
    handled_tick: Optional[int] = None
    handling: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["kind_label"] = RECEIPT_KIND_LABELS.get(self.kind, self.kind)
        data["status_label"] = RECEIPT_STATUS_LABELS.get(self.status, self.status)
        return data


@dataclass
class Node:
    id: str
    state: str = "idle"
    sim_status: str = "idle"
    job_id: Optional[str] = None
    active_epoch: int = 0
    step: int = 0
    last_step: int = 0
    checkpoint_step: int = 0
    hold_receipts: bool = False
    fail_next_save: bool = False
    pending: Optional[dict[str, Any]] = None
    last_message: str = "节点空闲"
    held_receipt_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["state_label"] = NODE_STATE_LABELS.get(self.state, self.state)
        data["sim_status_label"] = {
            "idle": "模拟进程空闲",
            "running": "正在计算",
            "saving": "正在保存",
            "stopped": "已停算·回执待调度接收",
            "reserved": "已腾出",
        }.get(self.sim_status, self.sim_status)
        return data


class Scheduler:
    def __init__(
        self,
        steps_per_tick: int = 3,
        save_delay_ticks: int = 2,
        log_limit: int = 200,
    ) -> None:
        self.lock = threading.RLock()
        self.steps_per_tick = max(1, int(steps_per_tick))
        self.save_delay_ticks = max(1, int(save_delay_ticks))
        self.log_limit = log_limit

        self.meter = AccessMeter()

        self.tick_count = 0
        self.jobs: MeteredJobStore = MeteredJobStore(self.meter)
        self.nodes: dict[str, Node] = {node_id: Node(id=node_id) for node_id in NODE_IDS}
        self.receipts: dict[str, Receipt] = {}
        self.receipt_order: list[str] = []
        self.events: list[dict[str, Any]] = []

        # Submission-order intrusive queue of queued job ids.
        self._q_head: Optional[str] = None
        self._q_tail: Optional[str] = None
        self._queue_size = 0
        # FIFO index of queued pausable singles for O(1) backfill selection.
        self._p_head: Optional[str] = None
        self._p_tail: Optional[str] = None
        self._pausable_queue_size = 0

        # Direct pointers avoid scanning the whole task table each tick.
        self._active_dual_id: Optional[str] = None
        self._preparing_dual_id: Optional[str] = None

        # Every job that reached a terminal state, oldest first (full history).
        self.terminal_order: list[str] = []
        self._recent_terminal_ids: list[str] = []

        self._job_seq = 0
        self._receipt_seq = 0
        self._event_seq = 0

        self.log("调度器已启动：两台模拟节点，每台最多一个任务", level="success")

    # ------------------------------------------------------------------
    # Queue indexes (intrusive linked lists; every touch is metered)
    # ------------------------------------------------------------------
    def _is_pausable_candidate(self, job: Job) -> bool:
        return job.kind == "single" and job.pausable and job.status == "queued"

    def _q_append(self, job: Job) -> None:
        self.meter.note("queue")
        job.q_prev = self._q_tail
        job.q_next = None
        if self._q_tail is not None:
            self.jobs[self._q_tail].q_next = job.id
        else:
            self._q_head = job.id
        self._q_tail = job.id
        self._queue_size += 1
        if self._is_pausable_candidate(job):
            self._p_append(job)

    def _q_unlink(self, job: Job) -> None:
        if job.q_prev is None and job.q_next is None and self._q_head != job.id:
            # Already detached.
            return
        self.meter.note("queue")
        prev_id, next_id = job.q_prev, job.q_next
        if prev_id is not None:
            self.jobs[prev_id].q_next = next_id
        else:
            self._q_head = next_id
        if next_id is not None:
            self.jobs[next_id].q_prev = prev_id
        else:
            self._q_tail = prev_id
        job.q_prev = job.q_next = None
        self._queue_size -= 1
        if self._p_contains(job):
            self._p_unlink(job)

    def _p_append(self, job: Job) -> None:
        self.meter.note("queue")
        job.p_prev = self._p_tail
        job.p_next = None
        if self._p_tail is not None:
            self.jobs[self._p_tail].p_next = job.id
        else:
            self._p_head = job.id
        self._p_tail = job.id
        self._pausable_queue_size += 1

    def _p_contains(self, job: Job) -> bool:
        return job.p_prev is not None or job.p_next is not None or self._p_head == job.id

    def _p_unlink(self, job: Job) -> None:
        if not self._p_contains(job):
            return
        self.meter.note("queue")
        prev_id, next_id = job.p_prev, job.p_next
        if prev_id is not None:
            self.jobs[prev_id].p_next = next_id
        else:
            self._p_head = next_id
        if next_id is not None:
            self.jobs[next_id].p_prev = prev_id
        else:
            self._p_tail = prev_id
        job.p_prev = job.p_next = None
        self._pausable_queue_size -= 1

    def _p_pop_head(self) -> Optional[Job]:
        if self._p_head is None:
            return None
        self.meter.note("queue")
        job = self.jobs[self._p_head]
        self._p_unlink(job)
        return job

    def _queue_head_job(self) -> Optional[Job]:
        if self._q_head is None:
            return None
        self.meter.note("queue")
        return self.jobs[self._q_head]

    def _iter_queue_ids(self) -> Iterator[str]:
        # Query-only traversal; the meter is inactive on query paths.
        current = self._q_head
        while current is not None:
            yield current
            current = self.jobs[current].q_next

    def _remove_from_queues(self, job: Job) -> None:
        if job.q_prev is not None or job.q_next is not None or self._q_head == job.id:
            self._q_unlink(job)
        elif self._p_contains(job):
            self._p_unlink(job)

    def _mark_terminal(self, job: Job) -> None:
        if job.id not in self.terminal_order:
            self.terminal_order.append(job.id)
            self._recent_terminal_ids.append(job.id)
            del self._recent_terminal_ids[:-RECENT_TERMINAL_LIMIT]

    # ------------------------------------------------------------------
    # Public query / serialization (never metered: status queries are free)
    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            queue: list[dict[str, Any]] = []
            for position, job_id in enumerate(self._iter_queue_ids(), start=1):
                job = self.jobs[job_id]
                job.queue_position = position
                if position <= SNAPSHOT_QUEUE_WINDOW:
                    item = job.to_dict()
                    item["queue_position"] = position
                    queue.append(item)

            # Default page stays cheap: active jobs, the visible queue window
            # and the most recent terminal jobs.  Full history is paged via
            # query_jobs() / the history page.
            visible_ids: list[str] = []
            seen: set[str] = set()

            def _include(job_id: str) -> None:
                if job_id not in seen and job_id in self.jobs:
                    seen.add(job_id)
                    visible_ids.append(job_id)

            for node in self.nodes.values():
                if node.job_id:
                    _include(node.job_id)
            for job in self.jobs.values():
                if job.status in {"preparing", "stopping", "paused"}:
                    _include(job.id)
            for item in queue:
                _include(item["id"])
            for job_id in reversed(self._recent_terminal_ids[-SNAPSHOT_TERMINAL_WINDOW:]):
                _include(job_id)

            jobs = [self.jobs[job_id].to_dict() for job_id in visible_ids]
            jobs.sort(key=lambda j: (j["created_tick"], j["id"]))

            nodes: list[dict[str, Any]] = []
            for node_id in NODE_IDS:
                node = self.nodes[node_id]
                data = node.to_dict()
                data["owner_label"] = self._owner_label(node)
                data["held_receipts"] = [
                    self.receipts[rid].to_dict()
                    for rid in node.held_receipt_ids
                    if self.receipts.get(rid) and self.receipts[rid].status == "held"
                ]
                data["held_receipt_count"] = len(data["held_receipts"])
                nodes.append(data)

            receipt_items = [self.receipts[rid].to_dict() for rid in self.receipt_order]
            receipt_items.reverse()

            status_counts: dict[str, int] = {}
            for job in self.jobs.values():
                status_counts[job.status] = status_counts.get(job.status, 0) + 1

            return {
                "tick": self.tick_count,
                "time": time.strftime("%H:%M:%S"),
                "steps_per_tick": self.steps_per_tick,
                "save_delay_ticks": self.save_delay_ticks,
                "nodes": nodes,
                "jobs": jobs,
                "queue": queue,
                "queue_total": self._queue_size,
                "queue_window": SNAPSHOT_QUEUE_WINDOW,
                "pausable_queue_total": self._pausable_queue_size,
                "receipts": receipt_items[-80:],
                "events": list(reversed(self.events[-80:])),
                "status_counts": status_counts,
                "ended_total": status_counts.get("ended", 0)
                + status_counts.get("completed", 0)
                + status_counts.get("canceled", 0),
                "access": self.meter.stats(),
                "counts": {
                    "held_receipts": sum(
                        1 for r in self.receipts.values() if r.status == "held"
                    ),
                    "active_jobs": sum(
                        1
                        for j in self.jobs.values()
                        if j.status in {"queued", "preparing", "running", "stopping", "paused"}
                    ),
                },
            }

    def query_queue(self, offset: int = 0, limit: int = 50) -> dict[str, Any]:
        """Paged submission-order queue view (a status query, not metered)."""
        with self.lock:
            offset = max(0, int(offset))
            limit = max(1, min(500, int(limit)))
            items: list[dict[str, Any]] = []
            for position, job_id in enumerate(self._iter_queue_ids(), start=1):
                if position <= offset:
                    continue
                if position > offset + limit:
                    break
                job = self.jobs[job_id]
                job.queue_position = position
                item = job.to_dict()
                item["queue_position"] = position
                items.append(item)
            return {
                "total": self._queue_size,
                "offset": offset,
                "limit": limit,
                "entries": items,
            }

    def query_jobs(
        self,
        status: Optional[str] = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Paged job history, optionally filtered by status (not metered)."""
        with self.lock:
            offset = max(0, int(offset))
            limit = max(1, min(500, int(limit)))
            if status in {"ended", "completed", "canceled", "start_failed"}:
                source = [
                    jid
                    for jid in self.terminal_order
                    if jid in self.jobs and self.jobs[jid].status == status
                ]
            elif status:
                source = [jid for jid, job in self.jobs.items() if job.status == status]
                source.sort(key=lambda jid: (self.jobs[jid].created_tick, jid))
            else:
                source = list(self.terminal_order)
            page = source[offset : offset + limit]
            return {
                "total": len(source),
                "offset": offset,
                "limit": limit,
                "status": status,
                "entries": [self.jobs[jid].to_dict() for jid in page],
            }

    def _owner_label(self, node: Node) -> str:
        if not node.job_id:
            return "无主 / 空闲"
        job = self.jobs.get(node.job_id)
        if not job:
            return f"{node.job_id}（任务记录不存在）"
        if job.kind == "dual":
            if node.state == "reserved":
                return f"预留双机单 {job.id}"
            return f"双机单 {job.id}"
        prefix = "不可暂停单机单" if not job.pausable else "可暂停单机单"
        return f"{prefix} {job.id}"

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def submit_job(
        self,
        kind: str = "single",
        pausable: bool = True,
        target_steps: int = 60,
    ) -> dict[str, Any]:
        with self.lock:
            job = self._build_job(kind=kind, pausable=pausable, target_steps=target_steps)
            self.jobs[job.id] = job
            self._q_append(job)
            self.log(
                f"提交{('双机单' if job.kind == 'dual' else '单机单')} {job.id}"
                + ("" if job.kind == "dual" else f"（{'不可暂停' if not job.pausable else '可暂停'}）"),
                level="info",
                job_id=job.id,
            )
            self.reconcile()
            return job.to_dict()

    def _build_job(
        self,
        kind: str,
        pausable: bool,
        target_steps: int,
        status: Optional[str] = None,
    ) -> Job:
        self._job_seq += 1
        job_id = f"{'D' if kind == 'dual' else 'S'}-{self._job_seq:05d}"
        kind = "dual" if kind == "dual" else "single"
        if kind == "dual":
            pausable = False
        try:
            target_steps = max(0, min(1_000_000, int(target_steps)))
        except (TypeError, ValueError):
            target_steps = 60
        job = Job(
            id=job_id,
            kind=kind,
            pausable=pausable,
            target_steps=target_steps,
            created_tick=self.tick_count,
        )
        if status:
            job.status = status
        return job

    def cancel_job(self, job_id: str, reason: str = "用户取消排队任务") -> dict[str, Any]:
        """Cancel a still-queued job. Running/paused jobs must use end_job()."""
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError(f"未知任务: {job_id}")
            if job.status != "queued":
                raise ValueError(f"任务 {job_id} 状态为 {job.status}，仅排队中的任务可取消")
            self._remove_from_queues(job)
            job.status = "canceled"
            job.finished_tick = self.tick_count
            job.result = reason
            self._mark_terminal(job)
            self.log(f"排队任务 {job_id} 已取消，回填候选队列同步移除", level="warn", job_id=job_id)
            return job.to_dict()

    def cancel_front_pausable(self, count: int = 100) -> dict[str, Any]:
        """Cancel the earliest *count* queued pausable singles (between ticks)."""
        with self.lock:
            count = max(0, int(count))
            canceled_ids: list[str] = []
            while len(canceled_ids) < count and self._p_head is not None:
                job = self.jobs[self._p_head]
                self._remove_from_queues(job)
                job.status = "canceled"
                job.finished_tick = self.tick_count
                job.result = "批量取消队首可暂停短单"
                self._mark_terminal(job)
                canceled_ids.append(job.id)
            if canceled_ids:
                self.log(
                    f"已取消最前面的 {len(canceled_ids)} 笔可暂停短单，后续短单按序补位",
                    level="warn",
                )
            return {
                "canceled_count": len(canceled_ids),
                "canceled_ids": canceled_ids,
                "queue_total": self._queue_size,
                "pausable_queue_total": self._pausable_queue_size,
            }

    def end_job(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError(f"未知任务: {job_id}")
            if job.status in {"completed", "ended", "start_failed", "canceled"}:
                self.log(f"任务 {job_id} 已处于终态 {job.status}", "warn", job_id)
                return job.to_dict()

            self.log(f"用户结束任务 {job_id}", level="warn", job_id=job_id)

            if job.kind == "dual" and job.status in {"running", "preparing"}:
                self._finish_dual(job, "ended", "用户手动结束双机单")
                self.reconcile()
                return job.to_dict()

            self._remove_from_queues(job)

            if job.status == "paused":
                job.status = "ended"
                job.finished_tick = self.tick_count
                job.result = "用户结束已暂停任务"
                job.paused_for_dual = None
                self._mark_terminal(job)
                self.log(f"已暂停单机单 {job_id} 被结束，不再续跑", "warn", job_id)
                self.reconcile()
                return job.to_dict()

            # An explicit end invalidates the node lease. Any already-generated
            # old checkpoint receipt will therefore fail the epoch fence.
            for node in self.nodes.values():
                if node.job_id == job_id:
                    node.last_step = node.step
                    node.job_id = None
                    node.state = "idle"
                    node.sim_status = "idle"
                    node.pending = None
                    node.last_message = "任务被用户结束，节点已释放"
                    node.active_epoch += 1

            job.status = "ended"
            job.finished_tick = self.tick_count
            job.result = "用户手动结束"
            self._mark_terminal(job)
            self.reconcile()
            return job.to_dict()

    def set_hold_receipts(self, node_id: str, hold: bool) -> dict[str, Any]:
        with self.lock:
            node = self._get_node(node_id)
            node.hold_receipts = bool(hold)
            node.last_message = "已暂扣该节点后续回执" if hold else "已取消回执暂扣"
            self.log(
                f"节点 {node_id} {'开始暂扣回执' if hold else '取消暂扣回执（已暂存回执仍需手动放行）'}",
                level="warn" if hold else "info",
                node_id=node_id,
            )
            return node.to_dict()

    def simulate_save_failure(self, node_id: str, enabled: bool = True) -> dict[str, Any]:
        with self.lock:
            node = self._get_node(node_id)
            node.fail_next_save = bool(enabled)
            if node.pending and node.pending.get("type") == "checkpoint":
                node.pending["fail_once"] = bool(enabled)
            node.last_message = "已设置：下一次保存失败" if enabled else "已取消保存失败模拟"
            self.log(
                f"节点 {node_id} {'将模拟下一次保存失败' if enabled else '取消模拟保存失败'}",
                level="error" if enabled else "info",
                node_id=node_id,
            )
            return node.to_dict()

    def release_node_receipts(self, node_id: str, unhold: bool = False) -> list[dict[str, Any]]:
        with self.lock:
            self._get_node(node_id)
            held_ids = [
                rid
                for rid in self.receipt_order
                if self.receipts[rid].node_id == node_id
                and self.receipts[rid].status == "held"
            ]
            released = [self.release_receipt(rid) for rid in held_ids]
            if unhold:
                self.set_hold_receipts(node_id, False)
            return released

    def release_receipt(self, receipt_id: str) -> dict[str, Any]:
        with self.lock:
            receipt = self.receipts.get(receipt_id)
            if receipt is None:
                raise KeyError(f"未知回执: {receipt_id}")
            if receipt.status != "held":
                return receipt.to_dict()

            self.log(
                f"放行回执 {receipt_id}（节点 {receipt.node_id}，任务 {receipt.job_id}，epoch={receipt.epoch}）",
                node_id=receipt.node_id,
                job_id=receipt.job_id,
            )
            self._apply_receipt(receipt)
            self.reconcile()
            return receipt.to_dict()

    def reset(self) -> None:
        with self.lock:
            self.__init__(  # type: ignore[misc]
                steps_per_tick=self.steps_per_tick,
                save_delay_ticks=self.save_delay_ticks,
                log_limit=self.log_limit,
            )

    # ------------------------------------------------------------------
    # Scenario seeding (10k non-pausable wall + short jobs + ended history)
    # ------------------------------------------------------------------
    def seed_demo_scenario(
        self,
        n_blocking: int = 10_000,
        n_short: int = 300,
        n_ended: int = 10_000,
        blocker_finish_tick: int = 162,
        long_short_position: int = 260,
        long_short_ticks: int = 4,
    ) -> dict[str, Any]:
        """Build the long-queue backfill scenario without per-job reconciliation.

        Layout (submission order):

        #. ``n_ended`` already-ended single jobs (history queryable);
        #. one head dual job, waiting behind the non-pausable wall;
        #. ``n_blocking`` queued non-pausable singles (the long queue);
        #. ``n_short`` queued pausable shorts.  One of them (position
           ``long_short_position`` among shorts) takes ``long_short_ticks``
           ticks so that when the long blocker finishes naturally, the other
           node is still computing and hands over via a save-stop receipt.

        Two non-pausable leases run initially.  The node-2 blocker is seeded as
        completed so tick #1 already finishes one short and backfills the next.
        """
        with self.lock:
            self.reset()
            short_steps = self.steps_per_tick  # one tick per short job

            # 1) Ended history.
            for _ in range(max(0, n_ended)):
                job = self._build_job("single", pausable=True, target_steps=short_steps)
                job.status = "ended"
                job.started_tick = 0
                job.finished_tick = 0
                job.result = "历史已结束任务（场景预置）"
                job.step = job.target_steps
                self.jobs[job.id] = job
                self._mark_terminal(job)

            # 2) Head dual.
            dual = self._build_job("dual", pausable=False, target_steps=6 * self.steps_per_tick)
            self.jobs[dual.id] = job_dual = dual
            self._q_append(dual)

            # 3) Non-pausable wall behind the dual.
            for _ in range(max(0, n_blocking)):
                job = self._build_job("single", pausable=False, target_steps=0)
                self.jobs[job.id] = job
                self._q_append(job)

            # 4) Pausable shorts (one deliberately long for receipt handoff).
            long_index = max(1, min(n_short, int(long_short_position))) - 1
            short_ids: list[str] = []
            for index in range(max(1, n_short)):
                ticks = long_short_ticks if index == long_index else 1
                job = self._build_job(
                    "single",
                    pausable=True,
                    target_steps=max(self.steps_per_tick, ticks * self.steps_per_tick),
                )
                self.jobs[job.id] = job
                self._q_append(job)
                short_ids.append(job.id)
            long_short_id = short_ids[long_index] if short_ids else None

            # 5) Two running non-pausable blocker leases.
            long_blocker = self._build_job(
                "single",
                pausable=False,
                target_steps=max(self.steps_per_tick, int(blocker_finish_tick) * self.steps_per_tick),
            )
            long_blocker.status = "running"
            long_blocker.started_tick = 0
            long_blocker.nodes = ["node-1"]
            self.jobs[long_blocker.id] = long_blocker
            node1 = self.nodes["node-1"]
            node1.job_id = long_blocker.id
            node1.state = "running"
            node1.sim_status = "running"
            node1.active_epoch += 1
            node1.last_message = f"长挡路单 {long_blocker.id} 运行中（第 {blocker_finish_tick} 拍自然完工）"

            short_blocker = self._build_job(
                "single", pausable=False, target_steps=short_steps
            )
            short_blocker.status = "completed"
            short_blocker.started_tick = 0
            short_blocker.finished_tick = 0
            short_blocker.step = short_steps
            short_blocker.result = "预置挡路单：场景开始即完工，腾出 node-2"
            short_blocker.nodes = ["node-2"]
            self.jobs[short_blocker.id] = short_blocker
            self._mark_terminal(short_blocker)
            node2 = self.nodes["node-2"]
            node2.job_id = None
            node2.state = "idle"
            node2.sim_status = "idle"
            node2.step = short_steps
            node2.last_step = short_steps
            node2.last_message = "挡路单已完工，等待回填第一笔短单"

            self.log(
                f"场景预置完成：{n_ended} 笔已结束、队首双机单 {dual.id}、"
                f"{n_blocking} 笔不可暂停挡路单、{n_short} 笔可暂停短单"
                f"（含长短单 {long_short_id}）",
                level="success",
                job_id=dual.id,
            )
            # One dispatch decision: node-2 immediately receives the earliest
            # pausable short while the head dual stays blocked by node-1.
            self.reconcile()
            return {
                "dual_id": dual.id,
                "long_blocker_id": long_blocker.id,
                "seed_blocker_id": short_blocker.id,
                "short_ids": short_ids,
                "long_short_id": long_short_id,
                "queue_total": self._queue_size,
                "pausable_queue_total": self._pausable_queue_size,
                "node2_backfill": self.nodes["node-2"].job_id,
            }

    # ------------------------------------------------------------------
    # Simulation tick
    # ------------------------------------------------------------------
    def tick(self, count: int = 1) -> None:
        """Advance the deterministic simulated cluster by one or more ticks."""
        for _ in range(max(1, int(count))):
            with self.lock:
                self.tick_count += 1
                tick_no = self.tick_count
                # One metered record per tick; query paths never open a scope.
                with self.meter.tick_scope(tick_no):
                    with self.meter.phase_scope("advance"):
                        self._advance_running_work()
                    with self.meter.phase_scope("checkpoint"):
                        self._complete_due_checkpoints()
                    with self.meter.phase_scope("dispatch"):
                        self.reconcile()

    def _advance_running_work(self) -> None:
        finished_duals: list[Job] = []

        # The active dual is reached through a direct pointer, not a table scan.
        if self._active_dual_id is not None:
            dual = self.jobs.get(self._active_dual_id)
            if dual is not None and dual.status == "running" and dual.kind == "dual":
                dual.step += self.steps_per_tick
                for node_id in dual.nodes:
                    node = self.nodes[node_id]
                    node.step = dual.step
                    node.last_step = dual.step
                if dual.target_steps > 0 and dual.step >= dual.target_steps:
                    dual.step = dual.target_steps
                    finished_duals.append(dual)

        # Single-node steps. A node can be scheduler-state checkpointing while
        # a failure receipt is held; the simulated process then keeps running.
        for node in self.nodes.values():
            if not node.job_id:
                continue
            job = self.jobs.get(node.job_id)
            if not job or job.kind != "single":
                continue
            if node.sim_status in {"running", "saving"} and job.status in {"running", "stopping"}:
                job.step += self.steps_per_tick
                node.step = job.step
                node.last_step = job.step

            if job.status == "running" and job.target_steps > 0 and job.step >= job.target_steps:
                job.step = job.target_steps
                node.step = job.step
                self._complete_single(job, "单机训练到达目标步数")

        for job in finished_duals:
            self._finish_dual(job, "completed", "双机训练到达目标步数")

    def _complete_due_checkpoints(self) -> None:
        for node in self.nodes.values():
            pending = node.pending
            if not pending or pending.get("type") != "checkpoint":
                continue
            if int(pending.get("due_tick", -1)) > self.tick_count:
                continue
            if int(pending.get("epoch", -1)) != node.active_epoch:
                # The request was canceled/fenced before the simulated save.
                node.pending = None
                continue

            job = self.jobs.get(str(pending.get("job_id")))
            dual_id = pending.get("dual_id")
            epoch = int(pending["epoch"])
            fail = bool(node.fail_next_save or pending.get("fail_once"))
            node.fail_next_save = False
            node.pending = None

            if fail:
                receipt = self._add_receipt(
                    node_id=node.id,
                    kind="save_failed",
                    job_id=node.job_id or (job.id if job else "?"),
                    epoch=epoch,
                    step=node.step,
                    dual_id=dual_id,
                    saved=False,
                    stopped=False,
                )
                node.sim_status = "running"
                node.last_message = "模拟保存失败，训练进程继续计算"
                if job:
                    self.log(
                        f"节点 {node.id} 保存失败：单机单 {job.id} 继续推进",
                        level="error",
                        job_id=job.id,
                        node_id=node.id,
                    )
            else:
                saved_step = node.step
                receipt = self._add_receipt(
                    node_id=node.id,
                    kind="checkpoint_ack",
                    job_id=node.job_id or (job.id if job else "?"),
                    epoch=epoch,
                    step=saved_step,
                    dual_id=dual_id,
                    saved_step=saved_step,
                    saved=True,
                    stopped=True,
                )
                node.checkpoint_step = saved_step
                node.sim_status = "stopped"
                node.last_message = f"已在 step={saved_step} 保存并停算，等待调度接收回执"
                self.log(
                    f"节点 {node.id} 已在 step={saved_step} 保存并停算，生成回执 {receipt.id}"
                    + ("（被暂扣）" if node.hold_receipts else ""),
                    level="success",
                    job_id=receipt.job_id,
                    node_id=node.id,
                )

            self._route_receipt(receipt)

    # ------------------------------------------------------------------
    # Scheduling reconciliation
    # ------------------------------------------------------------------
    def reconcile(self) -> None:
        with self.lock:
            if self._active_dual_id is not None:
                return

            if self._preparing_dual_id is not None:
                preparing = self.jobs.get(self._preparing_dual_id)
                if preparing is not None and preparing.status == "preparing":
                    self._begin_dual_preparation(preparing)
                else:
                    self._preparing_dual_id = None
                return

            head = self._queue_head_job()
            if head is None:
                return

            if head.kind == "single":
                idle_node = self._idle_node()
                if idle_node is not None:
                    self._q_unlink(head)
                    self._assign_single(head, idle_node)
                return

            # Head is a queued dual. If a non-pausable lease blocks it, use idle
            # nodes for the earliest pausable singles (O(1) indexed backfill),
            # skipping every non-pausable job queued in front of them.
            blocker = self._nonpausable_blocker()
            if blocker is not None:
                for node_id in NODE_IDS:
                    node = self.nodes[node_id]
                    if node.state != "idle" or node.job_id is not None:
                        continue
                    backfill = self._p_pop_head()
                    if backfill is None:
                        break
                    self._q_unlink(backfill)
                    self._assign_single(backfill, node)
                return

            # Both nodes are idle or owned by pausable singles. Reserve idle
            # nodes immediately and request save-and-stop from busy pausable
            # singles. No new single may be dispatched during preparation.
            self._begin_dual_preparation(head)

    def _assign_single(self, job: Job, node: Node) -> None:
        job.status = "running"
        job.nodes = [node.id]
        job.started_tick = self.tick_count
        job.step = max(job.step, 0)
        node.active_epoch += 1
        node.job_id = job.id
        node.state = "running"
        node.sim_status = "running"
        node.step = job.step
        node.pending = None
        node.last_message = f"开始执行单机单 {job.id}"
        self.log(
            f"节点 {node.id} 开始执行{'不可暂停' if not job.pausable else '可暂停'}单机单 {job.id}",
            level="success",
            job_id=job.id,
            node_id=node.id,
        )

    def _begin_dual_preparation(self, dual: Job) -> None:
        if dual.status == "queued":
            dual.status = "preparing"
            dual.started_tick = self.tick_count
            self._preparing_dual_id = dual.id
            self._remove_from_queues(dual)
            self.log(
                f"队首双机单 {dual.id} 已满足“全空闲或仅被可暂停单占用”，停止派发单机单并准备开工",
                level="warn",
                job_id=dual.id,
            )

        for node_id in NODE_IDS:
            node = self.nodes[node_id]

            if node.state == "idle" and node.job_id is None:
                node.active_epoch += 1
                node.job_id = dual.id
                node.state = "reserved"
                node.sim_status = "reserved"
                node.pending = None
                node.last_message = "节点空闲，已预留给双机单"
                continue

            if node.state == "reserved" and node.job_id == dual.id:
                continue

            job = self.jobs.get(node.job_id or "")
            if (
                job
                and job.kind == "single"
                and job.pausable
                and node.state in {"running", "checkpointing"}
            ):
                if node.state != "checkpointing":
                    self._request_checkpoint(job, node, dual)
                continue

            # Should not normally happen because callers check blockers.
            self.log(
                f"双机单 {dual.id} 准备时发现节点 {node_id} 状态 {node.state}，继续等待",
                level="warn",
                job_id=dual.id,
                node_id=node_id,
            )

        self._maybe_start_dual(dual)

    def _request_checkpoint(self, job: Job, node: Node, dual: Job) -> None:
        node.active_epoch += 1
        epoch = node.active_epoch
        node.state = "checkpointing"
        node.sim_status = "saving"
        node.pending = {
            "type": "checkpoint",
            "job_id": job.id,
            "dual_id": dual.id,
            "epoch": epoch,
            "due_tick": self.tick_count + self.save_delay_ticks,
            "fail_once": False,
        }
        job.status = "stopping"
        self.log(
            f"要求可暂停单机单 {job.id} 在节点 {node.id} 保存步数并停算（epoch={epoch}）；"
            "收到确认前不收回节点",
            level="warn",
            job_id=job.id,
            node_id=node.id,
        )

    def _maybe_start_dual(self, dual: Job) -> None:
        ready_nodes: list[Node] = []
        for node_id in NODE_IDS:
            node = self.nodes[node_id]
            if node.state == "reserved" and node.job_id == dual.id:
                ready_nodes.append(node)

        if len(ready_nodes) != 2:
            return

        dual.status = "running"
        dual.nodes = list(NODE_IDS)
        dual.step = 0
        dual.started_tick = self.tick_count
        dual.finished_tick = None
        self._preparing_dual_id = None
        self._active_dual_id = dual.id

        for node in ready_nodes:
            node.state = "dual"
            node.sim_status = "running"
            node.step = 0
            node.pending = None
            node.last_message = f"与另一节点一起启动双机单 {dual.id}"

        self.log(
            f"两台节点均已腾出并共同启动双机单 {dual.id}",
            level="success",
            job_id=dual.id,
        )

    # ------------------------------------------------------------------
    # Receipt handling / fencing
    # ------------------------------------------------------------------
    def _add_receipt(self, **kwargs: Any) -> Receipt:
        self._receipt_seq += 1
        receipt_id = f"R-{self._receipt_seq:05d}"
        receipt = Receipt(id=receipt_id, created_tick=self.tick_count, **kwargs)
        node = self.nodes[receipt.node_id]
        if node.hold_receipts:
            receipt.status = "held"
            node.held_receipt_ids.append(receipt_id)
        else:
            receipt.status = "new"
        self.receipts[receipt_id] = receipt
        self.receipt_order.append(receipt_id)
        if len(self.receipt_order) > self.log_limit * 2:
            old = self.receipt_order.pop(0)
            self.receipts.pop(old, None)
        return receipt

    def _route_receipt(self, receipt: Receipt) -> None:
        if receipt.status == "held":
            self.log(
                f"回执 {receipt.id} 被节点 {receipt.node_id} 暂扣，调度器尚未收到",
                level="warn",
                node_id=receipt.node_id,
            )
            return
        self._apply_receipt(receipt)

    def _apply_receipt(self, receipt: Receipt) -> None:
        if receipt.status in {"applied", "stale", "duplicate"}:
            return

        node = self.nodes.get(receipt.node_id)
        receipt.handled_tick = self.tick_count

        if node is None:
            receipt.status = "stale"
            receipt.handling = "节点不存在"
            return

        current_job = self.jobs.get(node.job_id or "") if node.job_id else None
        epoch_matches = receipt.epoch == node.active_epoch
        owner_matches = receipt.job_id == node.job_id

        if not epoch_matches or not owner_matches or node.state != "checkpointing":
            receipt.status = "stale"
            receipt.handling = (
                f"拒绝：epoch={receipt.epoch}（当前 {node.active_epoch}），"
                f"回执任务={receipt.job_id}，当前归属={node.job_id or '无'}"
            )
            self.log(
                f"迟到/过期回执 {receipt.id} 未释放节点 {node.id}；{receipt.handling}",
                level="error",
                job_id=receipt.job_id,
                node_id=node.id,
            )
            return

        job = self.jobs.get(receipt.job_id)
        if job is None:
            receipt.status = "stale"
            receipt.handling = "任务不存在"
            return

        if receipt.kind == "checkpoint_ack":
            saved_step = int(receipt.saved_step if receipt.saved_step is not None else receipt.step)
            job.step = saved_step
            job.checkpoint_step = saved_step
            job.status = "paused"
            job.paused_node_id = node.id
            job.paused_for_dual = receipt.dual_id
            receipt.status = "applied"
            receipt.handling = f"确认保存到 step={saved_step} 且已停算，节点收回"

            # The lease now belongs to the preparing dual. Bumping the epoch
            # fences any duplicate or delayed copy of this old receipt.
            dual_id = receipt.dual_id
            node.active_epoch += 1
            node.job_id = dual_id
            node.state = "reserved"
            node.sim_status = "reserved"
            node.step = saved_step
            node.checkpoint_step = saved_step
            node.pending = None
            node.last_message = f"已收回，预留给双机单 {dual_id or '?'}"
            self.log(
                f"收到保存步数并停算确认 {receipt.id}：节点 {node.id} 在 step={saved_step} 腾出",
                level="success",
                job_id=job.id,
                node_id=node.id,
            )
            return

        if receipt.kind == "save_failed":
            receipt.status = "applied"
            receipt.handling = "保存失败已确认；原单机单继续运行"
            node.state = "running"
            node.sim_status = "running"
            node.pending = None
            node.last_message = "保存失败，训练继续推进"
            node.active_epoch += 1
            if job.status == "stopping":
                job.status = "running"
            self.log(
                f"收到节点 {node.id} 保存失败确认 {receipt.id}，相关单机单继续计算",
                level="error",
                job_id=job.id,
                node_id=node.id,
            )
            dual = self.jobs.get(receipt.dual_id or "") if receipt.dual_id else None
            if dual and dual.status == "preparing":
                self._fail_dual_start(dual, f"节点 {node.id} 保存失败")
            return

        receipt.status = "stale"
        receipt.handling = f"未知回执类型 {receipt.kind}"

    def _fail_dual_start(self, dual: Job, reason: str) -> None:
        if dual.status != "preparing":
            return
        dual.status = "start_failed"
        dual.error = reason
        dual.result = reason
        dual.finished_tick = self.tick_count
        self._preparing_dual_id = None
        self._mark_terminal(dual)
        self.log(f"双机单 {dual.id} 启动失败：{reason}", level="error", job_id=dual.id)

        # Resume jobs whose save-and-stop acknowledgement was applied and whose
        # node was consequently reserved for this dual.
        for job in list(self.jobs.values()):
            if job.paused_for_dual == dual.id and job.status == "paused":
                self._resume_single(job, f"双机单 {dual.id} 启动失败，从保存点续跑")

        # For nodes whose checkpoint acknowledgement was still withheld or not
        # yet processed, do not claim the node was reclaimed. Fence the old
        # request and tell the still-owned single to continue. A later release
        # of the old receipt will be rejected by _apply_receipt.
        for node in self.nodes.values():
            pending_dual = (node.pending or {}).get("dual_id")
            held_for_dual = any(
                self.receipts[rid].status == "held"
                and self.receipts[rid].dual_id == dual.id
                and self.receipts[rid].node_id == node.id
                for rid in node.held_receipt_ids
            )
            if pending_dual == dual.id or (
                held_for_dual and node.state == "checkpointing" and node.job_id
            ):
                job = self.jobs.get(node.job_id)
                node.pending = None
                node.active_epoch += 1
                node.state = "running"
                node.sim_status = "running"
                node.last_message = "双机开工失败，撤销旧保存请求并继续计算"
                if job and job.status == "stopping":
                    job.status = "running"
                self.log(
                    f"节点 {node.id} 未凭旧回执释放；撤销过期保存请求，单机单 {node.job_id} 继续推进",
                    level="warn",
                    job_id=node.job_id,
                    node_id=node.id,
                )

    def _resume_single(self, job: Job, reason: str) -> None:
        node_id = job.paused_node_id or (job.nodes[0] if job.nodes else NODE_IDS[0])
        node = self.nodes[node_id]
        job.status = "running"
        job.paused_for_dual = None
        job.paused_node_id = node_id
        job.resume_count += 1
        job.step = job.checkpoint_step
        if node_id not in job.nodes:
            job.nodes = [node_id]

        node.active_epoch += 1
        node.job_id = job.id
        node.state = "running"
        node.sim_status = "running"
        node.step = job.checkpoint_step
        node.pending = None
        node.last_message = f"从保存点 step={job.checkpoint_step} 续跑"
        self.log(
            f"单机单 {job.id} 在节点 {node_id} 从保存点 step={job.checkpoint_step} 续跑（第 {job.resume_count} 次）：{reason}",
            level="success",
            job_id=job.id,
            node_id=node.id,
        )

    # ------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------
    def _complete_single(self, job: Job, reason: str) -> None:
        job.status = "completed"
        job.result = reason
        job.finished_tick = self.tick_count
        self._remove_from_queues(job)
        for node in self.nodes.values():
            if node.job_id == job.id:
                node.last_step = node.step
                node.job_id = None
                node.state = "idle"
                node.sim_status = "idle"
                node.pending = None
                node.last_message = "单机单完成，节点空闲"
                node.active_epoch += 1
        self._mark_terminal(job)
        self.log(f"单机单 {job.id} 完成：{reason}", level="success", job_id=job.id)

    def _finish_dual(self, dual: Job, status: str, reason: str) -> None:
        if dual.status in {"completed", "ended", "start_failed"}:
            return
        dual.status = status
        dual.result = reason
        dual.finished_tick = self.tick_count
        if self._active_dual_id == dual.id:
            self._active_dual_id = None
        if self._preparing_dual_id == dual.id:
            self._preparing_dual_id = None
        self._remove_from_queues(dual)

        # If a preparing dual is ended by the user while a checkpoint is still
        # outstanding, fence that old request and let the single keep ownership.
        for node_id in NODE_IDS:
            node = self.nodes[node_id]
            if node.state == "checkpointing":
                job = self.jobs.get(node.job_id or "") if node.job_id else None
                node.pending = None
                node.active_epoch += 1
                node.state = "running"
                node.sim_status = "running"
                node.last_message = "双机单已结束/取消，继续单机训练"
                if job and job.status == "stopping":
                    job.status = "running"

        for node_id in NODE_IDS:
            node = self.nodes[node_id]
            if node.job_id == dual.id or node.state in {"dual", "reserved"}:
                node.last_step = dual.step
                node.job_id = None
                node.state = "idle"
                node.sim_status = "idle"
                node.pending = None
                node.last_message = f"双机单 {dual.id} 结束，节点空闲"
                node.active_epoch += 1

        self._mark_terminal(dual)
        self.log(
            f"双机单 {dual.id} {JOB_STATUS_LABELS[status]}：{reason}",
            level="success" if status == "completed" else "warn",
            job_id=dual.id,
        )

        for job in list(self.jobs.values()):
            if job.paused_for_dual == dual.id and job.status == "paused":
                self._resume_single(job, f"双机单 {dual.id} 已{JOB_STATUS_LABELS[status]}，从保存点续跑")

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    def _get_node(self, node_id: str) -> Node:
        if node_id not in self.nodes:
            raise KeyError(f"未知节点: {node_id}")
        return self.nodes[node_id]

    def _idle_node(self) -> Optional[Node]:
        for node_id in NODE_IDS:
            node = self.nodes[node_id]
            if node.state == "idle" and node.job_id is None:
                return node
        return None

    def _nonpausable_blocker(self) -> Optional[Node]:
        for node_id in NODE_IDS:
            node = self.nodes[node_id]
            if not node.job_id:
                continue
            job = self.jobs.get(node.job_id)
            if job and job.kind == "single" and not job.pausable and job.status in {"running", "stopping"}:
                return node
        return None

    def log(self, message: str, level: str = "info", **refs: Any) -> None:
        self._event_seq += 1
        event = {
            "id": self._event_seq,
            "tick": self.tick_count,
            "time": time.strftime("%H:%M:%S"),
            "level": level,
            "message": message,
            "job_id": refs.get("job_id"),
            "node_id": refs.get("node_id"),
        }
        self.events.append(event)
        if len(self.events) > self.log_limit:
            self.events = self.events[-self.log_limit :]
