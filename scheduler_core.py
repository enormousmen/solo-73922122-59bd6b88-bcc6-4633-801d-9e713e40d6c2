"""Thread-safe scheduling core for two simulated training nodes.

The core is intentionally independent of Flask so the scheduling rules can be
unit-tested without a web server or Docker.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional


NODE_IDS = ("node-1", "node-2")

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
}

RECEIPT_STATUS_LABELS = {
    "held": "暂扣中",
    "applied": "已生效",
    "stale": "旧回执·已拒绝",
    "duplicate": "重复回执·已忽略",
}

RECEIPT_KIND_LABELS = {
    "checkpoint_ack": "保存步数并停算确认",
    "save_failed": "保存失败回执",
}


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

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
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
    status: str = "held"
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

        self.tick_count = 0
        self.jobs: dict[str, Job] = {}
        self.queued_order: list[str] = []
        self.nodes: dict[str, Node] = {node_id: Node(id=node_id) for node_id in NODE_IDS}
        self.receipts: dict[str, Receipt] = {}
        self.receipt_order: list[str] = []
        self.events: list[dict[str, Any]] = []

        self._job_seq = 0
        self._receipt_seq = 0
        self._event_seq = 0

        self.log("调度器已启动：两台模拟节点，每台最多一个任务", level="success")

    # ------------------------------------------------------------------
    # Public query / serialization
    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            queue: list[dict[str, Any]] = []
            for position, job_id in enumerate(self.queued_order, start=1):
                job = self.jobs[job_id]
                job.queue_position = position
                item = job.to_dict()
                item["queue_position"] = position
                queue.append(item)

            jobs = [self.jobs[job_id].to_dict() for job_id in sorted(self.jobs)]
            jobs.sort(key=lambda j: j["created_tick"])

            nodes: list[dict[str, Any]] = []
            for node_id in NODE_IDS:
                node = self.nodes[node_id]
                data = node.to_dict()
                data["owner_label"] = self._owner_label(node)
                data["held_receipts"] = [
                    self.receipts[rid].to_dict()
                    for rid in self.receipt_order
                    if self.receipts[rid].node_id == node_id
                    and self.receipts[rid].status == "held"
                ]
                data["held_receipt_count"] = len(data["held_receipts"])
                nodes.append(data)

            receipt_items = [self.receipts[rid].to_dict() for rid in self.receipt_order]
            receipt_items.reverse()

            return {
                "tick": self.tick_count,
                "time": time.strftime("%H:%M:%S"),
                "steps_per_tick": self.steps_per_tick,
                "save_delay_ticks": self.save_delay_ticks,
                "nodes": nodes,
                "jobs": jobs,
                "queue": queue,
                "receipts": receipt_items[-80:],
                "events": list(reversed(self.events[-80:])),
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
            self._job_seq += 1
            job_id = f"{'D' if kind == 'dual' else 'S'}-{self._job_seq:03d}"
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
            self.jobs[job_id] = job
            self.queued_order.append(job_id)
            self.log(
                f"提交{JOB_STATUS_LABELS['queued'] and ('双机单' if kind == 'dual' else '单机单')} "
                f"{job_id}"
                + ("" if kind == "dual" else f"（{'不可暂停' if not pausable else '可暂停'}）"),
                level="info",
                job_id=job_id,
            )
            self.reconcile()
            return job.to_dict()

    def end_job(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError(f"未知任务: {job_id}")
            if job.status in {"completed", "ended", "start_failed"}:
                self.log(f"任务 {job_id} 已处于终态 {job.status_label if hasattr(job, 'status_label') else job.status}", "warn", job_id)
                return job.to_dict()

            self.log(f"用户结束任务 {job_id}", level="warn", job_id=job_id)

            if job.kind == "dual" and job.status in {"running", "preparing"}:
                self._finish_dual(job, "ended", "用户手动结束双机单")
                self.reconcile()
                return job.to_dict()

            if job_id in self.queued_order:
                self.queued_order.remove(job_id)

            if job.status == "paused":
                job.status = "ended"
                job.finished_tick = self.tick_count
                job.result = "用户结束已暂停任务"
                job.paused_for_dual = None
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
    # Simulation tick
    # ------------------------------------------------------------------
    def tick(self, count: int = 1) -> None:
        """Advance the deterministic simulated cluster by one or more ticks."""
        for _ in range(max(1, int(count))):
            with self.lock:
                self.tick_count += 1
                self._advance_running_work()
                self._complete_due_checkpoints()
                self.reconcile()

    def _advance_running_work(self) -> None:
        finished_duals: list[Job] = []

        # Dual steps are cluster-level and copied to both node views.
        for job in list(self.jobs.values()):
            if job.status != "running" or job.kind != "dual":
                continue
            job.step += self.steps_per_tick
            for node_id in job.nodes:
                node = self.nodes[node_id]
                node.step = job.step
                node.last_step = job.step
            if job.target_steps > 0 and job.step >= job.target_steps:
                job.step = job.target_steps
                # Defer resume/cleanup until after this tick's single-node
                # advancement so a resumed checkpoint is visibly the baseline.
                finished_duals.append(job)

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
            running_dual = self._find_job_by_status("running", kind="dual")
            if running_dual:
                return

            preparing_dual = self._find_job_by_status("preparing", kind="dual")
            if preparing_dual:
                self._begin_dual_preparation(preparing_dual)
                return

            # Defensive queue cleanup.
            self.queued_order = [jid for jid in self.queued_order if self.jobs[jid].status == "queued"]
            if not self.queued_order:
                return

            head = self.jobs[self.queued_order[0]]

            if head.kind == "single":
                idle_node = self._idle_node()
                if idle_node is not None:
                    self.queued_order.pop(0)
                    self._assign_single(head, idle_node)
                return

            # Head is a queued dual. If a non-pausable lease blocks it, use idle
            # nodes for later pausable singles (backfilling around the queue).
            blocker = self._nonpausable_blocker()
            if blocker is not None:
                for node_id in NODE_IDS:
                    node = self.nodes[node_id]
                    if node.state != "idle" or node.job_id is not None:
                        continue
                    backfill = self._pick_backfill_single()
                    if backfill is None:
                        break
                    self.queued_order.remove(backfill.id)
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

    def _pick_backfill_single(self) -> Optional[Job]:
        # While the head dual is blocked by a non-pausable lease, deliberately
        # backfill only with later pausable singles. Starting another
        # non-pausable single would create an additional blocker.
        for job_id in self.queued_order[1:]:
            job = self.jobs[job_id]
            if job.kind == "single" and job.pausable and job.status == "queued":
                return job
        return None

    def _begin_dual_preparation(self, dual: Job) -> None:
        if dual.status == "queued":
            dual.status = "preparing"
            dual.started_tick = self.tick_count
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
        if dual.id in self.queued_order:
            self.queued_order.remove(dual.id)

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
        receipt_id = f"R-{self._receipt_seq:04d}"
        receipt = Receipt(id=receipt_id, created_tick=self.tick_count, **kwargs)
        if self.nodes[receipt.node_id].hold_receipts:
            receipt.status = "held"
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
        if dual.id in self.queued_order:
            self.queued_order.remove(dual.id)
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
                for rid in self.receipt_order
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
            node_id=node_id,
        )

    # ------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------
    def _complete_single(self, job: Job, reason: str) -> None:
        job.status = "completed"
        job.result = reason
        job.finished_tick = self.tick_count
        if job.id in self.queued_order:
            self.queued_order.remove(job.id)
        for node in self.nodes.values():
            if node.job_id == job.id:
                node.last_step = node.step
                node.job_id = None
                node.state = "idle"
                node.sim_status = "idle"
                node.pending = None
                node.last_message = "单机单完成，节点空闲"
                node.active_epoch += 1
        self.log(f"单机单 {job.id} 完成：{reason}", level="success", job_id=job.id)

    def _finish_dual(self, dual: Job, status: str, reason: str) -> None:
        if dual.status in {"completed", "ended", "start_failed"}:
            return
        dual.status = status
        dual.result = reason
        dual.finished_tick = self.tick_count
        if dual.id in self.queued_order:
            self.queued_order.remove(dual.id)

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

        self.log(f"双机单 {dual.id} {JOB_STATUS_LABELS[status]}：{reason}", level="success" if status == "completed" else "warn", job_id=dual.id)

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

    def _find_job_by_status(self, status: str, kind: Optional[str] = None) -> Optional[Job]:
        for job in self.jobs.values():
            if job.status == status and (kind is None or job.kind == kind):
                return job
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
