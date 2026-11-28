"""Flask entry point for the two-node training scheduler demo."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from flask import Flask, jsonify, redirect, render_template, request, url_for

from scheduler_core import Scheduler


def _as_bool(source: Any, key: str, default: bool = False) -> bool:
    if key not in source:
        return default
    value = source.get(key)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "on", "yes", "y"}


def _parse_submission(data: Any) -> dict[str, Any]:
    kind = str(data.get("kind", "single")).strip().lower()
    if kind in {"dual", "double", "2", "two"}:
        kind = "dual"
    else:
        kind = "single"

    if "non_pausable" in data:
        pausable = not _as_bool(data, "non_pausable", False)
    elif "pausable" in data:
        pausable = _as_bool(data, "pausable", True)
    else:
        pausable = True

    try:
        target_steps = int(data.get("target_steps", 60))
    except (TypeError, ValueError):
        target_steps = 60

    return {"kind": kind, "pausable": pausable, "target_steps": target_steps}


def create_app(start_background: bool | None = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False

    tick_seconds = float(os.environ.get("TICK_SECONDS", "1.5"))
    scheduler = Scheduler(
        steps_per_tick=int(os.environ.get("STEPS_PER_TICK", "3")),
        save_delay_ticks=int(os.environ.get("SAVE_DELAY_TICKS", "2")),
    )
    app.extensions["scheduler"] = scheduler

    if start_background is None:
        start_background = os.environ.get("SCHEDULER_BACKGROUND", "1") != "0"

    stop_event: threading.Event | None = None
    if start_background:
        stop_event = threading.Event()

        def worker() -> None:
            assert stop_event is not None
            while not stop_event.wait(tick_seconds):
                try:
                    scheduler.tick()
                except Exception:  # pragma: no cover - demo resilience
                    logging.exception("scheduler tick failed")

        thread = threading.Thread(target=worker, name="scheduler-worker", daemon=True)
        thread.start()

    def is_api_request() -> bool:
        return request.path.startswith("/api/") or request.is_json

    def respond(action: str, payload: Any = None, status: int = 200):
        if is_api_request():
            body: dict[str, Any] = {"ok": status < 400, "action": action}
            if isinstance(payload, dict):
                body.update(payload)
            elif payload is not None:
                body["result"] = payload
            return jsonify(body), status
        return redirect(url_for("index"))

    def error_response(message: str, status: int = 400):
        app.logger.warning(message)
        if is_api_request():
            return jsonify({"ok": False, "error": message}), status
        return redirect(url_for("index", error=message))

    @app.get("/")
    def index():
        snapshot = scheduler.snapshot()
        return render_template(
            "index.html",
            state=snapshot,
            tick_seconds=tick_seconds,
            error=request.args.get("error"),
        )

    @app.get("/queue")
    def queue_page():
        try:
            offset = max(0, int(request.args.get("offset", 0)))
            limit = max(1, min(500, int(request.args.get("limit", 50))))
        except (TypeError, ValueError):
            offset, limit = 0, 50
        data = scheduler.query_queue(offset, limit)
        return render_template(
            "queue.html", data=data, state=scheduler.snapshot()
        )

    @app.get("/history")
    def history_page():
        status = request.args.get("status") or None
        try:
            offset = max(0, int(request.args.get("offset", 0)))
            limit = max(1, min(500, int(request.args.get("limit", 50))))
        except (TypeError, ValueError):
            offset, limit = 0, 50
        data = scheduler.query_jobs(status, offset, limit)
        return render_template(
            "history.html", data=data, state=scheduler.snapshot()
        )

    @app.get("/healthz")
    def healthz():
        return jsonify({"ok": True, "tick": scheduler.tick_count})

    @app.get("/api/state")
    def api_state():
        return jsonify({"ok": True, "state": scheduler.snapshot()})

    @app.get("/api/queue")
    def api_queue():
        try:
            offset = int(request.args.get("offset", 0))
            limit = int(request.args.get("limit", 50))
        except (TypeError, ValueError):
            return error_response("offset/limit 必须是整数")
        return jsonify({"ok": True, "queue": scheduler.query_queue(offset, limit)})

    @app.get("/api/jobs/history")
    def api_jobs_history():
        status = request.args.get("status") or None
        try:
            offset = int(request.args.get("offset", 0))
            limit = int(request.args.get("limit", 50))
        except (TypeError, ValueError):
            return error_response("offset/limit 必须是整数")
        return jsonify(
            {"ok": True, "result": scheduler.query_jobs(status, offset, limit)}
        )

    @app.post("/api/scenario/seed")
    @app.post("/scenario/seed")
    def seed_scenario():
        data = request.get_json(silent=True) or request.form
        try:
            kwargs = {
                key: int(data[key])
                for key in (
                    "n_blocking",
                    "n_short",
                    "n_ended",
                    "blocker_finish_tick",
                    "long_short_position",
                    "long_short_ticks",
                )
                if key in data and str(data[key]).strip() != ""
            }
            result = scheduler.seed_demo_scenario(**kwargs)
        except (ValueError, TypeError) as exc:
            return error_response(f"场景参数无效: {exc}")
        return respond("seed_scenario", {"scenario": result})

    @app.post("/api/scenario/cancel-front")
    @app.post("/scenario/cancel-front")
    def cancel_front():
        data = request.get_json(silent=True) or request.form
        try:
            count = int(data.get("count", 100))
        except (TypeError, ValueError):
            count = 100
        result = scheduler.cancel_front_pausable(count)
        return respond("cancel_front_pausable", result)

    @app.post("/api/jobs/<job_id>/cancel")
    @app.post("/jobs/<job_id>/cancel")
    def cancel_job(job_id: str):
        try:
            job = scheduler.cancel_job(job_id)
        except KeyError as exc:
            return error_response(str(exc), 404)
        except ValueError as exc:
            return error_response(str(exc))
        return respond("cancel_job", {"job": job})

    @app.post("/api/tick")
    def api_tick():
        data = request.get_json(silent=True) or request.form
        try:
            count = int(data.get("count", request.args.get("count", 1)))
        except (TypeError, ValueError):
            count = 1
        scheduler.tick(count)
        return jsonify({"ok": True, "state": scheduler.snapshot()})

    @app.post("/api/jobs")
    @app.post("/jobs")
    def submit_job():
        data = request.get_json(silent=True) or request.form
        try:
            parsed = _parse_submission(data)
            job = scheduler.submit_job(**parsed)
        except (ValueError, TypeError) as exc:
            return error_response(str(exc))
        return respond("submit_job", {"job": job})

    @app.post("/api/jobs/<job_id>/end")
    @app.post("/jobs/<job_id>/end")
    def end_job(job_id: str):
        try:
            job = scheduler.end_job(job_id)
        except KeyError as exc:
            return error_response(str(exc), 404)
        return respond("end_job", {"job": job})

    @app.post("/api/nodes/<node_id>/hold")
    @app.post("/nodes/<node_id>/hold")
    def hold_node(node_id: str):
        data = request.get_json(silent=True) or request.form
        hold = _as_bool(data, "hold", not _as_bool(data, "release", False))
        try:
            node = scheduler.set_hold_receipts(node_id, hold)
        except KeyError as exc:
            return error_response(str(exc), 404)
        return respond("hold_node", {"node": node})

    @app.post("/api/nodes/<node_id>/fail-save")
    @app.post("/nodes/<node_id>/fail-save")
    def fail_save(node_id: str):
        data = request.get_json(silent=True) or request.form
        enabled = _as_bool(data, "enabled", True)
        try:
            node = scheduler.simulate_save_failure(node_id, enabled)
        except KeyError as exc:
            return error_response(str(exc), 404)
        return respond("fail_save", {"node": node})

    @app.post("/api/nodes/<node_id>/release-receipts")
    @app.post("/nodes/<node_id>/release-receipts")
    def release_node_receipts(node_id: str):
        data = request.get_json(silent=True) or request.form
        unhold = _as_bool(data, "unhold", False)
        try:
            receipts = scheduler.release_node_receipts(node_id, unhold=unhold)
        except KeyError as exc:
            return error_response(str(exc), 404)
        return respond("release_receipts", {"receipts": receipts})

    @app.post("/api/receipts/<receipt_id>/release")
    @app.post("/receipts/<receipt_id>/release")
    def release_receipt(receipt_id: str):
        try:
            receipt = scheduler.release_receipt(receipt_id)
        except KeyError as exc:
            return error_response(str(exc), 404)
        return respond("release_receipt", {"receipt": receipt})

    @app.post("/api/reset")
    @app.post("/reset")
    def reset():
        scheduler.reset()
        return respond("reset")

    return app


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
