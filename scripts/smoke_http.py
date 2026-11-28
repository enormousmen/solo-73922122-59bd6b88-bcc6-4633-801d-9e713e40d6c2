#!/usr/bin/env python3
"""HTTP smoke trial for dual-node start and post-failure resume.

Start the server first, for example:
    TICK_SECONDS=0 SCHEDULER_BACKGROUND=0 \
    SAVE_DELAY_TICKS=1 STEPS_PER_TICK=1 \
    PYTHONPATH=. python app.py

Then run:
    python scripts/smoke_http.py
"""

from __future__ import annotations

import json
import os
import time
import urllib.request

BASE = os.environ.get("TRIAL_BASE", "http://127.0.0.1:5000")


def request(method: str, path: str, payload=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        BASE + path, data=data, headers=headers, method=method
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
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


def job(state, job_id):
    return next(j for j in state["jobs"] if j["id"] == job_id)


def node(state, node_id):
    return next(n for n in state["nodes"] if n["id"] == node_id)


def main() -> None:
    wait_ready()
    request("POST", "/api/reset", {})

    # Both nodes run pausable singles. The dual must wait for both acks.
    a = request("POST", "/api/jobs", {"kind": "single", "pausable": True, "target_steps": 0})["job"]["id"]
    b = request("POST", "/api/jobs", {"kind": "single", "pausable": True, "target_steps": 0})["job"]["id"]
    request("POST", "/api/tick", {"count": 2})
    dual = request("POST", "/api/jobs", {"kind": "dual", "target_steps": 0})["job"]["id"]
    request("POST", "/api/tick", {"count": 1})
    state = request("GET", "/api/state")["state"]

    assert job(state, dual)["status"] == "running"
    assert all(node(state, n)["state"] == "dual" for n in ("node-1", "node-2"))
    assert job(state, a)["status"] == "paused"
    assert job(state, b)["status"] == "paused"
    print("dual start OK:", dual, "checkpoints:", job(state, a)["checkpoint_step"])

    request("POST", f"/api/jobs/{dual}/end", {})
    state = request("GET", "/api/state")["state"]
    assert job(state, a)["status"] == "running"
    assert job(state, b)["status"] == "running"
    print("resume after dual end OK:", job(state, a)["step"], job(state, b)["step"])

    # Node-2 fails to save. Dual startup fails; A resumes from checkpoint and B
    # never stopped, so both advance on the next tick.
    request("POST", "/api/reset", {})
    a = request("POST", "/api/jobs", {"kind": "single", "pausable": True, "target_steps": 0})["job"]["id"]
    b = request("POST", "/api/jobs", {"kind": "single", "pausable": True, "target_steps": 0})["job"]["id"]
    request("POST", "/api/tick", {"count": 2})
    request("POST", "/api/nodes/node-2/fail-save", {"enabled": True})
    dual = request("POST", "/api/jobs", {"kind": "dual", "target_steps": 0})["job"]["id"]
    request("POST", "/api/tick", {"count": 1})
    state = request("GET", "/api/state")["state"]

    assert job(state, dual)["status"] == "start_failed"
    assert "node-2" in job(state, dual)["error"]
    assert job(state, a)["status"] == "running"
    assert job(state, b)["status"] == "running"
    assert job(state, a)["step"] == job(state, b)["step"] == 3
    request("POST", "/api/tick", {"count": 1})
    state = request("GET", "/api/state")["state"]
    assert job(state, a)["step"] == job(state, b)["step"] == 4
    print("save-failure resume OK:", job(state, dual)["error"], "next steps:", job(state, a)["step"])

    # A withheld old receipt must be rejected after failure-driven fencing.
    request("POST", "/api/reset", {})
    a = request("POST", "/api/jobs", {"kind": "single", "pausable": True, "target_steps": 0})["job"]["id"]
    b = request("POST", "/api/jobs", {"kind": "single", "pausable": True, "target_steps": 0})["job"]["id"]
    request("POST", "/api/tick", {"count": 1})
    request("POST", "/api/nodes/node-1/hold", {"hold": True})
    request("POST", "/api/nodes/node-2/fail-save", {"enabled": True})
    dual = request("POST", "/api/jobs", {"kind": "dual", "target_steps": 0})["job"]["id"]
    request("POST", "/api/tick", {"count": 1})
    state = request("GET", "/api/state")["state"]
    held = [r for r in state["receipts"] if r["status"] == "held" and r["node_id"] == "node-1"]
    assert len(held) == 1
    released = request("POST", f"/api/receipts/{held[0]['id']}/release", {})["receipt"]
    state = request("GET", "/api/state")["state"]
    assert released["status"] == "stale"
    assert node(state, "node-1")["job_id"] == a
    assert node(state, "node-1")["state"] == "running"
    print("stale receipt fence OK:", held[0]["id"], released["handling"])

    print("SMOKE_HTTP_OK")


if __name__ == "__main__":
    main()
