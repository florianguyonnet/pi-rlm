#!/usr/bin/env python3
"""
LLM-free smoke test for kernel/rlm_kernel.py.

Acts as the pi-rlm host: binds a unix socket, spawns the shim, and drives
the JSONL protocol directly. Covers: ready, exec + namespace persistence,
trailing-expression repr, error tracebacks, set/vars, the rlm() and
refine() request/response round-trips, and snapshot save/restore across
two kernel lifecycles.

Run: python3 test/shim_smoke.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile

KERNEL = os.path.join(os.path.dirname(__file__), "..", "kernel", "rlm_kernel.py")

failures = []


def check(name, cond, detail=""):
    status = "ok " if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(name)


class Kernel:
    """Host-side handle for one kernel lifecycle."""

    def __init__(self, snapshot_path=None):
        self.sock_path = tempfile.mktemp(prefix="pi-rlm-test-", suffix=".sock")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.sock_path)
        self.server.listen(1)
        env = dict(os.environ, PI_RLM_SOCKET=self.sock_path, PI_RLM_DEPTH="0")
        if snapshot_path:
            env["PI_RLM_SNAPSHOT"] = snapshot_path
        self.proc = subprocess.Popen(
            [sys.executable, KERNEL],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.conn, _ = self.server.accept()
        self.rfile = self.conn.makefile("r", encoding="utf-8", newline="\n")
        self.ready = self.recv()

    def send(self, msg):
        self.conn.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    def recv(self):
        return json.loads(self.rfile.readline())

    def wait(self, msg_type):
        while True:
            msg = self.recv()
            if msg["type"] == msg_type:
                return msg

    def wait_result(self):
        return self.wait("result")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.server.close()
        os.unlink(self.sock_path)


def main() -> None:
    snapshot_path = tempfile.mktemp(prefix="pi-rlm-snap-", suffix=".pickle")

    # ------------------------------------------------------ first lifecycle
    k = Kernel(snapshot_path=snapshot_path)
    check("ready handshake", k.ready.get("type") == "ready", repr(k.ready))
    check("no restore on fresh boot", k.ready.get("restored") == [], repr(k.ready))

    k.send({"type": "exec", "id": 1, "code": "x = sum(i*i for i in range(10))\nprint('x =', x)"})
    r = k.wait_result()
    check("exec + stdout capture", r["ok"] and "x = 285" in r["stdout"], repr(r))

    k.send({"type": "exec", "id": 2, "code": "x * 2"})
    r = k.wait_result()
    check("persistence + trailing expr repr", r["ok"] and r["result"] == "570", repr(r))

    k.send({"type": "exec", "id": 3, "code": "1/0"})
    r = k.wait_result()
    check("error traceback", not r["ok"] and "ZeroDivisionError" in r["stderr"], repr(r))

    k.send({"type": "set", "id": 4, "name": "user_prompt", "value": "hello world"})
    k.wait("set_done")
    k.send({"type": "vars_request", "id": 5})
    msg = k.wait("vars")
    var_names = {v["name"] for v in msg["vars"]}
    check("set + vars snapshot", {"x", "user_prompt", "rlm", "refine"} <= var_names, repr(sorted(var_names)))

    k.send({"type": "exec", "id": 6, "code": "ans = rlm('say hi')"})
    while True:
        msg = k.recv()
        if msg["type"] == "rlm_request":
            check("rlm request shape", msg["prompt"] == "say hi" and msg["depth"] == 1, repr(msg))
            k.send({"type": "rlm_response", "id": msg["id"], "ok": True, "result": "HI"})
        elif msg["type"] == "result":
            r = msg
            break
    check("rlm round-trip", r["ok"], repr(r))

    k.send({"type": "exec", "id": 7, "code": "ans"})
    r = k.wait_result()
    check("rlm result persisted", r["ok"] and r["result"] == "'HI'", repr(r))

    k.send({"type": "exec", "id": 8, "code": "rlm('boom')"})
    while True:
        msg = k.recv()
        if msg["type"] == "rlm_request":
            k.send({"type": "rlm_response", "id": msg["id"], "ok": False, "error": "max depth reached"})
        elif msg["type"] == "result":
            r = msg
            break
    check("rlm error surfaces as exception", not r["ok"] and "max depth reached" in r["stderr"], repr(r))

    k.send({"type": "exec", "id": 9, "code": "out = refine('remember to run tests', global_=True)"})
    while True:
        msg = k.recv()
        if msg["type"] == "refine_request":
            check(
                "refine request shape",
                msg["instructions"] == "remember to run tests" and msg["global"] is True,
                repr(msg),
            )
            k.send({"type": "refine_response", "id": msg["id"], "scheduled": True})
        elif msg["type"] == "result":
            r = msg
            break
    check("refine round-trip", r["ok"], repr(r))

    k.send({"type": "exec", "id": 10, "code": "out"})
    r = k.wait_result()
    check("refine result persisted", r["ok"] and "'scheduled': True" in (r["result"] or ""), repr(r))

    # snapshot: x and ans should be saved; rlm/refine/user_prompt must not be
    k.send({"type": "snapshot_request", "id": 11})
    msg = k.wait("snapshot_done")
    check("snapshot saved", msg.get("ok") and "x" in msg.get("saved", []), repr(msg))
    check(
        "snapshot excludes host names",
        not {"rlm", "refine", "user_prompt"} & set(msg.get("saved", [])),
        repr(msg),
    )
    check("snapshot file exists", os.path.exists(snapshot_path))
    k.stop()

    # ----------------------------------------------------- second lifecycle
    k2 = Kernel(snapshot_path=snapshot_path)
    check("ready on reboot", k2.ready.get("type") == "ready", repr(k2.ready))
    check(
        "namespace restored from snapshot",
        "x" in k2.ready.get("restored", []) and "ans" in k2.ready.get("restored", []),
        repr(k2.ready),
    )
    k2.send({"type": "exec", "id": 1, "code": "x * 2"})
    r = k2.wait_result()
    check("restored value is usable", r["ok"] and r["result"] == "570", repr(r))
    k2.stop()

    os.unlink(snapshot_path)

    if failures:
        print(f"\nshim smoke: {len(failures)} FAILURE(S): {', '.join(failures)}")
        sys.exit(1)
    print("\nshim smoke: ALL PASS")


if __name__ == "__main__":
    main()
