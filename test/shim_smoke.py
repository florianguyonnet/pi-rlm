#!/usr/bin/env python3
"""
LLM-free smoke test for kernel/rlm_kernel.py.

Acts as the pi-rlm host: binds a unix socket, spawns the shim, and drives
the JSONL protocol directly. Covers: ready, exec + namespace persistence,
trailing-expression repr, error tracebacks, set/vars, and the rlm()
request/response round-trip.

Run: python3 test/shim_smoke.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile

KERNEL = os.path.join(os.path.dirname(__file__), "..", "kernel", "rlm_kernel.py")


def main() -> None:
    sock_path = tempfile.mktemp(prefix="pi-rlm-test-", suffix=".sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(sock_path)
    server.listen(1)

    env = dict(os.environ, PI_RLM_SOCKET=sock_path, PI_RLM_DEPTH="0")
    proc = subprocess.Popen(
        [sys.executable, KERNEL],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    failures = []

    def check(name, cond, detail=""):
        status = "ok " if cond else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    try:
        conn, _ = server.accept()
        rfile = conn.makefile("r", encoding="utf-8", newline="\n")

        def send(msg):
            conn.sendall((json.dumps(msg) + "\n").encode("utf-8"))

        def recv():
            return json.loads(rfile.readline())

        def wait_result():
            while True:
                msg = recv()
                if msg["type"] == "result":
                    return msg
                # stream / other messages are fine to skip here

        ready = recv()
        check("ready handshake", ready.get("type") == "ready", repr(ready))

        send({"type": "exec", "id": 1, "code": "x = sum(i*i for i in range(10))\nprint('x =', x)"})
        r = wait_result()
        check("exec + stdout capture", r["ok"] and "x = 285" in r["stdout"], repr(r))

        send({"type": "exec", "id": 2, "code": "x * 2"})
        r = wait_result()
        check(
            "persistence + trailing expr repr",
            r["ok"] and r["result"] == "570",
            repr(r),
        )

        send({"type": "exec", "id": 3, "code": "1/0"})
        r = wait_result()
        check(
            "error traceback",
            not r["ok"] and "ZeroDivisionError" in r["stderr"],
            repr(r),
        )

        send({"type": "set", "id": 4, "name": "user_prompt", "value": "hello world"})
        while True:
            msg = recv()
            if msg["type"] == "set_done":
                break
        send({"type": "vars_request", "id": 5})
        while True:
            msg = recv()
            if msg["type"] == "vars":
                var_names = {v["name"] for v in msg["vars"]}
                break
        check(
            "set + vars snapshot",
            {"x", "user_prompt", "rlm"} <= var_names,
            repr(sorted(var_names)),
        )

        send({"type": "exec", "id": 6, "code": "ans = rlm('say hi')"})
        while True:
            msg = recv()
            if msg["type"] == "rlm_request":
                check(
                    "rlm request shape",
                    msg["prompt"] == "say hi" and msg["depth"] == 1,
                    repr(msg),
                )
                send({"type": "rlm_response", "id": msg["id"], "ok": True, "result": "HI"})
            elif msg["type"] == "result":
                r = msg
                break
        check("rlm round-trip", r["ok"], repr(r))

        send({"type": "exec", "id": 7, "code": "ans"})
        r = wait_result()
        check("rlm result persisted", r["ok"] and r["result"] == "'HI'", repr(r))

        send({"type": "exec", "id": 8, "code": "rlm('boom')"})
        while True:
            msg = recv()
            if msg["type"] == "rlm_request":
                send({"type": "rlm_response", "id": msg["id"], "ok": False, "error": "max depth reached"})
            elif msg["type"] == "result":
                r = msg
                break
        check(
            "rlm error surfaces as exception",
            not r["ok"] and "max depth reached" in r["stderr"],
            repr(r),
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        server.close()
        os.unlink(sock_path)

    if failures:
        print(f"\nshim smoke: {len(failures)} FAILURE(S): {', '.join(failures)}")
        sys.exit(1)
    print("\nshim smoke: ALL PASS")


if __name__ == "__main__":
    main()
