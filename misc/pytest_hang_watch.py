#!/usr/bin/env python3
"""Print active pytest-xdist tests and flag tests that stop making progress."""
import json
import os
import signal
import sys
import time
from pathlib import Path

STATUS_DIR = Path(os.environ.get("PYTEST_HANG_DIR", "pytest-hang-status"))
INTERVAL = int(os.environ.get("PYTEST_HANG_INTERVAL", "30"))
SUSPECT_AFTER = int(os.environ.get("PYTEST_HANG_SUSPECT_AFTER", "120"))
running = True


def stop(_signum, _frame):
    global running
    running = False


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)


def report():
    now = time.time()
    files = sorted(STATUS_DIR.glob("worker-*.json")) if STATUS_DIR.exists() else []
    active = []
    for path in files:
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if state.get("active"):
            age = max(0, int(now - float(state.get("started_at", now))))
            active.append((state.get("worker", path.stem), state.get("nodeid", "<unknown>"), age))
    if not active:
        print("[pytest-watch] No test currently marked active.", flush=True)
        return
    for worker, nodeid, age in active:
        flag = " HANG SUSPECT" if age >= SUSPECT_AFTER else ""
        print(f"[pytest-watch] {worker}: {nodeid} | running {age}s{flag}", flush=True)


print(f"[pytest-watch] Monitoring {STATUS_DIR}; suspect threshold={SUSPECT_AFTER}s", flush=True)
while running:
    report()
    for _ in range(INTERVAL):
        if not running:
            break
        time.sleep(1)
report()
print("[pytest-watch] Stopped.", flush=True)
