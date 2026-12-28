"""Verify that PyO3 entry points genuinely release the Python GIL."""

from __future__ import annotations

import threading
import time

import rschunk


def test_process_batch_releases_gil() -> None:
    """A pure-Python heartbeat thread must make progress while Rust executes."""
    base = (
        "Incident report from alice@example.com on gateway 192.168.10.22; "
        "call (415) 555-0199 to rotate compromised credentials immediately. "
    ) * 4
    texts = [base] * 40_000

    ticks = 0
    stop = threading.Event()
    started = threading.Event()

    def _heartbeat() -> None:
        nonlocal ticks
        started.set()
        while not stop.is_set():
            # Perform light Python bytecode work that strictly requires the GIL.
            _ = sum(range(200))
            ticks += 1
            time.sleep(0.0005)

    thread = threading.Thread(target=_heartbeat)
    thread.start()
    started.wait(timeout=2.0)

    try:
        result = rschunk.process_batch(texts, chunk_size=120, overlap=24)
    finally:
        stop.set()
        thread.join(timeout=2.0)

    assert len(result) > 40_000
    assert ticks >= 2, f"Expected heartbeat thread to run while Rust held no GIL, got {ticks} ticks"
