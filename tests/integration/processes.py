"""Child processes for tests that start them from several threads."""

from __future__ import annotations

import threading
from multiprocessing.connection import wait
from multiprocessing.context import ForkServerProcess

# Starting a process also collects those that have ended. If another thread is just collecting one
# of them, one of the two finds its exit code gone, and Python makes it 255.
_LOCK = threading.Lock()


def run(child: ForkServerProcess, timeout_s: float = 60) -> int:
    """Its exit code, or minus the signal that has killed it."""
    with _LOCK:
        child.start()
    ended = wait([child.sentinel], timeout_s)
    with _LOCK:
        if not ended:
            child.kill()
            child.join(10)
            raise TimeoutError("the process did not end")
        child.join()
        assert child.exitcode is not None
        return child.exitcode
