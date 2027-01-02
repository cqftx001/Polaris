"""The demo is what people see first, so it has to work (T5.4)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_the_demo() -> None:
    """With its own server, database and scripted model."""
    done = subprocess.run(
        [sys.executable, "-m", "demo", "--pause", "0"],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert done.returncode == 0, done.stderr
    shown = done.stdout
    assert "[c1] is valid, locks.md > Transactions in InnoDB > Reading: MVCC" in shown
    # The searches are not repeated after the kill, only the answer that was cut off.
    assert "kill -9" in shown and "at each request: 0, 1, 2, 2." in shown
    assert "Polaris stops and asks you" in shown and "Notifications that were sent: 0" in shown
    assert "// Java, as you like it" in shown
    assert len(re.findall(r"score 1.0, NOT_RECORDED", shown)) == 2
