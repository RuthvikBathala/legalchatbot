"""A daily cap on questions, so a public link can't run up the API bill.

The count lives in memory. It resets when the app restarts and isn't shared
between copies of the app, so also set a spending limit with your AI provider.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, date, datetime


class DailyLimit:
    def __init__(self, limit: int, today: Callable[[], date] = lambda: datetime.now(UTC).date()):
        self.limit = limit
        self._today = today
        self._day = today()
        self._used = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        """Count one question. False means today's allowance is used up."""
        with self._lock:
            if self._today() != self._day:
                self._day, self._used = self._today(), 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True
