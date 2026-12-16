"""Session guard: one heavy pipeline run at a time per Studio process."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator


class AlreadyRunningError(RuntimeError):
    """Raised when Run is pressed while another session is active."""


class SessionGuard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: str | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self._current is not None

    def current(self) -> str | None:
        with self._lock:
            return self._current

    @contextmanager
    def claim(self, session_id: str) -> Iterator[None]:
        with self._lock:
            if self._current is not None:
                raise AlreadyRunningError(
                    f"session '{self._current}' is still running; cancel it or wait for it to finish"
                )
            self._current = session_id
        try:
            yield
        finally:
            with self._lock:
                if self._current == session_id:
                    self._current = None
