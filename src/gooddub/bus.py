"""Progress events and cooperative cancellation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List


class CancelledError(RuntimeError):
    """Raised when a caller observes a cancelled run."""


@dataclass(frozen=True)
class ProgressEvent:
    stage: str
    current: int
    total: int
    message: str
    level: str = "info"
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "current": self.current,
            "total": self.total,
            "message": self.message,
            "level": self.level,
            "timestamp": self.timestamp,
        }


class EventBus:
    def __init__(self) -> None:
        self._subscribers: List[Callable[[ProgressEvent], None]] = []
        self.events: List[ProgressEvent] = []

    def subscribe(self, callback: Callable[[ProgressEvent], None]) -> Callable[[], None]:
        self._subscribers.append(callback)

        def unsubscribe() -> None:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    def emit(self, stage: str, current: int, total: int, message: str, level: str = "info") -> ProgressEvent:
        # perf_counter: monotonic, high-resolution — required for rate/ETA estimation.
        event = ProgressEvent(stage, current, total, message, level, time.perf_counter())
        self.events.append(event)
        for callback in list(self._subscribers):
            callback(event)
        return event


class CancellationToken:
    def __init__(self) -> None:
        self.reason: str | None = None

    @property
    def cancelled(self) -> bool:
        return self.reason is not None

    def cancel(self, reason: str = "cancelled") -> None:
        self.reason = reason

    def check(self) -> None:
        if self.reason is not None:
            raise CancelledError(self.reason)
