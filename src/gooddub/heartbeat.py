"""Session heartbeat: a tiny liveness file a kill/resume banner can read."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable


class Heartbeat:
    def __init__(self, path: str | Path, interval_s: float, state_fn: Callable[[], dict] | None = None):
        self.path = Path(path)
        self.interval_s = float(interval_s)
        self.state_fn = state_fn or (lambda: {})
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _write_once(self) -> None:
        payload = {"ts": time.time(), "pid": os.getpid(), **self.state_fn()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.path)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._write_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("heartbeat already started")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gooddub-heartbeat")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s * 4)
            self._thread = None
