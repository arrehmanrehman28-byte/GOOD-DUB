"""Undo/redo history for Studio edits. Deep-copied snapshots, capped at 50 states."""

from __future__ import annotations

import copy
from typing import Any


class NothingToUndoError(RuntimeError):
    pass


class NothingToRedoError(RuntimeError):
    pass


class UndoManager:
    def __init__(self, max_states: int = 50):
        if max_states < 1:
            raise ValueError("max_states must be >= 1")
        self.max_states = max_states
        self._stack: list[dict[str, Any]] = []
        self._index: int = -1

    def push(self, state: dict[str, Any]) -> None:
        """Record one state. Pushing after undos truncates the redo tail."""
        self._stack = self._stack[: self._index + 1]
        self._stack.append(copy.deepcopy(state))
        if len(self._stack) > self.max_states:
            self._stack = self._stack[-self.max_states :]
        self._index = len(self._stack) - 1

    def current(self) -> dict[str, Any]:
        if self._index < 0:
            raise NothingToUndoError("history is empty")
        return copy.deepcopy(self._stack[self._index])

    def undo(self) -> dict[str, Any]:
        if self._index <= 0:
            raise NothingToUndoError("nothing to undo")
        self._index -= 1
        return copy.deepcopy(self._stack[self._index])

    def redo(self) -> dict[str, Any]:
        if self._index >= len(self._stack) - 1:
            raise NothingToRedoError("nothing to redo")
        self._index += 1
        return copy.deepcopy(self._stack[self._index])

    def can_undo(self) -> bool:
        return self._index > 0

    def can_redo(self) -> bool:
        return self._index < len(self._stack) - 1

    def size(self) -> int:
        return len(self._stack)
