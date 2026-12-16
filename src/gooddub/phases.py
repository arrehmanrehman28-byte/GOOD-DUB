"""M1 phase machine: ordered, persisted pipeline state that resumes instead of restarting."""

from __future__ import annotations

from typing import Any

from .store import AtomicJsonStore

PHASE_ORDER = ("ingest", "transcribe", "translate", "synth", "fit", "mix", "export")


class UnknownPhaseError(KeyError):
    """Raised when a phase name is not part of the ordered pipeline."""


class PhaseMachine:
    """Reads and writes the phases dict of project.json through an atomic store."""

    def __init__(self, store: AtomicJsonStore):
        self.store = store
        project = store.read("project.json", None)
        if project is None:
            raise RuntimeError("PhaseMachine requires project.json to exist; create the project first")
        phases = project.get("phases")
        if not isinstance(phases, dict):
            raise RuntimeError("project.json has no phases dict; the project was created by an older build")
        missing = [name for name in PHASE_ORDER if name not in phases]
        if missing:
            raise RuntimeError(f"project.json phases missing entries: {', '.join(missing)}")

    def _project(self) -> dict[str, Any]:
        return self.store.read("project.json")

    def status(self, phase: str) -> str:
        if phase not in PHASE_ORDER:
            raise UnknownPhaseError(phase)
        return str(self._project()["phases"][phase])

    def can_start(self, phase: str) -> bool:
        """A phase may start when every predecessor is done. A partially-run phase is
        resumable, so being in 'line N' does not block restarting work on it."""
        if phase not in PHASE_ORDER:
            raise UnknownPhaseError(phase)
        index = PHASE_ORDER.index(phase)
        if index == 0:
            return True
        return all(self.status(name) == "done" for name in PHASE_ORDER[:index])

    def mark_line(self, phase: str, line_id: int) -> None:
        if phase not in PHASE_ORDER:
            raise UnknownPhaseError(phase)
        project = self._project()
        project["phases"][phase] = f"line {line_id}"
        self.store.write("project.json", project)

    def mark_phase_done(self, phase: str) -> None:
        if phase not in PHASE_ORDER:
            raise UnknownPhaseError(phase)
        project = self._project()
        project["phases"][phase] = "done"
        self.store.write("project.json", project)

    def mark_all_done(self) -> None:
        project = self._project()
        for phase in PHASE_ORDER:
            project["phases"][phase] = "done"
        self.store.write("project.json", project)
