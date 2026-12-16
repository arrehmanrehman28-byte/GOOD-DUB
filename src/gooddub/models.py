"""Typed project.json data contracts. JSON field names follow the GoodDub schema."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .config import DEFAULT_SETTINGS


def _now() -> str:
    # GOODDUB_FAKE_NOW pins wall-clock time for the seeded golden regression; production
    # always uses the real clock.
    fake = os.environ.get("GOODDUB_FAKE_NOW")
    if fake:
        return fake
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Take:
    id: str
    file: str
    seed: int
    dur: float
    settings: dict[str, Any]
    sim: float | None = None
    back_wer: float | None = None
    mos: float | None = None
    tempo_needed: float | None = None
    profile: str = "real-t4"
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "file": self.file,
            "seed": self.seed,
            "dur": round(self.dur, 6),
            "sim": self.sim,
            "backWER": self.back_wer,
            "mos": self.mos,
            "tempoNeeded": self.tempo_needed,
            "profile": self.profile,
            "createdAt": self.created_at,
            "settings": dict(self.settings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Take":
        return cls(
            id=str(data["id"]),
            file=str(data["file"]),
            seed=int(data["seed"]),
            dur=float(data.get("dur", 0.0)),
            settings=dict(data.get("settings", {})),
            sim=data.get("sim"),
            back_wer=data.get("backWER"),
            mos=data.get("mos"),
            tempo_needed=data.get("tempoNeeded"),
            profile=str(data.get("profile", "real-t4")),
            created_at=str(data.get("createdAt", _now())),
        )


@dataclass
class Line:
    id: int
    start: float
    end: float
    lang: str = "en"
    slot: float = 0.0
    text: str = ""
    translation: str = ""
    short_suggestion: str = ""
    budget_chars: int = 0
    gain_db: float = 0.0
    offset_ms: int = 0
    ref_mode: str = "self"
    voice_id: str | None = None
    emotion: str = "neutral"
    exaggeration: float = 0.5
    cfg_weight: float = 0.0
    tempo: float = 1.0
    status: str = "todo"
    flags: list[str] = field(default_factory=list)
    approved: bool = False
    locked: bool = False
    note: str = ""
    rms: float = 0.0
    peak: float = 0.0
    takes: list[Take] = field(default_factory=list)
    selected_take: str | None = None
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "lang": self.lang,
            "slot": round(self.slot, 6),
            "gainDb": self.gain_db,
            "offsetMs": self.offset_ms,
            "text": self.text,
            "translation": self.translation,
            "shortSuggestion": self.short_suggestion,
            "budgetChars": self.budget_chars,
            "refMode": self.ref_mode,
            "voiceId": self.voice_id,
            "emotion": self.emotion,
            "exaggeration": self.exaggeration,
            "cfgWeight": self.cfg_weight,
            "tempo": self.tempo,
            "status": self.status,
            "flags": list(self.flags),
            "approved": self.approved,
            "locked": self.locked,
            "note": self.note,
            "rms": round(self.rms, 6),
            "peak": round(self.peak, 6),
            "confidence": round(self.confidence, 6),
            "takes": [take.to_dict() for take in self.takes],
            "selectedTake": self.selected_take,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Line":
        return cls(
            id=int(data["id"]),
            start=float(data["start"]),
            end=float(data["end"]),
            lang=str(data.get("lang", "en")),
            slot=float(data.get("slot", data["end"] - data["start"])),
            text=str(data.get("text", "")),
            translation=str(data.get("translation", "")),
            short_suggestion=str(data.get("shortSuggestion", "")),
            budget_chars=int(data.get("budgetChars", 0)),
            gain_db=float(data.get("gainDb", 0.0)),
            offset_ms=int(data.get("offsetMs", 0)),
            ref_mode=str(data.get("refMode", "self")),
            voice_id=data.get("voiceId"),
            emotion=str(data.get("emotion", "neutral")),
            exaggeration=float(data.get("exaggeration", 0.5)),
            cfg_weight=float(data.get("cfgWeight", 0.0)),
            tempo=float(data.get("tempo", 1.0)),
            status=str(data.get("status", "todo")),
            flags=list(data.get("flags", [])),
            approved=bool(data.get("approved", False)),
            locked=bool(data.get("locked", False)),
            note=str(data.get("note", "")),
            rms=float(data.get("rms", 0.0)),
            peak=float(data.get("peak", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
            takes=[Take.from_dict(item) for item in data.get("takes", [])],
            selected_take=data.get("selectedTake"),
        )


@dataclass
class ProjectSettings:
    tts: str = DEFAULT_SETTINGS["tts"]
    translator: str = DEFAULT_SETTINGS["translator"]
    takes: int = DEFAULT_SETTINGS["takes"]
    max_tempo: float = DEFAULT_SETTINGS["maxTempo"]
    mix_mode: str = DEFAULT_SETTINGS["mixMode"]
    loudness: str = DEFAULT_SETTINGS["loudness"]
    voice_memory: bool = DEFAULT_SETTINGS["voiceMemory"]
    demucs: str = DEFAULT_SETTINGS["demucs"]
    global_offset_ms: int = DEFAULT_SETTINGS["globalOffsetMs"]
    global_tempo_bias: float = DEFAULT_SETTINGS["globalTempoBias"]
    n_ctx: int = DEFAULT_SETTINGS["nCtx"]
    batch_size: int = DEFAULT_SETTINGS["batchSize"]
    max_tts_chars: int = DEFAULT_SETTINGS["maxTtsChars"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tts": self.tts,
            "translator": self.translator,
            "takes": self.takes,
            "maxTempo": self.max_tempo,
            "mixMode": self.mix_mode,
            "loudness": self.loudness,
            "voiceMemory": self.voice_memory,
            "demucs": self.demucs,
            "globalOffsetMs": self.global_offset_ms,
            "globalTempoBias": self.global_tempo_bias,
            "nCtx": self.n_ctx,
            "batchSize": self.batch_size,
            "maxTtsChars": self.max_tts_chars,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProjectSettings":
        defaults = cls()
        return cls(
            tts=str(data.get("tts", defaults.tts)),
            translator=str(data.get("translator", defaults.translator)),
            takes=int(data.get("takes", defaults.takes)),
            max_tempo=float(data.get("maxTempo", defaults.max_tempo)),
            mix_mode=str(data.get("mixMode", defaults.mix_mode)),
            loudness=str(data.get("loudness", defaults.loudness)),
            voice_memory=bool(data.get("voiceMemory", defaults.voice_memory)),
            demucs=str(data.get("demucs", defaults.demucs)),
            global_offset_ms=int(data.get("globalOffsetMs", defaults.global_offset_ms)),
            global_tempo_bias=float(data.get("globalTempoBias", defaults.global_tempo_bias)),
            n_ctx=int(data.get("nCtx", defaults.n_ctx)),
            batch_size=int(data.get("batchSize", defaults.batch_size)),
            max_tts_chars=int(data.get("maxTtsChars", defaults.max_tts_chars)),
        )


@dataclass
class Project:
    id: str
    created_at: str = field(default_factory=_now)
    consent: bool = False
    video_topic: str = ""
    mode: str = "autopilot"
    source_file: str = ""
    source_lang: str = "en"
    duration: float = 0.0
    music_detected: bool = False
    target_lang: str = "hi"
    style_directive: str | None = None
    settings: ProjectSettings = field(default_factory=ProjectSettings)
    glossary: list[dict[str, Any]] = field(default_factory=list)
    phases: dict[str, str] = field(default_factory=dict)
    voices: list[dict[str, Any]] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    qa: dict[str, Any] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=lambda: {"undoDepth": 50})
    provenance: dict[str, Any] = field(default_factory=lambda: {"label": "AI-dubbed by GoodDub"})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "gooddub-project/0.1",
            "project": {
                "id": self.id,
                "createdAt": self.created_at,
                "consent": self.consent,
                "videoTopic": self.video_topic,
                "mode": self.mode,
            },
            "source": {
                "file": self.source_file,
                "lang": self.source_lang,
                "duration": round(self.duration, 6),
                "musicDetected": self.music_detected,
            },
            "target": {"lang": self.target_lang, "styleDirective": self.style_directive},
            "settings": self.settings.to_dict(),
            "glossary": list(self.glossary),
            "phases": dict(self.phases),
            "voices": list(self.voices),
            "lines": [line.to_dict() for line in self.lines],
            "qa": dict(self.qa),
            "history": dict(self.history),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Project":
        project = data.get("project", {})
        source = data.get("source", {})
        target = data.get("target", {})
        return cls(
            id=str(project.get("id", "project")),
            created_at=str(project.get("createdAt", _now())),
            consent=bool(project.get("consent", False)),
            video_topic=str(project.get("videoTopic", "")),
            mode=str(project.get("mode", "autopilot")),
            source_file=str(source.get("file", "")),
            source_lang=str(source.get("lang", "en")),
            duration=float(source.get("duration", 0.0)),
            music_detected=bool(source.get("musicDetected", False)),
            target_lang=str(target.get("lang", "hi")),
            style_directive=target.get("styleDirective"),
            settings=ProjectSettings.from_dict(data.get("settings", {})),
            glossary=list(data.get("glossary", [])),
            phases=dict(data.get("phases", {})),
            voices=list(data.get("voices", [])),
            lines=[Line.from_dict(item) for item in data.get("lines", [])],
            qa=dict(data.get("qa", {})),
            history=dict(data.get("history", {"undoDepth": 50})),
            provenance=dict(data.get("provenance", {"label": "AI-dubbed by GoodDub"})),
        )


def new_project(project_id: str, target_lang: str, consent: bool, source_file: str, duration: float) -> Project:
    return Project(
        id=project_id,
        consent=consent,
        source_file=source_file,
        duration=duration,
        target_lang=target_lang,
        phases={key: "todo" for key in ("ingest", "transcribe", "translate", "synth", "fit", "mix", "export")},
    )
