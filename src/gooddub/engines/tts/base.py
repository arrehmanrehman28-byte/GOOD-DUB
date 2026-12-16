"""Abstract TTS engine contract. Implementations are loaded lazily."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ...audio import PCM


@dataclass
class SynthesisSettings:
    engine: str = "chatterbox-v3"
    dtype: str = "float16"
    watermark: str = "perth"
    exaggeration: float = 0.5
    cfg_weight: float = 0.0
    temperature: float = 0.8
    repetition_penalty: float = 1.2
    min_p: float = 0.05
    top_p: float = 1.0
    model_revision: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "dtype": self.dtype,
            "watermark": self.watermark,
            "exaggeration": self.exaggeration,
            "cfgWeight": self.cfg_weight,
            "temperature": self.temperature,
            "repetitionPenalty": self.repetition_penalty,
            "minP": self.min_p,
            "topP": self.top_p,
            "modelRevision": self.model_revision,
            "extra": dict(self.extra),
        }


@runtime_checkable
class TTSEngine(Protocol):
    name: str
    sample_rate: int
    watermark: str

    def load(self) -> None:
        """Load exactly one heavy TTS model into the current residency slot."""

    def synthesize(self, text: str, ref_path: str | Path, target_lang: str, seed: int, settings: dict[str, Any]) -> PCM:
        """Return a 24 kHz mono PCM take for one text chunk."""

    def supports_language(self, language: str) -> bool:
        """Return whether this engine can synthesize the requested language."""

    def unload(self) -> None:
        """Release CUDA memory and clear the residency slot."""
