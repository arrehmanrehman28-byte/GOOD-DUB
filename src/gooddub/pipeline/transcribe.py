"""Stage B input/output contracts for word-timestamp ASR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..audio import PCM
from ..bus import CancellationToken, EventBus


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "probability": self.probability,
        }


@dataclass
class ASRResult:
    words: list[Word] = field(default_factory=list)
    language: str = "en"
    language_probability: float = 1.0
    duration: float = 0.0
    engine: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "words": [word.to_dict() for word in self.words],
            "language": self.language,
            "languageProbability": self.language_probability,
            "duration": self.duration,
            "engine": self.engine,
        }


def words_from_dict(data: list[dict[str, Any]]) -> list[Word]:
    return [
        Word(str(item["text"]), float(item["start"]), float(item["end"]), float(item.get("probability", 1.0)))
        for item in data
    ]


def transcribe_pcm(
    engine: Any,
    pcm: PCM,
    language: str | None = None,
    bus: EventBus | None = None,
    cancel: CancellationToken | None = None,
) -> ASRResult:
    if cancel is not None:
        cancel.check()
    if bus is not None:
        bus.emit("transcribe", 0, 1, f"transcribing {pcm.duration:.2f}s at {pcm.sample_rate} Hz")
    result = engine.transcribe(pcm, language)
    if not isinstance(result, ASRResult):
        raise TypeError(f"ASR engine returned {type(result).__name__}, expected ASRResult")
    if bus is not None:
        bus.emit("transcribe", 1, 1, f"{len(result.words)} words, language={result.language}")
    return result


def detect_line_language(engine: Any, pcm_slice: PCM, default: str) -> str:
    detector = getattr(engine, "detect_language", None)
    if not callable(detector):
        return default
    value = detector(pcm_slice)
    if not value:
        raise RuntimeError("ASR language detection returned no language for a dialogue line")
    return str(value)
