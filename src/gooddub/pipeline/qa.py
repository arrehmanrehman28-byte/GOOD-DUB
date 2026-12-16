"""Stage E quality signals. Missing models produce `None`, never invented scores."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..audio import PCM

_DIGIT_MAP = str.maketrans(
    "०१२३४५६७८९" "٠١٢٣٤٥٦٧٨٩" "۰۱۲۳۴۵۶۷۸۹",
    "0123456789" "0123456789" "0123456789",
)


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKD", text).translate(_DIGIT_MAP)
    value = "".join(char for char in value if not unicodedata.combining(char))
    tokens = []
    for char in value.lower():
        if char.isalnum() or char.isspace():
            tokens.append(char)
        else:
            tokens.append(" ")
    return " ".join("".join(tokens).split())


def _levenshtein(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    rows = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, start=1):
        previous = rows[0]
        rows[0] = i
        for j, hyp in enumerate(hypothesis, start=1):
            saved = rows[j]
            rows[j] = min(rows[j] + 1, rows[j - 1] + 1, previous + (0 if ref == hyp else 1))
            previous = saved
    return rows[-1]


def back_wer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("embedding vectors must have equal, non-zero length")
    dot = sum(a * b for a, b in zip(left, right))
    norm_l = math.sqrt(sum(a * a for a in left))
    norm_r = math.sqrt(sum(b * b for b in right))
    if norm_l == 0 or norm_r == 0:
        return 0.0
    return dot / (norm_l * norm_r)


def repetition_penalty(text: str, ngram: int = 3) -> float:
    words = normalize_text(text).split()
    if len(words) < ngram * 2:
        return 0.0
    grams = [tuple(words[i : i + ngram]) for i in range(len(words) - ngram + 1)]
    duplicate = len(grams) - len(set(grams))
    return min(1.0, duplicate / max(1, len(grams)))


def quality_score(back_wer_value: float, similarity: float, slotfit: float, naturalness_penalty: float) -> float:
    return 0.4 * (1.0 - back_wer_value) + 0.3 * similarity + 0.2 * slotfit - 0.1 * naturalness_penalty


@dataclass
class QAResult:
    back_wer: float | None = None
    similarity: float | None = None
    mos: float | None = None
    repetition_penalty: float = 0.0
    truncation: bool = False
    confidence: float = 0.5
    flags: list[str] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "backWER": self.back_wer,
            "sim": self.similarity,
            "mos": self.mos,
            "repetitionPenalty": self.repetition_penalty,
            "truncation": self.truncation,
            "confidence": self.confidence,
            "flags": list(self.flags),
            "detail": self.detail,
        }


def evaluate_take(
    take_pcm: PCM,
    ref_pcm: PCM,
    translation: str,
    slot_s: float,
    back_asr: Any = None,
    embedding: Any = None,
) -> QAResult:
    flags: list[str] = []
    back_value: float | None = None
    sim: float | None = None
    if back_asr is not None:
        transcript = back_asr.transcribe_text(take_pcm)
        back_value = back_wer(translation, transcript)
        if back_value > 0.05:
            flags.append("back-check failed")
    if embedding is not None:
        left = embedding.embed(ref_pcm)
        right = embedding.embed(take_pcm)
        sim = cosine_similarity(left, right)
        if sim < 0.70:
            flags.append("low similarity")
    repetition = repetition_penalty(translation)
    if repetition > 0.25:
        flags.append("repetition")
    truncation = take_pcm.duration > slot_s * 1.45
    if truncation:
        flags.append("possible truncation")
    confidence = 0.5
    if back_value is not None:
        confidence += 0.25 * (1.0 - min(1.0, back_value))
    if sim is not None:
        confidence += 0.25 * max(0.0, min(1.0, sim))
    return QAResult(
        back_wer=back_value,
        similarity=sim,
        mos=None,
        repetition_penalty=repetition,
        truncation=truncation,
        confidence=max(0.0, min(1.0, confidence)),
        flags=flags,
        detail="MOS proxy disabled by license rule; use the human spot-check list",
    )


def human_spotcheck(lines: list[dict[str, Any]], count: int = 5) -> list[int]:
    ordered = sorted(lines, key=lambda item: float(item.get("confidence", 0.5)))
    return [int(item["id"]) for item in ordered[: max(0, count)]]
