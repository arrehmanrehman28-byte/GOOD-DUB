"""Stage D: self-contained voice references and optional sound-similarity borrowing.

No diarization and no speaker-identity labels are produced. Embeddings, when available, are used
only to rank reference audio for short lines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ..audio import PCM, concat, read_wav, silence, write_wav
from ..cache import canonical_hash


@dataclass(frozen=True)
class ReferenceCandidate:
    ref_id: str
    duration: float
    score: float
    path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.ref_id,
            "duration": self.duration,
            "score": self.score,
            "path": str(self.path),
        }


@dataclass(frozen=True)
class ReferenceResult:
    path: Path
    mode: str
    duration: float
    flags: list[str] = field(default_factory=list)
    candidate: ReferenceCandidate | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "mode": self.mode,
            "duration": self.duration,
            "flags": list(self.flags),
            "candidate": None if self.candidate is None else self.candidate.to_dict(),
        }


def trim_silence(pcm: PCM, window_s: float = 0.02, margin_s: float = 0.05) -> PCM:
    window = max(1, int(window_s * pcm.sample_rate))
    energies: list[float] = []
    for start in range(0, len(pcm.samples), window):
        chunk = pcm.samples[start : start + window]
        energies.append(math.sqrt(sum(value * value for value in chunk) / len(chunk)) if chunk else 0.0)
    if not energies:
        return pcm
    threshold = max(0.005, 0.10 * max(energies))
    active = [index for index, energy in enumerate(energies) if energy >= threshold]
    if not active:
        return pcm
    start_s = max(0.0, active[0] * window_s - margin_s)
    end_s = min(pcm.duration, (active[-1] + 1) * window_s + margin_s)
    return pcm.slice(start_s, end_s)


def self_reference(
    pcm: PCM,
    line: Any,
    out_dir: str | Path,
    min_s: float = 0.5,
    max_s: float = 10.0,
    target_sr: int = 24_000,
) -> ReferenceResult:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    start = max(0.0, float(getattr(line, "start", 0.0)))
    end = float(getattr(line, "end", start))
    clip = pcm.slice(start, end).resample(target_sr)
    trimmed = trim_silence(clip).fade(0.01)
    if trimmed.duration < min_s:
        trimmed = concat([trimmed, silence(min_s - trimmed.duration, target_sr)])
    trimmed = trimmed.slice(0.0, min(max_s, trimmed.duration))
    cleaned = trimmed.normalize_peak(-20.0)
    digest = canonical_hash(pcm.sha256(), start, end, target_sr, cleaned.sha256())[:20]
    path = write_wav(cleaned, root / f"self_{digest}.wav")
    flags: list[str] = []
    slot = float(getattr(line, "slot", end - start))
    if slot < 2.5:
        flags.append("very_short")
    if cleaned.rms() > 0.22 and cleaned.peak() > 0.95:
        flags.append("noisy ref")
    return ReferenceResult(path=path, mode="self", duration=cleaned.duration, flags=flags)


def borrow_reference(
    line: Any,
    candidates: Sequence[ReferenceCandidate],
    similarity: Callable[[Any, ReferenceCandidate], float] | None = None,
    min_duration: float = 2.5,
) -> ReferenceCandidate | None:
    if float(getattr(line, "slot", 0.0)) >= min_duration:
        return None
    eligible = [candidate for candidate in candidates if candidate.duration >= min_duration]
    if not eligible:
        return None

    def score(candidate: ReferenceCandidate) -> float:
        if similarity is None:
            return candidate.score
        return float(similarity(line, candidate))

    return max(eligible, key=lambda candidate: (score(candidate), candidate.duration))


def make_voice_refs(
    pcm: PCM,
    lines: Sequence[Any],
    out_dir: str | Path,
    similarity: Callable[[Any, ReferenceCandidate], float] | None = None,
) -> dict[int, ReferenceResult]:
    results: dict[int, ReferenceResult] = {}
    candidates: list[ReferenceCandidate] = []
    for line in lines:
        result = self_reference(pcm, line, out_dir)
        results[int(getattr(line, "id"))] = result
        candidates.append(
            ReferenceCandidate(
                f"line-{getattr(line, 'id')}",
                result.duration,
                1.0,
                result.path,
            )
        )
    for line in lines:
        line_id = int(getattr(line, "id"))
        borrowed = borrow_reference(line, candidates, similarity)
        if borrowed is not None and borrowed.ref_id != f"line-{line_id}":
            result = results[line_id]
            results[line_id] = ReferenceResult(
                path=borrowed.path,
                mode="borrow",
                duration=borrowed.duration,
                flags=list(result.flags) + ["borrowed ref"],
                candidate=borrowed,
            )
    return results


def load_reference(path: str | Path) -> PCM:
    return read_wav(path)
