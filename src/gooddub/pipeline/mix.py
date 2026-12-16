"""Stage G: timeline mix, ducked music bed, limiter, and loudness measurement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..audio import PCM, mix_into, true_peak_4x_dbfs


class BedUnavailableError(RuntimeError):
    """Raised when studioBed was selected but no Demucs no_vocals bed exists."""


@dataclass(frozen=True)
class MixSettings:
    mix_mode: str = "studioBed"
    target_lufs: float = -16.0
    true_peak_dbfs: float = -1.0
    duck_db: float = -6.0
    limiter: bool = True
    pyloudnorm: Any = None
    demucs_available: bool = False


@dataclass(frozen=True)
class MixMetrics:
    integrated_lufs: float | None
    peak_dbfs: float
    true_peak_dbfs: float | None
    mode: str
    clipped_words: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "integratedLUFS": self.integrated_lufs,
            "peakDbfs": round(self.peak_dbfs, 6),
            "truePeakDbfs": self.true_peak_dbfs,
            "mode": self.mode,
            "clippedWords": self.clipped_words,
        }


@dataclass(frozen=True)
class MixResult:
    pcm: PCM
    metrics: MixMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration": round(self.pcm.duration, 6),
            "metrics": self.metrics.to_dict(),
        }


def _limit(pcm: PCM, ceiling_dbfs: float) -> PCM:
    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    return pcm.with_samples(tuple(max(-ceiling, min(ceiling, value)) for value in pcm.samples))


def _measure_loudness(pcm: PCM, pyloudnorm: Any) -> tuple[float | None, float | None]:
    if pyloudnorm is None:
        return None, None
    meter = pyloudnorm.Meter(pcm.sample_rate)
    integrated = float(meter.integrated_loudness(pcm.samples))
    true_peak = float(true_peak_4x_dbfs(pcm))
    return integrated, true_peak


def mix_timeline(
    takes: Sequence[tuple[float, PCM]],
    duration: float,
    bed_pcm: PCM | None,
    settings: MixSettings | None = None,
    music_detected: bool = False,
    demucs_available: bool = False,
    pyloudnorm: Any = None,
) -> MixResult:
    active = settings or MixSettings()
    if active.mix_mode == "studioBed" and (music_detected or active.mix_mode == "studioBed") and not demucs_available:
        if bed_pcm is None or not music_detected:
            pass
        else:
            raise BedUnavailableError("studioBed requires Demucs no_vocals bed; use replace or dubOnly instead")
    sample_rate = 48_000
    count = max(1, int(round(duration * sample_rate)))
    timeline = [0.0] * count
    clipped = 0
    for start, take in takes:
        if take.sample_rate != sample_rate:
            take = take.resample(sample_rate)
        if take.peak() >= 0.999:
            clipped += 1
        mix_into(timeline, take, start, gain=1.0)
    if active.mix_mode in {"studioBed", "replace"} and bed_pcm is not None:
        bed = bed_pcm if bed_pcm.sample_rate == sample_rate else bed_pcm.resample(sample_rate)
        gain = 10.0 ** (active.duck_db / 20.0) if active.mix_mode == "studioBed" else 1.0
        mix_into(timeline, bed, 0.0, gain=gain)
    pcm = PCM(tuple(timeline), sample_rate, 1)
    pcm = _limit(pcm, active.true_peak_dbfs)
    pyloudnorm_module = pyloudnorm or active.pyloudnorm
    integrated, true_peak = _measure_loudness(pcm, pyloudnorm_module)
    mode = "EBU_R128" if integrated is not None else "diagnostic_peak_only"
    peak = pcm.dbfs()
    metrics = MixMetrics(
        integrated_lufs=integrated,
        peak_dbfs=peak,
        true_peak_dbfs=true_peak,
        mode=mode,
        clipped_words=clipped,
    )
    return MixResult(pcm, metrics)
