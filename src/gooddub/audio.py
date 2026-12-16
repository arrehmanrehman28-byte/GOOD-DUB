"""Small, dependency-free PCM16 WAV layer used by the M0 contracts and CPU smoke run.

The real T4 profile uses ffmpeg for pitch-preserving atempo and pyloudnorm for BS.1770 loudness.
The linear resamplers here are deterministic diagnostics and are labelled as such in output
metadata; they are never presented as broadcast mastering.
"""

from __future__ import annotations

import hashlib
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


def _clamp16(value: float) -> int:
    return int(max(-32768, min(32767, round(value * 32767.0))))


@dataclass(frozen=True)
class PCM:
    samples: tuple[float, ...]
    sample_rate: int
    channels: int = 1

    @property
    def duration(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return len(self.samples) / self.sample_rate

    @property
    def frame_count(self) -> int:
        return len(self.samples)

    def rms(self) -> float:
        if not self.samples:
            return 0.0
        return math.sqrt(sum(sample * sample for sample in self.samples) / len(self.samples))

    def peak(self) -> float:
        return max((abs(sample) for sample in self.samples), default=0.0)

    def dbfs(self) -> float:
        peak = self.peak()
        if peak <= 1e-12:
            return -120.0
        return 20.0 * math.log10(peak)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_pcm16_bytes()).hexdigest()

    def to_pcm16_bytes(self) -> bytes:
        return struct.pack(f"<{len(self.samples)}h", *(_clamp16(sample) for sample in self.samples))

    def with_samples(self, samples: Sequence[float], sample_rate: int | None = None) -> "PCM":
        return PCM(tuple(samples), sample_rate or self.sample_rate, 1)

    def scale(self, factor: float) -> "PCM":
        return self.with_samples(tuple(sample * factor for sample in self.samples))

    def normalize_peak(self, target_dbfs: float) -> "PCM":
        peak = self.peak()
        if peak <= 1e-12:
            return self
        target = 10.0 ** (target_dbfs / 20.0)
        return self.scale(target / peak)

    def slice(self, start_s: float, end_s: float | None = None) -> "PCM":
        start = max(0, int(start_s * self.sample_rate))
        stop = len(self.samples) if end_s is None else max(start, int(end_s * self.sample_rate))
        return self.with_samples(self.samples[start:stop])

    def resample(self, target_sr: int) -> "PCM":
        if target_sr <= 0:
            raise ValueError("target sample rate must be positive")
        if target_sr == self.sample_rate or not self.samples:
            return PCM(self.samples, target_sr, 1)
        ratio = target_sr / self.sample_rate
        out_len = max(1, int(round(len(self.samples) * ratio)))
        last = len(self.samples) - 1
        values = []
        for i in range(out_len):
            pos = i / ratio
            lo = min(last, int(math.floor(pos)))
            hi = min(last, lo + 1)
            frac = pos - lo
            values.append(self.samples[lo] * (1.0 - frac) + self.samples[hi] * frac)
        return PCM(tuple(values), target_sr, 1)

    def time_stretch(self, tempo: float) -> "PCM":
        if tempo <= 0:
            raise ValueError("tempo must be positive")
        if abs(tempo - 1.0) < 1e-9 or not self.samples:
            return self
        out_len = max(1, int(round(len(self.samples) / tempo)))
        last = len(self.samples) - 1
        values = []
        for i in range(out_len):
            pos = min(last, i * tempo)
            lo = int(math.floor(pos))
            hi = min(last, lo + 1)
            frac = pos - lo
            values.append(self.samples[lo] * (1.0 - frac) + self.samples[hi] * frac)
        return PCM(tuple(values), self.sample_rate, 1)

    def fade(self, fade_s: float = 0.01) -> "PCM":
        n = max(0, min(len(self.samples) // 2, int(fade_s * self.sample_rate)))
        if n == 0:
            return self
        values = list(self.samples)
        for i in range(n):
            gain = i / n
            values[i] *= gain
            values[-1 - i] *= gain
        return self.with_samples(values)


def silence(seconds: float, sample_rate: int) -> PCM:
    return PCM(tuple(0.0 for _ in range(int(seconds * sample_rate))), sample_rate, 1)


def from_iterable(values: Iterable[float], sample_rate: int) -> PCM:
    return PCM(tuple(float(value) for value in values), sample_rate, 1)


def read_wav(path: str | Path) -> PCM:
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if sample_width != 2:
        raise ValueError(f"{wav_path}: only PCM16 WAV is supported by the dependency-free reader")
    count = len(frames) // 2
    raw = struct.unpack(f"<{count}h", frames[: count * 2])
    if channels == 1:
        samples = tuple(value / 32767.0 for value in raw)
    else:
        samples = tuple(
            sum(raw[i : i + channels]) / channels / 32767.0
            for i in range(0, len(raw) - channels + 1, channels)
        )
    return PCM(samples, sample_rate, channels)


def write_wav(pcm: PCM, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = pcm.to_pcm16_bytes()
    with wave.open(str(out), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(pcm.sample_rate)
        handle.writeframes(data)
    return out


def concat(parts: Sequence[PCM], sample_rate: int | None = None) -> PCM:
    if not parts:
        return silence(0.0, sample_rate or 24_000)
    rate = sample_rate or parts[0].sample_rate
    values: list[float] = []
    for part in parts:
        normalized = part if part.sample_rate == rate else part.resample(rate)
        values.extend(normalized.samples)
    return PCM(tuple(values), rate, 1)


def mix_into(target: list[float], source: PCM, start_s: float, gain: float = 1.0) -> None:
    start = int(start_s * source.sample_rate)
    for i, value in enumerate(source.samples):
        index = start + i
        if 0 <= index < len(target):
            target[index] += value * gain


def true_peak_4x_dbfs(pcm: PCM) -> float:
    """4x linear-oversampled sample peak. It is an estimate, not a certified dBTP meter."""
    if not pcm.samples:
        return -120.0
    peak = 0.0
    for i in range((len(pcm.samples) - 1) * 4 + 1):
        pos = i / 4.0
        lo = int(math.floor(pos))
        hi = min(len(pcm.samples) - 1, lo + 1)
        frac = pos - lo
        peak = max(peak, abs(pcm.samples[lo] * (1.0 - frac) + pcm.samples[hi] * frac))
    if peak <= 1e-12:
        return -120.0
    return 20.0 * math.log10(peak)


def srt_time(seconds: float) -> str:
    millis = max(0, int(round(seconds * 1000)))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
