"""VAD contract. The T4 profile uses Silero VAD inside faster-whisper; weights are verified there."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from ..audio import PCM


@dataclass(frozen=True)
class SpeechSegment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def energy_vad(pcm: PCM, threshold: float = 0.01, window_s: float = 0.03, min_speech_s: float = 0.12) -> list[SpeechSegment]:
    """Diagnostic energy VAD for CPU tests. Production uses the ASR engine's Silero VAD."""
    window = max(1, int(window_s * pcm.sample_rate))
    flags: list[bool] = []
    for start in range(0, len(pcm.samples), window):
        chunk = pcm.samples[start : start + window]
        rms = math.sqrt(sum(value * value for value in chunk) / len(chunk)) if chunk else 0.0
        flags.append(rms >= threshold)
    segments: list[SpeechSegment] = []
    run_start: int | None = None
    for index, active in enumerate(flags):
        if active and run_start is None:
            run_start = index
        if not active and run_start is not None:
            start_s = run_start * window_s
            end_s = index * window_s
            if end_s - start_s >= min_speech_s:
                segments.append(SpeechSegment(start_s, end_s))
            run_start = None
    if run_start is not None:
        start_s = run_start * window_s
        end_s = len(flags) * window_s
        if end_s - start_s >= min_speech_s:
            segments.append(SpeechSegment(start_s, end_s))
    return segments


def music_likelihood(pcm: PCM, segments: Sequence[SpeechSegment]) -> float:
    total = pcm.duration
    if total <= 0:
        return 0.0
    speech = sum(segment.duration for segment in segments)
    return max(0.0, min(1.0, 1.0 - speech / total))
