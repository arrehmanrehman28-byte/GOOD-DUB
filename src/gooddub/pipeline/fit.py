"""Stage F: fit takes to source slots, with a fixer for every QA flag."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..audio import PCM, concat, read_wav, silence

FIXERS = {
    "+Ns long": ("apply_shorter", "atempo", "nudge_start", "fit_to_slot", "split_line"),
    "-Ns short": ("pad_slot", "regenerate", "nudge_start"),
    "collision": ("nudge_start", "fit_to_slot", "adjust_end"),
    "back-check failed": ("retry_new_seed", "edit_dub", "regenerate"),
    "low similarity": ("select_ref", "retry_new_seed", "replace_ref"),
    "noisy ref": ("replace_ref", "upload_ref", "record_ref"),
    "music_bleed": ("replace_ref", "clean_ref"),
    "very_short": ("borrow_ref", "replace_ref", "upload_ref"),
    "mid-word cut": ("adjust_end", "nudge_start", "split_line"),
    "tempo rail": ("apply_shorter", "regenerate", "accept_tempo"),
    "low MOS": ("regenerate", "select_take", "human_approve"),
    "repetition": ("retry_new_seed", "edit_dub", "regenerate"),
    "possible truncation": ("retry_new_seed", "edit_dub", "regenerate"),
    "clipped words": ("gain_down", "regenerate", "edit_dub"),
}


def flags_have_fixers(flags: Sequence[str]) -> bool:
    for flag in flags:
        normalized = re.sub(r"\d+(?:\.\d+)?s?", "ns", str(flag).lower())
        if normalized not in {key.lower() for key in FIXERS}:
            return False
    return True


@dataclass(frozen=True)
class FitSettings:
    max_tempo: float = 1.35
    min_tempo: float = 0.90
    shorten_helper: str | None = None
    ffmpeg_path: str | None = None


@dataclass(frozen=True)
class FitResult:
    pcm: PCM
    tempo: float
    duration: float
    start: float
    end: float
    flags: list[str]
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tempo": self.tempo,
            "duration": self.duration,
            "start": self.start,
            "end": self.end,
            "flags": list(self.flags),
            "method": self.method,
        }


def _ffmpeg_atempo(pcm: PCM, tempo: float, ffmpeg_path: str, tmp_dir: Path) -> PCM:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    source = tmp_dir / "in.wav"
    target = tmp_dir / "out.wav"
    from ..audio import write_wav

    write_wav(pcm, source)
    filters = []
    remaining = tempo
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    filters.append(f"atempo={remaining:.6f}")
    cmd = [
        ffmpeg_path,
        "-y",
        "-v",
        "error",
        "-i",
        str(source),
        "-filter:a",
        ",".join(filters),
        "-ar",
        str(pcm.sample_rate),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return read_wav(target)


def fit_take(pcm: PCM, slot: float, settings: FitSettings | None = None, ffmpeg_path: str | None = None) -> FitResult:
    active = settings or FitSettings()
    if slot <= 0:
        raise ValueError("slot must be positive")
    duration = pcm.duration
    required = duration / slot
    tempo = max(active.min_tempo, min(active.max_tempo, required))
    flags: list[str] = []
    method = "none"
    if required > active.max_tempo + 1e-9:
        flags.append(f"+{duration - slot:.1f}s long")
        flags.append("tempo rail")
    elif required < active.min_tempo - 1e-9:
        flags.append(f"-{slot - duration:.1f}s short")
    fitted = pcm
    binary = ffmpeg_path or active.ffmpeg_path or shutil.which("ffmpeg")
    if abs(tempo - 1.0) > 1e-6:
        fitted = _ffmpeg_atempo(pcm, tempo, binary, Path("/tmp/gooddub-atempo")) if binary else pcm.time_stretch(tempo)
        method = "ffmpeg_atempo" if binary else "diagnostic_linear_resample"
    if fitted.duration > slot:
        fitted = fitted.slice(0.0, slot)
        flags.append("+0.1s long")
    elif fitted.duration < slot:
        fitted = concat([fitted, silence(slot - fitted.duration, fitted.sample_rate)])
        method = f"{method}+pad"
    return FitResult(
        pcm=fitted.fade(0.01),
        tempo=tempo,
        duration=fitted.duration,
        start=0.0,
        end=fitted.duration,
        flags=flags,
        method=method,
    )


def detect_collisions(placed: Sequence[dict[str, Any]], tolerance: float = 1e-6) -> list[tuple[int, int]]:
    ordered = sorted(placed, key=lambda item: float(item.get("start", 0.0)))
    collisions = []
    for index, earlier in enumerate(ordered):
        for later in ordered[index + 1 :]:
            if float(later.get("start", 0.0)) >= float(earlier.get("end", 0.0)) - tolerance:
                break
            collisions.append((int(earlier["id"]), int(later["id"])))
    return collisions


def fixer_for(flag: str) -> tuple[str, ...]:
    lowered = flag.lower()
    for key, actions in FIXERS.items():
        if key.lower() in lowered or lowered in key.lower():
            return actions
    return ()
