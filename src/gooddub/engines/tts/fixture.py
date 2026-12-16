"""Deterministic diagnostic TTS used by contract tests and the CPU smoke profile.

Its output is a labelled tone, not speech. The spike runner marks this profile as
`contract-smoke` and never describes the resulting WAV as a finished dub.
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Any

from ...audio import PCM


class FixtureTTSEngine:
    def __init__(self) -> None:
        self.name = "fixture"
        self.sample_rate = 24_000
        self.watermark = "perth"

    def load(self) -> None:
        return None

    def synthesize(self, text: str, ref_path: str | Path, target_lang: str, seed: int, settings: dict[str, Any]) -> PCM:
        ref = Path(ref_path)
        if ref.exists():
            ref_key = hashlib.sha256(ref.read_bytes()).hexdigest()
        else:
            ref_key = str(ref_path)
        digest = hashlib.sha256(f"{text}|{ref_key}|{target_lang}|{seed}".encode("utf-8")).hexdigest()
        rng = random.Random(int(digest[:16], 16))
        duration = 0.35 + min(1.2, len(text) / 120.0)
        frequency = 180.0 + rng.random() * 220.0
        count = int(duration * self.sample_rate)
        values = []
        for index in range(count):
            envelope = 0.5 + 0.5 * math.sin(math.pi * index / max(1, count))
            values.append(0.18 * envelope * math.sin(2 * math.pi * frequency * index / self.sample_rate))
        return PCM(tuple(values), self.sample_rate, 1)

    def supports_language(self, language: str) -> bool:
        return bool(language)

    def unload(self) -> None:
        return None
