from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest


def _write_tone(path: Path, seconds: float = 2.0, rate: int = 16_000) -> Path:
    frames = int(seconds * rate)
    data = bytearray()
    for i in range(frames):
        env = 0.15 + 0.55 * (0.5 + 0.5 * math.sin(2 * math.pi * 1.3 * i / rate))
        value = int(max(-1.0, min(1.0, env * math.sin(2 * math.pi * 220 * i / rate))) * 22000)
        data.extend(struct.pack("<h", value))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(data))
    return path


@pytest.fixture()
def sample_wav(tmp_path: Path) -> Path:
    return _write_tone(tmp_path / "sample_16k.wav")


@pytest.fixture()
def workdir(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path
