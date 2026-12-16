"""Real-MP4 fixture helpers (require av + numpy; tests import with importorskip)."""

from __future__ import annotations

import math
from pathlib import Path

import av
import numpy as np


def _tone(rate: int, seconds: float, freq: float = 220.0) -> np.ndarray:
    count = int(seconds * rate)
    t = np.arange(count, dtype=np.float64)
    wave = 0.25 * np.sin(2 * math.pi * freq * t / rate)
    return (wave * 32767.0).astype(np.int16)


def make_video_mp4(path: Path, seconds: float = 2.0, width: int = 64, height: int = 48, fps: int = 24, codec: str = "libx264") -> Path:
    """Encode a real MP4 (video + tone audio) with the av-bundled ffmpeg libs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), "w")
    try:
        vstream = container.add_stream(codec, rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"

        astream = container.add_stream("aac", rate=48_000)
        astream.layout = "mono"

        frames = int(seconds * fps)
        xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
        for index in range(frames):
            matrix = np.zeros((height, width, 3), dtype=np.uint8)
            gradient = (xs * 255.0).astype(np.uint8)[None, :]
            matrix[:, :, 0] = gradient
            matrix[:, :, 1] = (index * 2) % 256
            matrix[:, :, 2] = 128
            frame = av.VideoFrame.from_ndarray(matrix, format="rgb24")
            for packet in vstream.encode(frame):
                container.mux(packet)

        audio = _tone(48_000, seconds)
        chunk = 48_000 // 10
        for start in range(0, len(audio), chunk):
            piece = audio[start : start + chunk]
            aframe = av.AudioFrame.from_ndarray(piece[None, :], format="s16", layout="mono")
            aframe.sample_rate = 48_000
            aframe.pts = None
            for packet in astream.encode(aframe):
                container.mux(packet)
        for packet in vstream.encode(None):
            container.mux(packet)
        for packet in astream.encode(None):
            container.mux(packet)
    finally:
        container.close()
    return path
