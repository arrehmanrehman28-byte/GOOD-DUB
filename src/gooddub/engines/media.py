"""Real video toolchain: probe, audio extraction, dubbed-MP4 muxing.

ffmpeg resolution order (ADR-008): GOODDUB_FFMPEG env → PATH → imageio-ffmpeg bundled
executable → loud error. Audio extraction prefers the binary and falls back to PyAV's bundled
ffmpeg libs (already required by faster-whisper). The video stream is always copied, never
re-encoded, and every dubbed MP4 carries the AI-dubbed provenance metadata.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any


def resolve_ffmpeg() -> str | None:
    """Executable path or None. Env beats PATH beats the imageio-ffmpeg bundle."""
    env = os.environ.get("GOODDUB_FFMPEG")
    if env:
        return env
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    return _bundled_ffmpeg()


def _bundled_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def resolve_ffmpeg_or_raise(allow_av: bool = True) -> str:
    binary = resolve_ffmpeg()
    if binary is None:
        raise RuntimeError(
            "no ffmpeg executable found: set GOODDUB_FFMPEG, install ffmpeg (Colab: apt-get "
            "install -y ffmpeg), or pip install imageio-ffmpeg — GoodDub never fakes a video result"
        )
    if not allow_av and binary == _bundled_ffmpeg():
        raise RuntimeError(
            "only the imageio-ffmpeg bundled binary is available and this operation requires a "
            "real ffmpeg executable; set GOODDUB_FFMPEG or install ffmpeg"
        )
    return binary


def probe_video(path: str | Path) -> dict[str, Any]:
    import av

    media = Path(path)
    container = av.open(str(media))
    try:
        video_codecs = [stream.codec_context.name for stream in container.streams.video]
        audio_codec = None
        for stream in container.streams.audio:
            audio_codec = stream.codec_context.name
            break
        duration = float((container.duration or 0) / 1e6)
        width = container.streams.video[0].codec_context.width if container.streams.video else 0
        height = container.streams.video[0].codec_context.height if container.streams.video else 0
    finally:
        container.close()
    return {
        "path": str(media),
        "kind": "video" if video_codecs else "audio",
        "duration": duration,
        "video_codecs": video_codecs,
        "audio_codec": audio_codec,
        "width": width,
        "height": height,
    }


def extract_audio(video: str | Path, out_wav: str | Path, rate: int = 16_000, mono: bool = True, allow_av: bool = True) -> Path:
    """Decode the audio track to PCM16 WAV. Deterministic for the same input.

    Order: ffmpeg binary (exact, fast) → PyAV bundled libs (av is already a pinned dependency
    of faster-whisper) → loud error. `allow_av=False` restricts to the binary path.
    """
    source = Path(video)
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    binary = resolve_ffmpeg()
    if binary is not None:
        cmd = [
            binary,
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1" if mono else "2",
            "-ar",
            str(rate),
            "-c:a",
            "pcm_s16le",
            str(out),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return out
    if allow_av:
        return _extract_audio_av(source, out, rate, mono)
    raise RuntimeError("no ffmpeg executable found and the PyAV fallback is disabled")


def _extract_audio_av(source: Path, out: Path, rate: int, mono: bool) -> Path:
    import av

    container = av.open(str(source))
    try:
        if not container.streams.audio:
            raise RuntimeError(f"{source} has no audio track to dub")
        resampler = av.AudioResampler(
            format="s16" if mono else "s16p",
            layout="mono" if mono else "stereo",
            rate=rate,
        )
        chunks: list[bytes] = []
        for frame in container.decode(audio=0):
            for item in resampler.resample(frame):
                array = item.to_ndarray()
                chunks.append(array.reshape(-1).astype("<i2").tobytes())
    finally:
        container.close()
    with wave.open(str(out), "wb") as handle:
        handle.setnchannels(1 if mono else 2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"".join(chunks))
    return out


def mux_dubbed(source_video: str | Path, dubbed_wav: str | Path, srt: str | Path, out_mp4: str | Path, target_lang: str) -> Path:
    """Copy the video stream, encode the dub as AAC, embed AI-dubbed metadata, attach the SRT."""
    from ..pipeline.export import mp4_command

    binary = resolve_ffmpeg()
    if binary is None:
        raise RuntimeError(
            "no ffmpeg executable found: set GOODDUB_FFMPEG, install ffmpeg, or pip install "
            "imageio-ffmpeg — the video stream can only be copied by ffmpeg"
        )
    cmd = mp4_command(Path(source_video), Path(dubbed_wav), Path(out_mp4), target_lang, Path(srt))
    cmd[0] = binary
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return Path(out_mp4)
