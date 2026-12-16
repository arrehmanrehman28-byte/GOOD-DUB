"""Stage A: media probe, source WAV extraction, and music-bed suggestion."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..audio import PCM, read_wav, write_wav
from ..cache import content_hash_file


@dataclass(frozen=True)
class MediaInfo:
    path: str
    kind: str
    duration: float
    sample_rate: int
    channels: int
    sha256: str
    ffprobe: dict[str, Any]


@dataclass(frozen=True)
class IngestArtifacts:
    info: MediaInfo
    src16k: PCM
    src48k: PCM
    src16k_path: Path
    src48k_path: Path
    music_detected: bool


@dataclass(frozen=True)
class MusicBedSuggestion:
    music_detected: bool
    non_speech_rms: float
    recommend_demucs: bool
    detail: str


def _sha256(path: Path) -> str:
    return content_hash_file(path)


def _wav_info(path: Path) -> tuple[float, int, int]:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        frames = handle.getnframes()
    return frames / rate, rate, channels


def probe_media(path: str | Path, ffprobe_path: str | None = None) -> MediaInfo:
    media = Path(path)
    if not media.exists():
        raise FileNotFoundError(media)
    if media.suffix.lower() == ".wav":
        duration, rate, channels = _wav_info(media)
        return MediaInfo(str(media), "audio", duration, rate, channels, _sha256(media), {})
    binary = ffprobe_path or shutil.which("ffprobe")
    if binary is None:
        # No ffprobe binary: fall back to the av-bundled ffmpeg libs (pinned dependency of
        # faster-whisper), so probing works on bare machines too.
        from ..engines.media import probe_video

        probed = probe_video(media)
        return MediaInfo(
            path=str(media),
            kind=probed["kind"],
            duration=probed["duration"],
            sample_rate=0,
            channels=0,
            sha256=_sha256(media),
            ffprobe=probed,
        )
    cmd = [
        binary,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name,sample_rate,channels",
        "-of",
        "json",
        str(media),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), {})
    return MediaInfo(
        path=str(media),
        kind="video" if any(stream.get("codec_type") == "video" for stream in streams) else "audio",
        duration=float(data.get("format", {}).get("duration", 0.0)),
        sample_rate=int(audio.get("sample_rate", 0) or 0),
        channels=int(audio.get("channels", 0) or 0),
        sha256=_sha256(media),
        ffprobe=data,
    )


def ingest_wav(path: str | Path, out_dir: str | Path) -> IngestArtifacts:
    media = Path(path)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    info = probe_media(media)
    source = read_wav(media)
    src16k = source.resample(16_000)
    src48k = source.resample(48_000)
    p16 = write_wav(src16k, root / "src_16k.wav")
    p48 = write_wav(src48k, root / "src_48k.wav")
    return IngestArtifacts(info, src16k, src48k, p16, p48, False)


def ingest_media(
    path: str | Path,
    out_dir: str | Path,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
) -> IngestArtifacts:
    media = Path(path)
    if media.suffix.lower() == ".wav":
        return ingest_wav(media, out_dir)
    binary = ffmpeg_path or shutil.which("ffmpeg")
    if binary is None:
        raise RuntimeError("ffmpeg is required to extract audio from non-WAV media")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    info = probe_media(media, ffprobe_path)
    p16 = root / "src_16k.wav"
    p48 = root / "src_48k.wav"
    for target, rate in ((p16, 16_000), (p48, 48_000)):
        cmd = [binary, "-y", "-v", "error", "-i", str(media), "-vn", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(target)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    src16k = read_wav(p16)
    src48k = read_wav(p48)
    suggestion = estimate_music(src48k, [])
    return IngestArtifacts(info, src16k, src48k, p16, p48, suggestion.music_detected)


def estimate_music(pcm: PCM, lines: list[dict[str, Any]], threshold: float = 0.012) -> MusicBedSuggestion:
    intervals: list[tuple[float, float]] = []
    cursor = 0.0
    for line in sorted(lines, key=lambda item: float(item.get("start", 0.0))):
        start = max(0.0, float(line.get("start", 0.0)))
        end = min(pcm.duration, float(line.get("end", start)))
        if start > cursor:
            intervals.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < pcm.duration:
        intervals.append((cursor, pcm.duration))
    energies = [pcm.slice(start, end).rms() for start, end in intervals if end > start]
    non_speech_rms = sum(energies) / len(energies) if energies else 0.0
    music = non_speech_rms >= threshold
    return MusicBedSuggestion(
        music_detected=music,
        non_speech_rms=non_speech_rms,
        recommend_demucs=music,
        detail="non-dialogue RMS; Demucs separation is required for studioBed",
    )
