"""M2.5 contracts: real video in, dubbed MP4 out — proven with actual encoded files.

Written before the implementation; fails against M2-only code.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

av = pytest.importorskip("av", reason="av ships the ffmpeg libs; install constraints.txt")
np = pytest.importorskip("numpy")

from helpers_video import make_video_mp4  # noqa: E402


def load(name: str):
    return importlib.import_module(name)


MANIFEST = Path(__file__).resolve().parents[1] / "qa" / "golden" / "m0" / "manifest.json"


def _manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _streams(path: Path):
    container = av.open(str(path))
    try:
        return [
            (stream.type, stream.codec_context.name, float((container.duration or 0) / 1e6))
            for stream in container.streams
        ], dict(container.metadata or {})
    finally:
        container.close()


def test_ffmpeg_binary_resolution_chain(monkeypatch):
    media = load("gooddub.engines.media")
    # 1. explicit env wins
    monkeypatch.setenv("GOODDUB_FFMPEG", "/opt/fake/ffmpeg")
    assert media.resolve_ffmpeg() == "/opt/fake/ffmpeg"
    # 2. imageio-ffmpeg bundled binary is the final fallback
    monkeypatch.delenv("GOODDUB_FFMPEG")
    monkeypatch.setattr("shutil.which", lambda name: None)
    resolved = media.resolve_ffmpeg()
    assert resolved and Path(resolved).exists()
    # 3. PATH hit wins over the bundle
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
    assert media.resolve_ffmpeg() == "/usr/bin/ffmpeg"


def test_probe_real_mp4_without_ffprobe_binary(tmp_path, monkeypatch):
    media = load("gooddub.engines.media")
    ingest = load("gooddub.pipeline.ingest")
    video = make_video_mp4(tmp_path / "clip.mp4", seconds=2.0)
    monkeypatch.setattr("shutil.which", lambda name: None)  # no ffprobe/ffmpeg on PATH
    info = media.probe_video(video)
    assert info["kind"] == "video"
    assert info["duration"] == pytest.approx(2.0, abs=0.2)
    assert any(codec == "h264" for codec in info["video_codecs"]) or any(codec == "mpeg4" for codec in info["video_codecs"])
    assert info["audio_codec"] == "aac"
    legacy = ingest.probe_media(video)
    assert legacy.kind == "video" and legacy.duration == pytest.approx(2.0, abs=0.2)


def test_extract_audio_real_mp4_deterministic(tmp_path, monkeypatch):
    media = load("gooddub.engines.media")
    from gooddub.audio import read_wav

    video = make_video_mp4(tmp_path / "clip.mp4", seconds=2.0)
    monkeypatch.setattr("shutil.which", lambda name: None)
    out_a = media.extract_audio(video, tmp_path / "a.wav", rate=16_000, mono=True)
    out_b = media.extract_audio(video, tmp_path / "b.wav", rate=16_000, mono=True)
    pcm = read_wav(out_a)
    assert out_a.read_bytes() == out_b.read_bytes()
    assert pcm.sample_rate == 16_000 and pcm.channels == 1
    assert pcm.duration == pytest.approx(2.0, abs=0.25)


def test_mux_dubbed_copies_video_stream_and_labels_metadata(tmp_path):
    media = load("gooddub.engines.media")
    export = load("gooddub.pipeline.export")
    from gooddub.audio import PCM

    source = make_video_mp4(tmp_path / "source.mp4", seconds=2.0)
    source_streams, _ = _streams(source)
    source_video_codec = next(codec for kind, codec, _ in source_streams if kind == "video")

    dub = PCM(tuple(0.2 * ((i % 480) / 480 - 0.5) for i in range(48_000 * 2)), 48_000, 1)
    from gooddub.audio import write_wav

    write_wav(dub, tmp_path / "dub.wav")
    lines = [{"id": 0, "start": 0.0, "end": 1.0, "translation": "डब परीक्षण"}]
    srt = export.write_srt(lines, "hi", tmp_path / "dub.srt")

    out = media.mux_dubbed(source, tmp_path / "dub.wav", srt, tmp_path / "dubbed.mp4", target_lang="hi")
    out_streams, metadata = _streams(out)
    video_codec = next(codec for kind, codec, _ in out_streams if kind == "video")
    audio_codec = next(codec for kind, codec, _ in out_streams if kind == "audio")
    assert video_codec == source_video_codec, "video stream must be copied, not re-encoded"
    assert audio_codec == "aac"
    assert any("AI-dubbed" in str(value) for value in metadata.values())
    assert srt.exists() and "डब परीक्षण" in srt.read_text(encoding="utf-8")


def test_session_accepts_video_source_end_to_end(tmp_path):
    """A real MP4 goes in; a real dubbed MP4 comes out — through the one session code path."""
    runner = load("gooddub.runner")
    regression = load("qa.golden.regression")
    from gooddub.engines.llm.fixture import FixtureLLMEngine
    from gooddub.engines.tts.fixture import FixtureTTSEngine

    manifest = _manifest()
    source = make_video_mp4(tmp_path / "input.mp4", seconds=60.0, codec="mpeg4")
    config = runner.SessionConfig(
        project_id="video-e2e",
        target_lang=manifest["targetLang"],
        source_lang=manifest["sourceLang"],
        video_topic=manifest["videoTopic"],
        glossary=manifest["glossary"],
        seed=int(manifest["seed"]),
        profile="contract-smoke",
        source_path=source,
    )
    session = runner.GoodDubSession(
        root=tmp_path,
        config=config,
        engines={
            "asr": regression.FixtureASREngine(manifest),
            "llm": FixtureLLMEngine({line["text"]: line["translation"] for line in manifest["lines"]}),
            "tts": FixtureTTSEngine(),
        },
    )
    result = session.run()
    assert result["lines"] == 10
    assert (tmp_path / "input.wav").exists(), "session must extract the audio track itself"
    assert (tmp_path / "out" / "dub.mp4").exists(), "session must mux the dubbed MP4 when the source is video"
    out_streams, metadata = _streams(tmp_path / "out" / "dub.mp4")
    video_codec = next(codec for kind, codec, _ in out_streams if kind == "video")
    assert video_codec == "mpeg4", "video stream copied from the source"
    assert any("AI-dubbed" in str(value) for value in metadata.values())
    assert any(kind == "audio" for kind, _, _ in out_streams)


def test_missing_toolchain_fails_loudly(tmp_path, monkeypatch):
    """With no env var, no PATH binary, and no fallback package, the error names the fix."""
    media = load("gooddub.engines.media")
    video = make_video_mp4(tmp_path / "clip.mp4", seconds=1.0)
    monkeypatch.delenv("GOODDUB_FFMPEG", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr(media, "_bundled_ffmpeg", lambda: None)
    monkeypatch.setattr("av.open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("av must not be used for extraction fallback")))
    with pytest.raises(RuntimeError, match="ffmpeg"):
        media.extract_audio(video, tmp_path / "out.wav", rate=16_000, mono=True, allow_av=False)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        media.resolve_ffmpeg_or_raise(allow_av=False)
