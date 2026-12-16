"""Seeded end-to-end regression runner for the M0 golden clip (contract-smoke profile).

Since M1 this is a thin wrapper over gooddub.runner.GoodDubSession: fresh runs, killed runs,
and resumed runs all execute the same code, and the byte-identical golden test guards that
refactor against drift.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from gooddub.audio import PCM, write_wav
from gooddub.engines.llm.fixture import FixtureLLMEngine
from gooddub.engines.tts.fixture import FixtureTTSEngine
from gooddub.pipeline.transcribe import ASRResult, words_from_dict
from gooddub.runner import GoodDubSession, SessionConfig

MANIFEST = Path(__file__).resolve().parent / "m0" / "manifest.json"
EXPECTED = Path(__file__).resolve().parent / "m0" / "expected.json"


class FixtureASREngine:
    """Replays the manifest word timestamps instead of running a model."""

    name = "fixture-asr"

    def __init__(self, manifest: dict[str, Any]) -> None:
        self._words = words_from_dict(manifest["words"])
        self.language = manifest["sourceLang"]

    def transcribe(self, pcm: PCM, language: str | None = None) -> ASRResult:
        return ASRResult(words=list(self._words), language=self.language, duration=pcm.duration, engine=self.name)

    def transcribe_text(self, pcm: PCM) -> str:
        return " ".join(word.text for word in self._words)


def _source_pcm(sample_rate: int, duration: float, seed: int) -> PCM:
    values = []
    total = int(duration * sample_rate)
    state = seed
    for _ in range(total):
        state = (state * 1103515245 + 12345) % (2**31)
        values.append((state / 2**31 - 0.5) * 0.02)
    return PCM(tuple(values), sample_rate, 1)


def run_m0_golden(out_dir: str | Path, manifest_path: Path | None = None) -> dict[str, Any]:
    """Run the full A–H pipeline on the M0 manifest with fixture engines.

    Returns artifact hashes and the QA report card. Deterministic by construction:
    wall-clock timestamps are pinned via GOODDUB_FAKE_NOW for the duration of the run.
    """
    root = Path(out_dir)
    manifest = json.loads((manifest_path or MANIFEST).read_text(encoding="utf-8"))
    previous_fake_now = os.environ.get("GOODDUB_FAKE_NOW")
    os.environ["GOODDUB_FAKE_NOW"] = "2026-01-01T00:00:00+00:00"
    try:
        config = SessionConfig(
            project_id=str(manifest["clipId"]),
            target_lang=manifest["targetLang"],
            source_lang=manifest["sourceLang"],
            video_topic=manifest["videoTopic"],
            glossary=manifest["glossary"],
            seed=int(manifest["seed"]),
            profile="contract-smoke",
        )
        write_wav(_source_pcm(16_000, float(manifest["durationS"]), int(manifest["seed"])), root / "input.wav")
        session = GoodDubSession(
            root=root,
            config=config,
            engines={
                "asr": FixtureASREngine(manifest),
                "llm": FixtureLLMEngine({line["text"]: line["translation"] for line in manifest["lines"]}),
                "tts": FixtureTTSEngine(),
            },
        )
        return session.run()
    finally:
        if previous_fake_now is None:
            os.environ.pop("GOODDUB_FAKE_NOW", None)
        else:
            os.environ["GOODDUB_FAKE_NOW"] = previous_fake_now


def load_expected() -> dict[str, Any]:
    return json.loads(EXPECTED.read_text(encoding="utf-8"))
