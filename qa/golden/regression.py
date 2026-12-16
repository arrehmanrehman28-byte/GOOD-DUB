"""Seeded end-to-end regression runner for the M0 golden clip (contract-smoke profile)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gooddub.audio import PCM, write_wav
from gooddub.bus import CancellationToken, EventBus
from gooddub.cache import StageCache
from gooddub.engines.llm.fixture import FixtureLLMEngine
from gooddub.engines.tts.fixture import FixtureTTSEngine
from gooddub.models import new_project
from gooddub.pipeline.fit import fit_take
from gooddub.pipeline.ingest import ingest_wav
from gooddub.pipeline.qa import evaluate_take, human_spotcheck
from gooddub.pipeline.segment import SegmentRules, segment_words
from gooddub.pipeline.synth import SynthesisRequest, synthesize_line
from gooddub.pipeline.transcribe import ASRResult, words_from_dict
from gooddub.store import AtomicJsonStore, checkpoint_line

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
    import os

    root = Path(out_dir)
    manifest = json.loads((manifest_path or MANIFEST).read_text(encoding="utf-8"))
    seed = int(manifest["seed"])
    target_lang = manifest["targetLang"]
    previous_fake_now = os.environ.get("GOODDUB_FAKE_NOW")
    os.environ["GOODDUB_FAKE_NOW"] = "2026-01-01T00:00:00+00:00"
    try:
        return _run_m0_golden(root, manifest, seed, target_lang)
    finally:
        if previous_fake_now is None:
            os.environ.pop("GOODDUB_FAKE_NOW", None)
        else:
            os.environ["GOODDUB_FAKE_NOW"] = previous_fake_now


def _run_m0_golden(root: Path, manifest: dict[str, Any], seed: int, target_lang: str) -> dict[str, Any]:

    store = AtomicJsonStore(root)
    cache = StageCache(root / "cache")
    bus = EventBus()
    cancel = CancellationToken()

    source = _source_pcm(16_000, float(manifest["durationS"]), seed)
    source_path = root / "input.wav"
    write_wav(source, source_path)

    ingest = ingest_wav(source_path, root / "src")
    asr = FixtureASREngine(manifest)
    asr_result = asr.transcribe(ingest.src16k)
    lines = segment_words(asr_result.words, SegmentRules(), pcm=ingest.src16k)

    project = new_project("m0-golden-clip", target_lang, True, source_path.name, ingest.info.duration)
    project.video_topic = manifest["videoTopic"]
    project.glossary = manifest["glossary"]
    project.music_detected = ingest.music_detected
    project_dict = project.to_dict()

    llm = FixtureLLMEngine({line["text"]: line["translation"] for line in manifest["lines"]})

    ctx = SimpleNamespace(store=store, cache=cache, bus=bus, cancel=cancel, consent=True)

    tts = FixtureTTSEngine()
    project_lines: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    take_paths: list[Path] = []
    fitted_parts: list[tuple[float, PCM]] = []

    from gooddub.pipeline.translate import TranslationRequest, budget_chars, translate_lines

    for line in lines:
        budget = budget_chars(line.slot, target_lang)
        request = TranslationRequest(
            lines=[{"id": line.id, "text": line.text, "slot": line.slot}],
            target_lang=target_lang,
            source_lang=manifest["sourceLang"],
            video_topic=manifest["videoTopic"],
            glossary=manifest["glossary"],
        )
        from gooddub.cache import TranslationMemory

        memory = TranslationMemory(root / "tm.json")
        result = translate_lines(llm, request, [budget], memory, ctx)[0]
        ref_result = write_wav(
            ingest.src48k.slice(line.start, line.end).resample(24_000),
            root / "refs" / f"line_{line.id:04d}.wav",
        )
        synth = synthesize_line(
            tts,
            SynthesisRequest(
                line_id=line.id,
                text=result.text,
                target_lang=target_lang,
                ref_path=ref_result,
                seed=seed + line.id,
                settings={"engine": "fixture", "dtype": "diagnostic", "watermark": "perth"},
                profile="contract-smoke",
            ),
            ctx,
        )
        take_pcm = synth.pcm
        fitted = fit_take(take_pcm, line.slot)
        fitted_parts.append((line.start, fitted.pcm))
        qa = evaluate_take(take_pcm, take_pcm, result.text, line.slot)
        qa_dict = qa.to_dict()
        take = synth.take
        take.sim = None
        take.back_wer = qa.back_wer
        take.tempo_needed = fitted.tempo
        line_dict = line.to_dict()
        line_dict.update(
            {
                "translation": result.text,
                "budgetChars": budget,
                "tempo": fitted.tempo,
                "status": "done" if not qa.flags else "flagged",
                "flags": qa.flags,
                "confidence": qa.confidence,
                "takes": [take.to_dict()],
                "selectedTake": take.id,
            }
        )
        project_lines.append(line_dict)
        qa_rows.append({"id": line.id, "confidence": qa.confidence, **qa_dict})
        take_paths.append(root / take.file)
        checkpoint_line(store, project_dict, line_dict)

    from gooddub.pipeline.mix import MixSettings, mix_timeline

    mix_result = mix_timeline(
        fitted_parts,
        duration=float(manifest["durationS"]),
        bed_pcm=None,
        settings=MixSettings(mix_mode="dubOnly"),
        music_detected=False,
        demucs_available=False,
    )

    from qa.gates import compute_gates

    report = compute_gates(
        project_lines,
        mix_result.metrics.to_dict(),
        spotcheck=human_spotcheck(qa_rows, count=2),
    )
    project_dict["qa"] = report
    project_dict["phases"] = {key: "done" for key in ("ingest", "transcribe", "translate", "synth", "fit", "mix", "export")}

    from gooddub.pipeline.export import export_bundle

    bundle = export_bundle(
        project=project_dict,
        lines=project_lines,
        takes=take_paths,
        final_pcm=mix_result.pcm,
        target_lang=target_lang,
        report=report,
        out_dir=root / "out",
    )

    def file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    return {
        "profile": "contract-smoke",
        "seed": seed,
        "lines": len(project_lines),
        "dubWavSha256": file_hash(bundle.wav),
        "srtSha256": file_hash(bundle.srt),
        "takesZipSha256": file_hash(bundle.takes_zip),
        "qaReport": report,
        "projectJson": file_hash(bundle.project),
    }


def load_expected() -> dict[str, Any]:
    return json.loads(EXPECTED.read_text(encoding="utf-8"))
