"""M1 contracts: phase machine, Drive store, resume, orphan hygiene, self-healing cache.

Written before the implementation; these tests fail against M0-only code.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load(name: str):
    return importlib.import_module(name)


GOLDEN_MANIFEST = None  # resolved lazily from qa.golden.regression


def _manifest():
    global GOLDEN_MANIFEST
    if GOLDEN_MANIFEST is None:
        GOLDEN_MANIFEST = json.loads(
            (Path(__file__).resolve().parents[1] / "qa" / "golden" / "m0" / "manifest.json").read_text(encoding="utf-8")
        )
    return GOLDEN_MANIFEST


def _write_manifest_copy(workdir: Path) -> dict:
    manifest = dict(_manifest())
    return manifest


# Phase machine.
def test_phase_machine_blocks_skipping_and_persists(workdir: Path):
    store = load("gooddub.store")
    phases = load("gooddub.phases")
    atomic = store.AtomicJsonStore(workdir)
    project = {"id": "p1", "phases": {name: "todo" for name in phases.PHASE_ORDER}}
    atomic.write("project.json", project)
    machine = phases.PhaseMachine(atomic)
    assert machine.status("ingest") == "todo"
    assert machine.can_start("ingest")
    assert not machine.can_start("translate")
    machine.mark_phase_done("ingest")
    machine.mark_phase_done("transcribe")
    machine.mark_phase_done("translate")
    assert not machine.can_start("fit")
    machine.mark_line("synth", 3)
    assert machine.status("synth") == "line 3"
    assert not machine.can_start("fit")
    machine.mark_phase_done("synth")
    assert machine.status("synth") == "done"
    assert machine.can_start("fit")
    # A fresh machine over the same store sees the persisted state (new session).
    reloaded = phases.PhaseMachine(atomic)
    assert reloaded.status("synth") == "done"
    with pytest.raises(phases.UnknownPhaseError):
        machine.status("bogus")


# Store: Drive layout + weight refusal + .bak recovery.
def test_drive_layout_matches_doctrine(workdir: Path):
    store = load("gooddub.store")
    layout = store.DriveLayout(workdir / "projects" / "abc123")
    layout.ensure()
    for name in ("src", "refs", "takes", "out", "logs"):
        assert (workdir / "projects" / "abc123" / name).is_dir()
    assert (workdir / "projects" / "abc123" / "project.json").parent.is_dir()
    with pytest.raises(store.WeightsOnDriveError):
        layout.assert_not_weights(workdir / "refs" / "s3gen_v3.pt")
    with pytest.raises(store.WeightsOnDriveError):
        layout.assert_not_weights(workdir / "refs" / "Qwen3-8B-Q4_K_M.gguf")
    layout.assert_not_weights(workdir / "refs" / "line_0000.wav")  # allowed


def test_store_refuses_model_weights_and_recovers_from_bak(workdir: Path):
    store = load("gooddub.store")
    atomic = store.AtomicJsonStore(workdir)
    with pytest.raises(store.WeightsOnDriveError):
        atomic.write("weights.safetensors", {"x": 1})
    atomic.write("project.json", {"rev": 1})
    atomic.write("project.json", {"rev": 2})
    # Corrupt the live file; the store must recover from .bak, not raise.
    (workdir / "project.json").write_text("{corrupt", encoding="utf-8")
    assert atomic.read("project.json") == {"rev": 1}


def test_resume_plan_lists_completed_pending_missing(workdir: Path):
    resume = load("gooddub.resume")
    takes = workdir / "takes"
    takes.mkdir(parents=True)
    (takes / "t0.wav").write_bytes(b"kept")
    (takes / "t1.wav").write_bytes(b"kept")
    project = {
        "lines": [
            {"id": 0, "selectedTake": "a", "takes": [{"id": "a", "file": "takes/t0.wav"}]},
            {"id": 1, "selectedTake": "b", "takes": [{"id": "b", "file": "takes/t1.wav"}]},
            {"id": 2, "selectedTake": "c", "takes": [{"id": "c", "file": "takes/t2.wav"}]},  # file lost
            {"id": 3, "selectedTake": None, "takes": []},
        ]
    }
    plan = resume.resume_plan(project, workdir)
    assert plan["completed"] == [0, 1]
    assert plan["missing"] == [2]
    assert plan["pending"] == [3]
    assert plan["linesToSynthesize"] == [2, 3]


def test_prune_orphan_takes_moves_never_deletes(workdir: Path):
    store = load("gooddub.store")
    takes = workdir / "takes"
    takes.mkdir(parents=True)
    (takes / "referenced.wav").write_bytes(b"keep")
    (takes / "orphan.wav").write_bytes(b"move")
    project = {"lines": [{"id": 0, "takes": [{"id": "a", "file": "takes/referenced.wav"}], "selectedTake": "a"}]}
    moved = store.prune_orphan_takes(project, takes, workdir / "logs" / "orphans")
    assert moved == ["orphan.wav"]
    assert (workdir / "logs" / "orphans" / "orphan.wav").read_bytes() == b"move"
    assert not (takes / "orphan.wav").exists()
    assert (takes / "referenced.wav").exists()


def test_checkpoints_accumulate_across_calls(workdir: Path):
    """Regression: checkpoints once merged against the caller's snapshot, so every write
    replaced the whole lines list with just the current line — a kill mid-run lost all
    previously checkpointed lines even though their take files were on disk."""
    store = load("gooddub.store")
    atomic = store.AtomicJsonStore(workdir)
    atomic.write("project.json", {"phases": {"synth": "todo"}})
    snapshot = {"phases": {"synth": "todo"}}  # deliberately never updated by the caller
    for line_id in range(3):
        snapshot = store.checkpoint_line(
            atomic, snapshot, {"id": line_id, "selectedTake": f"t{line_id}", "takes": []}
        )
    on_disk = atomic.read("project.json")
    assert [line["id"] for line in on_disk["lines"]] == [0, 1, 2]


# Session runner: kill mid-synth, resume, byte-identical.
class CountingTTS:
    """Transparent proxy that counts synthesis calls (the expensive heavy-model op)."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.calls = 0
        self.name = inner.name
        self.sample_rate = inner.sample_rate
        self.watermark = inner.watermark

    def load(self) -> None:
        self._inner.load()

    def synthesize(self, text, ref_path, target_lang, seed, settings):
        self.calls += 1
        return self._inner.synthesize(text, ref_path, target_lang, seed, settings)

    def supports_language(self, language: str) -> bool:
        return self._inner.supports_language(language)

    def unload(self) -> None:
        self._inner.unload()


class CountingLLM:
    def __init__(self, inner) -> None:
        self._inner = inner
        self.calls = 0
        self.name = inner.name

    def translate(self, messages, schema, seed=0):
        self.calls += 1
        return self._inner.translate(messages, schema, seed)


def _run_sessions(workdir: Path, cancel_after_line: int | None):
    regression = load("qa.golden.regression")
    bus = load("gooddub.bus")
    manifest = _manifest()

    import os

    previous = os.environ.get("GOODDUB_FAKE_NOW")
    os.environ["GOODDUB_FAKE_NOW"] = "2026-01-01T00:00:00+00:00"
    try:
        fresh_dir = workdir / "fresh"
        fresh_result = regression.run_m0_golden(fresh_dir)

        killed_dir = workdir / "killed"

        # Session 1: die mid-synth.
        from gooddub.runner import GoodDubSession, SessionConfig
        from gooddub.audio import write_wav
        from gooddub.engines.tts.fixture import FixtureTTSEngine
        from gooddub.engines.llm.fixture import FixtureLLMEngine

        root = killed_dir
        config = SessionConfig(
            project_id=str(manifest["clipId"]),
            target_lang=manifest["targetLang"],
            source_lang=manifest["sourceLang"],
            video_topic=manifest["videoTopic"],
            glossary=manifest["glossary"],
            seed=int(manifest["seed"]),
            profile="contract-smoke",
        )
        token = bus.CancellationToken()

        def kill_on_line_3(event):
            if event.stage == "synth" and event.current == 4:
                token.cancel("simulated session death after line 3")

        tts1 = CountingTTS(FixtureTTSEngine())
        llm1 = CountingLLM(FixtureLLMEngine({line["text"]: line["translation"] for line in manifest["lines"]}))
        session1 = GoodDubSession(
            root=root,
            config=config,
            engines={"asr": regression.FixtureASREngine(manifest), "llm": llm1, "tts": tts1},
            cancel=token,
            bus_hooks=[kill_on_line_3],
        )
        write_wav(regression._source_pcm(16_000, float(manifest["durationS"]), int(manifest["seed"])), root / "input.wav")
        with pytest.raises(bus.CancelledError):
            session1.run()
        killed_calls_after_kill = tts1.calls

        # Session 2: a brand-new session in the same project dir resumes to completion.
        tts2 = CountingTTS(FixtureTTSEngine())
        llm2 = CountingLLM(FixtureLLMEngine({line["text"]: line["translation"] for line in manifest["lines"]}))
        session2 = GoodDubSession(
            root=root,
            config=config,
            engines={"asr": regression.FixtureASREngine(manifest), "llm": llm2, "tts": tts2},
        )
        resumed_result = session2.run()
        resumed_calls = tts2.calls
        return {
            "fresh": fresh_result,
            "resumed": resumed_result,
            "killedCalls": killed_calls_after_kill,
            "resumedCalls": resumed_calls,
            "llmCallsOnResume": llm2.calls,
        }
    finally:
        if previous is None:
            os.environ.pop("GOODDUB_FAKE_NOW", None)
        else:
            os.environ["GOODDUB_FAKE_NOW"] = previous


def test_kill_mid_synth_resume_completes_without_resynthesizing(workdir: Path):
    results = _run_sessions(workdir, cancel_after_line=3)
    # The first session died after finishing line 3 (ids 0..3) => exactly 4 synth calls.
    assert results["killedCalls"] == 4
    # The resumed session synthesized only the 6 remaining lines.
    assert results["resumedCalls"] == 6
    # The local LLM ran once per *pending* line only — lines 0..3 (already translated and
    # checkpointed) were skipped outright, so no completed work was redone.
    assert results["llmCallsOnResume"] == 6
    assert results["resumed"]["lines"] == 10


def test_resumed_run_byte_identical_to_uninterrupted_run(workdir: Path):
    results = _run_sessions(workdir, cancel_after_line=3)
    fresh, resumed = results["fresh"], results["resumed"]
    for key in ("dubWavSha256", "srtSha256", "takesZipSha256", "projectJson"):
        assert fresh[key] == resumed[key], f"{key} differs between fresh and resumed runs"


def test_synthesis_self_heals_missing_take_file(sample_wav: Path, workdir: Path):
    synth = load("gooddub.pipeline.synth")
    fixture = load("gooddub.engines.tts.fixture")
    store = load("gooddub.store")
    cache = load("gooddub.cache")
    bus = load("gooddub.bus")
    request = synth.SynthesisRequest(
        line_id=0,
        text="नमस्ते",
        target_lang="hi",
        ref_path=sample_wav,
        seed=41231,
        settings={"engine": "fixture", "dtype": "diagnostic", "watermark": "perth"},
        profile="contract-smoke",
    )
    ctx = SimpleNamespace(
        store=store.AtomicJsonStore(workdir),
        cache=cache.StageCache(workdir / "cache"),
        bus=bus.EventBus(),
        cancel=bus.CancellationToken(),
        consent=True,
    )
    first = synth.synthesize_line(fixture.FixtureTTSEngine(), request, ctx)
    first_bytes = first.path.read_bytes()
    first.path.unlink()  # Drive file lost, cache entry still present
    second = synth.synthesize_line(fixture.FixtureTTSEngine(), request, ctx)
    assert second.path.read_bytes() == first_bytes
