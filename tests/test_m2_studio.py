"""M2 contracts: Studio logic, undo history, fast-preview, one-click run, guard/heartbeat.

Written before implementation; fails against M1-only code.
"""

from __future__ import annotations

import importlib
import json
import os
import time
from pathlib import Path
import pytest


def load(name: str):
    return importlib.import_module(name)


MANIFEST = None


def _manifest():
    global MANIFEST
    if MANIFEST is None:
        MANIFEST = json.loads(
            (Path(__file__).resolve().parents[1] / "qa" / "golden" / "m0" / "manifest.json").read_text(encoding="utf-8")
        )
    return MANIFEST


def _golden_project(workdir: Path) -> dict:
    regression = load("qa.golden.regression")
    result = regression.run_m0_golden(workdir / "golden")
    return json.loads((workdir / "golden" / "project.json").read_text(encoding="utf-8")), result


# Undo/redo history.
def test_history_undo_redo_caps_at_50():
    history = load("gooddub.history")
    manager = history.UndoManager(max_states=50)
    for i in range(60):
        manager.push({"state": i})
    assert manager.size() == 50
    assert manager.current()["state"] == 59
    for _ in range(49):
        manager.undo()
    assert manager.current()["state"] == 10
    assert manager.can_undo() is False
    with pytest.raises(history.NothingToUndoError):
        manager.undo()
    assert manager.can_redo() is True
    state = manager.redo()
    assert state["state"] == 11
    # Pushing after undo truncates the redo tail.
    manager.push({"state": 100})
    with pytest.raises(history.NothingToRedoError):
        manager.redo()


# Studio line actions.
def test_studio_edit_translation_updates_line_and_marks_status(workdir: Path):
    project, _ = _golden_project(workdir)
    studio = load("gooddub.studio")
    updated = studio.edit_translation(project, 2, "नई बात।")
    line = next(item for item in updated["lines"] if item["id"] == 2)
    assert line["translation"] == "नई बात।"
    assert line["status"] == "edited"
    assert "back-check failed" not in line["flags"]
    with pytest.raises(ValueError):
        studio.edit_translation(project, 99, "x")


def test_studio_apply_shorter_uses_precomputed_suggestion(workdir: Path):
    project, _ = _golden_project(workdir)
    studio = load("gooddub.studio")
    project = studio.edit_translation(project, 1, "x")
    project = studio.apply_shorter(project, 1)
    line = next(item for item in project["lines"] if item["id"] == 1)
    assert line["translation"] == line["shortSuggestion"]
    assert line["status"] == "edited"


def test_studio_split_and_merge_lines(workdir: Path):
    project, _ = _golden_project(workdir)
    studio = load("gooddub.studio")
    before = len(project["lines"])
    original = next(item for item in project["lines"] if item["id"] == 0)
    original_end = original["end"]
    split = studio.split_line(project, 0, fraction=0.5)
    assert len(split["lines"]) == before + 1
    first = next(item for item in split["lines"] if item["id"] == 0)
    new = next(item for item in split["lines"] if item["id"] == 10)
    # The split snaps to the nearest word boundary (never mid-word): the two halves share
    # the boundary point, so the new line starts exactly where the first half now ends.
    midpoint = (first["start"] + first["end"]) / 2
    half = (first["end"] - first["start"]) / 2
    assert first["start"] < new["start"] <= first["end"]
    assert new["start"] == pytest.approx(midpoint, abs=half)
    assert new["takes"] == [] and new["selectedTake"] is None
    assert "split" in new["flags"] or new["status"] in {"todo", "edited"}
    merged = studio.merge_lines(split, 0, 10)
    assert len(merged["lines"]) == before
    back = next(item for item in merged["lines"] if item["id"] == 0)
    assert back["start"] == pytest.approx(original["start"], abs=0.2)
    assert back["end"] == pytest.approx(original_end, abs=0.2)


def test_studio_nudge_gain_offset_note_approve_lock(workdir: Path):
    project, _ = _golden_project(workdir)
    studio = load("gooddub.studio")
    updated = studio.nudge_start(project, 3, ms=250)
    line = next(item for item in updated["lines"] if item["id"] == 3)
    assert line["offsetMs"] == 250
    updated = studio.set_gain(updated, 3, db=-2.5)
    updated = studio.set_offset(updated, 3, ms=-500)
    updated = studio.set_note(updated, 3, note="sounds rushed")
    updated = studio.set_emotion(updated, 3, emotion="excited", exaggeration=0.7)
    line = next(item for item in updated["lines"] if item["id"] == 3)
    assert line["gainDb"] == -2.5 and line["offsetMs"] == -500
    assert line["note"] == "sounds rushed"
    assert line["emotion"] == "excited" and line["exaggeration"] == 0.7
    updated = studio.approve_lock(updated, 3)
    line = next(item for item in updated["lines"] if item["id"] == 3)
    assert line["approved"] is True and line["locked"] is True
    updated = studio.unlock(updated, 3)
    line = next(item for item in updated["lines"] if item["id"] == 3)
    assert line["locked"] is False


def test_studio_paginated_cards_15_per_page(workdir: Path):
    project, _ = _golden_project(workdir)
    components = importlib.import_module("ui.components.line_cards")
    page0 = components.render_page(project, page=0, filter_mode="all")
    assert len(page0) == 10  # fewer than 15 lines -> single page
    page1 = components.render_page(project, page=1, filter_mode="all")
    assert page1 == []
    flagged_project = dict(project)
    flagged_project["lines"] = [dict(line, flags=["+0.9s long"]) for line in project["lines"]]
    flagged = components.render_page(flagged_project, page=0, filter_mode="flagged")
    assert len(flagged) == 10


# Fixers: every flag maps to an action; pure fixers apply, synthesis fixers queue.
def test_every_flag_has_fixer_and_fixers_apply(workdir: Path):
    fit = load("gooddub.pipeline.fit")
    studio = load("gooddub.studio")
    for flag in fit.FIXERS:
        assert flag in studio.FIXER_ACTIONS, f"flag '{flag}' has no Studio fixer"
    project, _ = _golden_project(workdir)
    flagged = dict(project)
    line = dict(project["lines"][4], flags=["+0.9s long", "low similarity", "back-check failed"])
    flagged["lines"] = [line if item["id"] == 4 else item for item in project["lines"]]
    result = studio.run_fixer(flagged, 4, "+0.9s long")
    updated_project, action = result
    assert action in {"apply_shorter+fit", "queued_regenerate", "regenerate", "apply_shorter"}
    updated_project, action2 = studio.run_fixer(updated_project, 4, "back-check failed")
    assert action2 in {"retry_new_seed", "queued_regenerate"}
    updated_line = next(item for item in updated_project["lines"] if item["id"] == 4)
    assert updated_line["flags"] == ["low similarity"]


# Regenerate: exactly one TTS call, only that line.
def test_regenerate_synthesizes_only_that_line(workdir: Path):
    project_path = workdir / "golden"
    regression = load("qa.golden.regression")
    regression.run_m0_golden(project_path)
    studio = load("gooddub.studio")
    fixture = load("gooddub.engines.tts.fixture")
    from test_m1_resume import CountingTTS

    counting = CountingTTS(fixture.FixtureTTSEngine())
    updated_line = studio.regenerate_line(
        root=project_path,
        engines={"tts": counting},
        line_id=5,
        seed_base=41231,
        profile="contract-smoke",
        target_lang="hi",
    )
    assert counting.calls == 1
    disk = json.loads((project_path / "project.json").read_text(encoding="utf-8"))
    line = next(item for item in disk["lines"] if item["id"] == 5)
    assert line is not updated_line  # returns the new line dict
    assert len(line["takes"]) == 2
    assert line["selectedTake"] == line["takes"][-1]["id"]
    others = [item for item in disk["lines"] if item["id"] != 5]
    assert all(len(item["takes"]) == 1 for item in others)


# Fast preview.
def test_fast_preview_synthesizes_only_sample_lines(workdir: Path):
    regression = load("qa.golden.regression")
    preview = load("gooddub.preview")
    manifest = _manifest()
    from gooddub.audio import write_wav
    from gooddub.engines.tts.fixture import FixtureTTSEngine
    from gooddub.engines.llm.fixture import FixtureLLMEngine
    from gooddub.runner import SessionConfig
    from test_m1_resume import CountingTTS

    counting = CountingTTS(FixtureTTSEngine())
    config = SessionConfig(
        project_id=str(manifest["clipId"]),
        target_lang=manifest["targetLang"],
        source_lang=manifest["sourceLang"],
        video_topic=manifest["videoTopic"],
        glossary=manifest["glossary"],
        seed=int(manifest["seed"]),
        profile="fast-preview",
        preview_lines=5,
    )
    write_wav(regression._source_pcm(16_000, float(manifest["durationS"]), int(manifest["seed"])), workdir / "input.wav")
    result = preview.run_preview(
        root=workdir,
        config=config,
        engines={
            "asr": regression.FixtureASREngine(manifest),
            "llm": FixtureLLMEngine({line["text"]: line["translation"] for line in manifest["lines"]}),
            "tts": counting,
        },
    )
    assert counting.calls == 5
    assert result["lines"] == 5
    assert result["preview"] is True and result["previewLines"] == 5
    srt = (workdir / "out" / "dub.srt").read_text(encoding="utf-8")
    assert "fast-preview" in srt


# One-click 5-minute run.
def test_five_minute_clip_one_click_end_to_end(workdir: Path):
    regression = load("qa.golden.regression")
    runner = load("gooddub.runner")
    from gooddub.audio import read_wav, write_wav
    from gooddub.engines.tts.fixture import FixtureTTSEngine
    from gooddub.engines.llm.fixture import FixtureLLMEngine

    manifest = _manifest()
    write_wav(regression._source_pcm(16_000, 300.0, int(manifest["seed"])), workdir / "input.wav")
    config = runner.SessionConfig(
        project_id="five-min",
        target_lang=manifest["targetLang"],
        source_lang=manifest["sourceLang"],
        video_topic=manifest["videoTopic"],
        glossary=manifest["glossary"],
        seed=int(manifest["seed"]),
        profile="contract-smoke",
    )
    session = runner.GoodDubSession(
        root=workdir,
        config=config,
        engines={
            "asr": regression.FixtureASREngine(manifest),
            "llm": FixtureLLMEngine({line["text"]: line["translation"] for line in manifest["lines"]}),
            "tts": FixtureTTSEngine(),
        },
    )
    result = session.run()
    assert result["lines"] == 10
    dub = read_wav(workdir / "out" / "dub.wav")
    assert dub.duration == pytest.approx(300.0, abs=0.5)
    card = (workdir / "out" / "qa_report.md").read_text(encoding="utf-8")
    assert "GoodDub QA report card" in card and "G8" in card


# Session guard + heartbeat + ETA.
def test_session_guard_blocks_double_run():
    ui_guard = importlib.import_module("ui.components.session")
    guard = ui_guard.SessionGuard()
    with guard.claim("run-1"):
        assert guard.is_running()
        with pytest.raises(ui_guard.AlreadyRunningError):
            with guard.claim("run-2"):
                pass
    assert guard.is_running() is False
    with guard.claim("run-3"):
        assert guard.current() == "run-3"


def test_heartbeat_writes_progress_file(workdir: Path):
    heartbeat = load("gooddub.heartbeat")
    heart = heartbeat.Heartbeat(workdir / "logs" / "heartbeat.json", interval_s=0.05, state_fn=lambda: {"phase": "synth", "line": 3})
    heart.start()
    time.sleep(0.25)
    heart.stop()
    data = json.loads((workdir / "logs" / "heartbeat.json").read_text(encoding="utf-8"))
    assert data["phase"] == "synth" and data["line"] == 3
    assert data["pid"] == os.getpid()
    assert "ts" in data


def test_eta_estimator_from_events():
    bus = load("gooddub.bus")
    progress = load("gooddub.progress")
    event_bus = bus.EventBus()
    for i in range(1, 5):
        event_bus.emit("synth", i, 10, f"line {i}")
    events = event_bus.events
    t0, t3 = events[0].timestamp, events[3].timestamp
    assert t3 > t0
    eta = progress.estimate_eta(events, total=10)
    assert 0 < eta < float("inf")
    assert progress.estimate_eta([], total=10) is None
    # A finished stage reports zero remaining time.
    done_bus = bus.EventBus()
    for i in range(1, 5):
        done_bus.emit("synth", i, 4, f"line {i}")
    assert progress.estimate_eta(done_bus.events, total=4) == 0.0


def test_export_settings_presets():
    studio = load("gooddub.studio")
    s16 = studio.export_settings(mix_mode="dubOnly", loudness="-16LUFS")
    assert s16.target_lufs == -16.0 and s16.true_peak_dbfs == -1.0
    s14 = studio.export_settings(mix_mode="replace", loudness="-14LUFS")
    assert s14.target_lufs == -14.0
    s18 = studio.export_settings(mix_mode="studioBed", loudness="-18LUFS")
    assert s18.target_lufs == -18.0
    with pytest.raises(ValueError):
        studio.export_settings(mix_mode="dubOnly", loudness="-99LUFS")
