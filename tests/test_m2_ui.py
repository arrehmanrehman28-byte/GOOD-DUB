"""M2 UI contracts: headless build, doctrine tabs, theme, injectable engines, no localhost."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

gradio = pytest.importorskip("gradio", reason="gradio is a pinned dependency; install constraints.txt")


def load(name: str):
    return importlib.import_module(name)


def _fixture_factories():
    from gooddub.engines.tts.fixture import FixtureTTSEngine

    class _NullASR:
        name = "fixture-asr"

        def transcribe(self, pcm, language=None):
            from gooddub.pipeline.transcribe import ASRResult

            return ASRResult(words=[], language="en", duration=pcm.duration, engine=self.name)

    class _NullLLM:
        name = "fixture-llm"

        def translate(self, messages, schema, seed=0):
            raise RuntimeError("fixture UI build must not translate")

    return {
        "asr": _NullASR,
        "llm": _NullLLM,
        "tts": FixtureTTSEngine,
    }


def test_build_app_headless_with_four_doctrine_tabs(tmp_path: Path):
    gradio_app = load("ui.gradio_app")
    demo = gradio_app.build_app(projects_root=tmp_path / "projects", engine_factories=_fixture_factories())
    labels = [
        getattr(block, "label", None)
        for block in demo.blocks.values()
        if block.__class__.__name__ in {"Tab", "TabItem"}
    ]
    for tab in ("Process", "Studio", "Export", "Settings"):
        assert tab in labels, f"missing Studio tab '{tab}' (found {labels})"


def test_theme_css_is_dark_and_loaded(tmp_path: Path):
    gradio_app = load("ui.gradio_app")
    theme = importlib.import_module("ui.theme")
    assert "background" in theme.THEME_CSS and "#0e1117" in theme.THEME_CSS
    demo = gradio_app.build_app(projects_root=tmp_path / "projects", engine_factories=_fixture_factories())
    assert theme.THEME_CSS in (demo.css or "")


def test_no_localhost_hardcoding_in_ui():
    root = Path(__file__).resolve().parents[1]
    for path in (root / "ui" / "gradio_app.py", root / "ui" / "theme.py", root / "ui" / "theme.css"):
        text = path.read_text(encoding="utf-8")
        assert "localhost" not in text and "127.0.0.1" not in text, f"{path} hardcodes a loopback host"
        assert "http://" not in text, f"{path} contains a plain-http URL"


def test_session_guard_blocks_double_run():
    session = load("ui.components.session")
    guard = session.SessionGuard()
    with guard.claim("run-1"):
        assert guard.is_running()
        with pytest.raises(session.AlreadyRunningError):
            with guard.claim("run-2"):
                pass
        assert guard.current() == "run-1"
    assert guard.is_running() is False


def test_streaming_run_reports_progress_and_qa_dashboard(tmp_path: Path):
    """The Process tab's Run handler streams stage events and ends with the QA dashboard.

    Driven with fixture engines on the 60 s golden clip — the same code path a stranger's
    one-click Run uses.
    """
    gradio_app = load("ui.gradio_app")
    regression = load("qa.golden.regression")
    from gooddub.audio import write_wav
    from gooddub.engines.llm.fixture import FixtureLLMEngine
    from gooddub.engines.tts.fixture import FixtureTTSEngine

    import json

    manifest_data = json.loads((Path(__file__).resolve().parents[1] / "qa" / "golden" / "m0" / "manifest.json").read_text(encoding="utf-8"))
    root = tmp_path / "projects" / "uistream"
    root.mkdir(parents=True)
    write_wav(regression._source_pcm(16_000, 60.0, int(manifest_data["seed"])), root / "input.wav")

    factories = {
        "asr": lambda: regression.FixtureASREngine(manifest_data),
        "llm": lambda: FixtureLLMEngine({line["text"]: line["translation"] for line in manifest_data["lines"]}),
        "tts": FixtureTTSEngine,
    }
    app = gradio_app.StudioApp(tmp_path / "projects", engine_factories=factories)
    yields = list(
        app.run_process_stream(
            root / "input.wav",
            "uistream",
            manifest_data["targetLang"],
            manifest_data["sourceLang"],
            "Autopilot (fixture)",
            True,
            manifest_data["videoTopic"],
            json.dumps(manifest_data["glossary"]),
        )
    )
    assert yields, "Run produced no progress output"
    final_log, rail, eta, dashboard = yields[-1]
    assert "Done." in final_log and "10 lines" in final_log
    assert "export ✓" in rail
    assert dashboard is not None and set(dashboard) == {"G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"}
    # The guard released after completion.
    assert app.guard.is_running() is False


def test_consent_gate_refuses_run_without_consent(tmp_path: Path):
    gradio_app = load("ui.gradio_app")
    app = gradio_app.StudioApp(tmp_path / "projects", engine_factories=_fixture_factories())
    yields = list(app.run_process_stream(None, "p", "hi", "auto", "Autopilot (fixture)", False, "", ""))
    assert "CONSENT REQUIRED" in yields[0][0]
