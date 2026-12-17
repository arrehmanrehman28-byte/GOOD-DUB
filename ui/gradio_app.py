"""GoodDub Studio — Gradio 5 dark UI over the M1 session engine.

Tabs: Process, Studio, Export, Settings. Every action maps to a pure transform in
gooddub.studio + gooddub.history, or to a single-line engine call — the whole pipeline is
never re-run for a one-line edit. Engines are injected via factories so the app is
headless-testable and the same code runs on CPU fixtures and the Colab T4.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import gradio as gr

from gooddub.bus import CancelledError, CancellationToken, EventBus
from gooddub.heartbeat import Heartbeat
from gooddub.history import NothingToRedoError, NothingToUndoError, UndoManager
from gooddub.pipeline.export import export_bundle
from gooddub.pipeline.fit import fit_take
from gooddub.pipeline.mix import mix_timeline
from gooddub.pipeline.qa import human_spotcheck
from gooddub.runner import GoodDubSession, SessionConfig
from gooddub.studio import (
    StudioError,
    export_settings,
    load_project,
    run_fixer,
    save_project,
)
from ui.components.session import AlreadyRunningError, SessionGuard
from ui.theme import THEME_CSS

PHASES = ("ingest", "transcribe", "translate", "synth", "fit", "mix", "export")

EMOTIONS = ("neutral", "happy", "sad", "angry", "excited", "whisper", "serious")


def default_engine_factories(profile: str = "real-t4") -> dict[str, Callable[[], Any]]:
    """Lazily import real engines — importing torch/chatterbox at UI load would be a crime."""

    def asr() -> Any:
        from gooddub.engines.asr.faster_whisper import FasterWhisperEngine

        return FasterWhisperEngine()

    def llm() -> Any:
        import os

        from gooddub.engines.llm.llamacpp import LlamaCppEngine

        gguf = os.environ.get("GOODDUB_QWEN_GGUF", "")
        if not gguf:
            raise RuntimeError("set GOODDUB_QWEN_GGUF to the pinned Qwen3-8B-Q4_K_M.gguf path")
        return LlamaCppEngine(gguf)

    def tts() -> Any:
        from gooddub.engines.tts.chatterbox import ChatterboxV3Engine

        return ChatterboxV3Engine(device="cuda")

    return {"asr": asr, "llm": llm, "tts": tts}


def stage_rail(project: dict[str, Any] | None) -> str:
    if not project:
        return "| ".join(f"~~{name}~~" for name in PHASES)
    phases = project.get("phases", {})
    parts = []
    for name in PHASES:
        status = str(phases.get(name, "todo"))
        if status == "done":
            parts.append(f'<span class="stage-done">{name} ✓</span>')
        elif status.startswith("line"):
            parts.append(f'<span class="stage-active">{name} ({status})</span>')
        else:
            parts.append(f'<span class="stage-todo">{name}</span>')
    return " | ".join(parts)


class StudioApp:
    def __init__(
        self,
        projects_root: str | Path,
        engine_factories: dict[str, Callable[[], Any]] | None = None,
        seed_base: int = 41231,
    ) -> None:
        self.projects_root = Path(projects_root)
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self.factories = engine_factories or default_engine_factories()
        self.guard = SessionGuard()
        self.history = UndoManager(max_states=50)
        self.cancel = CancellationToken()
        self.seed_base = seed_base
        self.last_project_dir: Path | None = None

    # --- Process --------------------------------------------------------------------------

    def _build_session(self, input_path: Path, project_dir: Path, config_kwargs: dict[str, Any]) -> GoodDubSession:
        config = SessionConfig(
            project_id=project_dir.name,
            target_lang=config_kwargs["target_lang"],
            source_lang=config_kwargs.get("source_lang") or "auto",
            video_topic=config_kwargs.get("video_topic", ""),
            glossary=config_kwargs.get("glossary", []),
            seed=self.seed_base,
            profile=config_kwargs.get("profile", "real-t4"),
            preview_lines=config_kwargs.get("preview_lines"),
            source_path=input_path,
        )
        engines = {
            name: factory()
            for name, factory in self.factories.items()
        }
        return GoodDubSession(
            root=project_dir,
            config=config,
            engines=engines,
            cancel=self.cancel,
            bus=EventBus(),
        )

    def run_process_stream(
        self,
        input_file: Any,
        project_dir: str,
        target_lang: str,
        source_lang: str,
        mode: str,
        consent: bool,
        video_topic: str,
        glossary_json: str,
    ) -> Iterator[tuple[str, str, str, dict[str, Any] | None]]:
        """Live stage rail + run log + ETA. 'Fast preview' synthesizes only the first 10 lines."""
        if not consent:
            yield "CONSENT REQUIRED: tick the consent box (you own or have rights to clone this audio).", stage_rail(None), "", None
            return
        if input_file is None:
            yield "Drop a media file first.", stage_rail(None), "", None
            return
        src = Path(str(input_file)) if not isinstance(input_file, str) else Path(input_file)
        root = self.projects_root / Path(project_dir).name if project_dir else self.projects_root / "session"
        root.mkdir(parents=True, exist_ok=True)
        try:
            glossary = json.loads(glossary_json) if glossary_json.strip() else []
        except json.JSONDecodeError as exc:
            yield f"Glossary JSON invalid: {exc}", stage_rail(None), "", None
            return
        session_id = f"run-{src.stem}-{threading.get_ident()}"
        events: list[Any] = []
        event_bus = EventBus()
        event_bus.subscribe(lambda event: events.append(event))

        session = self._build_session(src, root, {
            "target_lang": target_lang,
            "source_lang": None if source_lang in {"auto", "", None} else source_lang,
            "video_topic": video_topic,
            "glossary": glossary,
            "profile": "fast-preview" if mode == "Fast preview" else ("contract-smoke" if mode == "Autopilot (fixture)" else "real-t4"),
            "preview_lines": 10 if mode == "Fast preview" else None,
        })
        session.bus = event_bus
        log: list[str] = []
        outcome: dict[str, Any] | None = None
        error: str | None = None

        def worker() -> None:
            nonlocal outcome, error
            try:
                with self.guard.claim(session_id):
                    heart = Heartbeat(root / "logs" / "heartbeat.json", interval_s=5.0, state_fn=lambda: {"phase": "session", "project": root.name})
                    heart.start()
                    try:
                        outcome = session.run()
                    finally:
                        heart.stop()
            except AlreadyRunningError as exc:
                error = f"BUSY: {exc}"
            except CancelledError as exc:
                error = f"CANCELLED: {exc}"
            except Exception as exc:  # surfaced in the run log, never swallowed
                error = f"{type(exc).__name__}: {exc}"

        self.cancel = CancellationToken()
        session.cancel = self.cancel
        thread = threading.Thread(target=worker, daemon=True, name="gooddub-session")
        thread.start()
        try:
            yield from self._stream_until_done(thread, events, root, log)
        finally:
            thread.join(timeout=60.0)  # guard release happens inside the worker's claim exit
        if error is not None:
            yield f"RUN FAILED — {error}", stage_rail(load_project(root) if (root / "project.json").exists() else None), "", None
            return
        project = load_project(root)
        report = project.get("qa", {})
        self.history.push(project)
        self.last_project_dir = root
        yield f"Done. {outcome['lines']} lines. Artifacts in {root / 'out'}", stage_rail(project), "ETA: 0s", report


    def _stream_until_done(self, thread: threading.Thread, events: list[Any], root: Path, log: list[str]) -> Iterator[tuple[str, str, str, None]]:
        while thread.is_alive():
            project = load_project(root) if (root / "project.json").exists() else None
            eta = _eta_line(events, len(project.get("lines", [])) if project else 0)
            log.append(f"events: {len(events)}; ETA {eta if eta is not None else 'measuring…'}")
            yield "\n".join(log[-12:]), stage_rail(project), (f"ETA: {eta:.0f}s" if eta is not None else "ETA: measuring…"), None
            thread.join(timeout=1.0)

    def cancel_run(self) -> str:
        self.cancel.cancel("user requested")
        return "Cancellation requested; the session will stop at the next line boundary and stay resumable."

    # --- Studio ---------------------------------------------------------------------------

    def _push(self, root: Path, project: dict[str, Any]) -> None:
        save_project(root, project)
        self.history.push(project)

    def studio_load(self, project_dir: str, line_id: int) -> tuple:
        root = self.projects_root / Path(project_dir).name
        project = load_project(root)
        self.history.push(project)
        line = next(item for item in project["lines"] if int(item["id"]) == int(line_id))
        take_path = None
        if line.get("selectedTake"):
            take_path = str(root / next(t for t in line["takes"] if str(t["id"]) == str(line["selectedTake"]))["file"])
        ref_path = str(root / "refs" / f"line_{int(line_id):04d}.wav")
        fixer_choices = [flag for flag in line.get("flags", [])]
        return (
            line.get("text", ""),
            line.get("translation", ""),
            line.get("shortSuggestion", ""),
            ", ".join(line.get("flags", [])) or "—",
            line.get("emotion", "neutral"),
            float(line.get("exaggeration", 0.5)),
            float(line.get("gainDb", 0.0)),
            int(line.get("offsetMs", 0)),
            line.get("note", ""),
            take_path,
            ref_path if Path(ref_path).exists() else None,
            gr.update(choices=fixer_choices, value=fixer_choices[0] if fixer_choices else None),
        )

    def studio_action(self, project_dir: str, line_id: int, action: str, value: float | str | None = None) -> str:
        root = self.projects_root / Path(project_dir).name
        project = load_project(root)
        from gooddub import studio as s

        fn = {
            "apply_shorter": lambda: s.apply_shorter(project, line_id),
            "nudge+150ms": lambda: s.nudge_start(project, line_id, 150),
            "nudge-150ms": lambda: s.nudge_start(project, line_id, -150),
            "approve&lock": lambda: s.approve_lock(project, line_id),
            "unlock": lambda: s.unlock(project, line_id),
            "split": lambda: s.split_line(project, line_id),
            "approve": lambda: s.approve_lock(project, line_id),
        }.get(action)
        if fn is None:
            return f"unknown action {action}"
        try:
            updated = fn()
        except (StudioError, ValueError) as exc:
            return f"FIXER REFUSED: {exc}"
        self._push(root, updated)
        return f"{action} applied to line {line_id} (undo available)"

    def studio_edit(self, project_dir: str, line_id: int, field: str, value: Any) -> str:
        root = self.projects_root / Path(project_dir).name
        project = load_project(root)
        from gooddub import studio as s

        mapping = {
            "translation": lambda: s.edit_translation(project, line_id, str(value)),
            "note": lambda: s.set_note(project, line_id, str(value)),
            "gain": lambda: s.set_gain(project, line_id, float(value)),
            "offset": lambda: s.set_offset(project, line_id, int(value)),
            "emotion": lambda: s.set_emotion(project, line_id, str(value), 0.5),
            "tempo": lambda: s.set_tempo_bias(project, line_id, float(value)),
        }
        try:
            updated = mapping[field]()
        except (KeyError, ValueError) as exc:
            return f"edit refused: {exc}"
        self._push(root, updated)
        return f"line {line_id}.{field} saved"

    def studio_fixer(self, project_dir: str, line_id: int, flag: str) -> str:
        root = self.projects_root / Path(project_dir).name
        project = load_project(root)
        updated, action = run_fixer(project, line_id, flag)
        self._push(root, updated)
        if action == "queued_regenerate":
            line = self.regenerate(root, line_id)
            return f"fixer '{flag}' queued + regenerated line {line_id} (take {line.get('selectedTake')})"
        return f"fixer '{flag}' applied ({action}) on line {line_id}"

    def studio_apply_shorter(self, project_dir: str, line_id: int) -> str:
        return self.studio_action(project_dir, line_id, "apply_shorter")

    def regenerate(self, root: Path, line_id: int) -> dict[str, Any]:
        engines = {name: factory() for name, factory in self.factories.items()}
        from gooddub import studio as s

        return s.regenerate_line(
            root=root,
            engines={"tts": engines["tts"]},
            line_id=line_id,
            seed_base=self.seed_base,
            profile="contract-smoke" if self.factories is not default_engine_factories() else "real-t4",
        )

    def studio_merge(self, project_dir: str, line_id: int, other_id: int) -> str:
        root = self.projects_root / Path(project_dir).name
        project = load_project(root)
        from gooddub import studio as s

        try:
            updated = s.merge_lines(project, int(line_id), int(other_id))
        except (StudioError, ValueError) as exc:
            return f"MERGE REFUSED: {exc}"
        self._push(root, updated)
        return f"lines {line_id} and {other_id} merged (takes dropped; regenerate to re-synthesize)"

    def studio_regenerate(self, project_dir: str, line_id: int, use_shorter: bool) -> tuple[str, Any]:
        root = self.projects_root / Path(project_dir).name
        try:
            line = self.regenerate(root, line_id)
        except StudioError as exc:
            return f"REGENERATE REFUSED: {exc}", None
        project = load_project(root)
        self.history.push(project)
        take_file = next(t for t in line["takes"] if str(t["id"]) == str(line["selectedTake"]))["file"]
        return f"line {line_id} regenerated: take {line['selectedTake']} (1 line re-synthesized)", str(root / take_file)

    def undo(self, project_dir: str) -> str:
        root = self.projects_root / Path(project_dir).name
        try:
            project = self.history.undo()
        except NothingToUndoError as exc:
            return f"undo: {exc}"
        save_project(root, project)
        return "undo applied"

    def redo(self, project_dir: str) -> str:
        root = self.projects_root / Path(project_dir).name
        try:
            project = self.history.redo()
        except NothingToRedoError as exc:
            return f"redo: {exc}"
        save_project(root, project)
        return "redo applied"

    # --- Export ---------------------------------------------------------------------------

    def export_deliverables(self, project_dir: str, mix_mode: str, loudness: str) -> tuple[str, Any, Any, str]:
        root = self.projects_root / Path(project_dir).name
        project = load_project(root)
        settings = export_settings(mix_mode=mix_mode, loudness=loudness)
        parts = []
        take_paths = []
        for line in project.get("lines", []):
            if not line.get("selectedTake"):
                continue
            take_file = next(t for t in line["takes"] if str(t["id"]) == str(line["selectedTake"]))["file"]
            take_pcm = _read_wav(root / take_file)
            fitted = fit_take(take_pcm, float(line.get("slot", take_pcm.duration)))
            parts.append((float(line["start"]), fitted.pcm))
            take_paths.append(root / take_file)
        duration = max((float(line.get("end", 0.0)) for line in project.get("lines", [])), default=0.0)
        mix_result = mix_timeline(
            parts,
            duration=max(duration, 0.001),
            bed_pcm=None,
            settings=settings,
            music_detected=bool(project.get("source", {}).get("musicDetected", False)),
            demucs_available=False,
        )
        from qa.gates import compute_gates

        report = compute_gates(project.get("lines", []), mix_result.metrics.to_dict(), spotcheck=human_spotcheck(project.get("lines", []), count=5))
        bundle = export_bundle(
            project=project,
            lines=project.get("lines", []),
            takes=take_paths,
            final_pcm=mix_result.pcm,
            target_lang=project.get("target", {}).get("lang", "hi"),
            report=report,
            out_dir=root / "out",
            profile=project.get("lines", [{}])[0].get("profile", "real-t4") if project.get("lines") else "real-t4",
        )
        from qa.report import render_report_card

        card = render_report_card(report)
        return f"Exported to {bundle.out_dir}", str(bundle.wav), str(bundle.srt), card


def _read_wav(path: Path):
    from gooddub.audio import read_wav

    return read_wav(path)


def _eta_line(events: list[Any], total: int) -> float | None:
    from gooddub.progress import estimate_eta

    if total <= 0:
        return None
    return estimate_eta(events, total=total)


def build_app(
    projects_root: str | Path = "/content/drive/MyDrive/GoodDub/projects",
    engine_factories: dict[str, Callable[[], Any]] | None = None,
) -> gr.Blocks:
    app_state = StudioApp(projects_root, engine_factories)

    with gr.Blocks(css=THEME_CSS, title="GoodDub Studio") as demo:
        gr.Markdown("# GoodDub Studio — $0 local AI dubbing", elem_classes=["gd-title"])
        with gr.Tabs():
            # ---- Process ----
            with gr.Tab("Process"):
                with gr.Row():
                    input_file = gr.File(label="Drop video/audio (≤10 min)")
                    project_dir = gr.Textbox(label="Project name (stored under projects/)", value="session")
                with gr.Row():
                    source_lang = gr.Dropdown(choices=["auto", "en", "hi", "ur", "ar", "fr", "de", "es", "pt", "ru", "ja", "ko", "zh"], value="auto", label="Source language")
                    target_lang = gr.Dropdown(choices=["en", "hi", "ur", "ar", "fr", "de", "es", "pt", "ru", "ja", "ko", "zh"], value="hi", label="Target language")
                    mode = gr.Radio(choices=["Autopilot", "Quality", "Fast preview", "Autopilot (fixture)"], value="Autopilot", label="Mode")
                topic = gr.Textbox(label="Video topic (translation context)", value="")
                glossary = gr.Textbox(label='Glossary JSON (terms to keep, e.g. [{"term":"GoodDub","keep":true}])', value="")
                consent = gr.Checkbox(label="I own or have the rights to clone the voice in this file", value=False)
                with gr.Row():
                    run_btn = gr.Button("Run", variant="primary")
                    cancel_btn = gr.Button("Cancel / resume later")
                rail = gr.Markdown(stage_rail(None), elem_classes=["gd-stage-rail"], label="Stage rail")
                eta = gr.Markdown("ETA: —")
                run_log = gr.Textbox(label="Run log", lines=8)
                qa_dashboard = gr.JSON(label="QA dashboard (G1–G8)")

                run_btn.click(
                    app_state.run_process_stream,
                    inputs=[input_file, project_dir, target_lang, source_lang, mode, consent, topic, glossary],
                    outputs=[run_log, rail, eta, qa_dashboard],
                )
                cancel_btn.click(app_state.cancel_run, inputs=None, outputs=[eta])

            # ---- Studio ----
            with gr.Tab("Studio"):
                with gr.Row():
                    studio_project = gr.Textbox(label="Project name", value="session")
                    line_id = gr.Number(label="Line id", precision=0, value=0)
                    load_btn = gr.Button("Load line")
                flags_md = gr.Markdown("Flags: —", elem_classes=["gd-flag"])
                with gr.Row():
                    src_box = gr.Textbox(label="Source text", lines=2)
                    dub_box = gr.Textbox(label="Dub text (editable)", lines=2)
                    shorter_box = gr.Textbox(label="AI shorter suggestion", lines=2)
                apply_shorter_btn = gr.Button("Apply shorter suggestion")
                with gr.Row():
                    fixer_dd = gr.Dropdown(label="QA flag → one-click fixer", choices=[])
                    fixer_btn = gr.Button("Run fixer")
                with gr.Row():
                    orig_audio = gr.Audio(label="Original ref", interactive=False)
                    dub_audio = gr.Audio(label="Selected dub take", interactive=False)
                with gr.Row():
                    emotion_dd = gr.Dropdown(choices=list(EMOTIONS), value="neutral", label="Emotion")
                    exaggeration = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Exaggeration")
                    tempo_bias = gr.Slider(0.9, 1.35, value=1.0, step=0.01, label="Tempo bias")
                with gr.Row():
                    gain = gr.Slider(-12, 12, value=0.0, step=0.5, label="Gain dB")
                    offset = gr.Number(label="Offset ms", value=0)
                    nudge_plus = gr.Button("+150 ms")
                    nudge_minus = gr.Button("−150 ms")
                notes = gr.Textbox(label="Notes")
                with gr.Row():
                    regen_btn = gr.Button("Regenerate (this line only)")
                    use_shorter_cb = gr.Checkbox(label="Use shorter suggestion when regenerating", value=False)
                    approve_btn = gr.Button("Approve & lock")
                    split_btn = gr.Button("Split")
                    merge_btn = gr.Button("Merge with…")
                    merge_id = gr.Number(label="…line id", precision=0, value=0, visible=True)
                with gr.Row():
                    undo_btn = gr.Button("↩ Undo (50 states)")
                    redo_btn = gr.Button("↪ Redo")
                status = gr.Markdown("Ready.")

                load_btn.click(
                    app_state.studio_load,
                    inputs=[studio_project, line_id],
                    outputs=[src_box, dub_box, shorter_box, flags_md, emotion_dd, exaggeration, gain, offset, notes, dub_audio, orig_audio, fixer_dd],
                )
                dub_box.blur(lambda p, i, v: app_state.studio_edit(p, i, "translation", v), inputs=[studio_project, line_id, dub_box], outputs=[status])
                notes.blur(lambda p, i, v: app_state.studio_edit(p, i, "note", v), inputs=[studio_project, line_id, notes], outputs=[status])
                gain.release(lambda p, i, v: app_state.studio_edit(p, i, "gain", v), inputs=[studio_project, line_id, gain], outputs=[status])
                offset.submit(lambda p, i, v: app_state.studio_edit(p, i, "offset", v), inputs=[studio_project, line_id, offset], outputs=[status])
                apply_shorter_btn.click(app_state.studio_apply_shorter, inputs=[studio_project, line_id], outputs=[status])
                fixer_btn.click(app_state.studio_fixer, inputs=[studio_project, line_id, fixer_dd], outputs=[status])
                emotion_dd.change(lambda p, i, v: app_state.studio_edit(p, i, "emotion", v), inputs=[studio_project, line_id, emotion_dd], outputs=[status])
                nudge_plus.click(lambda p, i: app_state.studio_action(p, i, "nudge+150ms"), inputs=[studio_project, line_id], outputs=[status])
                nudge_minus.click(lambda p, i: app_state.studio_action(p, i, "nudge-150ms"), inputs=[studio_project, line_id], outputs=[status])
                approve_btn.click(lambda p, i: app_state.studio_action(p, i, "approve&lock"), inputs=[studio_project, line_id], outputs=[status])
                split_btn.click(lambda p, i: app_state.studio_action(p, i, "split"), inputs=[studio_project, line_id], outputs=[status])
                tempo_bias.release(lambda p, i, v: app_state.studio_edit(p, i, "tempo", v), inputs=[studio_project, line_id, tempo_bias], outputs=[status])
                merge_btn.click(app_state.studio_merge, inputs=[studio_project, line_id, merge_id], outputs=[status])
                regen_btn.click(app_state.studio_regenerate, inputs=[studio_project, line_id, use_shorter_cb], outputs=[status, dub_audio])
                undo_btn.click(app_state.undo, inputs=[studio_project], outputs=[status])
                redo_btn.click(app_state.redo, inputs=[studio_project], outputs=[status])

            # ---- Export ----
            with gr.Tab("Export"):
                with gr.Row():
                    export_project = gr.Textbox(label="Project name", value="session")
                    mix_mode = gr.Radio(choices=["studioBed", "replace", "dubOnly"], value="studioBed", label="Mix mode")
                    loudness = gr.Radio(choices=["-16LUFS", "-14LUFS", "-18LUFS"], value="-16LUFS", label="Loudness preset")
                export_btn = gr.Button("Export deliverables", variant="primary")
                export_status = gr.Markdown("")
                with gr.Row():
                    out_wav = gr.File(label="dub.wav (stem)")
                    out_srt = gr.File(label="dub.srt (AI-dubbed label)")
                qa_card = gr.Markdown("QA report card appears here.")

                export_btn.click(
                    app_state.export_deliverables,
                    inputs=[export_project, mix_mode, loudness],
                    outputs=[export_status, out_wav, out_srt, qa_card],
                )

            # ---- Settings ----
            with gr.Tab("Settings"):
                gr.Markdown(
                    "### Engines\n"
                    "- TTS: Chatterbox Multilingual V3 (fp16, T4) — default\n"
                    "- Translator: local Qwen3-8B Q4_K_M via llama.cpp — default; an OpenAI-compatible "
                    "accelerant is optional and OFF (set GOODDUB_ACCELERANT_KEY to enable; never required)\n"
                    "- ASR: faster-whisper large-v3-turbo int8\n"
                    "- Fallback TTS: Qwen3-TTS 0.6B (Apache-2.0) for ja/zh/ko/ru/pt/es/it front ends\n"
                )
                settings_glossary = gr.Textbox(label="Default glossary (JSON)", value="")
                settings_topic = gr.Textbox(label="Default video topic", value="")
                takes = gr.Slider(1, 3, value=1, step=1, label="Takes per flagged line")
                max_tempo = gr.Slider(1.0, 1.35, value=1.35, step=0.01, label="Max tempo")
                demucs = gr.Radio(choices=["auto", "on", "off"], value="auto", label="Demucs music bed (transient/off by default)")
                voice_memory = gr.Checkbox(label="Voice Memory (optional, off by default)", value=False)
                consent_check = gr.Checkbox(label="Per-project consent recorded", value=False)
                gr.Markdown(
                    "### Keyboard map\n"
                    "| Key | Action |\n| --- | --- |\n"
                    "| `J` / `K` | prev / next flagged line |\n"
                    "| `A` | approve & lock |\n"
                    "| `R` | regenerate line |\n"
                    "| `F` | fit to slot |\n"
                    "| `Ctrl+Z` / `Ctrl+Shift+Z` | undo / redo |"
                )
                save_settings = gr.Button("Save settings into project")

                def save_settings_fn(p, g, t, tk, mt, dm, vm, cc):
                    root = app_state.projects_root / Path(p).name
                    project = load_project(root)
                    project.setdefault("settings", {})
                    if g.strip():
                        project["glossary"] = json.loads(g)
                    project["videoTopic"] = t
                    project["settings"].update(
                        {"takes": int(tk), "maxTempo": float(mt), "demucs": dm, "voiceMemory": bool(vm)}
                    )
                    project["project"]["consent"] = bool(cc)
                    app_state._push(root, project)
                    return "Settings saved (undo available)."

                save_settings.click(
                    save_settings_fn,
                    inputs=[export_project, settings_glossary, settings_topic, takes, max_tempo, demucs, voice_memory, consent_check],
                    outputs=[export_status],
                )
    return demo


def serve(projects_root: str | Path = "/content/drive/MyDrive/GoodDub/projects", share: bool = False) -> gr.Blocks:
    demo = build_app(projects_root)
    demo.queue(max_size=8)
    # server_port=None lets gradio scan 7860-7986 for a free port. A hardcoded 7860 turns
    # the scan range into a single port and crashes with "Cannot find empty port in range:
    # 7860-7860" when a previous Studio instance on the same VM still holds it.
    demo.launch(server_name="0.0.0.0", server_port=None, share=share, show_error=True)
    return demo


if __name__ == "__main__":
    serve()
