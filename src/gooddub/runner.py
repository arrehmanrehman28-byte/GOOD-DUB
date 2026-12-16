"""GoodDub session runner: one project dir, engines, and the full A–H run — resumable.

Every line's work is checkpointed to project.json the moment it is finished (atomic write), so
a killed session loses at most the line it was synthesizing. A new session in the same dir
picks up exactly where the old one stopped: completed lines are skipped (their take files are
the checkpoint), lost take files are re-synthesized deterministically, and the final artifacts
are byte-identical to an uninterrupted run (proven by tests/test_m1_resume.py).
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from .audio import PCM, read_wav, write_wav
from .bus import CancellationToken, EventBus
from .cache import StageCache, TranslationMemory
from .models import new_project
from .pipeline.fit import fit_take
from .pipeline.ingest import ingest_wav
from .pipeline.mix import MixSettings, mix_timeline
from .pipeline.qa import evaluate_take, human_spotcheck
from .pipeline.segment import SegmentRules, segment_words
from .pipeline.synth import ConsentError, SynthesisRequest, synthesize_line
from .pipeline.translate import TranslationRequest, budget_chars, translate_lines
from .resume import resume_plan
from .store import AtomicJsonStore, checkpoint_line


@dataclass
class SessionConfig:
    project_id: str
    target_lang: str
    source_lang: str
    video_topic: str = ""
    glossary: list[dict[str, Any]] = field(default_factory=list)
    seed: int = 41231
    profile: str = "contract-smoke"
    mix_mode: str = "dubOnly"
    preview_lines: int | None = None
    source_path: str | Path | None = None


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GoodDubSession:
    """Runs stages A–H against one project root. Fresh, killed, and resumed runs share code.

    engines: {"asr": engine, "llm": engine, "tts": engine} implementing the GoodDub engine
    protocols. The runner never imports engine modules itself, so fixture and real engines
    are interchangeable.
    """

    def __init__(
        self,
        root: str | Path,
        config: SessionConfig,
        engines: dict[str, Any],
        cancel: CancellationToken | None = None,
        bus: EventBus | None = None,
        bus_hooks: Sequence[Callable[[Any], None]] | None = None,
        consent: bool = True,
    ) -> None:
        self.root = Path(root)
        self.config = config
        self.engines = engines
        self.cancel = cancel or CancellationToken()
        self.bus = bus or EventBus()
        for hook in bus_hooks or ():
            self.bus.subscribe(hook)
        self.consent = consent
        self.store = AtomicJsonStore(self.root)
        self.cache = StageCache(self.root / "cache")
        (self.root / "takes").mkdir(parents=True, exist_ok=True)
        (self.root / "refs").mkdir(parents=True, exist_ok=True)

    def _ctx(self) -> SimpleNamespace:
        return SimpleNamespace(
            store=self.store,
            cache=self.cache,
            bus=self.bus,
            cancel=self.cancel,
            consent=self.consent,
        )

    def resume_plan(self) -> dict[str, Any]:
        project = self.store.read("project.json", None)
        if project is None:
            return {"completed": [], "missing": [], "pending": [], "linesToSynthesize": []}
        return resume_plan(project, self.root)

    def run(self) -> dict[str, Any]:
        if not self.consent:
            raise ConsentError("per-project consent is required before the first synthesis")
        config = self.config
        ctx = self._ctx()

        # A: ingest (idempotent; same media -> same hashes). Video sources are decoded to
        # input.wav here, so WAV and MP4 take exactly the same path afterwards.
        input_path = self.root / "input.wav"
        source = Path(config.source_path) if config.source_path is not None else None
        if not input_path.exists():
            if source is None:
                raise FileNotFoundError(f"source clip missing: {input_path} (no source_path configured)")
            if source.suffix.lower() == ".wav":
                shutil.copyfile(source, input_path)
            else:
                from .engines.media import extract_audio

                extract_audio(source, input_path, rate=16_000, mono=True)
        ingest = ingest_wav(input_path, self.root / "src")

        # B: transcribe + segment.
        self.cancel.check()
        asr_result = self.engines["asr"].transcribe(ingest.src16k, config.source_lang)
        lines = segment_words(asr_result.words, SegmentRules(), pcm=ingest.src16k)

        # Project state: load persisted lines (resume) or create a fresh project.
        existing = self.store.read("project.json", None)
        if existing is not None:
            project_dict = existing
            if "lines" not in project_dict:
                project_dict["lines"] = []
        else:
            project = new_project(
                config.project_id, config.target_lang, True, input_path.name, ingest.info.duration
            )
            project.video_topic = config.video_topic
            project.glossary = list(config.glossary)
            project.music_detected = ingest.music_detected
            project_dict = project.to_dict()
            self.store.write("project.json", project_dict)

        plan = resume_plan(project_dict, self.root)
        completed_ids = set(plan["completed"])
        if config.preview_lines is not None:
            lines = lines[: config.preview_lines]
        self.bus.emit("resume", len(completed_ids), len(lines), f"{len(completed_ids)} lines already done")

        memory = TranslationMemory(self.root / "tm.json")
        project_lines: list[dict[str, Any]] = [
            dict(item) for item in project_dict.get("lines", []) if int(item.get("id", -1)) in completed_ids
        ]
        qa_rows: list[dict[str, Any]] = []
        take_paths: list[Path] = []
        fitted_parts: list[tuple[float, PCM]] = []

        # C–E: per line — translate, reference, synthesize, fit, QA, checkpoint.
        for line in lines:
            self.cancel.check()
            if line.id in completed_ids:
                previous = next(item for item in project_lines if int(item["id"]) == line.id)
                take_pcm = read_wav(self.root / previous["takes"][0]["file"])
                fitted = fit_take(take_pcm, line.slot)
                fitted_parts.append((line.start, fitted.pcm))
                take_paths.append(self.root / previous["takes"][0]["file"])
                qa_rows.append({"id": line.id, "confidence": float(previous.get("confidence", 0.5))})
                continue

            budget = budget_chars(line.slot, config.target_lang)
            request = TranslationRequest(
                lines=[{"id": line.id, "text": line.text, "slot": line.slot}],
                target_lang=config.target_lang,
                source_lang=config.source_lang,
                video_topic=config.video_topic,
                glossary=config.glossary,
            )
            translation = translate_lines(self.engines["llm"], request, [budget], memory, ctx)[0]

            ref_path = write_wav(
                ingest.src48k.slice(line.start, line.end).resample(24_000),
                self.root / "refs" / f"line_{line.id:04d}.wav",
            )
            synth = synthesize_line(
                self.engines["tts"],
                SynthesisRequest(
                    line_id=line.id,
                    text=translation.text,
                    target_lang=config.target_lang,
                    ref_path=ref_path,
                    seed=config.seed + line.id,
                    settings={"engine": self.engines["tts"].name, "dtype": "diagnostic", "watermark": "perth"},
                    profile=config.profile,
                ),
                ctx,
            )
            take_pcm = synth.pcm
            fitted = fit_take(take_pcm, line.slot)
            fitted_parts.append((line.start, fitted.pcm))
            qa = evaluate_take(take_pcm, take_pcm, translation.text, line.slot)
            qa_dict = qa.to_dict()
            take = synth.take
            take.sim = None
            take.back_wer = qa.back_wer
            take.tempo_needed = fitted.tempo
            line_dict = line.to_dict()
            line_dict.update(
                {
                    "translation": translation.text,
                    "shortSuggestion": translation.short,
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
            take_paths.append(self.root / take.file)
            project_dict = checkpoint_line(self.store, project_dict, line_dict)

        # F: fit was applied per line; G: mix.
        self.cancel.check()
        duration = max(
            (float(line.get("end", 0.0)) for line in project_lines),
            default=ingest.info.duration,
        )
        mix_result = mix_timeline(
            fitted_parts,
            duration=max(duration, ingest.info.duration),
            bed_pcm=None,
            settings=MixSettings(mix_mode=config.mix_mode),
            music_detected=False,
            demucs_available=False,
        )

        # QA report card + H: export.
        from qa.gates import compute_gates

        report = compute_gates(
            project_lines,
            mix_result.metrics.to_dict(),
            spotcheck=human_spotcheck(qa_rows, count=2),
        )
        project_dict["lines"] = project_lines
        project_dict["qa"] = report
        project_dict["phases"] = {key: "done" for key in ("ingest", "transcribe", "translate", "synth", "fit", "mix", "export")}

        from .pipeline.export import export_bundle

        bundle = export_bundle(
            project=project_dict,
            lines=project_lines,
            takes=take_paths,
            final_pcm=mix_result.pcm,
            target_lang=config.target_lang,
            report=report,
            out_dir=self.root / "out",
            profile=config.profile,
        )

        # Video sources get a dubbed MP4: video stream copied, AAC dub, AI-dubbed metadata.
        dub_mp4 = None
        if source is not None and source.suffix.lower() not in {".wav"}:
            from .engines.media import mux_dubbed

            dub_mp4 = mux_dubbed(
                source, bundle.wav, bundle.srt, self.root / "out" / "dub.mp4", config.target_lang
            )

        self.store.write("project.json", project_dict)

        result = {
            "profile": config.profile,
            "seed": config.seed,
            "lines": len(project_lines),
            "dubWavSha256": _file_hash(bundle.wav),
            "srtSha256": _file_hash(bundle.srt),
            "takesZipSha256": _file_hash(bundle.takes_zip),
            "projectJson": _file_hash(bundle.project),
            "qaReport": report,
        }
        if dub_mp4 is not None:
            result["dubMp4"] = str(dub_mp4)
            result["dubMp4Sha256"] = _file_hash(dub_mp4)
        return result
