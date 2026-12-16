"""GoodDub spike CLI.

Profiles:
- `real-t4` (default): the M0 definition-of-done path. faster-whisper large-v3-turbo int8,
  Qwen3-8B Q4_K_M via llama.cpp (GGUF path in GOODDUB_QWEN_GGUF), Chatterbox Multilingual V3
  fp16 on CUDA. Every stage is measured (time + peak VRAM/RAM) into a JSONL file.
- `smoke`: replays the seeded M0 golden manifest through the fixture engines. The output is a
  diagnostic pipeline check, clearly labelled; it is never a finished dub.

Both profiles fail loudly instead of silently degrading.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from .audio import read_wav
from .bench import BenchmarkRecorder
from .bus import CancellationToken, EventBus
from .cache import StageCache, TranslationMemory
from .config import VERSION
from .models import new_project
from .pipeline.fit import fit_take
from .pipeline.ingest import ingest_media, ingest_wav
from .pipeline.mix import MixSettings, mix_timeline
from .pipeline.segment import SegmentRules, segment_words
from .pipeline.synth import ConsentError, SynthesisRequest, synthesize_line
from .pipeline.translate import TranslationRequest, budget_chars, translate_lines
from .pipeline.voice_refs import self_reference
from .store import AtomicJsonStore, checkpoint_line
from .vram import VRAMManager, assert_t4_runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gooddub", description="GoodDub M0 spike CLI")
    parser.add_argument("--input", required=True, help="path to a media file (wav for the CPU profile)")
    parser.add_argument("--target", default="hi", help="target language code")
    parser.add_argument("--source", default=None, help="source language code (default: auto)")
    parser.add_argument("--profile", choices=["real-t4", "smoke"], default="real-t4")
    parser.add_argument("--consent", action="store_true", help="confirm you own or have rights to clone this audio")
    parser.add_argument("--out", required=True, help="project directory")
    return parser


def run_real_t4(args: argparse.Namespace) -> int:
    import torch

    from .engines.asr.faster_whisper import FasterWhisperEngine
    from .pipeline.transcribe import transcribe_pcm
    from qa.gates import compute_gates
    from .pipeline.export import export_bundle

    if not torch.cuda.is_available():
        raise RuntimeError(
            "real-t4 requires a CUDA GPU (Colab free T4). This machine has none; "
            "run notebooks/Spike.ipynb on Colab, or use --profile smoke for the diagnostic replay."
        )
    assert_t4_runtime(torch)

    out = Path(args.out)
    recorder = BenchmarkRecorder(out / "measurements.jsonl")
    bus = EventBus()
    cancel = CancellationToken()
    bus.subscribe(lambda event: print(f"[{event.stage}] {event.current}/{event.total} {event.message}", flush=True))
    store = AtomicJsonStore(out)
    ctx = SimpleNamespace(store=store, cache=StageCache(out / "cache"), bus=bus, cancel=cancel, consent=bool(args.consent))
    if not args.consent:
        raise ConsentError(
            "consent is required: pass --consent to confirm you own or have rights to clone this audio"
        )

    with recorder.measure("ingest", engine="ffmpeg+wave", dtype="pcm16"):
        if Path(args.input).suffix.lower() == ".wav":
            ingest = ingest_wav(args.input, out / "src")
        else:
            ingest = ingest_media(args.input, out / "src")
    print(f"ingest: {ingest.info.kind} {ingest.info.duration:.2f}s sha={ingest.info.sha256[:12]}", flush=True)

    manager = VRAMManager()
    asr_engine = manager.acquire(
        "asr", lambda: FasterWhisperEngine(language=args.source)
    )
    with recorder.measure("asr", engine=asr_engine.name, dtype="int8"):
        asr_result = transcribe_pcm(asr_engine, ingest.src16k, args.source, bus, cancel)
    lines = segment_words(asr_result.words, SegmentRules(), pcm=ingest.src16k)
    print(f"segment: {len(lines)} dialogue lines", flush=True)
    manager.release("asr")

    gguf_path = os.environ.get("GOODDUB_QWEN_GGUF", "")
    if not gguf_path:
        raise RuntimeError("set GOODDUB_QWEN_GGUF to the pinned Qwen3-8B-Q4_K_M.gguf path before translating")
    from .engines.llm.llamacpp import LlamaCppEngine

    llm = manager.acquire("llm", lambda: LlamaCppEngine(gguf_path))
    with recorder.measure("translate", engine=llm.name, dtype="Q4_K_M"):
        memory = TranslationMemory(out / "tm.json")
        budgets = [budget_chars(line.slot, args.target) for line in lines]
        request = TranslationRequest(
            lines=[line.to_dict() for line in lines],
            target_lang=args.target,
            source_lang=args.source or asr_result.language,
        )
        translations = translate_lines(llm, request, budgets, memory, ctx)
    print(f"translate: {len(translations)} lines", flush=True)
    manager.release("llm")

    from .engines.tts.chatterbox import ChatterboxV3Engine, coverage_check

    coverage_check(args.target)
    tts = manager.acquire("tts", lambda: ChatterboxV3Engine(device="cuda"))
    project = new_project(Path(args.input).stem, args.target, True, Path(args.input).name, ingest.info.duration)
    project_lines: list[dict] = []
    for index, (line, translation) in enumerate(zip(lines, translations)):
        if cancel is not None:
            cancel.check()
        ref = self_reference(ingest.src48k, line, out / "refs")
        with recorder.measure(f"synth_line_{line.id}", engine=tts.name, dtype="float16"):
            result = synthesize_line(
                tts,
                SynthesisRequest(
                    line_id=line.id,
                    text=translation.text,
                    target_lang=args.target,
                    ref_path=ref.path,
                    seed=41231 + line.id,
                    settings={"engine": tts.name, "dtype": "float16", "watermark": "perth"},
                    profile="real-t4",
                ),
                ctx,
            )
        line_dict = line.to_dict()
        line_dict.update(
            {
                "translation": translation.text,
                "budgetChars": translation.budget_chars,
                "takes": [result.take.to_dict()],
                "selectedTake": result.take.id,
                "status": "done",
            }
        )
        project_dict = project.to_dict()
        checkpoint_line(store, project_dict, line_dict)
        project_lines.append(line_dict)
        bus.emit("synth", index + 1, len(lines), f"line {line.id} take {result.take.id}")
    print(f"synth: {len(project_lines)} takes at {tts.sample_rate} Hz", flush=True)
    manager.release("tts")

    for line_dict in project_lines:
        take_pcm = read_wav(out / line_dict["takes"][0]["file"])
        fitted = fit_take(take_pcm, line_dict["slot"])
        line_dict["tempo"] = fitted.tempo
        line_dict["flags"] = list(line_dict.get("flags", [])) + fitted.flags
    print("fit: complete", flush=True)

    parts = [(line_dict["start"], read_wav(out / line_dict["takes"][0]["file"])) for line_dict in project_lines]
    with recorder.measure("mix", engine="gooddub-mix", dtype="pcm16"):
        mix_result = mix_timeline(
            parts,
            duration=ingest.info.duration,
            bed_pcm=None,
            settings=MixSettings(mix_mode="dubOnly"),
            music_detected=False,
            demucs_available=False,
        )
    print(f"mix: {mix_result.metrics.mode} peak={mix_result.metrics.peak_dbfs:.2f} dBFS", flush=True)

    report = compute_gates(project_lines, mix_result.metrics.to_dict(), spotcheck=[])
    with recorder.measure("export", engine="gooddub-export", dtype="pcm16"):
        bundle = export_bundle(
            project=project.to_dict(),
            lines=project_lines,
            takes=[out / line_dict["takes"][0]["file"] for line_dict in project_lines],
            final_pcm=mix_result.pcm,
            target_lang=args.target,
            report=report,
            out_dir=out / "out",
        )
        dub_mp4 = None
        if Path(args.input).suffix.lower() != ".wav":
            from .engines.media import mux_dubbed

            dub_mp4 = mux_dubbed(args.input, bundle.wav, bundle.srt, out / "out" / "dub.mp4", args.target)
    print(f"export: {bundle.wav} + {bundle.srt}" + (f" + {dub_mp4}" if dub_mp4 else ""), flush=True)
    recorder.write_markdown(out / "measurements.md")
    return 0


def run_smoke(args: argparse.Namespace) -> int:
    if not args.consent:
        raise ConsentError("consent is required even for the diagnostic smoke replay")
    from qa.golden.regression import run_m0_golden

    result = run_m0_golden(Path(args.out))
    print(
        "smoke replay complete: this output is a deterministic diagnostic built from fixture engines; "
        f"it is not a dub. artifacts: {json_line(result)}",
        flush=True,
    )
    return 0


def json_line(result: dict) -> str:
    import json

    return json.dumps({key: result[key] for key in ("profile", "seed", "lines", "dubWavSha256")})


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"GoodDub {VERSION} profile={args.profile}", flush=True)
    try:
        if args.profile == "smoke":
            return run_smoke(args)
        return run_real_t4(args)
    except ConsentError as exc:
        print(f"CONSENT REQUIRED: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(
            f"BLOCKED: missing dependency ({exc}). On Colab run notebooks/Spike.ipynb Cell 1 first; "
            "the pinned install is in constraints.txt.",
            file=sys.stderr,
        )
        return 3
    except RuntimeError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
