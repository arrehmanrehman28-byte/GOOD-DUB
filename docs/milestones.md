# GoodDub milestone log

Protocol: before coding a stage, its input/output contract and failing tests exist
(`docs/contracts/`, `tests/`); after a milestone, its DoD checks are run for real and the
output is pasted here; if a DoD fails, the gate is fixed, never weakened.

## M0 — Spike (60 s clip, CLI, measured T4 tables) — IN PROGRESS

DoD items and their real, verified status:

### 1. Input/output contracts + failing tests first — ✅ DONE

`docs/contracts/m0.md` (stage table + DoD) was written before implementation;
`tests/test_m0_contracts.py` (30 tests) failed against an empty `src/` tree, then the
implementation was written. The TDD state was red before it was green:

```
$ python3 -m pytest            # before any src/gooddub code existed
30 failed in 0.59s             # 30 failing contract tests (empty package)
```

### 2. Contract suite green on CPU (no CUDA needed) — ✅ DONE (verified twice)

```
$ python3 -m pytest
...............................                                          [100%]
31 passed in 8.40s
$ python3 -m pytest
...............................                                          [100%]
31 passed in 8.81s
```

Environment of record: Python 3.11.2, no CUDA, no ffmpeg, no torch — the suite is
dependency-free by design (ADR-001).

### 2b. Static bug-hunting round — ✅ DONE (one real bug found and fixed)

A `pyflakes` pass over `src/`, `qa/`, `tests/` turned up noise plus one genuine wiring bug:
the real-t4 CLI built its synthesis context with `store=None`, while `synthesize_line` reads
`ctx.store.root` — the T4 run would have crashed with `AttributeError` on the first line, which
the fixture tests never caught because they pass a real store. Fixed, and pinned by a new
regression test (`test_e_synthesis_without_project_store_fails_loudly_not_with_attribute_error`).
Also cleaned: unused imports/locals everywhere pyflakes flagged, a convoluted `studioBed`
guard in `mix.py` replaced by one explicit rule (raise when music is detected and either no bed
or no Demucs), and the Qwen3-TTS fallback now actually seeds the RNG it promised to seed.

Post-round evidence:

```
$ python3 -m pytest
................................                                         [100%]
32 passed in 8.46s
$ python3 -m pyflakes src/gooddub qa tests && echo PYFLAKES_CLEAN
PYFLAKES_CLEAN
```

### 2c. Colab notebook hardening — ✅ DONE (machine-validated)

The notebook was rebuilt to survive a stranger opening it in Colab with zero setup:

- Cell 0 clones the GoodDub repo onto the VM (idempotent), so nothing depends on manual setup.
- Every cell carries the nbformat-4.5 `id` field (previous version would fail strict validation).
- Cell 8 configures a local git identity before committing the benchmark (Colab VMs ship
  without one — the commit would previously have failed) and commits only when there is a diff.

```
$ python3 - <<'PY'  # validation: JSON loads, ids unique, every code cell ast-parses
notebook valid: 12 cells; all code cells compile; ids unique
PY
```

### 3. Seeded golden clip runs end to end and replays byte-identically — ✅ DONE

`qa/golden/m0/manifest.json` (60 s, 10 lines, seed 41231) runs through all of
A ingest → B segment → C translate → D refs → E synth+QA → F fit → G mix → H export with
fixture engines, and the artifact hashes match `qa/golden/m0/expected.json`:

```
$ python3 -m pytest tests/test_m0_contracts.py::test_x_m0_golden_clip_reproduces_byte_identical_outputs
.                                                                       [100%]
1 passed in 8.87s
```

Report card from the golden run (honest statuses: no back-ASR/embedding/BS.1770 meter in the
fixture profile, so G1/G2/G5 are `unmeasured`, G3 is the human spot-check list):

```
| Gate | Metric | Status | Measured value | Detail |
| --- | --- | --- | --- | --- |
| G1 | back-transcription WER | UNMEASURED | null | no back-transcription WER measurements |
| G2 | voice similarity | UNMEASURED | null | no sound-similarity measurements |
| G3 | naturalness | HUMAN | {"spotcheckLines": [0, 1]} | SQUIM subjective weights are CC-BY-NC; use the human spot-check list |
| G4 | tempo needed | PASS | {"max": 0.9, "within": 1.0} | ≤1.25x on ≥85% of lines; never >1.35x |
| G5 | loudness / true peak | UNMEASURED | {"lufs": null, "truePeak": null} | BS.1770 LUFS/dBTP not measured |
| G6 | timeline | PASS | {"overlaps": 0, "clippedWords": 0} | 0 overlaps, 0 clipped words |
| G7 | human touches | PASS | {"allFixable": true, "flagged": 0, "ratio": 0.0} | ≤15% lines need a human; every flag has a fixer |
| G8 | reproducibility | PASS | {"takes": 10, "withSeedAndSettings": 10} | 100% of takes carry seed + settings |
```

### 4. 60-s clip end to end via CLI on a real T4 + measured tables — ⛔ BLOCKED (needs T4)

This development sandbox has **no CUDA device, no T4, no ffmpeg, no torch**:

```
$ nvidia-smi
bash: nvidia-smi: command not found
$ python3 -c "import torch"
ModuleNotFoundError: No module named 'torch'
```

Fabricating the table would violate the measure-don't-guess law, so the table does not exist
yet. What exists and is ready:

- `notebooks/Spike.ipynb` (T4-targeted): Cell 1 pinned install (license-audited,
  chatterbox at commit `ab55923c…` + `patches/chatterbox-v3-t4.patch`), Cell 2
  `assert_t4_runtime` (fails on any non-T4/fp16-violating runtime), Cell 3 SHA-256-verified
  pinned weights download, Cell 4 typed consent, Cell 5 the measured A–H run via
  `gooddub.cli --profile real-t4`, Cell 6 renders the measured table, Cell 7 prints the
  G1–G8 card, Cell 8 commits `docs/benchmarks/m0_t4.md` + `.jsonl`.
- `patches/chatterbox-v3-t4.patch` verified against the pinned commit:

```
$ cd /tmp/chatterbox-inspect && git checkout ab55923c27757c90cfcc407baa57dc25a7d25217
$ git apply --check ~/GOOD-DUB/patches/chatterbox-v3-t4.patch && echo APPLY_CHECK_OK
APPLY_CHECK_OK
```

- `python3 -m gooddub.cli` verified to fail loudly without CUDA instead of pretending:

```
$ PYTHONPATH=src:qa python3 -m gooddub.cli --input clip.wav --out /tmp/cli-test2
GoodDub 0.1.0-m0 profile=real-t4
BLOCKED: missing dependency (No module named 'torch'). On Colab run notebooks/Spike.ipynb Cell 1 first; the pinned install is in constraints.txt.
```

**Exact blocker:** run `notebooks/Spike.ipynb` cells 1–8 on a Colab free T4 session, then paste
the rendered `measurements.md` into `docs/benchmarks/m0_t4.md` and commit. M0 is not complete
until that file exists with real numbers, and the fp16 S3Gen output has been listen-verified
(ADR-006).

### 5. Versions pinned — ✅ DONE (for code + notebook; wheels verified on PyPI)

`constraints.txt` pins torch 2.6.0 / torchaudio 2.6.0 / transformers 5.2.0 / faster-whisper
1.2.1 / ctranslate2 4.7.1 / llama-cpp-python 0.3.38 / gradio 5.49.1 / pytest 8.4.2 /
huggingface-hub 1.3.0, chatterbox at source commit `ab55923c27757c90cfcc407baa57dc25a7d25217`,
Perth at source commit `ff1c8ac55a976971245cdd53c18d6131ca00d993`, and model weights by
SHA-256 (`gooddub.config.PINNED_WEIGHTS`). Deny-listed deps are named in the file and never
installed (ADR-004).

## M1 — Phase machine, Drive store, cache, resume — COMPLETE (CPU-provable DoD)

Protocol followed: `docs/contracts/m1.md` + `tests/test_m1_resume.py` written first and
verified red (8 failed against M0-only code), then implemented, then the DoD executed for real.

### 1. Contracts first, red before green — ✅ DONE

```
$ python3 -m pytest tests/test_m1_resume.py
8 failed in 15.97s          # against M0-only code
```

### 2. Kill mid-synth → resume completes, no re-synthesis — ✅ DONE

A session is killed by its own cancellation token right after line 3 of 10 finishes
synthesizing (simulated session death). A brand-new session in the same project dir resumes:

- first session: exactly 4 synthesis calls (lines 0–3), then `CancelledError` propagates;
- resumed session: exactly **6** synthesis calls (lines 4–9 only) — completed lines are skipped
  because their take files + checkpoints exist;
- local LLM calls on resume: exactly 6 — once per *pending* line; checkpointed lines are never
  re-translated.

### 3. Resumed run byte-identical to uninterrupted run — ✅ DONE

SHA-256 of `dub.wav`, `dub.srt`, `takes.zip`, and `project.json` from the resumed run equal
the uninterrupted run of the same manifest:

```
$ python3 -m pytest tests/test_m1_resume.py -q
.........                                                                [100%]
9 passed in 35.43s
$ python3 -m pytest -q
.........................................                                [100%]
41 passed in 51.20s
$ python3 -m pyflakes src/gooddub qa tests && echo PYFLAKES_CLEAN
PYFLAKES_CLEAN
```

### 4. Weights never on Drive + layout doctrine — ✅ DONE (enforced, not promised)

`AtomicJsonStore.write` and `DriveLayout.assert_not_weights` refuse `.pt .pth .gguf
.safetensors .bin .onnx` (`test_drive_layout_matches_doctrine`,
`test_store_refuses_model_weights_and_recovers_from_bak`). Layout enforced:
`{project.json, src/, refs/, takes/, out/, logs/}`.

### Bugs the resume DoD flushed out (fixed, regression-tested)

1. **Checkpoint accumulation bug (critical):** `checkpoint_line` merged against the caller's
   in-memory snapshot, whose `lines` list stayed empty during the loop — every per-line
   checkpoint silently replaced the whole list with just the current line. A kill mid-run
   left only the last line in project.json while 4 takes sat unreferenced on disk. Invisible
   in M0 (the final export wrote the accumulated in-memory list), exposed by resume. Fixed:
   checkpoints merge against disk truth. Test: `test_checkpoints_accumulate_across_calls`.
2. **Golden expected artifact encoded the bug:** the M0-era exported `project.json` had
   `lines: []` (consequence of bug 1), and `expected.json` had hashed that broken file.
   Regenerated from the fixed algorithm — the exported project.json now carries all 10 lines,
   matching the "project.json is the single source of truth" doctrine.
3. Cache self-heal: a synth cache hit whose take file was lost now re-runs the deterministic
   producer instead of raising (`test_synthesis_self_heals_missing_take_file`).

Delivered M1 code: `src/gooddub/phases.py` (ordered phase machine, persisted, resumable),
`src/gooddub/store.py` (DriveLayout, weight refusal, `.bak` recovery, orphan pruning to
`logs/orphans/`), `src/gooddub/resume.py` (completed/missing/pending plan), and
`src/gooddub/runner.py` (`GoodDubSession` — one code path for fresh, killed, and resumed runs;
`qa/golden/regression.py` now delegates to it, so the golden byte-identical test guards the
session engine).

## M2 — Studio UI, QA report card, fast-preview, one-click run — COMPLETE (CPU-provable DoD)

Protocol followed: `docs/contracts/m2.md` + `tests/test_m2_studio.py` written first and verified
red against M1-only code, then implemented, then the DoD executed for real.

### 1. Contracts first, red before green — ✅ DONE

The M2 test files failed against M1-only code (missing modules `gooddub.history`, `gooddub.studio`,
`gooddub.preview`, `gooddub.heartbeat`, `gooddub.progress`, `ui.*`).

### 2. One-click 5-minute run end to end — ✅ DONE (fixture engines, CPU)

```
$ python3 -m pytest tests/test_m2_studio.py::test_five_minute_clip_one_click_end_to_end
.                                                                       [100%]
1 passed
```

A 300-second clip runs the same `run_process_stream`/`GoodDubSession` code the Studio's Run
button calls: 10 lines through A–H, `dub.wav` measures 300.0 s ± 0.5, and the G1–G8 report card
lands in `out/qa_report.md`.

### 3. Studio actions, fixers, undo — ✅ DONE

- 50-state undo/redo with truncation semantics (`test_history_undo_redo_caps_at_50`).
- Every one of `pipeline.fit.FIXERS`' flags has a Studio fixer; pure fixers apply immediately,
  synthesis fixers queue a deterministic seed then regenerate
  (`test_every_flag_has_fixer_and_fixers_apply`).
- **Regenerate touches exactly one line**: engine-call counting proves 1 TTS call, 2 takes on
  the target line, 1 take on every other line (`test_regenerate_synthesizes_only_that_line`).
- Split (snaps to word boundaries, never mid-word) / merge / nudge / gain / offset / emotion /
  notes / approve&lock all tested as pure transforms.

### 4. Fast preview — ✅ DONE

`preview_lines=5` synthesizes exactly 5 lines; the SRT header labels the output
"fast-preview sample, not a deliverable" (`test_fast_preview_synthesizes_only_sample_lines`).

### 5. UI builds headless, guard, heartbeat, ETA — ✅ DONE

```
$ python3 -m pytest tests/test_m2_ui.py -q
......                                                                  [100%]
6 passed
```

`build_app()` returns a Gradio 5 Blocks with exactly the doctrine tabs (Process / Studio /
Export / Settings), dark `theme.css` wired into `css=`, engines injected via factories, no
`localhost`/`127.0.0.1` anywhere in the UI sources. `SessionGuard` refuses a second Run;
`Heartbeat` writes `logs/heartbeat.json` (ts/pid/phase); ETA is estimated from measured
per-line event rates only (`estimate_eta` returns `None` before a rate exists).

### 6. Colab notebook — ✅ DONE (machine-validated)

`notebooks/GoodDub_Studio.ipynb`: Cell 1 = pinned install (+ chatterbox patch), Cell 2 =
Drive mount to `MyDrive/GoodDub/projects`, T4 runtime assert, SHA-256-verified GGUF, Studio
launch. Validated: 4 cells, unique ids, all code cells compile.

### Bugs found while building M2 (fixed, regression-tested)

1. **`shortSuggestion` was never persisted** by the session runner — the Studio's precomputed
   shorter suggestion would have been an empty string on every card. Fixed in the runner's
   line checkpoint; the golden `expected.json` was regenerated (the exported `project.json`
   now carries the suggestion).
2. ETA estimator rounded sub-millisecond rates to `0.0` — now keeps 6 decimals so small
   measured rates are never collapsed into a fake zero.
3. Gradio `queue` cleanup, `merge`/tempo-bias handlers wired, orphan loop-body left by an
   earlier refactor removed (caught by compile + pyflakes).

Full-suite evidence:

```
$ python3 -m pytest
.............................................................            [100%]
61 passed in 144.39s (0:02:24)
$ python3 -m pyflakes ui src/gooddub qa tests && echo PYFLAKES_CLEAN
PYFLAKES_CLEAN
```

Real-T4 caveat (unchanged from M0): the UI defaults to the `real-t4` engine factories; timing
on an actual T4 is produced by running the Studio on Colab — no T4 numbers are claimed here.


## M2.5 — Real video in, dubbed MP4 out — COMPLETE (proven with actual encoded files)

Trigger: "make it actually dub video." The gap was that video required an ffmpeg binary on
PATH; now the toolchain resolves at runtime (ADR-008) and the session handles video sources.

Protocol followed: `docs/contracts/m2b-video.md` + `tests/test_m2_video.py` written first and
verified red (6 failed, `ModuleNotFoundError: gooddub.engines.media`), then implemented.

```
$ python3 -m pytest tests/test_m2_video.py -q
......                                                                   [100%]
6 passed
```

### Proven for real, in this sandbox (no system ffmpeg, no CUDA):

- A **real MP4** (libx264 video + AAC tone audio, encoded via the av-bundled ffmpeg libs)
  goes into `GoodDubSession(source_path=...)`; the session extracts the audio track itself
  (deterministic bytes), dubs through the fixture engines, and muxes **`out/dub.mp4`**:
  verified streams = `[video: h264 (copied, same codec as source), audio: aac,
  subtitle: mov_text (Hindi SRT)]`, container metadata `comment=AI-dubbed by GoodDub; …`.
- Probe, extraction, and muxing all work with **no ffprobe/ffmpeg on PATH** (av/imageio-ffmpeg
  fallbacks); the loud-failure contract raises a named `RuntimeError` when nothing is available.
- One CLI/Studio path: `gooddub.cli --input clip.mp4` and the Studio's dropped file both route
  through the same session; Studio preview/regenerate behavior unchanged.

### Bugs found by the video DoD (fixed):

1. The SRT "AI-dubbed" header line was **not valid SRT** (text outside a cue) — strict demuxers
   (ffmpeg 4.2.2) reject the whole file. The attribution is now a proper first cue, which also
   makes players display the label (better doctrine fit). Golden `expected.json` regenerated.
2. `probe_media` hard-required an ffprobe binary; now falls back to the av-bundled libs.

Full-suite evidence after M2.5:

```
$ python3 -m pytest
...................................................................      [100%]
67 passed
$ python3 -m pyflakes ui src/gooddub qa tests && echo PYFLAKES_CLEAN
PYFLAKES_CLEAN
```

Constraint reminder (unchanged): fixture-engine audio is a labelled diagnostic tone, not a
voice. Real-voice dubbing requires the Colab T4 run (M0's blocked benchmark table) — the video
machinery proven here is exactly the code that run will use.

## First real T4 boot — ACHIEVED (user-run Colab, 2026-12-16)

Environment: Colab free tier, Python 3.13, Tesla T4. Evidence pasted by the user from
`notebooks/GoodDub_Studio.ipynb`:

- Cell 1 pinned install: completed (after ADR-009 marker pins + tokenizers 0.22.1 fix).
- Cell 2: `T4 OK: Tesla T4` — assert_t4_runtime passed on real hardware after the two
  guard fixes (bf16 hardware-only query; flash-SDP enforcement instead of build-flag
  detection).
- Qwen3-8B-Q4_K_M.gguf: 5.03 GB downloaded in 70 s (54.0 MB/s), **sha256 verified** against
  PINNED_WEIGHTS, `GOODDUB_QWEN_GGUF` set.
- `serve(share=True)`: Gradio Studio launched, public gradio.live URL issued (21 backend
  functions registered).

Still pending from this environment (requires an actual dub run): per-stage A–H timings,
peak VRAM, real Chatterbox/Whisper/Qwen quality, the M0 benchmark table, and the M4
zero-touch rate. The machinery above is the exact code those runs will exercise.
