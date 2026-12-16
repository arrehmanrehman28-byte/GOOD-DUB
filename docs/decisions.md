# GoodDub decisions

Short ADRs. Each one states context, decision, consequence. New decisions go on top.

## ADR-007 — G3 naturalness = human spot-check list, not a neural MOS proxy

- **Context:** The naturalness gate (G3, "MOS proxy ≥ 3.7/5") needs a model. Torchaudio's
  `SQUIM_SUBJECTIVE` weights are CC-BY-NC 4.0; NISQA weights are NC. Both violate the license
  law. No MIT/Apache/BSD MOS predictor of usable quality was found.
- **Decision:** G3 runs as a generated human spot-check list: the N lowest-confidence lines
  (`qa.pipeline.qa.human_spotcheck`), each surfaced in Studio with the take player. No neural
  MOS score is computed or displayed. `qa/gates.py` reports G3 as `human` with the line ids.
- **Consequence:** Autopilot cannot claim a numeric naturalness score. The report card shows
  "HUMAN" instead of pass/fail, and the Studio queue makes the spot-check actionable. If a
  permissively licensed MOS model appears, an adapter can slot into `engines/` without touching
  the pipeline.

## ADR-006 — Chatterbox V3 on T4 requires a patch (fp16, s3gen_v3, pinned revision)

- **Context:** Upstream `chatterbox` master (pinned commit `ab55923c27757c90cfcc407baa57dc25a7d25217`)
  (a) pins `revision="main"` in `snapshot_download`, so weights float; (b) downloads/loads the
  legacy `s3gen.pt` even when `t3_model="v3"` selects the V3 T3, silently mixing generations;
  (c) loads T3/S3Gen in fp32 (and its LlamaConfig says bfloat16) which breaks the fp16-only T4
  law and doubles VRAM; (d) hands the watermarker fp16 numpy after an fp16 S3Gen.
- **Decision:** Vendor a repo patch (`patches/chatterbox-v3-t4.patch`) applied to the pinned
  commit: pinned HF revision `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`, `s3gen_v3.pt` everywhere,
  T3+S3Gen cast to fp16, conditioning cast to fp16, float32 handed to Perth. The S3Tokenizer
  front end stays fp32 (its mel buffers are fp32-only). `ChatterboxV3Engine.assert_patch_applied()`
  refuses to run against an unpatched install.
- **Consequence:** Upstream fp16 S3Gen is marked "FIXME (fp16 mode)" by the authors; the T4 run in
  `Spike.ipynb` must listen-verify output before M0 closes. If fp16 S3Gen proves unstable on
  Turing, the measured fallback is fp16 T3 + fp32 S3Gen with a new VRAM measurement — never a
  silent change.

## ADR-005 — Voice similarity embeddings: Resemblyzer only, selection-only use

- **Context:** Borrowed references for <2.5 s lines and the optional Voice Memory need a
  sound-similarity embedding. Resemblyzer is Apache-2.0. WeSpeaker VoxCeleb weights have
  conflicting license statements upstream (CC-BY-4.0 vs Apache-2.0 cards).
- **Decision:** Resemblyzer is the only embedding backend. Embeddings rank reference audio
  exclusively; the code and the UI never label speakers, never produce "Speaker A/B", and never
  present a similarity score as identity. WeSpeaker stays out until its license is unambiguous.
- **Consequence:** Reference selection is a sound-match feature; the no-diarization law is
  structural (no diarization code exists in the default path).

## ADR-004 — License deny-list and front-end routing

- **Context:** Chatterbox's multilingual front end imports `pykakasi` (GPL-3.0+),
  `spacy-pkuseg` (MIT) for Chinese, `russian_text_stresser` (AGPL-3.0+) for Russian, and
  `dicta_onnx` for Hebrew, whose upstream call site is broken (chatterbox issue #467) and whose
  model terms are unclear. Its `pyproject.toml` also pins `gradio==6.8.0` (conflicts with the
  Studio's gradio 5.49.1).
- **Decision:** `constraints.txt` never installs pykakasi / russian_text_stresser / dicta_onnx /
  gradio 6.8.0. Chatterbox is installed `--no-deps` with its MIT/Apache/BSD runtime deps pinned
  explicitly. Japanese, Chinese, Korean and Russian route to the Apache-2.0 Qwen3-TTS fallback
  (`coverage_check`), Hebrew is blocked with an explicit error and Studio fixer, Urdu is blocked
  with the `Train_SLP.ipynb` route documented — quality is never promised where it cannot be
  measured.
- **Consequence:** `gooddub.engines.tts.chatterbox.coverage_check` is the single routing table;
  adding a language means adding a measured engine, not flipping a flag.

## ADR-003 — Qwen3-TTS fallback is implemented but not installed in M0

- **Context:** `qwen-tts==0.1.1` (Apache-2.0) needs `transformers==4.57.3`; Chatterbox needs
  `transformers==5.2.0`. Both are correct in their own envs; together they conflict.
- **Decision:** M0 installs Chatterbox's pin. `engines/tts/qwen3_tts.py` implements the fp16/SDPA
  fallback adapter (weights revision pinned) but the dependency stays commented out in
  `constraints.txt`. When ja/zh/ko/ru routing is needed in a later milestone, the notebook
  installs it in the same session it is used, and the VRAM/fp16 proof runs then.
- **Consequence:** No silent mixed-version installs; the conflict is explicit and documented
  instead of papered over with loose constraints.

## ADR-002 — No speaker diarization in the default path

- **Context:** Dubbing pipelines usually diarize to pick voices. GoodDub's doctrine says every
  line's voice comes from that line's own audio, and the license-ambiguity of diarization model
  weights adds risk.
- **Decision:** There is no diarization code in the default path at any milestone. Lines are
  self-contained (`voice_refs.self_reference`); a borrowed reference for very short lines is a
  sound-similarity choice the user can see and replace in Studio.
- **Consequence:** Mixed-speaker sources work without labeling; Voice Memory (optional,
  off-by-default) reuses user-approved references only.

## ADR-001 — Contract tests run without torch; real engines load lazily

- **Context:** The DoD requires the contract suite to pass on a CPU laptop before any T4 run,
  and requires real measurements from a real T4 before any optimization claim.
- **Decision:** The package core (`gooddub.pipeline.*`, `gooddub.audio`, stores, caches, gates)
  is dependency-free pure Python. Real engines (`faster_whisper`, `chatterbox`, `llama_cpp`,
  `qwen_tts`) are imported inside `load()`/`synthesize()`. Fixture engines implement the same
  protocols and are labelled `diagnostic`.
- **Consequence:** `pytest` runs anywhere; the T4 notebook exercises the same contracts with
  real engines; the two can never be confused because profiles are explicit
  (`real-t4` vs `contract-smoke`) and the CLI refuses the fixture engine under `real-t4`.

## ADR-008 — ffmpeg / PyAV: LGPL toolchain treated as platform runtime

- **Context:** Real video dubbing needs ffmpeg (decode audio, mux MP4 with `-c:v copy`). ffmpeg
  is LGPL-2.1+ — outside the MIT/Apache/BSD allowlist as a *library* we'd vendor. But the pinned
  stack already depends on it transitively (faster-whisper → PyAV → bundled ffmpeg libs), and
  Colab ships a system ffmpeg.
- **Decision:** GoodDub never vendors, modifies, or redistributes ffmpeg. Resolution order:
  `GOODDUB_FFMPEG` env → PATH → imageio-ffmpeg (BSD-2) bundled executable → loud error. PyAV
  (BSD-3-Clause package) is the in-process decode fallback. This mirrors the existing CUDA
  treatment: proprietary/LGPL platform runtime, used unmodified, never stored in the repo.
  Written into `docs/decisions.md` so the license law stays auditable; if the project ever
  needs strict MIT-only, the Colab platform binary path (subprocess) remains sufficient.
- **Consequence:** Video dubbing works on Colab (apt ffmpeg), bare VMs (imageio-ffmpeg pin),
  and dev boxes with av installed. Every failure mode is a named `RuntimeError`, never a
  silent degradation. The video stream is always copied (`-c:v copy`), never re-encoded.

## ADR-009 — Python 3.13 on Colab: numpy/onnxruntime marker pins + audioop-lts (PSF-2.0)

**Date:** 2026-12-16 · **Status:** accepted

Colab's runtime moved to Python 3.13 (`/usr/lib/python3.13`); the M0 pins were audited on
3.11, so Cell 1's `pip install -r constraints.txt` failed with three root causes:
numpy 1.26.4 and onnxruntime 1.19.2 publish no cp313 wheels (pip aborts the whole resolve),
and Python 3.13 removed the stdlib `audioop` module that `pydub` (and therefore Perth's
`waveform.py`) imports.

**Decision:**
1. constraints.txt splits interpreter lines with exact environment markers —
   `numpy==1.26.4; python_version < "3.13"` / `numpy==2.2.6; python_version >= "3.13"` and
   `onnxruntime==1.19.2` / `1.21.1` the same way. Every line stays an exact pin; numpy 2.2.6
   is accepted by librosa 0.11.0 (`numpy>=1.22.3`, no upper bound), pyloudnorm, ctranslate2
   4.7.1, torch/torchaudio 2.6.0 (verified cp313 wheels on PyPI).
2. `audioop-lts==0.3.1; python_version >= "3.13"` is pinned explicitly (it restores the
   removed stdlib module for pydub/Perth; gradio 5.49.1 already depends on it on 3.13).
3. **License ruling:** audioop-lts is PSF-2.0 — the CPython license itself, BSD-style
   permissive. Approved as compatible with the MIT/Apache-2.0/BSD law; not GPL, not unclear.
4. Notebook install cells never run pip with swallowed output again: they capture stdout/
   stderr and print the tail of the real error before raising a named failure (anti-pattern:
   "swallowed exceptions"). Cell 1 now also `git fetch` + `reset --hard origin/<branch>` an
   existing clone so stale /content/GoodDub checkouts can't run old pins.
