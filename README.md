# GoodDub

$0, open-source, studio-grade AI video dubbing. One Colab notebook + the `gooddub` package +
a Gradio 5 dark Studio. Every project state lives in `MyDrive/GoodDub/projects/<id>/` and every
generated voice comes — with consent — from the line's own audio. No paid APIs, no paid GPUs,
no NC-license weights, no speaker recognition, no silent failures.

## Status: M0 ✅ (T4 table pending) · M1 ✅ · M2 ✅ — branch `arena/fa9c44bf-good-dub`

| Milestone | State |
| --- | --- |
| **M0 spike** — contracts, A–H pipeline, engine interfaces, T4 patch, golden regression, CLI | ✅ code complete; ⛔ measured T4 benchmark table still needs a real Colab T4 run of `notebooks/Spike.ipynb` |
| **M1** — phase machine, Drive store, cache, resume | ✅ DoD proven: kill mid-synth → resume completes, byte-identical artifacts, no re-synthesis |
| **M2/M2.5** — Gradio 5 Studio UI, QA report card, fast-preview, one-click run, **real video→dubbed MP4** | ✅ DoD proven on CPU: 5-min clip end-to-end via the UI code path, every flag has a fixer, 50-state undo, Regenerate = 1 line, guard+heartbeat+ETA; real MP4 in → dubbed MP4 out (video copied, AAC, subtitle, AI-dubbed metadata) with no ffmpeg binary required |

61 tests pass on CPU; pyflakes clean. Evidence in `docs/milestones.md`.

## Run the contracts (any CPU box, no GPU needed)

```bash
python3 -m pip install pytest==8.4.2
python3 -m pytest
```

The contract suite exercises every stage with deterministic fixture engines. It deliberately
contains **no CUDA benchmarks** — the T4 table is produced by `notebooks/Spike.ipynb` on a real
free Colab T4 and committed under `docs/benchmarks/`.

## Run the spike (Colab free T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrehmanrehman28-byte/GOOD-DUB/blob/main/notebooks/Spike.ipynb)
[![Open Studio in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrehmanrehman28-byte/GOOD-DUB/blob/main/notebooks/GoodDub_Studio.ipynb)

**Studio (M2):** open `notebooks/GoodDub_Studio.ipynb` → Runtime → T4 GPU → run Cell 1
(install), Cell 2 (mount Drive, verify T4 + pinned weights, launch UI). Then: drop a **video**
(MP4/MOV/anything ffmpeg reads) or audio, pick a language, tick consent, **Run**. The session
decodes the audio track itself, dubs it, and muxes **`out/dub.mp4`** with the video stream
copied (never re-encoded), AAC dub, embedded subtitle track, and AI-dubbed metadata. Fast
preview synthesizes 10 lines (~5 min); flagged lines are fixed one-click in Studio.

**Spike (M0):** open `notebooks/Spike.ipynb` in Colab, Runtime → T4 GPU.

1. **Cell 0** clones the GoodDub repo onto the VM (idempotent).
2. Cell 1 installs pinned deps + Chatterbox at the pinned commit + the T4 patch.
3. Cell 3 downloads and SHA-256-verifies the pinned Qwen3-8B Q4_K_M GGUF and Chatterbox weights.
4. Upload your ≤60 s clip to `/content/clip.wav`, type the consent line in cell 4.
5. Cell 5 runs A–H; cell 6 prints the measured table; cell 7 prints the G1–G8 report card;
   cell 8 commits `docs/benchmarks/m0_t4.md`.

```bash
# or, without the notebook UI:
PYTHONPATH=src:qa python3 -m gooddub.cli --input clip.wav --target hi --consent --out project/
```

## Layout

```
notebooks/Spike.ipynb          M0 spike (measured T4 benchmark flow)
notebooks/GoodDub_Studio.ipynb M2 Studio launcher (Cell 1 install + Cell 2 Drive/UI)
src/gooddub/pipeline/          A ingest · B transcribe/segment · C translate · D voice_refs
                               E synth/qa · F fit · G mix · H export
src/gooddub/engines/           tts/{base,chatterbox,qwen3_tts,fixture} · asr/faster_whisper
                               llm/{llamacpp,openai_compat,fixture} · vad · embeddings · emotion
src/gooddub/                   vram.py store.py cache.py bus.py bench.py config.py models.py cli.py
                               phases.py resume.py runner.py history.py studio.py preview.py
                               heartbeat.py progress.py
ui/                            gradio_app.py · theme.css · components/{line_cards,session}.py
qa/                            gates.py report.py golden/
tests/                         contract suite (CPU, deterministic)
patches/                       chatterbox-v3-t4.patch
docs/                          contracts/ decisions/ milestones/ benchmarks/
constraints.txt                pinned, license-audited dependencies
```

## The laws (enforced by tests, not vibes)

- **$0** — no paid APIs, hosting, GPUs, or licenses; free-tier keys stay optional and off.
- **Licenses** — MIT/Apache-2.0/BSD/ISC only. Denied: XTTS-v2, F5-TTS weights, Fish Audio,
  NISQA, Silero TTS NC models, SQUIM subjective (CC-BY-NC), pykakasi (GPL), russian_text_stresser
  (AGPL), dicta_onnx (unclear terms).
- **No speaker recognition** — every line's voice comes from its own audio; embeddings are used
  only to pick/borrow reference audio, never to label identity.
- **T4 is home** — fp16 only, SDPA, no bf16/flash-attn, one heavy model resident, ≤6.5 GB peak.
- **Survive-kill** — atomic JSON (`tmp → .bak → rename`), per-line checkpoints, byte-identical replay.
- **Every flag has a fixer** — `qa` flags map to one-click Studio actions (M2+); no dead ends.
- **Measure, don't guess** — benchmarks exist only where `BenchmarkRecorder` wrote them.
- **Consent & provenance** — typed consent before synthesis, inaudible Perth watermark retained,
  "AI-dubbed" label in exported metadata and SRT.
