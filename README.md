# GoodDub

$0, open-source, studio-grade AI video dubbing. One Colab notebook + the `gooddub` package +
a Gradio 5 dark Studio. Every project state lives in `MyDrive/GoodDub/projects/<id>/` and every
generated voice comes — with consent — from the line's own audio. No paid APIs, no paid GPUs,
no NC-license weights, no speaker recognition, no silent failures.

## Status: M0 (spike) — work in progress on branch `arena/fa9c44bf-good-dub`

| M0 deliverable | State |
| --- | --- |
| Input/output contracts + failing tests per stage | ✅ `docs/contracts/m0.md`, `tests/test_m0_contracts.py` (31 passing on CPU) |
| Stage A–H pipeline code, typed and runnable | ✅ `src/gooddub/pipeline/*.py` |
| Abstract engine interfaces (TTS / ASR / LLM / VAD / embeddings / emotion) | ✅ `src/gooddub/engines/*` |
| Chatterbox V3 T4 patch (fp16 + `s3gen_v3.pt` + pinned HF revision) | ✅ `patches/chatterbox-v3-t4.patch` (verified `git apply --check` against pinned commit) |
| Seeded golden regression, byte-identical rerun | ✅ `qa/golden/` + `test_x_m0_golden_clip_reproduces_byte_identical_outputs` |
| CLI | ✅ `python -m gooddub.cli` (`real-t4` + `smoke` profiles) |
| Pinned constraints + license table | ✅ `constraints.txt`, `docs/decisions.md` |
| **Measured T4 benchmark table** | ⛔ **Blocked: needs a real T4.** `notebooks/Spike.ipynb` produces and commits it in cells 5–8. No numbers exist yet and none may be invented. |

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

(Badge opens the notebook from `main`; until this branch merges, open the same file from the
branch you are on — Cell 0 clones the correct repo either way.)

1. Open `notebooks/Spike.ipynb` in Colab, Runtime → T4 GPU.
2. **Cell 0** clones the GoodDub repo onto the VM (idempotent).
3. Cell 1 installs pinned deps + Chatterbox at the pinned commit + the T4 patch.
4. Cell 3 downloads and SHA-256-verifies the pinned Qwen3-8B Q4_K_M GGUF and Chatterbox weights.
5. Upload your ≤60 s clip to `/content/clip.wav`, type the consent line in cell 4.
6. Cell 5 runs A–H; cell 6 prints the measured table; cell 7 prints the G1–G8 report card;
   cell 8 commits `docs/benchmarks/m0_t4.md`.

```bash
# or, without the notebook UI:
PYTHONPATH=src:qa python3 -m gooddub.cli --input clip.wav --target hi --consent --out project/
```

## Layout

```
notebooks/Spike.ipynb          M0 spike (this milestone)
src/gooddub/pipeline/          A ingest · B transcribe/segment · C translate · D voice_refs
                               E synth/qa · F fit · G mix · H export
src/gooddub/engines/           tts/{base,chatterbox,qwen3_tts,fixture} · asr/faster_whisper
                               llm/{llamacpp,openai_compat,fixture} · vad · embeddings · emotion
src/gooddub/                   vram.py store.py cache.py bus.py bench.py config.py models.py cli.py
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
