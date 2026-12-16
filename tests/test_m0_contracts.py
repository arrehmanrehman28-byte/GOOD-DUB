from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load(name: str):
    return importlib.import_module(name)


# Stage A — ingest.
def test_a_probe_and_ingest_wav(sample_wav: Path, workdir: Path):
    ingest = load("gooddub.pipeline.ingest")
    audio = load("gooddub.audio")
    info = ingest.probe_media(sample_wav)
    assert info.duration == pytest.approx(2.0, abs=0.01)
    assert info.sample_rate == 16_000
    assert info.channels == 1
    assert len(info.sha256) == 64
    artifacts = ingest.ingest_wav(sample_wav, workdir)
    assert artifacts.src16k.sample_rate == 16_000
    assert artifacts.src48k.sample_rate == 48_000
    assert artifacts.src16k.duration == pytest.approx(2.0, abs=0.01)
    assert (workdir / "src_16k.wav").is_file()
    assert (workdir / "src_48k.wav").is_file()
    assert isinstance(audio.read_wav(workdir / "src_48k.wav"), audio.PCM)


def test_a_ingest_is_idempotent(sample_wav: Path, workdir: Path):
    ingest = load("gooddub.pipeline.ingest")
    first = ingest.ingest_wav(sample_wav, workdir)
    second = ingest.ingest_wav(sample_wav, workdir)
    assert first.info.sha256 == second.info.sha256
    assert first.src16k.sha256() == second.src16k.sha256()


def test_a_video_without_ffmpeg_fails_loudly(workdir: Path):
    ingest = load("gooddub.pipeline.ingest")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        ingest.ingest_media(Path("clip.mp4"), workdir, ffmpeg_path=None)


# Stage B — transcribe and segment.
def _words(texts, starts, ends):
    transcribe = load("gooddub.pipeline.transcribe")
    return [transcribe.Word(t, a, b, 0.99) for t, a, b in zip(texts, starts, ends)]


def test_b_pause_and_sentence_split():
    segment = load("gooddub.pipeline.segment")
    words = _words(
        ["Hello", "there.", "How", "are", "you?"],
        [0.00, 0.20, 1.00, 1.15, 1.30],
        [0.18, 0.40, 1.12, 1.27, 1.55],
    )
    lines = segment.segment_words(words, segment.SegmentRules())
    assert len(lines) == 2
    assert lines[0].text == "Hello there."
    assert lines[1].text == "How are you?"
    assert lines[0].slot == pytest.approx(0.40, abs=0.001)


def test_b_hard_cap_and_short_merge():
    segment = load("gooddub.pipeline.segment")
    words = _words(["w"] * 170, [i * 0.10 for i in range(170)], [i * 0.10 + 0.08 for i in range(170)])
    lines = segment.segment_words(words, segment.SegmentRules())
    assert len(lines) >= 2
    assert all(line.slot <= 15.0 for line in lines)
    assert all(len(line.text) <= 200 for line in lines)
    short = _words(["Hi", "Ok"], [0.0, 0.7], [0.2, 0.9])
    merged = segment.segment_words(short, segment.SegmentRules())
    assert len(merged) == 1
    assert "very_short" in merged[0].flags


# Stage C — translate.
def test_c_budget_is_slot_rate_and_safety_margin():
    translate = load("gooddub.pipeline.translate")
    assert translate.budget_chars(3.8, "hi") == int(3.8 * 12.0 * 0.92)
    assert translate.budget_chars(3.8, "en") == int(3.8 * 14.0 * 0.92)


def test_c_prompt_is_localized_and_contextual():
    translate = load("gooddub.pipeline.translate")
    req = translate.TranslationRequest(
        lines=[{"id": 0, "text": "Hello there!", "slot": 3.8}],
        target_lang="hi",
        source_lang="en",
        video_topic="tech review",
        glossary=[{"term": "GoodDub", "keep": True}],
        style_directive=None,
    )
    messages = translate.build_batch_messages(req, budgets=[28])
    assert "हिंदी" in messages[0]["content"]
    assert "GoodDub" in messages[1]["content"]
    assert "28" in messages[1]["content"]


def test_c_translation_memory_keyed_by_text_context_and_glossary(workdir: Path):
    cache = load("gooddub.cache")
    memory = cache.TranslationMemory(workdir / "tm.json")
    memory.put("Hello", "ctx-1", "gloss-1", "नमस्ते")
    assert memory.get("Hello", "ctx-1", "gloss-1") == "नमस्ते"
    assert memory.get("Hello", "ctx-1", "gloss-2") is None
    assert memory.get("Hello", "ctx-2", "gloss-1") is None


def test_c_json_parser_rejects_wrong_line_count():
    translate = load("gooddub.pipeline.translate")
    payload = json.dumps({"translations": [{"id": 0, "text": "नमस्ते", "short": "नमस्ते"}]})
    with pytest.raises(ValueError):
        translate.parse_translation_json(payload, expected_ids=[0, 1], budgets={0: 20, 1: 20})


# Stage D — voice references.
def test_d_self_reference_is_24k_mono_pcm16(sample_wav: Path, workdir: Path):
    audio = load("gooddub.audio")
    voice_refs = load("gooddub.pipeline.voice_refs")
    pcm = audio.read_wav(sample_wav)
    line = SimpleNamespace(id=0, start=0.0, end=2.0, slot=2.0)
    ref = voice_refs.self_reference(pcm, line, workdir / "refs")
    out = audio.read_wav(ref.path)
    assert out.sample_rate == 24_000
    assert out.channels == 1
    assert 0.5 <= out.duration <= 10.0
    assert ref.mode == "self"


def test_d_short_line_borrows_longest_similar_reference():
    voice_refs = load("gooddub.pipeline.voice_refs")
    line = SimpleNamespace(id=0, start=0.0, end=1.0, slot=1.0)
    candidates = [
        voice_refs.ReferenceCandidate("short", 1.0, 0.90, Path("short.wav")),
        voice_refs.ReferenceCandidate("long", 5.0, 0.88, Path("long.wav")),
    ]
    chosen = voice_refs.borrow_reference(line, candidates, similarity=lambda line_obj, candidate: candidate.score)
    assert chosen is not None
    assert chosen.ref_id == "long"


# Stage E — synthesis and QA.
def test_e_chunk_text_at_sentence_boundary():
    synth = load("gooddub.pipeline.synth")
    text = ("This is a sentence. " * 20).strip()
    chunks = synth.chunk_text(text, max_chars=120)
    assert chunks
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert all(chunk.strip().endswith((".", "!", "?", "।")) for chunk in chunks[:-1])


def test_e_synthesis_requires_consent_and_stores_seed_settings(sample_wav: Path, workdir: Path):
    synth = load("gooddub.pipeline.synth")
    fixture = load("gooddub.engines.tts.fixture")
    store = load("gooddub.store")
    cache = load("gooddub.cache")
    bus = load("gooddub.bus")
    engine = fixture.FixtureTTSEngine()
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
        consent=False,
    )
    with pytest.raises(synth.ConsentError):
        synth.synthesize_line(engine, request, ctx)
    ctx.consent = True
    first = synth.synthesize_line(engine, request, ctx)
    second = synth.synthesize_line(engine, request, ctx)
    assert first.take.seed == 41231
    assert first.take.settings["watermark"] == "perth"
    assert first.path.read_bytes() == second.path.read_bytes()


def test_e_synthesis_without_project_store_fails_loudly_not_with_attribute_error(sample_wav: Path):
    """Regression: the real-t4 CLI once wired ctx.store=None and crashed mid-run.

    The contract suite passes a real store, so the bug only surfaced in a static scan; this
    test pins the loud-failure behavior the survive-kill law requires.
    """
    synth = load("gooddub.pipeline.synth")
    fixture = load("gooddub.engines.tts.fixture")
    cache = load("gooddub.cache")
    bus = load("gooddub.bus")
    engine = fixture.FixtureTTSEngine()
    request = synth.SynthesisRequest(
        line_id=0,
        text="नमस्ते",
        target_lang="hi",
        ref_path=sample_wav,
        seed=41231,
        settings={"engine": "fixture", "dtype": "diagnostic", "watermark": "perth"},
        profile="contract-smoke",
    )
    ctx = SimpleNamespace(store=None, cache=cache.StageCache("/tmp"), bus=bus.EventBus(), cancel=bus.CancellationToken(), consent=True)
    with pytest.raises(RuntimeError, match="ctx.store"):
        synth.synthesize_line(engine, request, ctx)


def test_e_back_wer_and_quality_score():
    qa = load("gooddub.pipeline.qa")
    assert qa.back_wer("hello there", "hello there") == 0.0
    assert qa.back_wer("hello there", "hello here") == 0.5
    good = qa.quality_score(0.0, 0.90, 1.0, 0.0)
    bad = qa.quality_score(0.30, 0.60, 0.7, 0.5)
    assert good > bad
    assert len(qa.human_spotcheck([{"id": 1, "confidence": 0.2}, {"id": 2, "confidence": 0.9}], 1)) == 1


# Stage F — timing fit.
def test_f_tempo_never_exceeds_max_and_flags_overhang(workdir: Path):
    audio = load("gooddub.audio")
    fit = load("gooddub.pipeline.fit")
    pcm = audio.PCM(tuple(0.1 for _ in range(24_000 * 5)), 24_000, 1)
    fitted = fit.fit_take(pcm, slot=3.0, settings=fit.FitSettings(max_tempo=1.35), ffmpeg_path=None)
    assert fitted.tempo <= 1.35
    assert fitted.duration < 5.0
    assert any("long" in flag or "tempo rail" in flag for flag in fitted.flags)


def test_f_collision_and_fixer_coverage():
    fit = load("gooddub.pipeline.fit")
    placed = [{"id": 0, "start": 0.0, "end": 3.0}, {"id": 1, "start": 2.8, "end": 5.0}]
    assert fit.detect_collisions(placed) == [(0, 1)]
    flags = ["+0.8s long", "low similarity", "back-check failed", "collision"]
    assert fit.flags_have_fixers(flags)
    assert "retry_new_seed" in fit.FIXERS["back-check failed"]


# Stage G — mix and master.
def test_g_mix_places_takes_and_limits_peak(workdir: Path):
    audio = load("gooddub.audio")
    mix = load("gooddub.pipeline.mix")
    pcm = audio.PCM(tuple(0.6 for _ in range(24_000)), 24_000, 1)
    result = mix.mix_timeline(
        [(0.0, pcm), (1.2, pcm)],
        duration=3.0,
        bed_pcm=None,
        settings=mix.MixSettings(mix_mode="dubOnly", target_lufs=-16.0, true_peak_dbfs=-1.0),
        music_detected=False,
        demucs_available=False,
    )
    assert result.pcm.duration == pytest.approx(3.0, abs=0.001)
    assert result.metrics.peak_dbfs <= -1.0 + 1e-6
    assert result.metrics.mode in {"diagnostic_peak_only", "EBU_R128"}


def test_g_studio_bed_without_demucs_fails_loudly():
    audio = load("gooddub.audio")
    mix = load("gooddub.pipeline.mix")
    pcm = audio.PCM(tuple(0.1 for _ in range(24_000)), 24_000, 1)
    with pytest.raises(mix.BedUnavailableError):
        mix.mix_timeline(
            [(0.0, pcm)],
            duration=2.0,
            bed_pcm=pcm,
            settings=mix.MixSettings(mix_mode="studioBed"),
            music_detected=True,
            demucs_available=False,
        )


# Stage H — export.
def test_h_srt_embeds_ai_dubbed_label(workdir: Path):
    export = load("gooddub.pipeline.export")
    lines = [{"id": 0, "start": 0.0, "end": 1.5, "translation": "नमस्ते"}]
    path = export.write_srt(lines, "hi", workdir / "dub.srt")
    content = path.read_text(encoding="utf-8")
    assert "AI-dubbed" in content
    assert "नमस्ते" in content
    assert "00:00:00,000 --> 00:00:01,500" in content


def test_h_mp4_command_copies_video_and_labels_metadata():
    export = load("gooddub.pipeline.export")
    cmd = export.mp4_command(Path("in.mp4"), Path("dub.wav"), Path("out.mp4"), "hi", Path("dub.srt"))
    assert "-c:v" in cmd and "copy" in cmd
    assert any("AI-dubbed" in part for part in cmd)
    assert any("hi" in part for part in cmd)


def test_h_export_bundle_writes_all_deliverables(workdir: Path):
    audio = load("gooddub.audio")
    export = load("gooddub.pipeline.export")
    gates = load("qa.gates")
    pcm = audio.PCM(tuple(0.0 for _ in range(24_000)), 24_000, 1)
    (workdir / "take.wav").write_bytes(b"RIFF")
    report = gates.compute_gates(
        lines=[
            {
                "id": 0,
                "start": 0.0,
                "end": 1.0,
                "tempo": 1.0,
                "flags": [],
                "takes": [{"seed": 1, "settings": {"engine": "fixture"}}],
                "selectedTake": "x",
            }
        ],
        mix_metrics={"peak_dbfs": -2.0, "integrated_lufs": None, "true_peak_dbfs": None},
        spotcheck=[0],
    )
    with pytest.raises(RuntimeError, match="QA report is incomplete"):
        export.export_bundle(
            project={"project": {"id": "m0", "consent": True}},
            lines=[{"id": 0, "start": 0.0, "end": 1.0, "translation": "नमस्ते"}],
            takes=[workdir / "take.wav"],
            final_pcm=pcm,
            target_lang="hi",
            report={"G1": "unmeasured"},
            out_dir=workdir / "out",
        )
    bundle = export.export_bundle(
        project={"project": {"id": "m0", "consent": True}},
        lines=[{"id": 0, "start": 0.0, "end": 1.0, "translation": "नमस्ते"}],
        takes=[workdir / "take.wav"],
        final_pcm=pcm,
        target_lang="hi",
        report=report,
        out_dir=workdir / "out",
    )
    for item in ("dub.wav", "dub.srt", "project.json", "qa_report.json", "takes.zip"):
        assert (bundle.out_dir / item).is_file()


# Cross-cutting laws.
def test_x_atomic_store_keeps_backup_and_resumes(workdir: Path):
    store = load("gooddub.store")
    atomic = store.AtomicJsonStore(workdir)
    atomic.write("project.json", {"line": 1})
    atomic.write("project.json", {"line": 2})
    assert atomic.read("project.json") == {"line": 2}
    assert (workdir / "project.json.bak").read_text(encoding="utf-8").find('"line": 1') >= 0
    assert store.completed_line_ids({"lines": [{"id": 0, "selectedTake": "a"}, {"id": 1, "selectedTake": None}]}) == {0}


def test_x_stage_cache_is_content_and_settings_keyed(workdir: Path):
    cache = load("gooddub.cache")
    stage = cache.StageCache(workdir / "cache")
    calls = []

    def work():
        calls.append(1)
        return {"value": 42}

    first = stage.get_or_compute("ingest", b"audio", {"rate": 16000}, work)
    second = stage.get_or_compute("ingest", b"audio", {"rate": 16000}, work)
    stage.get_or_compute("ingest", b"audio", {"rate": 48000}, work)
    assert first == second == {"value": 42}
    assert len(calls) == 2


def test_x_bus_cancel_is_observable():
    bus = load("gooddub.bus")
    events = []
    event_bus = bus.EventBus()
    event_bus.subscribe(lambda event: events.append(event))
    event_bus.emit("synth", 1, 2, "line")
    token = bus.CancellationToken()
    token.cancel("user")
    with pytest.raises(bus.CancelledError):
        token.check()
    assert events and events[0].stage == "synth"


class _FakeCuda:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def is_bf16_supported(including_emulation: bool = True):
        return False

    @staticmethod
    def empty_cache():
        return None

    @staticmethod
    def reset_peak_memory_stats():
        return None

    @staticmethod
    def max_memory_allocated():
        return 1024 * 1024

    @staticmethod
    def synchronize():
        return None


class _FakeTorch:
    float16 = "float16"
    bfloat16 = "bfloat16"
    cuda = _FakeCuda()

    class _NoFlash:
        @staticmethod
        def is_flash_attention_available():
            return False

    backends = SimpleNamespace(cuda=_NoFlash)

    @staticmethod
    def inference_mode():
        class _Ctx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        return _Ctx()


def test_x_vram_manager_allows_only_one_heavy_model():
    vram = load("gooddub.vram")
    released = []
    manager = vram.VRAMManager(torch_module=_FakeTorch, unload_hook=released.append)
    manager.acquire("asr", lambda: object(), heavy=True)
    second = manager.acquire("llm", lambda: object(), heavy=True)
    assert "asr" in released
    assert manager.get("asr") is None
    assert manager.get("llm") is second
    small = manager.acquire("embedding", lambda: object(), heavy=False)
    assert manager.get("llm") is second
    assert manager.get("embedding") is small
    assert vram.assert_t4_runtime(_FakeTorch) is True


def _cuda_namespace(capability, bf16_hardware, emulate_bf16=True):
    return SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda device=0: capability,
        # Real torch semantics: the zero-arg call defaults to including_emulation=True.
        # On a genuine T4 (torch 2.6) that returns True while native bf16 does not exist.
        is_bf16_supported=lambda including_emulation=True: (
            bf16_hardware if not including_emulation else (bf16_hardware or emulate_bf16)
        ),
    )


def _torch_namespace(cuda):
    return SimpleNamespace(
        cuda=cuda,
        backends=SimpleNamespace(
            cuda=SimpleNamespace(is_flash_attention_available=lambda: False)
        ),
    )


def test_t4_runtime_accepts_real_t4_when_torch_reports_bf16_emulation():
    vram = load("gooddub.vram")
    # Colab T4, torch 2.6: cuda.is_bf16_supported() (default = including emulation) is True
    # even though the GPU has no native bf16. The guard must accept this exact GPU.
    torch_fake = _torch_namespace(_cuda_namespace(capability=(7, 5), bf16_hardware=False))
    assert vram.assert_t4_runtime(torch_fake) is True


def test_t4_runtime_rejects_non_turing_gpu_with_capability_message():
    vram = load("gooddub.vram")
    # Ampere+ must be rejected for being the wrong GPU, not with a misleading bf16 message.
    torch_fake = _torch_namespace(_cuda_namespace(capability=(8, 0), bf16_hardware=True))
    with pytest.raises(RuntimeError, match="compute capability"):
        vram.assert_t4_runtime(torch_fake)


def test_t4_runtime_rejects_native_bf16_even_on_turing_capability():
    vram = load("gooddub.vram")
    torch_fake = _torch_namespace(_cuda_namespace(capability=(7, 5), bf16_hardware=True))
    with pytest.raises(RuntimeError, match="bf16"):
        vram.assert_t4_runtime(torch_fake)


def _flash_backends(availability, enforceable=True, enforce_works=True):
    calls = []

    def enable_flash_sdp(flag):
        calls.append(flag)
        if enforce_works:
            state["enabled"] = flag

    state = {"enabled": True}
    ns = SimpleNamespace(
        is_flash_attention_available=lambda: availability,  # build-time flag, like Colab's torch
        enable_flash_sdp=enable_flash_sdp if enforceable else None,
        flash_sdp_enabled=lambda: state["enabled"],
    )
    return ns, calls


def _torch_with_backends(backends_cuda):
    return SimpleNamespace(cuda=_cuda_namespace(capability=(7, 5), bf16_hardware=False),
                           backends=SimpleNamespace(cuda=backends_cuda))


def test_t4_runtime_disables_flash_sdp_instead_of_rejecting_real_t4():
    vram = load("gooddub.vram")
    # Colab reality: is_flash_attention_available() is a BUILD flag — True on the T4.
    # The guard must enforce the law (disable the flash SDP backend) and pass.
    backends, calls = _flash_backends(availability=True, enforceable=True, enforce_works=True)
    assert vram.assert_t4_runtime(_torch_with_backends(backends)) is True
    assert calls == [False]
    assert backends.flash_sdp_enabled() is False


def test_t4_runtime_raises_when_flash_sdp_cannot_be_disabled():
    vram = load("gooddub.vram")
    backends, _ = _flash_backends(availability=True, enforceable=True, enforce_works=False)
    with pytest.raises(RuntimeError, match="disable"):
        vram.assert_t4_runtime(_torch_with_backends(backends))


def test_t4_runtime_falls_back_to_detect_when_no_enforcement_api():
    vram = load("gooddub.vram")
    # Old torch without enable_flash_sdp: detection fallback must still forbid flash.
    backends, _ = _flash_backends(availability=True, enforceable=False)
    with pytest.raises(RuntimeError, match="flash"):
        vram.assert_t4_runtime(_torch_with_backends(backends))



def test_x_benchmark_records_real_environment_without_fabricating_vram(workdir: Path):
    bench = load("gooddub.bench")
    recorder = bench.BenchmarkRecorder(workdir / "measurements.jsonl", torch_module=None)
    measurement = recorder.measure("fixture", lambda: 7, engine="fixture", dtype="diagnostic")
    assert measurement.status == "ok"
    assert measurement.cuda_available is False
    assert measurement.peak_vram_mb is None
    rows = [json.loads(line) for line in (workdir / "measurements.jsonl").read_text().splitlines()]
    assert rows[0]["peak_vram_mb"] is None


def test_x_gates_report_card_has_all_eight_gates():
    gates = load("qa.gates")
    report = gates.compute_gates(
        lines=[
            {
                "id": 0,
                "start": 0.0,
                "end": 2.0,
                "tempo": 1.0,
                "flags": [],
                "takes": [{"seed": 1, "settings": {"engine": "fixture"}}],
                "selectedTake": "a",
            }
        ],
        mix_metrics={"peak_dbfs": -2.0, "integrated_lufs": None, "true_peak_dbfs": None},
        spotcheck=[0],
    )
    assert set(report) == {"G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"}
    assert report["G3"]["status"] == "human"
    assert report["G8"]["status"] == "pass"


def test_x_license_deny_list_and_language_coverage():
    config = load("gooddub.config")
    chatterbox = load("gooddub.engines.tts.chatterbox")
    for blocked in ("XTTS-v2", "F5-TTS", "Fish Audio", "NISQA", "Silero TTS"):
        assert any(blocked.lower() in item.lower() for item in config.LICENSE_DENY_LIST)
    with pytest.raises(chatterbox.UnsupportedLanguageError, match="Train_SLP"):
        chatterbox.coverage_check("ur")
    with pytest.raises(chatterbox.UnsupportedLanguageError, match="Hebrew"):
        chatterbox.coverage_check("he")
    assert chatterbox.coverage_check("ja") == "qwen3-tts"


def test_x_pins_and_golden_manifest_are_real():
    root = Path(__file__).resolve().parents[1]
    patch = (root / "patches" / "chatterbox-v3-t4.patch").read_text(encoding="utf-8")
    assert "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18" in patch
    assert "ff1c8ac55a976971245cdd53c18d6131ca00d993" in patch
    assert "float16" in patch
    manifest = json.loads((root / "qa" / "golden" / "m0" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["durationS"] == 60.0
    assert len(manifest["lines"]) == 10
    assert manifest["seed"] == 41231


def test_x_m0_golden_clip_reproduces_byte_identical_outputs(workdir: Path):
    regression = load("qa.golden.regression")
    expected = regression.load_expected()
    result = regression.run_m0_golden(workdir / "golden")
    assert result["lines"] == expected["lines"] == 10
    assert result["seed"] == expected["seed"]
    assert result["dubWavSha256"] == expected["dubWavSha256"]
    assert result["srtSha256"] == expected["srtSha256"]
    assert result["takesZipSha256"] == expected["takesZipSha256"]
    assert result["projectJson"] == expected["projectJson"]
    assert result["qaReport"]["G4"]["status"] == "pass"
    assert result["qaReport"]["G6"]["status"] == "pass"
    assert result["qaReport"]["G7"]["status"] == "pass"
    assert result["qaReport"]["G8"]["status"] == "pass"
    assert result["qaReport"]["G5"]["status"] == "unmeasured"
    assert result["qaReport"]["G3"]["status"] == "human"


def test_x_no_placeholder_code_in_milestone_deliverable():
    root = Path(__file__).resolve().parents[1]
    forbidden = ("TODO", "FIXME", "NotImplementedError", "placeholder", "stub")
    files = sorted((root / "src" / "gooddub").rglob("*.py"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path}: {token}"
        assert "\n        pass\n" not in text
