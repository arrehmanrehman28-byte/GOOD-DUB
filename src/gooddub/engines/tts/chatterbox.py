"""Chatterbox Multilingual V3 adapter for the free-tier T4 (fp16, SDPA, Perth watermark).

Requirements enforced here:
- the pinned source install + patches/chatterbox-v3-t4.patch must be applied (checked by marker),
- cfg_weight stays 0.0 for cross-language cloning (Resemble AI guidance for accent carry-over),
- every take keeps the inaudible Perth watermark (Chatterbox applies it in generate()),
- only one heavy model resident; unload() frees CUDA memory.
"""

from __future__ import annotations

import gc
import hashlib
import random
from pathlib import Path
from typing import Any

from ...audio import PCM
from ...config import BLOCKED_CHATTERBOX_LANGS, PINNED, QWEN3_TTS_LANGS, SUPPORTED_CHATTERBOX_LANGS
from ...vram import verify_fp16


class UnsupportedLanguageError(RuntimeError):
    """Raised when neither engine can synthesize a target language."""


def coverage_check(language: str) -> str:
    """Return the engine that will synthesize `language`, or raise with the fix path."""
    code = language.lower().split("-")[0]
    if code in SUPPORTED_CHATTERBOX_LANGS and code not in BLOCKED_CHATTERBOX_LANGS:
        return "chatterbox-v3"
    if code in QWEN3_TTS_LANGS:
        return "qwen3-tts"
    if code == "ur":
        raise UnsupportedLanguageError(
            "Urdu is not covered by Chatterbox Multilingual V3 or Qwen3-TTS. GoodDub never promises "
            "quality it cannot measure: use the Studio coverage check, then the Train_SLP.ipynb "
            "T3-only fine-tune route, or pick a covered language."
        )
    if code == "he":
        raise UnsupportedLanguageError(
            "Hebrew is blocked: upstream Chatterbox Hebrew diacritization silently fails without an "
            "external Dicta ONNX model (chatterbox issue #467). Use the Studio coverage check to pick "
            "another engine or language."
        )
    raise UnsupportedLanguageError(
        f"language '{language}' has no pinned engine. Check Studio coverage or extend Train_SLP.ipynb."
    )


def assert_patch_applied() -> None:
    import chatterbox.mtl_tts as mtl_tts

    source = Path(mtl_tts.__file__).read_text(encoding="utf-8")
    if "s3gen_v3.pt" not in source or "float16" not in source:
        raise RuntimeError(
            "chatterbox must be installed from pinned commit "
            f"{PINNED['chatterbox_source_commit']} with patches/chatterbox-v3-t4.patch applied "
            "(fp16 + s3gen_v3.pt + pinned HF revision); found an unpatched install"
        )


class ChatterboxV3Engine:
    def __init__(self, device: str = "cuda", weights_dir: str | Path | None = None) -> None:
        self.name = "chatterbox-v3"
        self.sample_rate = 24_000
        self.watermark = "perth"
        self.device = device
        self.weights_dir = None if weights_dir is None else Path(weights_dir)
        self._model: Any = None
        self._conds_key: tuple[str, float] | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        assert_patch_applied()
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        if self.weights_dir is not None:
            model = ChatterboxMultilingualTTS.from_local(self.weights_dir, self.device, t3_model="v3")
        else:
            model = ChatterboxMultilingualTTS.from_pretrained(torch.device(self.device), t3_model="v3")
        if model.watermarker is None:
            raise RuntimeError("Perth watermarker failed to initialize; refusing to synthesize unwatermarked audio")
        model.conds.to(self.device, dtype=torch.float16)
        self._model = model

    def unload(self) -> None:
        del self._model
        self._model = None
        self._conds_key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def supports_language(self, language: str) -> bool:
        code = language.lower().split("-")[0]
        return coverage_check(code) in {"chatterbox-v3", "qwen3-tts"} or code in SUPPORTED_CHATTERBOX_LANGS

    def _prepare_conditionals(self, ref_path: str | Path, exaggeration: float) -> None:
        import torch

        model = self._model
        digest = hashlib.sha256(Path(ref_path).read_bytes()).hexdigest()
        key = (digest, round(float(exaggeration), 3))
        if self._conds_key == key:
            return
        model.prepare_conditionals(str(ref_path), exaggeration=float(exaggeration))
        model.conds.to(model.device, dtype=torch.float16)
        self._conds_key = key

    def synthesize(self, text: str, ref_path: str | Path, target_lang: str, seed: int, settings: dict[str, Any]) -> PCM:
        import numpy as np
        import torch

        self.load()
        model = self._model
        language_id = coverage_check(target_lang)
        if language_id == "qwen3-tts":
            raise UnsupportedLanguageError(
                f"language '{target_lang}' must be synthesized by the Qwen3-TTS engine, not Chatterbox"
            )
        verify_fp16(model.t3, torch)
        verify_fp16(model.s3gen, torch)
        self._prepare_conditionals(ref_path, float(settings.get("exaggeration", 0.5)))
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            wav = model.generate(
                text,
                language_id=language_id,
                exaggeration=float(settings.get("exaggeration", 0.5)),
                cfg_weight=float(settings.get("cfgWeight", 0.0)),
                temperature=float(settings.get("temperature", 0.8)),
                repetition_penalty=float(settings.get("repetitionPenalty", 1.2)),
                min_p=float(settings.get("minP", 0.05)),
                top_p=float(settings.get("topP", 1.0)),
            )
        if model.watermarker is None:
            raise RuntimeError("watermarker disappeared mid-run")
        samples = [float(value) for value in wav.squeeze(0).tolist()]
        return PCM(tuple(samples), self.sample_rate, 1)
