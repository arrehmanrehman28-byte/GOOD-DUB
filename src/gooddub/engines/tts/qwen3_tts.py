"""Qwen3-TTS 0.6B fallback adapter (Apache-2.0) for languages Chatterbox cannot front-end.

The upstream README defaults to bf16 + flash-attention; on the free T4 this adapter forces
float16 with the SDPA attention implementation. Weights revision is pinned in config.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from ...audio import PCM
from ...config import PINNED


class Qwen3TTSEngine:
    def __init__(self, device: str = "cuda", model_dir: str | Path | None = None) -> None:
        self.name = "qwen3-tts"
        self.sample_rate = 24_000
        self.watermark = "perth"
        self.device = device
        self.model_dir = None if model_dir is None else Path(model_dir)
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from qwen_tts import Qwen3TTSModel

        source = str(self.model_dir) if self.model_dir is not None else (
            f"Qwen/Qwen3-TTS-12Hz-0.6B-Base@{PINNED['qwen3_tts_hf_revision']}"
        )
        self._model = Qwen3TTSModel.from_pretrained(
            source,
            dtype=torch.float16,
            attn_implementation="sdpa",
            device_map=self.device,
        )
        self._model.eval()

    def unload(self) -> None:
        del self._model
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def supports_language(self, language: str) -> bool:
        from ...engines.tts.chatterbox import coverage_check

        code = language.lower().split("-")[0]
        try:
            return coverage_check(code) == "qwen3-tts"
        except Exception:
            return False

    def synthesize(self, text: str, ref_path: str | Path, target_lang: str, seed: int, settings: dict[str, Any]) -> PCM:
        import torch

        self.load()
        model = self._model
        language = target_lang.lower().split("-")[0]
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            wavs, sample_rate = model.generate(
                text=[text],
                language=language,
                speaker=ref_path if ref_path is not None else None,
                dtype=torch.float16,
            )
        wav = wavs[0]
        samples = [float(value) for value in wav.tolist()]
        return PCM(tuple(samples), int(sample_rate), 1)
