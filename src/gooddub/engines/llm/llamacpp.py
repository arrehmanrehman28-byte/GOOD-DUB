"""llama.cpp Qwen3-8B Q4_K_M adapter for the local translation stage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ...config import PINNED, PINNED_WEIGHTS, T4


class LlamaCppEngine:
    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 8192,
        n_gpu_layers: int = -1,
        seed: int = 41231,
        llama: Any = None,
    ) -> None:
        self.name = "qwen3-8b-q4-llamacpp"
        self.model_path = Path(model_path)
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.seed = seed
        self._llama = llama
        self._model: Any = None

    @property
    def settings(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "model": self.model_path.name,
            "sha256": PINNED_WEIGHTS["Qwen3-8B-Q4_K_M.gguf"]["sha256"],
            "revision": PINNED["qwen3_gguf_revision"],
            "nCtx": self.n_ctx,
            "nGpuLayers": self.n_gpu_layers,
            "flashAttn": False,
            "dtype": "Q4_K_M",
            "library": f"llama-cpp-python=={PINNED['llama_cpp_python']}",
        }

    def load(self) -> None:
        if self._model is not None:
            return
        if self._llama is None:
            from llama_cpp import Llama

            self._llama = Llama
        self._model = self._llama(
            model_path=str(self.model_path),
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            seed=self.seed,
            flash_attn=False,
            verbose=False,
        )

    def unload(self) -> None:
        del self._model
        self._model = None

    def translate(self, messages: list[dict[str, str]], schema: dict[str, Any], seed: int = 0) -> str:
        self.load()
        if self._model is None:
            raise RuntimeError("llama.cpp model failed to load")
        response = self._model.create_chat_completion(
            messages=messages,
            response_format={"type": "json_object", "schema": schema},
            seed=seed if seed else self.seed,
            temperature=0.2,
            top_p=0.9,
            max_tokens=2048,
        )
        choices = response.get("choices") or []
        if not choices:
            raise RuntimeError("llama.cpp returned no choices")
        text = str(choices[0].get("message", {}).get("content", "")).strip()
        if not text:
            raise RuntimeError("llama.cpp returned an empty completion")
        json.loads(text)
        return text
