"""Optional OpenAI-compatible accelerant. Off by default; a free key is never required."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


class OpenAICompatEngine:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: int = 60,
    ) -> None:
        self.name = "openai-compatible"
        resolved = api_key or os.environ.get("GOODDUB_ACCELERANT_KEY", "")
        if not resolved:
            raise RuntimeError(
                "OpenAI-compatible accelerant is off by default; set GOODDUB_ACCELERANT_KEY to enable it. "
                "GoodDub never requires a key: the local Qwen3-8B path is the default."
            )
        self.api_key = resolved
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    @property
    def settings(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "model": self.model,
            "baseUrl": self.base_url,
            "optional": True,
            "keySource": "GOODDUB_ACCELERANT_KEY",
        }

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def translate(self, messages: list[dict[str, str]], schema: dict[str, Any], seed: int = 0) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "seed": seed or 41231,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            data = json.loads(response.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("accelerant returned no choices")
        text = str(choices[0].get("message", {}).get("content", "")).strip()
        json.loads(text)
        return text
