"""Pinned versions, immutable model revisions, and T4-safe defaults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VERSION = "0.1.0-m0"

T4 = {
    "vram_gb": 16.0,
    "peak_vram_budget_gb": 6.5,
    "system_ram_gb": 12.7,
    "compute_capability": (7, 5),
    "dtype": "float16",
    "attention": "sdpa",
    "flash_attn": False,
    "bf16": False,
}

PINNED: dict[str, Any] = {
    "python": "3.11",
    "torch": "2.6.0",
    "torchaudio": "2.6.0",
    "transformers": "5.2.0",
    "faster_whisper": "1.2.1",
    "ctranslate2": "4.7.1",
    "llama_cpp_python": "0.3.38",
    "gradio": "5.49.1",
    "chatterbox_source_commit": "ab55923c27757c90cfcc407baa57dc25a7d25217",
    "perth_source_commit": "ff1c8ac55a976971245cdd53c18d6131ca00d993",
    "qwen3_tts_source_commit": "022e286b98fbec7e1e916cb940cdf532cd9f488e",
    "chatterbox_hf_revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
    "qwen3_gguf_revision": "7c41481f57cb95916b40956ab2f0b139b296d974",
    "qwen3_tts_hf_revision": "5d83992436eae1d760afd27aff78a71d676296fc",
}

PINNED_WEIGHTS: dict[str, dict[str, str]] = {
    "Qwen3-8B-Q4_K_M.gguf": {
        "repo": "Qwen/Qwen3-8B-GGUF",
        "revision": PINNED["qwen3_gguf_revision"],
        "sha256": "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
        "license": "Apache-2.0",
    },
    "t3_mtl23ls_v3.safetensors": {
        "repo": "ResembleAI/chatterbox",
        "revision": PINNED["chatterbox_hf_revision"],
        "sha256": "5abca8321ede76f8e61f1cc0d19aea6c946b28871017ce8726f8a69203f05953",
        "license": "MIT",
    },
    "s3gen_v3.pt": {
        "repo": "ResembleAI/chatterbox",
        "revision": PINNED["chatterbox_hf_revision"],
        "sha256": "f7abce4b196dae2d08d9296cbebc6521b046079577643b42a19a03499d08721e",
        "license": "MIT",
    },
    "ve.pt": {
        "repo": "ResembleAI/chatterbox",
        "revision": PINNED["chatterbox_hf_revision"],
        "sha256": "4b16d836bc598509860f6fa068165a8bb5e9ac84f05582dfcf278a5a372879f1",
        "license": "MIT",
    },
    "conds.pt": {
        "repo": "ResembleAI/chatterbox",
        "revision": PINNED["chatterbox_hf_revision"],
        "sha256": "6552d70568833628ba019c6b03459e77fe71ca197d5c560cef9411bee9d87f4e",
        "license": "MIT",
    },
}

LICENSE_DENY_LIST = (
    "XTTS-v2",
    "Coqui XTTS-v2",
    "F5-TTS weights",
    "Fish Audio / OpenAudio",
    "NISQA weights",
    "Silero TTS non-commercial models",
    "CC-BY-NC weights",
    "GPL-3.0 pykakasi",
    "AGPL-3.0 russian_text_stresser",
    "dicta_onnx with unclear model terms",
)

# Language names are used in prompts and CLI messages. This is not a translation of the UI; it
# prevents English-only prompt construction and gives the local LLM the target language in its
# own script.
LANGUAGE_NAMES = {
    "ar": "العربية",
    "da": "dansk",
    "de": "Deutsch",
    "el": "Ελληνικά",
    "en": "English",
    "es": "español",
    "fi": "suomi",
    "fr": "français",
    "he": "עברית",
    "hi": "हिंदी",
    "it": "italiano",
    "ja": "日本語",
    "ko": "한국어",
    "ms": "Bahasa Melayu",
    "nl": "Nederlands",
    "no": "norsk",
    "pl": "polski",
    "pt": "português",
    "ru": "русский",
    "sv": "svenska",
    "sw": "Kiswahili",
    "tr": "Türkçe",
    "ur": "اردو",
    "zh": "中文",
}

SPEAKING_RATE_CHARS_PER_S = {"default": 14.0, "hi": 12.0, "ur": 12.0, "zh": 8.0, "ja": 8.0}

SUPPORTED_CHATTERBOX_LANGS = frozenset(LANGUAGE_NAMES.keys()) - {"ur"}

# Front ends that need a denied dependency, a broken Hebrew diacritizer, or a checkpoint with
# published quality too poor to promise. Qwen3-TTS covers four of these under Apache-2.0.
BLOCKED_CHATTERBOX_LANGS = frozenset({"ja", "zh", "ko", "ru", "he"})
QWEN3_TTS_LANGS = frozenset({"zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"})

# Published upstream CER caveats are not GoodDub measurements. They are shown to users so the
# CLI never promises a quality bar the pinned checkpoint cannot meet.
UPSTREAM_QUALITY_CAVEATS = {
    "hi": "Resemble AI reports 6–8% CER for base Hindi V3; verify with back-transcription.",
    "ko": "Resemble AI reports very high Korean CER; use the Apache-2.0 Qwen3-TTS fallback.",
    "fi": "Resemble AI reports elevated Finnish CER; verify with back-transcription.",
    "ja": "Resemble AI reports elevated Japanese CER; use the Apache-2.0 Qwen3-TTS fallback.",
    "zh": "Chinese needs the MIT spacy-pkuseg front end; use Qwen3-TTS when its quality is better.",
    "he": "Upstream Hebrew diacritization is broken without an external model; blocked.",
    "ru": "Russian stress front end is AGPL-3.0; use the Apache-2.0 Qwen3-TTS fallback.",
}

DEFAULT_SETTINGS = {
    "tts": "chatterbox-v3",
    "translator": "qwen3-8b-q4",
    "takes": 1,
    "maxTempo": 1.35,
    "mixMode": "studioBed",
    "loudness": "-16LUFS",
    "voiceMemory": False,
    "demucs": "auto",
    "globalOffsetMs": 0,
    "globalTempoBias": 1.0,
    "nCtx": 8192,
    "batchSize": 12,
    "maxTtsChars": 250,
}


@dataclass(frozen=True)
class SegmentRuleConfig:
    pause_s: float = 0.45
    sentence_pause_s: float = 0.25
    max_line_s: float = 15.0
    max_chars: int = 200
    min_line_s: float = 0.6


@dataclass(frozen=True)
class T4RuntimeConfig:
    dtype: str = T4["dtype"]
    peak_vram_budget_gb: float = T4["peak_vram_budget_gb"]
    attention: str = T4["attention"]
    flash_attn: bool = T4["flash_attn"]
    bf16: bool = T4["bf16"]
    n_ctx: int = DEFAULT_SETTINGS["nCtx"]
