"""Stage C: local-LLM translation with context, glossary, length budgets, and memory."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..cache import TranslationMemory, canonical_hash
from ..config import LANGUAGE_NAMES, SPEAKING_RATE_CHARS_PER_S

PROMPT_I18N = {
    "en": {
        "system": "You are GoodDub's dubbing translator. Write spoken {target} that fits the slot.",
        "instruction": "Return JSON only. Keep names and glossary terms. Localize numbers and units.",
        "fit": "Each line must fit its character budget; also give a shorter spoken variant.",
    },
    "hi": {
        "system": "आप GoodDub के डबिंग अनुवादक हैं। बोली जाने वाली {target} लिखें जो समय-खंड में फिट हो।",
        "instruction": "केवल JSON दें। नाम और शब्दकोश के शब्द सुरक्षित रखें। अंक और इकाइयाँ स्थानीय रूप में लिखें।",
        "fit": "हर पंक्ति अपने अक्षर-बजट में फिट हो; साथ में एक छोटा बोला जाने वाला विकल्प दें।",
    },
    "fr": {
        "system": "Vous êtes le traducteur de doublage GoodDub. Écrivez du {target} parlé qui tient dans le créneau.",
        "instruction": "Répondez uniquement en JSON. Conservez les noms et le glossaire. Localisez nombres et unités.",
        "fit": "Chaque ligne respecte son budget de caractères; proposez aussi une variante plus courte.",
    },
    "es": {
        "system": "Eres el traductor de doblaje de GoodDub. Escribe {target} hablado que quepa en el espacio.",
        "instruction": "Devuelve solo JSON. Conserva nombres y glosario. Localiza números y unidades.",
        "fit": "Cada línea cabe en su presupuesto de caracteres; incluye una variante hablada más corta.",
    },
    "ur": {
        "system": "آپ GoodDub کے ڈبنگ مترجم ہیں۔ ایسی بولی جانے والی {target} لکھیں جو وقت میں سمائے۔",
        "instruction": "صرف JSON دیں۔ نام اور لغت کی اصطلاحات برقرار رکھیں۔ اعداد اور اکائیاں مقامی کریں۔",
        "fit": "ہر سطر اپنے حروف کے بجٹ میں ہو؛ ایک مختصر بولی جانے والی صورت بھی دیں۔",
    },
}


@dataclass
class TranslationRequest:
    lines: list[dict[str, Any]]
    target_lang: str
    source_lang: str = "en"
    video_topic: str = ""
    glossary: list[dict[str, Any]] = field(default_factory=list)
    style_directive: str | None = None


@dataclass
class TranslationResult:
    id: int
    text: str
    short: str
    budget_chars: int
    model: str = "qwen3-8b-q4"
    seed: int = 0
    settings: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "short": self.short,
            "budgetChars": self.budget_chars,
            "model": self.model,
            "seed": self.seed,
            "settings": dict(self.settings),
        }


class TranslationError(RuntimeError):
    """Raised when a local LLM cannot produce valid, in-budget JSON after retries."""


def budget_chars(slot_s: float, target_lang: str) -> int:
    rate = SPEAKING_RATE_CHARS_PER_S.get(target_lang, SPEAKING_RATE_CHARS_PER_S["default"])
    return max(1, int(slot_s * rate * 0.92))


def _language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, code)


def _prompt(code: str) -> dict[str, str]:
    return PROMPT_I18N.get(code, PROMPT_I18N["en"])


def build_batch_messages(request: TranslationRequest, budgets: Sequence[int]) -> list[dict[str, str]]:
    prompt = _prompt(request.target_lang)
    target_name = _language_name(request.target_lang)
    source_name = _language_name(request.source_lang)
    system = prompt["system"].format(target=target_name)
    payload = {
        "sourceLanguage": source_name,
        "targetLanguage": target_name,
        "videoTopic": request.video_topic,
        "glossary": request.glossary,
        "styleDirective": request.style_directive,
        "instruction": prompt["instruction"],
        "fit": prompt["fit"],
        "lines": [
            {
                "id": int(line["id"]),
                "text": str(line.get("text", "")),
                "slot": float(line.get("slot", 0.0)),
                "budgetChars": int(budget),
                "contextBefore": [str(item.get("text", "")) for item in request.lines[max(0, index - 2) : index]],
                "contextAfter": [str(item.get("text", "")) for item in request.lines[index + 1 : index + 3]],
            }
            for index, (line, budget) in enumerate(zip(request.lines, budgets))
        ],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def translation_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "translations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "text": {"type": "string"},
                        "short": {"type": "string"},
                    },
                    "required": ["id", "text", "short"],
                },
            }
        },
        "required": ["translations"],
    }


def parse_translation_json(payload: str, expected_ids: Sequence[int], budgets: dict[int, int]) -> dict[int, TranslationResult]:
    data = json.loads(payload)
    items = data.get("translations") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("translation JSON must contain a translations array")
    parsed: dict[int, TranslationResult] = {}
    for item in items:
        line_id = int(item["id"])
        text = str(item["text"]).strip()
        short = str(item.get("short", text)).strip()
        budget = int(budgets[line_id])
        if not text:
            raise ValueError(f"line {line_id} has empty translation")
        if len(text) > budget:
            raise ValueError(f"line {line_id} exceeds {budget} characters")
        parsed[line_id] = TranslationResult(line_id, text, short, budget)
    if set(parsed) != set(expected_ids):
        raise ValueError(f"expected ids {sorted(expected_ids)}, got {sorted(parsed)}")
    return parsed


def _context_hash(lines: list[dict[str, Any]], index: int) -> str:
    before = [str(item.get("text", "")) for item in lines[max(0, index - 2) : index]]
    after = [str(item.get("text", "")) for item in lines[index + 1 : index + 3]]
    return canonical_hash(before, after)


def translate_lines(
    engine: Any,
    request: TranslationRequest,
    budgets: Sequence[int],
    memory: TranslationMemory,
    ctx: Any,
    retries: int = 2,
) -> list[TranslationResult]:
    glossary_hash = canonical_hash(request.glossary, request.video_topic, request.style_directive)
    results: dict[int, TranslationResult] = {}
    for offset in range(0, len(request.lines), 12):
        batch = request.lines[offset : offset + 12]
        batch_budgets = list(budgets[offset : offset + 12])
        for index, line in enumerate(batch, start=offset):
            cached = memory.get(str(line.get("text", "")), _context_hash(request.lines, index), glossary_hash)
            if cached is not None:
                results[int(line["id"])] = TranslationResult(
                    int(line["id"]), cached, cached, int(budgets[index]), model="translation-memory"
                )
        missing = [line for line in batch if int(line["id"]) not in results]
        if not missing:
            continue
        missing_budgets = [int(budgets[offset + batch.index(line)]) for line in missing]
        sub_request = TranslationRequest(
            lines=missing,
            target_lang=request.target_lang,
            source_lang=request.source_lang,
            video_topic=request.video_topic,
            glossary=request.glossary,
            style_directive=request.style_directive,
        )
        expected_ids = [int(line["id"]) for line in missing]
        last_error = ""
        for attempt in range(retries + 1):
            if ctx.cancel is not None:
                ctx.cancel.check()
            active_budgets = [max(1, int(value * (1.0 - 0.1 * attempt))) for value in missing_budgets]
            messages = build_batch_messages(sub_request, active_budgets)
            if attempt > 0:
                messages[1]["content"] += f"\nRetry {attempt}: reduce length further and return JSON only."
            response = engine.translate(messages, translation_schema(), seed=1000 + offset + attempt)
            try:
                parsed = parse_translation_json(response, expected_ids, dict(zip(expected_ids, active_budgets)))
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                continue
            for line_id, item in parsed.items():
                item.model = getattr(engine, "name", "unknown")
                item.seed = 1000 + offset + attempt
                item.settings = {"provider": "local", "schema": "json_object", "attempt": attempt}
                results[line_id] = item
                original = next(line for line in batch if int(line["id"]) == line_id)
                memory.put(
                    str(original.get("text", "")),
                    _context_hash(request.lines, offset + batch.index(original)),
                    glossary_hash,
                    item.text,
                )
            break
        else:
            raise TranslationError(f"translation failed after {retries + 1} attempts: {last_error}")
        if ctx.bus is not None:
            ctx.bus.emit("translate", offset + len(batch), len(request.lines), "batch translated")
    return [results[int(line["id"])] for line in request.lines]
