"""Stage B: deterministic dialogue-line segmentation from word timestamps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..audio import PCM
from ..config import SegmentRuleConfig
from .transcribe import Word

_SENTENCE_MARKS = ".?!।"


@dataclass
class SegmentRules:
    pause_s: float = SegmentRuleConfig().pause_s
    sentence_pause_s: float = SegmentRuleConfig().sentence_pause_s
    max_line_s: float = SegmentRuleConfig().max_line_s
    max_chars: int = SegmentRuleConfig().max_chars
    min_line_s: float = SegmentRuleConfig().min_line_s


@dataclass
class LineDraft:
    id: int
    start: float
    end: float
    slot: float
    text: str
    lang: str = "en"
    rms: float = 0.0
    peak: float = 0.0
    flags: list[str] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    split_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "slot": round(self.slot, 6),
            "text": self.text,
            "lang": self.lang,
            "rms": round(self.rms, 6),
            "peak": round(self.peak, 6),
            "flags": list(self.flags),
            "words": [word.to_dict() for word in self.words],
            "splitReason": self.split_reason,
        }


def _ends_sentence(text: str) -> bool:
    stripped = text.rstrip()
    return bool(stripped) and stripped[-1] in _SENTENCE_MARKS


def _text(words: list[Word]) -> str:
    return " ".join(word.text.strip() for word in words).strip()


def _group_words(words: list[Word], rules: SegmentRules) -> list[tuple[list[Word], str]]:
    groups: list[tuple[list[Word], str]] = []
    current: list[Word] = []
    for word in words:
        if not current:
            current = [word]
            continue
        previous = current[-1]
        gap = word.start - previous.end
        candidate = _text(current + [word])
        duration = word.end - current[0].start
        reason = ""
        if gap >= rules.pause_s:
            reason = "pause"
        elif gap >= rules.sentence_pause_s and _ends_sentence(previous.text):
            reason = "sentence"
        elif duration > rules.max_line_s or len(candidate) > rules.max_chars:
            reason = "hard_cap"
        if reason:
            groups.append((current, reason))
            current = [word]
        else:
            current.append(word)
    if current:
        groups.append((current, "end"))
    return groups


def _merge_short(groups: list[tuple[list[Word], str]], rules: SegmentRules) -> list[tuple[list[Word], str]]:
    merged: list[tuple[list[Word], str]] = []
    for words, reason in groups:
        if merged:
            previous_words, previous_reason = merged[-1]
            previous_text = _text(previous_words)
            current_text = _text(words)
            previous_duration = previous_words[-1].end - previous_words[0].start
            current_duration = words[-1].end - words[0].start
            gap = words[0].start - previous_words[-1].end
            combined_duration = words[-1].end - previous_words[0].start
            if (
                previous_duration < rules.min_line_s
                and current_duration < rules.min_line_s
                and gap <= 1.0
                and not _ends_sentence(previous_text)
                and not _ends_sentence(current_text)
                and len(previous_text) + len(current_text) + 1 <= rules.max_chars
                and combined_duration <= rules.max_line_s
            ):
                merged[-1] = (previous_words + words, f"{previous_reason}+merge_short")
                continue
        merged.append((words, reason))
    return merged


def segment_words(
    words: list[Word],
    rules: SegmentRules | None = None,
    pcm: PCM | None = None,
    lang: str = "en",
) -> list[LineDraft]:
    active = rules or SegmentRules()
    if not words:
        return []
    ordered = sorted(words, key=lambda item: (item.start, item.end))
    groups = _merge_short(_group_words(ordered, active), active)
    drafts: list[LineDraft] = []
    for index, (group, reason) in enumerate(groups):
        start = group[0].start
        end = group[-1].end
        slot = max(0.0, end - start)
        flags: list[str] = []
        if slot < active.min_line_s or "merge_short" in reason:
            flags.append("very_short")
        rms = 0.0
        peak = 0.0
        if pcm is not None:
            clip = pcm.slice(start, end)
            rms = clip.rms()
            peak = clip.peak()
            if rms > 0.22 and peak > 0.95:
                flags.append("noisy")
            if rms > 0.08 and slot < 1.0:
                flags.append("music_bleed")
        drafts.append(
            LineDraft(
                id=index,
                start=start,
                end=end,
                slot=slot,
                text=_text(group),
                lang=lang,
                rms=rms,
                peak=peak,
                flags=flags,
                words=list(group),
                split_reason=reason,
            )
        )
    return drafts
