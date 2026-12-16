"""Emotion to Chatterbox exaggeration mapping. No external emotion model is required."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EmotionProfile:
    emotion: str
    exaggeration: float
    cfg_weight: float = 0.0


# cfg_weight stays at 0 for cross-language dubbing: Resemble AI documents that higher values
# pull the reference accent into the output.
EMOTION_MAP = {
    "neutral": EmotionProfile("neutral", 0.40),
    "happy": EmotionProfile("happy", 0.70),
    "sad": EmotionProfile("sad", 0.25),
    "angry": EmotionProfile("angry", 0.80),
    "excited": EmotionProfile("excited", 0.85),
    "whisper": EmotionProfile("whisper", 0.15),
    "serious": EmotionProfile("serious", 0.45),
}


def resolve_emotion(name: str, bias: float = 0.0) -> EmotionProfile:
    profile = EMOTION_MAP.get(name.lower())
    if profile is None:
        return EmotionProfile("neutral", max(0.05, min(0.95, 0.40 + bias)))
    exaggeration = max(0.05, min(0.95, profile.exaggeration + bias))
    return EmotionProfile(profile.emotion, exaggeration, profile.cfg_weight)


def settings_for_line(line: dict[str, Any]) -> dict[str, Any]:
    profile = resolve_emotion(str(line.get("emotion", "neutral")), float(line.get("exaggerationBias", 0.0)))
    return {
        "emotion": profile.emotion,
        "exaggeration": profile.exaggeration,
        "cfgWeight": profile.cfg_weight,
    }
