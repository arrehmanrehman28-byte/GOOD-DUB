"""Studio state transforms: pure, one-line-at-a-time, undo-safe.

Every Studio button maps to one function here. Pure transforms take a project dict and return
an updated dict without touching disk or models; audio-touching actions (`regenerate_line`)
talk to the session engine for exactly one line — the whole pipeline is never re-run.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .bus import EventBus
from .cache import StageCache
from .pipeline.fit import fit_take
from .pipeline.synth import SynthesisRequest, synthesize_line
from .store import AtomicJsonStore, checkpoint_line

# One-click fixer per QA flag (pipeline.fit.FIXERS). Values are studio actions:
# pure state transforms run immediately; anything needing synthesis queues a seed bump and
# the caller runs regenerate_line.
FIXER_ACTIONS = {
    "+Ns long": "apply_shorter+fit",
    "-Ns short": "pad",
    "collision": "nudge",
    "back-check failed": "retry_new_seed",
    "low similarity": "select_ref",
    "noisy ref": "replace_ref",
    "music_bleed": "replace_ref",
    "very_short": "borrow_ref",
    "mid-word cut": "adjust_end",
    "tempo rail": "apply_shorter+fit",
    "low MOS": "retry_new_seed",
    "repetition": "retry_new_seed",
    "possible truncation": "retry_new_seed",
    "clipped words": "gain_down",
}


class StudioError(RuntimeError):
    pass


def _line(project: dict[str, Any], line_id: int) -> dict[str, Any]:
    for line in project.get("lines", []):
        if int(line["id"]) == int(line_id):
            return line
    raise ValueError(f"no line with id {line_id}")


def _next_line_id(project: dict[str, Any]) -> int:
    return max((int(line["id"]) for line in project.get("lines", [])), default=-1) + 1


def _new_seed(line: dict[str, Any], seed_base: int) -> int:
    return int(seed_base) + int(line["id"]) * 7919 + len(line.get("takes", [])) * 104729


# --- pure state transforms ---------------------------------------------------------------

def edit_translation(project: dict[str, Any], line_id: int, text: str) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    line["translation"] = text.strip()
    line["status"] = "edited"
    line["flags"] = [flag for flag in line.get("flags", []) if flag != "back-check failed"]
    return updated


def apply_shorter(project: dict[str, Any], line_id: int) -> dict[str, Any]:
    """Apply the precomputed AI shorter suggestion (computed at translate time)."""
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    suggestion = str(line.get("shortSuggestion", "")).strip()
    if not suggestion:
        raise StudioError(f"line {line_id} has no shorter suggestion")
    line["translation"] = suggestion
    line["status"] = "edited"
    line["flags"] = [flag for flag in line.get("flags", []) if flag not in {"+0.1s long", "tempo rail"}]
    return updated


def split_line(project: dict[str, Any], line_id: int, fraction: float = 0.5) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    start = float(line["start"])
    end = float(line["end"])
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1")
    words = line.get("words") or []
    midpoint = start + (end - start) * fraction
    if words:
        best = min(words, key=lambda word: abs((float(word["start"]) + float(word["end"])) / 2 - midpoint))
        midpoint = float(best["end"])
    if midpoint <= start + 0.05 or midpoint >= end - 0.05:
        raise StudioError(f"line {line_id} is too short to split")
    translation = str(line.get("translation", ""))
    head, tail = _split_translation(translation)
    new_id = _next_line_id(updated)
    line.update(
        {
            "end": round(midpoint, 6),
            "slot": round(midpoint - start, 6),
            "translation": head,
            "takes": [],
            "selectedTake": None,
            "status": "edited",
            "flags": list({*line.get("flags", []), "split"}),
            "approved": False,
            "locked": False,
        }
    )
    updated["lines"].append(
        {
            **{key: value for key, value in line.items() if key not in {"id", "start", "end", "slot", "translation", "takes", "selectedTake", "status", "flags", "approved", "locked", "words", "note"}},
            "id": new_id,
            "start": round(midpoint, 6),
            "end": end,
            "slot": round(end - midpoint, 6),
            "translation": tail,
            "takes": [],
            "selectedTake": None,
            "status": "edited",
            "flags": ["split"],
            "approved": False,
            "locked": False,
            "words": [],
            "note": "",
        }
    )
    return updated


def _split_translation(translation: str) -> tuple[str, str]:
    text = translation.strip()
    for mark in ("।", ".", "!", "?"):
        index = text.find(mark)
        if 0 < index < len(text) - 1:
            return text[: index + 1].strip(), text[index + 1 :].strip()
    return text, ""


def merge_lines(project: dict[str, Any], id_a: int, id_b: int) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    a = _line(updated, id_a)
    b = _line(updated, id_b)
    first, second = sorted((a, b), key=lambda item: float(item["start"]))
    if second is first:
        raise StudioError("cannot merge a line with itself")
    first["end"] = second["end"]
    first["slot"] = round(float(first["end"]) - float(first["start"]), 6)
    first["text"] = " ".join(part for part in (str(first.get("text", "")), str(second.get("text", ""))) if part)
    first["translation"] = " ".join(part for part in (str(first.get("translation", "")), str(second.get("translation", ""))) if part)
    first["words"] = list(first.get("words", [])) + list(second.get("words", []))
    first["takes"] = []
    first["selectedTake"] = None
    first["status"] = "edited"
    first["flags"] = list({*first.get("flags", []), "merged"})
    first["approved"] = False
    first["locked"] = False
    updated["lines"] = [line for line in updated["lines"] if int(line["id"]) != int(second["id"])]
    return updated


def nudge_start(project: dict[str, Any], line_id: int, ms: int) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    line["offsetMs"] = int(line.get("offsetMs", 0)) + int(ms)
    return updated


def set_offset(project: dict[str, Any], line_id: int, ms: int) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    _line(updated, line_id)["offsetMs"] = int(ms)
    return updated


def set_gain(project: dict[str, Any], line_id: int, db: float) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    _line(updated, line_id)["gainDb"] = float(db)
    return updated


def set_tempo_bias(project: dict[str, Any], line_id: int, tempo: float) -> dict[str, Any]:
    if not 0.9 <= float(tempo) <= 1.35:
        raise ValueError("tempo must stay within 0.90–1.35")
    updated = copy.deepcopy(project)
    _line(updated, line_id)["tempo"] = float(tempo)
    return updated


def set_emotion(project: dict[str, Any], line_id: int, emotion: str, exaggeration: float) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    line["emotion"] = str(emotion)
    line["exaggeration"] = float(max(0.05, min(0.95, exaggeration)))
    return updated


def set_note(project: dict[str, Any], line_id: int, note: str) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    _line(updated, line_id)["note"] = str(note)
    return updated


def set_ref(project: dict[str, Any], line_id: int, ref_path: str, mode: str = "upload") -> dict[str, Any]:
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    line["voiceId"] = str(ref_path)
    line["refMode"] = str(mode)
    line["flags"] = [flag for flag in line.get("flags", []) if flag not in {"low similarity", "noisy ref", "music_bleed", "very_short"}]
    return updated


def approve_lock(project: dict[str, Any], line_id: int) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    line["approved"] = True
    line["locked"] = True
    line["status"] = "locked"
    return updated


def unlock(project: dict[str, Any], line_id: int) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    line["locked"] = False
    line["status"] = "edited" if line.get("takes") else "todo"
    return updated


def select_take(project: dict[str, Any], line_id: int, take_id: str) -> dict[str, Any]:
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)
    ids = {str(take.get("id")) for take in line.get("takes", [])}
    if str(take_id) not in ids:
        raise ValueError(f"take {take_id} does not exist on line {line_id}")
    line["selectedTake"] = str(take_id)
    return updated


# --- one-click fixers ---------------------------------------------------------------------

def _normalize_flag(flag: str) -> str:
    import re

    return re.sub(r"\d+(?:\.\d+)?s?", "ns", str(flag).lower())


NORMALIZED_FIXERS = {_normalize_flag(key): value for key, value in FIXER_ACTIONS.items()}


def run_fixer(project: dict[str, Any], line_id: int, flag: str) -> tuple[dict[str, Any], str]:
    """Apply the one-click fixer for a QA flag.

    Returns (project, action). Pure actions mutate the project directly; synthesis actions
    bump the seed and report "queued_regenerate" — the caller then runs regenerate_line.
    """
    action = FIXER_ACTIONS.get(flag) or NORMALIZED_FIXERS.get(_normalize_flag(flag))
    if action is None:
        raise StudioError(f"no fixer registered for flag '{flag}'")
    updated = copy.deepcopy(project)
    line = _line(updated, line_id)

    if action == "apply_shorter+fit":
        suggestion = str(line.get("shortSuggestion", "")).strip()
        if suggestion:
            line["translation"] = suggestion
        line["status"] = "edited"
        line["flags"] = [f for f in line.get("flags", []) if f != flag]
        return updated, "apply_shorter+fit"
    if action == "retry_new_seed":
        line["flags"] = [f for f in line.get("flags", []) if f != flag]
        line["status"] = "queued"
        line["nextSeed"] = _new_seed(line, 41231)
        return updated, "queued_regenerate"
    if action == "gain_down":
        line["gainDb"] = float(line.get("gainDb", 0.0)) - 3.0
        line["flags"] = [f for f in line.get("flags", []) if f != flag]
        return updated, "gain_down"
    if action == "nudge":
        line["offsetMs"] = int(line.get("offsetMs", 0)) + 150
        line["flags"] = [f for f in line.get("flags", []) if f != flag]
        return updated, "nudge"
    if action == "pad":
        line["status"] = "queued"
        line["nextSeed"] = _new_seed(line, 41231)
        return updated, "queued_regenerate"
    if action in {"select_ref", "replace_ref", "borrow_ref", "adjust_end"}:
        line["refMode"] = "borrow" if action in {"select_ref", "borrow_ref"} else line.get("refMode", "self")
        line["status"] = "queued"
        line["nextSeed"] = _new_seed(line, 41231)
        return updated, "queued_regenerate"
    if action == "regenerate":
        line["status"] = "queued"
        line["nextSeed"] = _new_seed(line, 41231)
        return updated, "queued_regenerate"
    raise StudioError(f"fixer action '{action}' is not wired")


# --- audio-touching action: exactly one line ----------------------------------------------

def regenerate_line(
    root: str | Path,
    engines: dict[str, Any],
    line_id: int,
    seed_base: int = 41231,
    profile: str = "real-t4",
    target_lang: str | None = None,
    use_shorter: bool = False,
) -> dict[str, Any]:
    """Re-synthesize ONE line and checkpoint it. Never touches other lines or stages."""
    store = AtomicJsonStore(root)
    project = store.read("project.json", None)
    if project is None:
        raise StudioError(f"no project at {root}")
    if not project.get("project", {}).get("consent", False):
        from .pipeline.synth import ConsentError

        raise ConsentError("per-project consent is required before synthesis")
    language = target_lang or project.get("target", {}).get("lang", "hi")
    line = _line(project, line_id)
    text = str(line.get("shortSuggestion") if use_shorter else line.get("translation") or line.get("shortSuggestion") or "").strip()
    if not text:
        raise StudioError(f"line {line_id} has no translation to synthesize")

    root_path = Path(root)
    ref_path = None
    voice_id = line.get("voiceId")
    if voice_id and Path(voice_id).exists():
        ref_path = Path(voice_id)
    else:
        candidate = root_path / "refs" / f"line_{int(line_id):04d}.wav"
        if not candidate.exists():
            src = root_path / "src" / "src_48k.wav"
            if not src.exists():
                raise StudioError(f"reference for line {line_id} is missing and source WAV is unavailable")
            from .audio import read_wav, write_wav

            clip = read_wav(src).slice(float(line["start"]), float(line["end"])).resample(24_000)
            write_wav(clip.fade(0.01).normalize_peak(-20.0), candidate)
        ref_path = candidate

    seed = int(line.get("nextSeed", _new_seed(line, seed_base)))
    settings = {"engine": engines["tts"].name, "dtype": "float16", "watermark": "perth", "profile": profile}
    ctx = SimpleNamespace(
        store=store,
        cache=StageCache(root_path / "cache"),
        bus=EventBus(),
        cancel=None,
        consent=True,
    )
    result = synthesize_line(
        engines["tts"],
        SynthesisRequest(
            line_id=int(line_id),
            text=text,
            target_lang=language,
            ref_path=ref_path,
            seed=seed,
            settings=settings,
            profile=profile,
        ),
        ctx,
    )
    take = result.take
    fitted = fit_take(result.pcm, float(line.get("slot", result.pcm.duration)))
    take.tempo_needed = fitted.tempo
    takes = [dict(item) for item in line.get("takes", [])]
    takes.append(take.to_dict())
    line = dict(line)
    line.update(
        {
            "takes": takes,
            "selectedTake": take.id,
            "tempo": fitted.tempo,
            "status": "done",
            "flags": [flag for flag in line.get("flags", []) if flag not in {"back-check failed", "tempo rail"}],
            "nextSeed": None,
        }
    )
    checkpoint_line(store, project, line)
    return line


# --- export settings ----------------------------------------------------------------------

LOUDNESS_PRESETS = {"-16LUFS": -16.0, "-14LUFS": -14.0, "-18LUFS": -18.0}


def export_settings(mix_mode: str, loudness: str) -> Any:
    from .pipeline.mix import MixSettings

    if mix_mode not in {"studioBed", "replace", "dubOnly"}:
        raise ValueError(f"unknown mix mode '{mix_mode}'")
    if loudness not in LOUDNESS_PRESETS:
        raise ValueError(f"unknown loudness preset '{loudness}'; expected one of {sorted(LOUDNESS_PRESETS)}")
    return MixSettings(mix_mode=mix_mode, target_lufs=LOUDNESS_PRESETS[loudness], true_peak_dbfs=-1.0)


def save_project(root: str | Path, project: dict[str, Any]) -> Path:
    """Persist an edited project (Studio edit -> save -> optional regenerate)."""
    return AtomicJsonStore(root).write("project.json", project)


def load_project(root: str | Path) -> dict[str, Any]:
    project = AtomicJsonStore(root).read("project.json", None)
    if project is None:
        raise StudioError(f"no project at {root}")
    return project
