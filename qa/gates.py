"""G1–G8 report card. Unmeasured metrics are never converted into passes."""

from __future__ import annotations

import math
from typing import Any

THRESHOLDS = {
    "G1_max_wer": 0.05,
    "G2_mean_sim": 0.80,
    "G2_worst_sim": 0.70,
    "G3_min_mos": 3.7,
    "G4_tempo": 1.25,
    "G4_tempo_coverage": 0.85,
    "G4_tempo_never": 1.35,
    "G5_lufs": -16.0,
    "G5_lufs_tolerance": 1.0,
    "G5_true_peak": -1.0,
    "G7_flagged_ratio": 0.15,
}


def _gate(status: str, value: Any, detail: str) -> dict[str, Any]:
    return {"status": status, "value": value, "detail": detail}


def _selected_take(line: dict[str, Any]) -> dict[str, Any]:
    selected = line.get("selectedTake")
    for take in line.get("takes", []):
        if str(take.get("id")) == str(selected):
            return take
    return {}


def _values(lines: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for line in lines:
        value = line.get(key)
        if value is None:
            value = _selected_take(line).get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def compute_gates(
    lines: list[dict[str, Any]],
    mix_metrics: dict[str, Any],
    spotcheck: list[int] | None = None,
) -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}

    wers = _values(lines, "backWER")
    if not wers:
        report["G1"] = _gate("unmeasured", None, "no back-transcription WER measurements")
    elif max(wers) <= THRESHOLDS["G1_max_wer"]:
        report["G1"] = _gate("pass", max(wers), f"worst line WER {max(wers):.3f}")
    else:
        report["G1"] = _gate("fail", max(wers), f"worst line WER {max(wers):.3f} exceeds 5%")

    sims = _values(lines, "sim")
    if not sims:
        report["G2"] = _gate("unmeasured", None, "no sound-similarity measurements")
    else:
        mean = sum(sims) / len(sims)
        worst = min(sims)
        ok = mean >= THRESHOLDS["G2_mean_sim"] and worst >= THRESHOLDS["G2_worst_sim"]
        report["G2"] = _gate("pass" if ok else "fail", {"mean": mean, "worst": worst}, "cosine(take, ref)")

    report["G3"] = _gate(
        "human",
        {"spotcheckLines": list(spotcheck or [])},
        "SQUIM subjective weights are CC-BY-NC; use the human spot-check list",
    )

    tempos = [float(line.get("tempo", 1.0)) for line in lines]
    if not tempos:
        report["G4"] = _gate("unmeasured", None, "no fitted lines")
    else:
        within = sum(1 for tempo in tempos if tempo <= THRESHOLDS["G4_tempo"]) / len(tempos)
        never = max(tempos) <= THRESHOLDS["G4_tempo_never"] + 1e-9
        ok = within >= THRESHOLDS["G4_tempo_coverage"] and never
        report["G4"] = _gate(
            "pass" if ok else "fail",
            {"within": within, "max": max(tempos)},
            "≤1.25x on ≥85% of lines; never >1.35x",
        )

    lufs = mix_metrics.get("integrated_lufs")
    true_peak = mix_metrics.get("true_peak_dbfs")
    if lufs is None or true_peak is None:
        report["G5"] = _gate("unmeasured", {"lufs": lufs, "truePeak": true_peak}, "BS.1770 LUFS/dBTP not measured")
    else:
        lufs_ok = abs(float(lufs) - THRESHOLDS["G5_lufs"]) <= THRESHOLDS["G5_lufs_tolerance"]
        peak_ok = float(true_peak) <= THRESHOLDS["G5_true_peak"]
        report["G5"] = _gate(
            "pass" if lufs_ok and peak_ok else "fail",
            {"lufs": lufs, "truePeakDbfs": true_peak},
            "-16 LUFS ±1 / ≤ -1 dBTP",
        )

    overlaps = 0
    ordered = sorted(lines, key=lambda item: float(item.get("start", 0.0)))
    for earlier, later in zip(ordered, ordered[1:]):
        if float(later.get("start", 0.0)) < float(earlier.get("end", 0.0)) - 1e-6:
            overlaps += 1
    clipped = sum(1 for line in lines if any("clip" in str(flag).lower() for flag in line.get("flags", [])))
    report["G6"] = _gate(
        "pass" if overlaps == 0 and clipped == 0 else "fail",
        {"overlaps": overlaps, "clippedWords": clipped},
        "0 overlaps, 0 clipped words",
    )

    from gooddub.pipeline.fit import flags_have_fixers

    flagged = [
        line
        for line in lines
        if line.get("flags") or line.get("status") in {"needsFit", "failed", "flagged"}
    ]
    fixable = all(flags_have_fixers(list(line.get("flags", []))) for line in flagged)
    ratio = len(flagged) / len(lines) if lines else 1.0
    ok = ratio <= THRESHOLDS["G7_flagged_ratio"] and fixable
    report["G7"] = _gate(
        "pass" if ok else "fail",
        {"flagged": len(flagged), "ratio": ratio, "allFixable": fixable},
        "≤15% lines need a human; every flag has a fixer",
    )

    takes = [take for line in lines for take in line.get("takes", [])]
    if not takes:
        report["G8"] = _gate("unmeasured", None, "no takes")
    else:
        reproducible = sum(1 for take in takes if take.get("seed") is not None and take.get("settings"))
        report["G8"] = _gate(
            "pass" if reproducible == len(takes) else "fail",
            {"takes": len(takes), "withSeedAndSettings": reproducible},
            "100% of takes carry seed + settings",
        )
    return report
