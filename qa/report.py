"""Human-readable G1–G8 report card rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

GATE_NAMES = {
    "G1": "back-transcription WER",
    "G2": "voice similarity",
    "G3": "naturalness",
    "G4": "tempo needed",
    "G5": "loudness / true peak",
    "G6": "timeline",
    "G7": "human touches",
    "G8": "reproducibility",
}

ICONS = {"pass": "PASS", "fail": "FAIL", "warn": "WARN", "human": "HUMAN", "unmeasured": "UNMEASURED"}


def assert_report_present(report: dict[str, Any]) -> None:
    missing = [gate for gate in GATE_NAMES if gate not in report]
    if missing:
        raise RuntimeError(f"QA report is incomplete; missing {', '.join(missing)}")


def render_report_card(report: dict[str, Any]) -> str:
    assert_report_present(report)
    lines = [
        "# GoodDub QA report card",
        "",
        "| Gate | Metric | Status | Measured value | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for gate in GATE_NAMES:
        item = report[gate]
        status = str(item.get("status", "unmeasured"))
        value = item.get("value")
        value_text = "null" if value is None else json.dumps(value, ensure_ascii=False, sort_keys=True)
        detail = str(item.get("detail", ""))
        lines.append(
            f"| {gate} | {GATE_NAMES[gate]} | {ICONS.get(status, status.upper())} | "
            f"{value_text} | {detail} |"
        )
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    card = out.with_name("qa_report.md")
    card.write_text(render_report_card(report), encoding="utf-8")
    return out
