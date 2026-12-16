"""Stage H: deliverables, QA-checked export, and AI-dubbed provenance."""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..audio import PCM, srt_time, write_wav
from qa.report import assert_report_present, render_report_card, write_report


@dataclass(frozen=True)
class ExportBundle:
    out_dir: Path
    wav: Path
    srt: Path
    project: Path
    qa_report: Path
    takes_zip: Path


def write_srt(lines: Sequence[dict[str, Any]], target_lang: str, path: str | Path, profile: str = "real-t4") -> Path:
    """Valid SRT only: the AI-dubbed attribution is cue 1 (players display it), never a bare
    header line — strict demuxers (ffmpeg 4.x) reject header text outside a cue."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    label = "fast-preview sample, not a deliverable" if profile == "fast-preview" else "synthetic cloned voices"
    label_text = f"AI-dubbed by GoodDub ({target_lang}, {profile}) — {label}"
    last_end = max((float(line.get("end", 0.0)) for line in lines), default=2.5)
    label_end = max(1.0, min(2.5, last_end))
    entries = [
        "1",
        f"{srt_time(0.0)} --> {srt_time(label_end)}",
        label_text,
        "",
    ]
    for index, line in enumerate(lines, start=2):
        start = float(line["start"])
        end = float(line["end"])
        text = str(line.get("translation") or line.get("text") or "").strip()
        entries.append(str(index))
        entries.append(f"{srt_time(start)} --> {srt_time(end)}")
        entries.append(text)
        entries.append("")
    out.write_text("\n".join(entries), encoding="utf-8")
    return out


def mp4_command(source_video: Path, dubbed_wav: Path, output: Path, target_lang: str, srt: Path) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(source_video),
        "-i",
        str(dubbed_wav),
        "-i",
        str(srt),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "224k",
        "-c:s",
        "mov_text",
        "-metadata:s:a:0",
        f"language={target_lang}",
        "-metadata:s:s:0",
        f"language={target_lang}",
        "-metadata",
        "comment=AI-dubbed by GoodDub; synthetic cloned voices; Perth watermark retained",
        "-metadata",
        "title=AI-dubbed",
        str(output),
    ]


def export_mp4(source_video: Path, dubbed_wav: Path, output: Path, target_lang: str, srt: Path, ffmpeg_path: str | None = None) -> Path:
    cmd = mp4_command(source_video, dubbed_wav, output, target_lang, srt)
    binary = ffmpeg_path or shutil.which("ffmpeg")
    if binary is None:
        raise RuntimeError("ffmpeg is required for MP4 export")
    cmd[0] = binary
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return Path(output)


def export_bundle(
    project: dict[str, Any],
    lines: Sequence[dict[str, Any]],
    takes: Sequence[Path],
    final_pcm: PCM,
    target_lang: str,
    report: dict[str, Any],
    out_dir: str | Path,
    profile: str = "real-t4",
) -> ExportBundle:
    assert_report_present(report)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    wav = write_wav(final_pcm, root / "dub.wav")
    srt = write_srt(lines, target_lang, root / "dub.srt", profile=profile)
    project_path = root / "project.json"
    project_path.write_text(json.dumps(project, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    qa_report = write_report(report, root / "qa_report.json")
    (root / "qa_report.md").write_text(render_report_card(report), encoding="utf-8")
    takes_zip = root / "takes.zip"
    with zipfile.ZipFile(takes_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for take in takes:
            path = Path(take)
            if path.exists():
                info = zipfile.ZipInfo(filename=path.name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, path.read_bytes())
    return ExportBundle(root, wav, srt, project_path, Path(qa_report), takes_zip)
