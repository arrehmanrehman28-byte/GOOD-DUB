"""Fast preview: small-sample synthesis path (N lines) labelled as a preview, never a dub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .runner import GoodDubSession, SessionConfig


def run_preview(root: str | Path, config: SessionConfig, engines: dict[str, Any], preview_lines: int | None = None) -> dict[str, Any]:
    """Run A–H over the first `preview_lines` lines only.

    The resulting dub.wav covers the sampled lines and is labelled fast-preview in the SRT and
    the result dict. It is a listenability sample for Studio tuning, not a deliverable.
    """
    config = SessionConfig(
        project_id=config.project_id,
        target_lang=config.target_lang,
        source_lang=config.source_lang,
        video_topic=config.video_topic,
        glossary=list(config.glossary),
        seed=config.seed,
        profile="fast-preview",
        mix_mode=config.mix_mode,
        preview_lines=int(preview_lines if preview_lines is not None else (config.preview_lines or 10)),
    )
    session = GoodDubSession(root=root, config=config, engines=engines)
    result = session.run()
    result["preview"] = True
    result["previewLines"] = config.preview_lines
    return result
