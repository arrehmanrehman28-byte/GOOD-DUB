"""ETA estimation from measured progress events (no invented rates)."""

from __future__ import annotations

from typing import Any, Sequence

from .bus import ProgressEvent


def estimate_eta(events: Sequence[ProgressEvent | dict[str, Any]], total: int) -> float | None:
    """Seconds remaining, or None when there is no measured rate yet; 0.0 when done."""
    if not events:
        return None
    rows = [event.to_dict() if isinstance(event, ProgressEvent) else dict(event) for event in events]
    synth = [row for row in rows if row.get("stage") == "synth" and row.get("total") == total]
    source = synth or [row for row in rows if row.get("total") == total]
    if not source:
        return None
    timestamps = sorted(float(row["timestamp"]) for row in source)
    done = len(timestamps)
    if done >= total:
        return 0.0
    if done < 2:
        return None
    elapsed = timestamps[-1] - timestamps[0]
    if elapsed <= 0:
        return None
    per_unit = elapsed / (done - 1)
    return round(per_unit * (total - done), 6)
