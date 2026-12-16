"""Stage E: chunked, deterministic, consent-gated synthesis with per-take checkpoints."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..audio import PCM, concat, read_wav, silence, write_wav
from ..cache import canonical_hash, content_hash_file
from ..models import Take


class ConsentError(RuntimeError):
    """Raised before any synthesis when the project consent box is not checked."""


@dataclass(frozen=True)
class SynthesisRequest:
    line_id: int
    text: str
    target_lang: str
    ref_path: str | Path
    seed: int
    settings: dict[str, Any]
    profile: str = "real-t4"
    chunk_size: int = 250


@dataclass(frozen=True)
class SynthesisResult:
    take: Take
    path: Path
    pcm: PCM


def chunk_text(text: str, max_chars: int = 250) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    sentences = re.split(r"(?<=[.!?।])\s+", clean)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            words = sentence.split(" ")
            part = ""
            for word in words:
                candidate = word if not part else f"{part} {word}"
                if len(candidate) > max_chars - 1:
                    chunks.append(part.rstrip() + ".")
                    part = word
                else:
                    part = candidate
            if part:
                chunks.append(part if part.rstrip().endswith(tuple(".!?।")) else part.rstrip() + ".")
            continue
        candidate = sentence if not current else f"{current} {sentence}"
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _joined_audio(engine: Any, request: SynthesisRequest, chunks: Sequence[str]) -> PCM:
    parts: list[PCM] = []
    for index, chunk in enumerate(chunks):
        part = engine.synthesize(chunk, request.ref_path, request.target_lang, request.seed + index, request.settings)
        if part.sample_rate != 24_000:
            part = part.resample(24_000)
        parts.append(part)
        if index < len(chunks) - 1:
            parts.append(silence(0.12, 24_000))
    return concat(parts, 24_000)


def synthesize_line(engine: Any, request: SynthesisRequest, ctx: Any) -> SynthesisResult:
    if not getattr(ctx, "consent", False):
        raise ConsentError("per-project consent is required before the first synthesis")
    if getattr(ctx, "store", None) is None:
        raise RuntimeError("synthesize_line requires a project store on the context (ctx.store)")
    if ctx.cancel is not None:
        ctx.cancel.check()
    settings = dict(request.settings)
    if settings.get("watermark") != "perth" or getattr(engine, "watermark", "") != "perth":
        raise RuntimeError("all generated audio must carry the Perth watermark")
    if request.profile == "real-t4" and getattr(engine, "name", "") == "fixture":
        raise RuntimeError("real-t4 profile cannot use the diagnostic fixture engine")
    ref_path = Path(request.ref_path)
    if not ref_path.exists():
        raise FileNotFoundError(ref_path)
    ref_hash = content_hash_file(ref_path)
    payload = canonical_hash(
        "synth",
        request.text,
        request.target_lang,
        ref_hash,
        request.seed,
        settings,
        request.profile,
        getattr(engine, "name", "unknown"),
        request.chunk_size,
    )
    store_root = Path(ctx.store.root)

    def producer() -> dict[str, Any]:
        chunks = chunk_text(request.text, request.chunk_size)
        pcm = _joined_audio(engine, request, chunks)
        digest = canonical_hash(payload, pcm.sha256())[:20]
        relative = Path("takes") / f"line_{request.line_id:04d}_{digest}.wav"
        write_wav(pcm, store_root / relative)
        full_settings = dict(settings)
        full_settings.update(
            {
                "engine": getattr(engine, "name", "unknown"),
                "seed": request.seed,
                "targetLang": request.target_lang,
                "refSha256": ref_hash,
                "text": request.text,
                "chunks": chunks,
                "chunkSize": request.chunk_size,
                "profile": request.profile,
                "sampleRate": pcm.sample_rate,
                "pcmFormat": "PCM16",
            }
        )
        take = Take(
            id=digest[:8],
            file=str(relative),
            seed=request.seed,
            dur=pcm.duration,
            settings=full_settings,
            profile=request.profile,
        )
        return {"path": str(relative), "take": take.to_dict()}

    cached = ctx.cache.get_or_compute("synth", payload, settings, producer)
    path = Path(cached["path"])
    absolute = path if path.is_absolute() else store_root / path
    if not absolute.exists():
        # Self-heal: the cache entry survived but its artifact was lost (torn Drive sync,
        # manual delete). Re-run the producer — synthesis is deterministic, so the rewritten
        # file is byte-identical to the one that was lost.
        cached = producer()
        path = Path(cached["path"])
        absolute = path if path.is_absolute() else store_root / path
    pcm = read_wav(absolute)
    take = Take.from_dict(cached["take"])
    if ctx.bus is not None:
        ctx.bus.emit("synth", request.line_id + 1, request.line_id + 1, f"take {take.id} ready")
    return SynthesisResult(take=take, path=absolute, pcm=pcm)
