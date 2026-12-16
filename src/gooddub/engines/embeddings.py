"""Sound-similarity embeddings for reference selection only — never speaker identity."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from ..audio import PCM
from ..pipeline.qa import cosine_similarity

LICENSE_NOTE = (
    "Resemblyzer is Apache-2.0 and is used only to rank reference audio by sound similarity. "
    "GoodDub never labels speakers or presents embeddings as identity."
)


class Embedding(Protocol):
    name: str

    def embed(self, pcm: PCM) -> list[float]:
        """Return one embedding vector for a mono PCM clip."""


class ResemblyzerEmbedding:
    def __init__(self, model: Any | None = None) -> None:
        self.name = "resemblyzer"
        self._model = model

    def load(self) -> None:
        if self._model is not None:
            return
        from resemblyzer import VoiceEncoder

        self._model = VoiceEncoder()

    def embed(self, pcm: PCM) -> list[float]:
        self.load()
        if self._model is None:
            raise RuntimeError("Resemblyzer VoiceEncoder failed to load")
        import numpy as np

        waveform = np.asarray(pcm.samples, dtype=np.float32)
        vector = self._model.embed_utterance(waveform)
        return [float(value) for value in vector]

    def unload(self) -> None:
        del self._model
        self._model = None


def rank_candidates(
    query: Sequence[float],
    candidates: Sequence[tuple[str, Sequence[float]]],
) -> list[tuple[str, float]]:
    scored = [(name, cosine_similarity(query, vector)) for name, vector in candidates]
    return sorted(scored, key=lambda item: item[1], reverse=True)
