"""faster-whisper large-v3-turbo int8 adapter with word timestamps and VAD."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ...audio import PCM, write_wav
from ...config import PINNED
from ...pipeline.transcribe import ASRResult, Word


class FasterWhisperEngine:
    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "int8",
        language: str | None = None,
        model: Any = None,
    ) -> None:
        self.name = "faster-whisper-large-v3-turbo-int8"
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model = model

    @property
    def settings(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "model": self.model_size,
            "computeType": self.compute_type,
            "device": self.device,
            "vad": True,
            "wordTimestamps": True,
            "library": f"faster-whisper=={PINNED['faster_whisper']}",
        }

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)

    def unload(self) -> None:
        del self._model
        self._model = None

    def transcribe(self, pcm: PCM, language: str | None = None) -> ASRResult:
        self.load()
        if self._model is None:
            raise RuntimeError("WhisperModel failed to load")
        with tempfile.TemporaryDirectory(prefix="gooddub-asr-") as directory:
            path = write_wav(pcm, Path(directory) / "line.wav")
            segments, info = self._model.transcribe(
                str(path),
                language=language or self.language,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 250},
            )
            words: list[Word] = []
            for segment in segments:
                for word in segment.words or []:
                    words.append(Word(str(word.word), float(word.start), float(word.end), float(getattr(word, "probability", 1.0))))
        return ASRResult(
            words=words,
            language=str(info.language),
            language_probability=float(info.language_probability),
            duration=pcm.duration,
            engine=self.name,
        )

    def detect_language(self, pcm: PCM) -> str:
        result = self.transcribe(pcm)
        return result.language

    def transcribe_text(self, pcm: PCM) -> str:
        result = self.transcribe(pcm)
        return " ".join(word.text for word in result.words)
