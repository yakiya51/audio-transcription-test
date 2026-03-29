from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import whisper


@dataclass
class StreamingTranscriberConfig:
    sample_rate: int = 16000
    chunk_seconds: float = 2.0
    model_name: str = "small"
    device: str = "auto"
    compute_type: str = "int8"
    language: str | None = None


class StreamingTranscriber:
    def __init__(self, config: StreamingTranscriberConfig | None = None) -> None:
        self.config = config or StreamingTranscriberConfig()
        if self.config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device

        # compute_type is kept in config for compatibility with existing call sites.
        self.model = whisper.load_model(self.config.model_name, device=self.device)
        self._buffer = np.array([], dtype=np.int16)
        self._samples_per_chunk = int(
            self.config.sample_rate * self.config.chunk_seconds
        )

    def push_audio(self, pcm16le_bytes: bytes) -> List[str]:
        """Append PCM bytes and return any transcripts generated from full chunks."""
        if not pcm16le_bytes:
            return []

        chunk = np.frombuffer(pcm16le_bytes, dtype=np.int16)
        if chunk.size == 0:
            return []

        self._buffer = np.concatenate((self._buffer, chunk))

        transcripts: List[str] = []
        while self._buffer.size >= self._samples_per_chunk:
            audio = self._buffer[: self._samples_per_chunk]
            self._buffer = self._buffer[self._samples_per_chunk :]
            text = self._transcribe(audio)
            if text:
                transcripts.append(text)

        return transcripts

    def flush(self) -> List[str]:
        """Transcribe any leftover audio in the internal buffer."""
        if self._buffer.size == 0:
            return []

        audio = self._buffer
        self._buffer = np.array([], dtype=np.int16)
        text = self._transcribe(audio)
        return [text] if text else []

    def _transcribe(self, audio_int16: np.ndarray) -> str:
        audio_float32 = audio_int16.astype(np.float32) / 32768.0

        result = self.model.transcribe(
            audio=audio_float32,
            language=self.config.language,
            fp16=(self.device == "cuda"),
            condition_on_previous_text=False,
            temperature=0.0,
        )

        text = str(result.get("text", "")).strip()
        return text.strip()
