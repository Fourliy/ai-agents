import os
import tempfile

import av
import numpy as np
from faster_whisper import WhisperModel


def _pcm(path: str) -> np.ndarray:
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(path, mode="r") as container:
        for frame in container.decode(audio=0):
            for item in resampler.resample(frame):
                chunks.append(item.to_ndarray().reshape(-1))
        for item in resampler.resample(None):
            chunks.append(item.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


class Speech:
    def __init__(self) -> None:
        self._model: WhisperModel | None = None

    def transcribe(self, audio: bytes) -> str:
        if self._model is None:
            self._model = WhisperModel("small", device="cpu", compute_type="int8")
        handle = tempfile.NamedTemporaryFile(suffix=".ogg", delete=False)
        path = handle.name
        try:
            handle.write(audio)
            handle.close()
            segments, _info = self._model.transcribe(
                _pcm(path),
                language="ru",
                vad_filter=True,
            )
            return " ".join(part.text.strip() for part in segments).strip()
        finally:
            os.remove(path)
