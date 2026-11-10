"""Gipformer 1.5 RNN-T ONNX ASR Adapter.

Runs sherpa-onnx CPU inference with explicit precision, decoding method, and thread count.
Strictly offline: requires pre-downloaded local weights directory.
"""

from __future__ import annotations

import os
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
FEATURE_DIM = 80

ONNX_FILES = {
    "fp32": {
        "encoder": "encoder.onnx",
        "decoder": "decoder.onnx",
        "joiner": "joiner.onnx",
    },
    "int8": {
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.int8.onnx",
        "joiner": "joiner.int8.onnx",
    },
}
TOKENS_FILE = "tokens.txt"


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    audio_duration_s: float
    latency_s: float
    sample_rate: int
    num_samples: int
    quantize: str


class GipformerASR:
    """Offline Gipformer 1.5 ONNX speech recognition adapter."""

    def __init__(
        self,
        model_dir: str | Path,
        quantize: str = "fp32",
        num_threads: int = 2,
        decoding_method: str = "greedy_search",
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        if quantize not in ONNX_FILES:
            raise ValueError(f"Unsupported quantize: {quantize!r}. Must be one of {list(ONNX_FILES.keys())}")

        if decoding_method != "greedy_search":
            raise ValueError(f"Explicit decoding_method must be 'greedy_search', got: {decoding_method!r}")

        self.quantize = quantize
        self.num_threads = int(num_threads)
        self.decoding_method = decoding_method

        # Resolve expected ONNX files locally (strict offline verification)
        self._model_paths = {}
        for key, fname in ONNX_FILES[quantize].items():
            fpath = self.model_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing ONNX model file: {fpath}")
            self._model_paths[key] = str(fpath)

        tokens_path = self.model_dir / TOKENS_FILE
        if not tokens_path.is_file():
            raise FileNotFoundError(f"Missing tokens file: {tokens_path}")
        self._model_paths["tokens"] = str(tokens_path)

        self._recognizer = None
        self.init_latency_s = 0.0

    def load(self) -> None:
        """Initialize sherpa-onnx OfflineRecognizer if not already initialized."""
        if self._recognizer is not None:
            return

        # Ensure offline environment
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "GipformerASR requires sherpa-onnx and sherpa-onnx-core. "
                "Ensure they are installed in the active environment."
            ) from exc

        t0 = time.monotonic()
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=self._model_paths["encoder"],
            decoder=self._model_paths["decoder"],
            joiner=self._model_paths["joiner"],
            tokens=self._model_paths["tokens"],
            num_threads=self.num_threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=FEATURE_DIM,
            decoding_method=self.decoding_method,
        )
        self.init_latency_s = time.monotonic() - t0

    def preprocess_audio(self, raw_audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
        """Convert audio to mono float32.

        Note: sherpa-onnx stream internally handles linear resampling when sample_rate != 16000.
        """
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

        audio = np.asarray(raw_audio, dtype=np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        elif audio.ndim != 1:
            raise ValueError("Audio must have shape (samples,) or (samples, channels)")

        if not np.isfinite(audio).all():
            raise ValueError("Audio contains NaN or infinite values")

        return audio, sample_rate

    def transcribe_audio_data(
        self,
        samples: np.ndarray,
        sample_rate: int,
        deadline: float | None = None,
    ) -> TranscriptionResult:
        """Transcribe in-memory audio samples."""
        self.load()

        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("ASR deadline exceeded before transcription start")

        audio, sr = self.preprocess_audio(samples, sample_rate)
        duration_s = float(len(audio)) / float(sr) if sr > 0 else 0.0

        t0 = time.monotonic()
        # Stream isolation: create a new stream for every audio input
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sr, audio)
        self._recognizer.decode_streams([stream])

        raw_text = stream.result.text.strip()
        # Unicode NFC normalization
        normalized_text = unicodedata.normalize("NFC", raw_text)
        latency_s = time.monotonic() - t0

        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("ASR deadline exceeded during transcription")

        return TranscriptionResult(
            text=normalized_text,
            audio_duration_s=duration_s,
            latency_s=latency_s,
            sample_rate=sr,
            num_samples=len(audio),
            quantize=self.quantize,
        )

    def transcribe(self, audio_path: str | Path, deadline: float | None = None) -> str:
        """Transcribe an audio file and return the normalized transcript string."""
        path = Path(audio_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("Audio file decoding requires soundfile") from exc

        samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        result = self.transcribe_audio_data(samples, sample_rate, deadline=deadline)
        return result.text
