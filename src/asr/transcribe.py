"""Offline PhoWhisper transcription with lightweight audio preparation."""

from __future__ import annotations

import os
import time
import unicodedata
from pathlib import Path

import numpy as np

from src.runtime import merge_inference_adapter

SAMPLE_RATE = 16_000


def preprocess_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return 16 kHz mono float32 audio, trimming long edge silences.

    A 20 ms RMS gate finds speech boundaries. Edge silence is trimmed only
    when it exceeds 1.5 seconds; 100 ms of context is retained at each edge.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError("audio must have shape (samples,) or (samples, channels)")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains non-finite samples")
    if sample_rate != SAMPLE_RATE and audio.size:
        try:
            from scipy.signal import resample_poly
        except ImportError as exc:
            raise RuntimeError("Audio resampling requires scipy") from exc
        from math import gcd

        divisor = gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, sample_rate // divisor)
    audio = np.asarray(audio, dtype=np.float32)
    if not audio.size:
        return audio

    frame_size = int(0.02 * SAMPLE_RATE)
    frame_count = (audio.size + frame_size - 1) // frame_size
    padded = np.pad(audio, (0, frame_count * frame_size - audio.size))
    rms = np.sqrt(np.mean(padded.reshape(frame_count, frame_size) ** 2, axis=1))
    threshold = max(0.001, 0.05 * float(rms.max()))
    active = np.flatnonzero(rms >= threshold)
    if not active.size:
        return np.empty(0, dtype=np.float32)

    first = int(active[0]) * frame_size
    last = min(audio.size, (int(active[-1]) + 1) * frame_size)
    pad = int(0.1 * SAMPLE_RATE)
    start = max(0, first - pad) if first > 1.5 * SAMPLE_RATE else 0
    end = min(audio.size, last + pad) if audio.size - last > 1.5 * SAMPLE_RATE else audio.size
    return audio[start:end]


def load_audio(path: str | Path) -> np.ndarray:
    """Decode an audio file and prepare it for Whisper's 16 kHz input."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Audio decoding requires soundfile") from exc
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return preprocess_audio(audio, sample_rate)


class PhoWhisperASR:
    """Lazily load a locally packaged PhoWhisper checkpoint and optional adapter."""

    def __init__(self, model_path: str, device: str | None = None,
                 adapter_path: str | None = None, merge_adapter: bool = False):
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"Local PhoWhisper directory not found: {self.model_path}")
        self.device = device
        self.merge_adapter = merge_adapter
        self.adapter_path = Path(adapter_path).expanduser().resolve() if adapter_path else None
        if self.adapter_path and not self.adapter_path.is_dir():
            raise FileNotFoundError(f"Local ASR adapter not found: {self.adapter_path}")
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError as exc:
            raise RuntimeError("PhoWhisper ASR requires torch and transformers (the ml extra)") from exc

        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        processor = WhisperProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            str(self.model_path), local_files_only=True, dtype=dtype
        ).to(device)
        self.parameter_count = model.num_parameters()
        if self.adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(self.adapter_path), is_trainable=False)
            model = merge_inference_adapter(model, self.merge_adapter, "ASR")
        model.eval()
        self._processor, self._model, self.device = processor, model, device

    def transcribe(self, audio_path: Path, deadline: float | None = None) -> str:
        """Decode one greedy transcript; ``deadline`` is a monotonic timestamp.

        Transformers checks ``max_time`` between generation steps, so the
        deadline is best effort during a single long decoder step.
        """
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("ASR deadline reached")
        audio = load_audio(audio_path)
        if not audio.size:
            return ""
        self._load()
        import torch

        inputs = self._processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        model_dtype = next(self._model.parameters()).dtype
        inputs = {key: value.to(self.device, dtype=model_dtype) if value.is_floating_point()
                  else value.to(self.device) for key, value in inputs.items()}
        generation = {}
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("ASR deadline reached")
            generation["max_time"] = remaining
        with torch.inference_mode():
            ids = self._model.generate(
                **inputs, language="vi", task="transcribe", num_beams=1,
                do_sample=False, **generation
            )
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("ASR deadline reached")
        text = self._processor.batch_decode(ids, skip_special_tokens=True)[0]
        return unicodedata.normalize("NFC", text.strip())
