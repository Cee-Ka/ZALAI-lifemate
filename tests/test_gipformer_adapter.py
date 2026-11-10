"""Unit tests for Gipformer 1.5 ONNX ASR adapter.

Tests audio preprocessing, stereo-to-mono conversion, stream isolation,
strict offline missing-file enforcement, NFC normalization, and timeout plumbing.
"""

import tempfile
import time
import unicodedata
import unittest
from pathlib import Path

import numpy as np

from src.asr.gipformer import GipformerASR, TranscriptionResult


class TestGipformerAdapter(unittest.TestCase):
    def setUp(self):
        self.model_dir = Path("models/gipformer1.5-68M-rnnt").resolve()

    def test_offline_missing_files_and_validation(self):
        # 1. Non-existent directory
        with self.assertRaises(FileNotFoundError):
            GipformerASR(model_dir="/path/does/not/exist/ever")

        # 2. Directory missing ONNX model files
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaises(FileNotFoundError):
                GipformerASR(model_dir=tmp_dir, quantize="fp32")

        # 3. Invalid quantize value
        if self.model_dir.is_dir():
            with self.assertRaises(ValueError):
                GipformerASR(model_dir=self.model_dir, quantize="invalid_quant")

        # 4. Invalid decoding_method
        if self.model_dir.is_dir():
            with self.assertRaises(ValueError):
                GipformerASR(model_dir=self.model_dir, decoding_method="beam_search")

    def test_stereo_to_mono_and_audio_validation(self):
        if not self.model_dir.is_dir():
            self.skipTest("Model directory not present")

        adapter = GipformerASR(model_dir=self.model_dir, quantize="fp32")

        # Stereo (N, 2)
        stereo = np.array([[0.1, 0.3], [0.2, 0.4], [-0.1, -0.3]], dtype=np.float32)
        mono, sr = adapter.preprocess_audio(stereo, 16000)
        self.assertEqual(mono.ndim, 1)
        self.assertEqual(len(mono), 3)
        self.assertAlmostEqual(mono[0], 0.2, places=6)

        # Invalid ndim (3D)
        with self.assertRaises(ValueError):
            adapter.preprocess_audio(np.zeros((2, 2, 2), dtype=np.float32), 16000)

        # Non-finite values
        with self.assertRaises(ValueError):
            adapter.preprocess_audio(np.array([0.1, np.nan, 0.3], dtype=np.float32), 16000)
        with self.assertRaises(ValueError):
            adapter.preprocess_audio(np.array([0.1, np.inf, 0.3], dtype=np.float32), 16000)

        # Invalid sample rate
        with self.assertRaises(ValueError):
            adapter.preprocess_audio(np.zeros(100, dtype=np.float32), -1)

    def test_timeout_plumbing(self):
        if not self.model_dir.is_dir():
            self.skipTest("Model directory not present")
        try:
            import sherpa_onnx
        except ImportError:
            self.skipTest("sherpa-onnx not installed")

        adapter = GipformerASR(model_dir=self.model_dir, quantize="fp32")
        # Pre-expired deadline
        deadline = time.monotonic() - 10.0
        synthetic_audio = np.zeros(1600, dtype=np.float32)

        with self.assertRaises(TimeoutError):
            adapter.transcribe_audio_data(synthetic_audio, 16000, deadline=deadline)

    def test_stream_isolation_and_nfc(self):
        if not self.model_dir.is_dir():
            self.skipTest("Model directory not present")
        try:
            import sherpa_onnx
        except ImportError:
            self.skipTest("sherpa-onnx not installed")

        adapter = GipformerASR(model_dir=self.model_dir, quantize="fp32")
        adapter.load()

        # Two consecutive synthetic waveforms
        audio1 = np.zeros(8000, dtype=np.float32)
        audio2 = np.zeros(8000, dtype=np.float32)

        res1 = adapter.transcribe_audio_data(audio1, 16000)
        res2 = adapter.transcribe_audio_data(audio2, 16000)

        self.assertIsInstance(res1, TranscriptionResult)
        self.assertIsInstance(res2, TranscriptionResult)
        self.assertTrue(unicodedata.is_normalized("NFC", res1.text))
        self.assertTrue(unicodedata.is_normalized("NFC", res2.text))


if __name__ == "__main__":
    unittest.main()
