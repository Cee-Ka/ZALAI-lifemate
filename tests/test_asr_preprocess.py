"""Small audio fixtures keep optional ASR model dependencies out of tests."""

import numpy as np

from src.asr.transcribe import SAMPLE_RATE, preprocess_audio


def test_resamples_stereo_to_16k_mono():
    source_rate = 8_000
    t = np.arange(source_rate, dtype=np.float32) / source_rate
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    stereo = np.column_stack((tone, tone))

    prepared = preprocess_audio(stereo, source_rate)

    assert prepared.dtype == np.float32
    assert prepared.ndim == 1
    assert len(prepared) == SAMPLE_RATE
    assert np.max(np.abs(prepared)) > 0.9


def test_trims_only_long_edge_silence():
    speech = np.full(SAMPLE_RATE, 0.2, dtype=np.float32)
    long_edges = np.concatenate((np.zeros(2 * SAMPLE_RATE), speech, np.zeros(2 * SAMPLE_RATE)))
    short_edges = np.concatenate((np.zeros(SAMPLE_RATE), speech, np.zeros(SAMPLE_RATE)))

    trimmed = preprocess_audio(long_edges, SAMPLE_RATE)

    assert SAMPLE_RATE <= len(trimmed) <= int(1.3 * SAMPLE_RATE)
    assert len(preprocess_audio(short_edges, SAMPLE_RATE)) == 3 * SAMPLE_RATE


def test_silence_and_invalid_audio():
    assert preprocess_audio(np.zeros(2 * SAMPLE_RATE), SAMPLE_RATE).size == 0
    try:
        preprocess_audio(np.array([float("nan")]), SAMPLE_RATE)
    except ValueError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("non-finite samples should be rejected")
