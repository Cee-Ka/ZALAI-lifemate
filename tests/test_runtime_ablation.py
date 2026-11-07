"""Tests for explicit Agent runtime selection, provenance, and frozen cache mode."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from scripts.predict import (
    resolve_agent_runtime,
    verify_agent_runtime,
    run_inference,
    _compute_sha256,
)
from src.agent.model import TransformersActionModel


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture(autouse=True)
def mock_fast_weights_sha(monkeypatch: pytest.MonkeyPatch):
    """Avoid reading 1.5GB/6GB real model files in unit tests."""
    monkeypatch.setattr(
        "scripts.predict._compute_weights_sha256",
        lambda path: "4f7ccb86432644b599a7e05c4bc4b8c7212b4cde97622737e1cc6d745864498b"
        if path else None
    )


# ---------------------------------------------------------------------------
# 1. Runtime Selection, Resolution & Verification Tests
# ---------------------------------------------------------------------------

def test_resolve_runtime_explicit_nf4_on_simulated_t4(monkeypatch: pytest.MonkeyPatch):
    """Explicit nf4 on a 16GB GPU must activate NF4 with FP16 compute and skip agent merge."""
    fake_props = MagicMock()
    fake_props.total_memory = 15.9 * (1024**3)

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_properties", lambda dev: fake_props)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda dev: (7, 5))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda dev: "NVIDIA T4")
    monkeypatch.setattr("torch.cuda.is_bf16_supported", lambda: False)

    runtime = resolve_agent_runtime(agent_quantization="nf4", merge_adapters=True, has_adapter=True)
    assert runtime["requested_quantization"] == "nf4"
    assert runtime["actual_quantization"] == "nf4"
    assert runtime["compute_dtype"] == "torch.float16"
    assert runtime["device"] == "cuda:0"
    assert runtime["gpu_name"] == "NVIDIA T4"
    assert runtime["compute_capability"] == [7, 5]
    # Quantized agent skips merge even when merge_adapters=True
    assert runtime["actual_agent_merged"] is False


def test_resolve_runtime_explicit_none_on_small_gpu(monkeypatch: pytest.MonkeyPatch):
    """Explicit none on a 4GB GPU must disable NF4 and allow dense merge."""
    fake_props = MagicMock()
    fake_props.total_memory = 4.0 * (1024**3)

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_properties", lambda dev: fake_props)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda dev: (8, 6))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda dev: "NVIDIA RTX 3050")
    monkeypatch.setattr("torch.cuda.is_bf16_supported", lambda: True)

    runtime = resolve_agent_runtime(agent_quantization="none", merge_adapters=True, has_adapter=True)
    assert runtime["requested_quantization"] == "none"
    assert runtime["actual_quantization"] == "none"
    assert runtime["compute_dtype"] == "torch.bfloat16"
    assert runtime["device"] == "cuda:0"
    assert runtime["gpu_name"] == "NVIDIA RTX 3050"
    assert runtime["compute_capability"] == [8, 6]
    assert runtime["actual_agent_merged"] is True


def test_resolve_runtime_auto_preserves_vram_threshold(monkeypatch: pytest.MonkeyPatch):
    """Auto mode selects NF4 on <8GB and unquantized on >=8GB."""
    fake_props_small = MagicMock(total_memory=4.0 * (1024**3))
    fake_props_large = MagicMock(total_memory=16.0 * (1024**3))

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda dev: (7, 5))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda dev: "NVIDIA T4")
    monkeypatch.setattr("torch.cuda.is_bf16_supported", lambda: False)

    monkeypatch.setattr("torch.cuda.get_device_properties", lambda dev: fake_props_small)
    small_rt = resolve_agent_runtime(agent_quantization="auto", merge_adapters=True, has_adapter=True)
    assert small_rt["actual_quantization"] == "nf4"
    assert small_rt["actual_agent_merged"] is False

    monkeypatch.setattr("torch.cuda.get_device_properties", lambda dev: fake_props_large)
    large_rt = resolve_agent_runtime(agent_quantization="auto", merge_adapters=True, has_adapter=True)
    assert large_rt["actual_quantization"] == "none"
    assert large_rt["actual_agent_merged"] is True


def test_resolve_runtime_explicit_nf4_rejected_on_cpu(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(ValueError, match="Explicit agent_quantization='nf4' requires CUDA"):
        resolve_agent_runtime(agent_quantization="nf4", merge_adapters=True, has_adapter=True)


def test_resolve_runtime_invalid_string_rejected():
    with pytest.raises(ValueError, match="Invalid agent_quantization"):
        resolve_agent_runtime(agent_quantization="fp4_turbo", merge_adapters=True, has_adapter=True)


def test_transformers_action_model_agent_quantization_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify TransformersActionModel passes BitsAndBytesConfig when nf4 is requested on 16GB GPU,
    and sets explicit float32 dtype on CPU."""
    model_dir = tmp_path / "dummy_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    fake_props = MagicMock(total_memory=16.0 * (1024**3))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_properties", lambda dev: fake_props)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda dev: (7, 5))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda dev: "NVIDIA T4")
    monkeypatch.setattr("torch.cuda.is_bf16_supported", lambda: False)

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: MagicMock())

    passed_kwargs = {}
    mock_param = MagicMock()
    mock_param.dtype = "torch.float16"
    mock_param.device = "cuda:0"
    mock_hf_model = MagicMock()
    mock_hf_model.is_loaded_in_4bit = True  # Simulate successful NF4 load
    mock_hf_model.num_parameters.return_value = 3_000_000_000
    mock_hf_model.parameters.return_value = iter([mock_param])
    # Simulate a bnb Linear4bit module in the model
    mock_linear4bit = MagicMock()
    mock_linear4bit.compute_dtype = MagicMock()  # torch dtype mock
    mock_linear4bit.compute_dtype.__str__ = lambda self: "torch.float16"
    mock_linear4bit.quant_type = "nf4"

    # Setup bitsandbytes mock for module inspection
    import types
    fake_bnb_nn = types.ModuleType("bitsandbytes.nn")
    fake_bnb_nn.Linear4bit = type(mock_linear4bit)
    monkeypatch.setitem(sys.modules, "bitsandbytes.nn", fake_bnb_nn)

    def fake_modules(self_model):
        yield mock_linear4bit
    mock_hf_model.modules = lambda: fake_modules(mock_hf_model)

    def fake_from_pretrained(path, **kwargs):
        passed_kwargs.update(kwargs)
        return mock_hf_model

    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", fake_from_pretrained)

    # 1. Test explicit nf4 on 16GB GPU
    action_model = TransformersActionModel(str(model_dir), agent_quantization="nf4")
    assert "quantization_config" in passed_kwargs
    assert action_model.actual_quantization == "nf4"
    info = action_model.get_runtime_info()
    assert info["actual_quantization"] == "nf4"
    assert info["requested_quantization"] == "nf4"
    assert info["gpu_name"] == "NVIDIA T4"
    assert info["compute_capability"] == [7, 5]
    assert info["bnb_quant_type"] == "nf4"
    # compute_dtype should come from bnb module, not param_dtype
    assert "float16" in info["compute_dtype"]
    # param_dtype is a separate diagnostic
    assert "param_dtype" in info

    # 2. Test explicit none on same GPU — must produce dense model
    passed_kwargs.clear()
    mock_hf_model.is_loaded_in_4bit = False
    mock_hf_model.parameters.return_value = iter([mock_param])
    # Remove bnb modules — dense model has no Linear4bit
    mock_hf_model.modules = lambda: iter([])
    action_model_none = TransformersActionModel(str(model_dir), agent_quantization="none")
    assert "quantization_config" not in passed_kwargs
    assert action_model_none.actual_quantization == "none"
    assert action_model_none.bnb_quant_type is None

    # 3. Test CPU loader sets explicit float32
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    passed_kwargs.clear()
    cpu_param = MagicMock()
    cpu_param.dtype = "torch.float32"
    cpu_param.device = "cpu"
    mock_hf_model.parameters.return_value = iter([cpu_param])
    action_model_cpu = TransformersActionModel(str(model_dir), agent_quantization="none")
    import torch
    assert passed_kwargs.get("dtype") == torch.float32
    cpu_info = action_model_cpu.get_runtime_info()
    assert cpu_info["device"] == "cpu"
    assert cpu_info["gpu_name"] is None
    assert cpu_info["param_dtype"] == "torch.float32"
    assert cpu_info["compute_dtype"] == "torch.float32"


def test_requested_nf4_but_dense_model_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """When NF4 was requested via kwargs but model did not load in 4-bit, raise RuntimeError."""
    model_dir = tmp_path / "dummy_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    fake_props = MagicMock(total_memory=16.0 * (1024**3))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_properties", lambda dev: fake_props)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda dev: (7, 5))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda dev: "NVIDIA T4")
    monkeypatch.setattr("torch.cuda.is_bf16_supported", lambda: False)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: MagicMock())

    mock_param = MagicMock()
    mock_param.dtype = "torch.float16"
    mock_param.device = "cuda:0"
    mock_hf_model = MagicMock()
    mock_hf_model.is_loaded_in_4bit = False  # NF4 was requested but model loaded dense!
    mock_hf_model.num_parameters.return_value = 3_000_000_000
    mock_hf_model.parameters.return_value = iter([mock_param])
    mock_hf_model.modules = lambda: iter([])

    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda path, **kw: mock_hf_model)

    with pytest.raises(RuntimeError, match="NF4 quantization was requested but model did not load in 4-bit"):
        TransformersActionModel(str(model_dir), agent_quantization="nf4")


def test_mixed_parameter_storage_dtype_distinguished_from_quantized_compute_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When model storage parameters are uint8 or float32 embeddings, compute_dtype from
    bnb Linear4bit (float16) is correctly observed and distinguished from param_dtype."""
    model_dir = tmp_path / "dummy_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    fake_props = MagicMock(total_memory=16.0 * (1024**3))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_properties", lambda dev: fake_props)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda dev: (7, 5))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda dev: "NVIDIA T4")
    monkeypatch.setattr("torch.cuda.is_bf16_supported", lambda: False)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: MagicMock())

    # First param is uint8 (e.g. packed quantized weight) or float32 (embedding)
    mock_param_uint8 = MagicMock()
    mock_param_uint8.dtype = "torch.uint8"
    mock_param_uint8.device = "cuda:0"

    mock_linear4bit = MagicMock()
    mock_linear4bit.compute_dtype = MagicMock()
    mock_linear4bit.compute_dtype.__str__ = lambda self: "torch.float16"
    mock_linear4bit.quant_type = "nf4"

    import types
    fake_bnb_nn = types.ModuleType("bitsandbytes.nn")
    fake_bnb_nn.Linear4bit = type(mock_linear4bit)
    monkeypatch.setitem(sys.modules, "bitsandbytes.nn", fake_bnb_nn)

    mock_hf_model = MagicMock()
    mock_hf_model.is_loaded_in_4bit = True
    mock_hf_model.num_parameters.return_value = 3_000_000_000
    mock_hf_model.parameters.return_value = iter([mock_param_uint8])
    mock_hf_model.modules = lambda: iter([mock_linear4bit])

    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda path, **kw: mock_hf_model)

    action_model = TransformersActionModel(str(model_dir), agent_quantization="nf4")
    info = action_model.get_runtime_info()

    # param_dtype describes first parameter storage
    assert info["param_dtype"] == "torch.uint8"
    # compute_dtype describes active arithmetic dtype from Linear4bit
    assert info["compute_dtype"] == "torch.float16"
    assert info["bnb_quant_type"] == "nf4"
    assert info["actual_quantization"] == "nf4"

    # Verify against expected runtime on T4
    expected = resolve_agent_runtime(agent_quantization="nf4", merge_adapters=True, has_adapter=True)
    verify_agent_runtime(expected, info)


def test_observed_runtime_mismatch_raises_before_toolenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """When observed model runtime differs from expected runtime, fail before any ToolEnv construction.
    Output, metadata, and trace sentinels must be preserved byte-for-byte."""
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])
    cache_sha = _make_synthetic_cache(cache_file, {
        "sample_1": {"final_transcript": "hi", "history_transcripts": {"0": "hist 0"}}
    })

    out_file = tmp_path / "pred.jsonl"
    meta_file = out_file.with_suffix(".run_meta.json")
    trace_file = tmp_path / "trace.jsonl"

    # Write sentinels to all three files
    sentinel_output = b"PROTECTED OUTPUT BEFORE MODEL MISMATCH"
    sentinel_meta = b"PROTECTED META SENTINEL"
    sentinel_trace = b"PROTECTED TRACE SENTINEL"
    out_file.write_bytes(sentinel_output)
    meta_file.write_bytes(sentinel_meta)
    trace_file.write_bytes(sentinel_trace)

    # Mock TransformersActionModel to return mismatched actual_quantization
    class MismatchedModel:
        def __init__(self, *a, **k):
            self.parameter_count = 3_000_000_000
        def get_runtime_info(self):
            return {
                "requested_quantization": "nf4",
                "actual_quantization": "none",  # Mismatch: expected nf4!
                "param_dtype": "torch.uint8",
                "compute_dtype": "torch.float16",
                "bnb_quant_type": None,
                "device": "cuda:0",
                "gpu_name": "NVIDIA T4",
                "compute_capability": [7, 5],
                "actual_agent_merged": False,
            }

    monkeypatch.setattr("scripts.predict.TransformersActionModel", MismatchedModel)

    toolenv_called = []
    class SpyToolEnv:
        def __init__(self, *a, **k):
            toolenv_called.append("ToolEnv")

    monkeypatch.setattr("zaic_tools.ToolEnv", SpyToolEnv)

    # Force simulated T4 in resolver
    fake_props = MagicMock(total_memory=16.0 * (1024**3))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_properties", lambda dev: fake_props)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda dev: (7, 5))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda dev: "NVIDIA T4")
    monkeypatch.setattr("torch.cuda.is_bf16_supported", lambda: False)

    with pytest.raises(RuntimeError, match="Agent runtime verification failed for actual_quantization"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            agent_quantization="nf4",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            trace_file=str(trace_file),
            resume=False,
        )

    # ToolEnv must NOT have been instantiated
    assert toolenv_called == []
    # All three sentinels must be preserved byte-for-byte
    assert out_file.read_bytes() == sentinel_output
    assert meta_file.read_bytes() == sentinel_meta
    assert trace_file.read_bytes() == sentinel_trace


def test_resume_mismatch_prevents_runtime_and_hardware_mixing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Resume must reject appending if observed hardware (e.g. GPU name) differs from previous run."""
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1", "sample_2"])

    out_file = tmp_path / "predictions.jsonl"
    meta_file = out_file.with_suffix(".run_meta.json")

    from scripts.predict import ROOT, _compute_weights_sha256
    code_files = [
        ROOT / "src/agent/baseline.py",
        ROOT / "src/agent/model.py",
        ROOT / "src/asr/transcribe.py",
        ROOT / "src/guard/schema_guard.py",
        ROOT / "scripts/predict.py",
        ROOT / "src/runtime.py",
    ]
    code_hashes = {str(p.relative_to(ROOT)): _compute_sha256(p) for p in code_files if p.exists()}

    out_file.write_text(json.dumps({"id": "sample_1", "tool_calls": [], "state_hash": "h1"}) + "\n", encoding="utf-8")
    saved_meta = {
        "split": "train",
        "input_file": str(val_file),
        "input_sha256": _compute_sha256(val_file),
        "asr_model": "models/phowhisper-medium",
        "asr_adapter": None,
        "asr_adapter_sha256": _compute_weights_sha256("models/phowhisper-medium"),
        "agent_model": "models/qwen2.5-3b-instruct",
        "agent_adapter": None,
        "agent_adapter_sha256": _compute_weights_sha256("models/qwen2.5-3b-instruct"),
        "agent_quantization": "none",
        "legacy_history": False,
        "expected_runtime": {
            "requested_quantization": "none",
            "actual_quantization": "none",
            "param_dtype": "torch.float32",
            "compute_dtype": "torch.float32",
            "bnb_quant_type": None,
            "device": "cpu",
            "gpu_name": None,
            "compute_capability": None,
            "actual_agent_merged": False,
        },
        "observed_runtime": {
            "requested_quantization": "none",
            "actual_quantization": "none",
            "param_dtype": "torch.float32",
            "compute_dtype": "torch.float32",
            "bnb_quant_type": None,
            "device": "cpu",
            "gpu_name": "NVIDIA A100",  # Previously recorded A100!
            "compute_capability": [8, 0],
            "actual_agent_merged": False,
        },
        "mode": "cached_diagnostic",
        "asr_device": None,
        "merge_adapters": False,
        "reuse_prefix_cache": False,
        "history_tools": False,
        "history_policy": "recent_3_user_audio",
        "frozen_cache_sha256": None,
        "decoding": {
            "temperature": 0.0,
            "max_new_tokens": 192,
            "max_turns": 6,
            "sample_timeout_seconds": 24.5,
            "decision_deadline_seconds": 24.0,
        },
        "code_hashes": code_hashes,
    }
    meta_file.write_text(json.dumps(saved_meta, indent=2), encoding="utf-8")

    # Current model observed on CPU / different GPU
    class CurrentModel:
        def __init__(self, *a, **k):
            self.parameter_count = 3_000_000_000
        def get_runtime_info(self):
            return {
                "requested_quantization": "none",
                "actual_quantization": "none",
                "compute_dtype": "torch.float32",
                "device": "cpu",
                "gpu_name": None,  # Mismatch with saved A100
                "compute_capability": None,
                "actual_agent_merged": False,
            }

    monkeypatch.setattr("scripts.predict.TransformersActionModel", CurrentModel)
    mock_asr = MagicMock()
    mock_asr.return_value.parameter_count = 769_000_000
    mock_asr.return_value.transcribe.return_value = "dummy"
    monkeypatch.setattr("src.asr.transcribe.PhoWhisperASR", mock_asr)

    dummy_catalog = tmp_path / "train" / "train_tools_catalog.json"
    dummy_catalog.parent.mkdir(parents=True, exist_ok=True)
    dummy_catalog.write_text("[]", encoding="utf-8")

    cache_file = tmp_path / "cache.json"
    _make_synthetic_cache(cache_file, {
        "sample_1": {"final_transcript": "hi", "history_transcripts": {"0": "hist 0"}},
        "sample_2": {"final_transcript": "hi2", "history_transcripts": {"0": "hist 0"}},
    })

    with pytest.raises(ValueError, match="observed hardware/runtime mismatch on gpu_name"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            agent_quantization="none",
            resume=True,
            root_data=tmp_path,
            cache_file_override=str(cache_file),
        )


# ---------------------------------------------------------------------------
# 2. Strict Immutable Transcript-Artifact Mode Tests with Sentinels & Spies
# ---------------------------------------------------------------------------

def _make_synthetic_cache(cache_path: Path, samples_dict: dict, meta_override: dict | None = None) -> str:
    meta = {
        "version": "2.1",
        "asr_model": "models/phowhisper-medium",
        "asr_adapter": "models/phowhisper-medium-lora/best",
        "asr_weights_sha256": "4f7ccb86432644b599a7e05c4bc4b8c7212b4cde97622737e1cc6d745864498b",
        "history_policy": "recent_3_user_audio",
        "merge_adapters": True,
    }
    if meta_override:
        meta.update(meta_override)
    data = {"meta": meta, "samples": samples_dict}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return _compute_sha256(cache_path)


def _make_dummy_val_items(input_path: Path, sample_ids: list[str]) -> str:
    input_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for sid in sample_ids:
        item = {
            "id": sid,
            "audio": f"audio/{sid}.wav",
            "audio_text": f"gold transcript for {sid}",
            "history": [
                {"role": "user", "audio": f"audio/{sid}_h0.wav", "audio_text": "hist gold 0"},
                {"role": "assistant", "text": "assistant turn 1"},
            ],
        }
        lines.append(json.dumps(item))
    input_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _compute_sha256(input_path)


@pytest.fixture
def execution_spies(monkeypatch: pytest.MonkeyPatch):
    """Spies asserting that no model, live ASR, or ToolEnv runs during preflight rejection."""
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    spies = {"agent_model": [], "asr_model": [], "toolenv": []}

    class SpyAgent:
        def __init__(self, *a, **k):
            spies["agent_model"].append(k)
            self.parameter_count = 3_000_000_000
            self.requested_quantization = k.get("agent_quantization", "auto")
        def get_runtime_info(self):
            return {
                "requested_quantization": self.requested_quantization,
                "actual_quantization": "none",
                "param_dtype": "torch.float32",
                "compute_dtype": "torch.float32",
                "bnb_quant_type": None,
                "device": "cpu",
                "gpu_name": None,
                "compute_capability": None,
                "actual_agent_merged": False,
            }
        def next_action(self, *a, **k): return '{"action": "finish"}'
        def begin_sample(self): pass
        def end_sample(self): pass

    class SpyASR:
        def __init__(self, *a, **k):
            spies["asr_model"].append(k)
            self.parameter_count = 1_000_000_000
        def _load(self): pass
        def transcribe(self, path): return "live transcript"

    class SpyToolEnv:
        def __init__(self, *a, **k):
            spies["toolenv"].append(k)
        def get_tool_calls(self): return []
        def get_state_hash(self): return "hash"

    monkeypatch.setattr("scripts.predict.TransformersActionModel", SpyAgent)
    monkeypatch.setattr("src.asr.transcribe.PhoWhisperASR", SpyASR)
    monkeypatch.setattr("zaic_tools.ToolEnv", SpyToolEnv)
    return spies


def test_frozen_cache_duplicate_keys_rejected(tmp_path: Path, execution_spies):
    """Detect duplicate keys in frozen cache JSON before model or environment construction."""
    cache_file = tmp_path / "dup_cache.json"
    raw_json = """{
      "meta": {
        "version": "2.1",
        "asr_model": "models/phowhisper-medium",
        "asr_adapter": "models/phowhisper-medium-lora/best",
        "asr_weights_sha256": "4f7ccb86432644b599a7e05c4bc4b8c7212b4cde97622737e1cc6d745864498b",
        "history_policy": "recent_3_user_audio",
        "merge_adapters": true
      },
      "samples": {
        "sample_1": {
          "final_transcript": "t1",
          "history_transcripts": {"0": "h0"}
        },
        "sample_1": {
          "final_transcript": "duplicate t1",
          "history_transcripts": {"0": "h0"}
        }
      }
    }"""
    cache_file.write_text(raw_json, encoding="utf-8")
    cache_sha = _compute_sha256(cache_file)

    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    out_file = tmp_path / "pred_dup.jsonl"
    sentinel = b"PROTECTED OUTPUT BEFORE DUP KEY"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="Duplicate key 'sample_1' found in JSON object"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["asr_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_missing_or_empty_asr_weights_sha_rejected(tmp_path: Path, execution_spies):
    """Missing or empty asr_weights_sha256 in cache meta must fail before output mutation."""
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    cache_sha = _make_synthetic_cache(
        cache_file,
        {"sample_1": {"final_transcript": "t1", "history_transcripts": {"0": "h0"}}},
        meta_override={"asr_weights_sha256": "   "}  # empty whitespace
    )

    out_file = tmp_path / "pred.jsonl"
    sentinel = b"SENTINEL PROTECTED"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="missing valid nonempty 'asr_weights_sha256'"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_empty_or_whitespace_history_rejected(tmp_path: Path, execution_spies):
    """Whitespace or empty history transcript must be rejected before output mutation."""
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    cache_sha = _make_synthetic_cache(cache_file, {
        "sample_1": {
            "final_transcript": "valid final",
            "history_transcripts": {"0": "   "}  # whitespace history
        }
    })

    out_file = tmp_path / "pred.jsonl"
    sentinel = b"SENTINEL PROTECTED"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="missing or empty in frozen cache"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_legacy_history_rejected(tmp_path: Path, execution_spies):
    """legacy_history=True is prohibited with frozen cache mode."""
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    cache_sha = _make_synthetic_cache(cache_file, {
        "sample_1": {"final_transcript": "t1", "history_transcripts": {"0": "h0"}}
    })

    out_file = tmp_path / "pred.jsonl"
    sentinel = b"SENTINEL PROTECTED"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="legacy_history=True is prohibited with frozen cache mode"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            legacy_history=True,  # Prohibited!
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_sha_mismatch_fails_before_output(tmp_path: Path, execution_spies):
    cache_file = tmp_path / "cache.json"
    _make_synthetic_cache(cache_file, {})
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    out_file = tmp_path / "pred.jsonl"
    sentinel = b"SENTINEL OUTPUT CONTENT"
    out_file.write_bytes(sentinel)

    wrong_sha = "a" * 64
    with pytest.raises(ValueError, match="Frozen cache SHA-256 mismatch"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            cache_file_override=str(cache_file),
            frozen_cache_sha256=wrong_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_forbidden_in_online_or_gold_mode(tmp_path: Path, execution_spies):
    cache_file = tmp_path / "cache.json"
    cache_sha = _make_synthetic_cache(cache_file, {})
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    with pytest.raises(ValueError, match="allowed only in cached_diagnostic mode"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(tmp_path / "out.jsonl"),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="online_e2e",
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
        )

    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_requires_cache_arg(tmp_path: Path, execution_spies):
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    with pytest.raises(ValueError, match="requires --cache PATH"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(tmp_path / "out.jsonl"),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            cache_file_override=None,
            frozen_cache_sha256="abc" * 20 + "abcd",
        )

    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_incomplete_history_rejected(tmp_path: Path, execution_spies):
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    samples = {
        "sample_1": {
            "final_transcript": "complete final transcript",
            "history_transcripts": {},  # missing "0"
        }
    }
    cache_sha = _make_synthetic_cache(cache_file, samples)

    out_file = tmp_path / "out.jsonl"
    sentinel = b"SENTINEL"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="missing history transcript for turn 0"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_empty_final_transcript_rejected(tmp_path: Path, execution_spies):
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    samples = {
        "sample_1": {
            "final_transcript": "   ",  # empty string
            "history_transcripts": {"0": "history text"},
        }
    }
    cache_sha = _make_synthetic_cache(cache_file, samples)

    out_file = tmp_path / "out.jsonl"
    sentinel = b"SENTINEL"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="missing or empty final_transcript"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_missing_sample_rejected(tmp_path: Path, execution_spies):
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1", "sample_2"])

    samples = {
        "sample_1": {
            "final_transcript": "text 1",
            "history_transcripts": {"0": "hist 0"},
        }
    }
    cache_sha = _make_synthetic_cache(cache_file, samples)

    out_file = tmp_path / "out.jsonl"
    sentinel = b"SENTINEL"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="missing from frozen cache"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_duplicate_sample_ids_rejected(tmp_path: Path, execution_spies):
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    val_file.write_text(
        json.dumps({"id": "dup_1", "audio": "a.wav", "history": []}) + "\n" +
        json.dumps({"id": "dup_1", "audio": "a.wav", "history": []}) + "\n",
        encoding="utf-8"
    )

    samples = {
        "dup_1": {
            "final_transcript": "final",
            "history_transcripts": {},
        }
    }
    cache_sha = _make_synthetic_cache(cache_file, samples)

    out_file = tmp_path / "out.jsonl"
    sentinel = b"SENTINEL"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="Duplicate sample IDs found in input items"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_meta_mismatch_rejected(tmp_path: Path, execution_spies):
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    samples = {
        "sample_1": {
            "final_transcript": "final",
            "history_transcripts": {"0": "hist 0"},
        }
    }
    cache_sha = _make_synthetic_cache(cache_file, samples, meta_override={"history_policy": "wrong_policy"})

    out_file = tmp_path / "out.jsonl"
    sentinel = b"SENTINEL"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="history_policy mismatch"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            history_policy="recent_3_user_audio",
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_asr_weights_mismatch_rejected(tmp_path: Path, execution_spies):
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    samples = {
        "sample_1": {
            "final_transcript": "final",
            "history_transcripts": {"0": "hist 0"},
        }
    }
    cache_sha = _make_synthetic_cache(cache_file, samples, meta_override={"asr_weights_sha256": "wrong_asr_weights_sha"})

    out_file = tmp_path / "out.jsonl"
    sentinel = b"SENTINEL"
    out_file.write_bytes(sentinel)

    with pytest.raises(ValueError, match="ASR adapter weights SHA-256 mismatch"):
        run_inference(
            split="train",
            input_file=str(val_file),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            mode="cached_diagnostic",
            merge_adapters=True,
            cache_file_override=str(cache_file),
            frozen_cache_sha256=cache_sha,
            resume=False,
        )

    assert out_file.read_bytes() == sentinel
    assert execution_spies["agent_model"] == []
    assert execution_spies["toolenv"] == []


def test_frozen_cache_path_difference_allowed_when_weights_and_meta_match(
    tmp_path: Path, execution_spies
):
    """Path strings in cache meta may differ from staged paths in explicit frozen mode."""
    cache_file = tmp_path / "cache.json"
    val_file = tmp_path / "val.jsonl"
    _make_dummy_val_items(val_file, ["sample_1"])

    samples = {
        "sample_1": {
            "final_transcript": "valid final transcript",
            "history_transcripts": {"0": "valid history transcript 0"},
        }
    }
    meta_override = {
        "asr_model": "/old/staged/models/phowhisper-medium",
        "asr_adapter": "/old/staged/models/phowhisper-medium-lora/best",
        "asr_weights_sha256": "4f7ccb86432644b599a7e05c4bc4b8c7212b4cde97622737e1cc6d745864498b",
        "history_policy": "recent_3_user_audio",
        "merge_adapters": True,
    }
    cache_sha = _make_synthetic_cache(cache_file, samples, meta_override=meta_override)

    out_file = tmp_path / "out.jsonl"
    trace_file = tmp_path / "trace.jsonl"

    initial_sha = _compute_sha256(cache_file)
    run_inference(
        split="train",
        input_file=str(val_file),
        output_file=str(out_file),
        asr_model="models/phowhisper-medium",
        asr_adapter="models/phowhisper-medium-lora/best",
        agent_model="models/qwen2.5-3b-instruct",
        mode="cached_diagnostic",
        merge_adapters=True,
        history_policy="recent_3_user_audio",
        cache_file_override=str(cache_file),
        frozen_cache_sha256=cache_sha,
        trace_file=str(trace_file),
        resume=False,
    )

    # Inference succeeded, output produced
    assert out_file.is_file()
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["id"] == "sample_1"

    # Verify run_meta contains both expected and observed runtime
    run_meta = json.loads(out_file.with_suffix(".run_meta.json").read_text(encoding="utf-8"))
    assert "expected_runtime" in run_meta
    assert "observed_runtime" in run_meta
    assert run_meta["expected_runtime"]["actual_quantization"] == "none"
    assert run_meta["observed_runtime"]["actual_quantization"] == "none"

    # Spies: Agent model called 1 time, ToolEnv called 1 time, ASR called 0 times (no live fallback!)
    assert len(execution_spies["agent_model"]) == 1
    assert len(execution_spies["toolenv"]) == 1
    assert execution_spies["asr_model"] == []

    # Cache file must NOT have mutated
    final_sha = _compute_sha256(cache_file)
    assert final_sha == initial_sha
