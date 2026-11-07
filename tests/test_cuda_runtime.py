"""Runtime policy regressions use mocked NVIDIA hardware, never allocate CUDA."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import time

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.agent.model import TransformersActionModel
from src.runtime import is_fatal_cuda_error


@pytest.mark.parametrize("major,vram_gb,expected,quantized", [
    (7, 16, torch.float16, False),   # T4, even if BF16 emulation reports support.
    (8, 24, torch.bfloat16, False), # A30.
    (8, 4, torch.bfloat16, True),   # RTX 3050 NF4.
])
def test_agent_selects_native_dtype_and_one_device(tmp_path, monkeypatch, major, vram_gb, expected, quantized):
    monkeypatch.setattr(torch, "manual_seed", MagicMock())
    monkeypatch.setattr(torch.cuda, "manual_seed_all", MagicMock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (major, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory=vram_gb * 1024**3, name="NVIDIA GPU"))
    model = MagicMock()
    model.num_parameters.return_value = 3_090_000_000
    model.is_loaded_in_4bit = quantized
    loader = MagicMock(return_value=model)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", loader)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", MagicMock())
    TransformersActionModel(str(tmp_path))
    kwargs = loader.call_args.kwargs
    assert kwargs["dtype"] == expected
    assert kwargs["device_map"] == {"": 0}
    assert ("quantization_config" in kwargs) is quantized
    if quantized:
        assert kwargs["quantization_config"].bnb_4bit_compute_dtype == expected


@pytest.mark.parametrize("message,expected", [
    ("CUDA error: an illegal memory access was encountered", True),
    ("CUDA error: device-side assert triggered", True),
    ("CUDA error: unspecified launch failure", True),
    ("CUDA out of memory. Tried to allocate 64 MiB", False),
    ("sample exceeded 24.5 seconds", False),
])
def test_fatal_cuda_classification(message, expected):
    assert is_fatal_cuda_error(RuntimeError(message)) is expected


def test_exhausted_generation_budget_cannot_report_model_finish():
    model = object.__new__(TransformersActionModel)
    with pytest.raises(TimeoutError, match="generation budget exhausted"):
        model.next_action([], deadline=time.monotonic() - 1)
