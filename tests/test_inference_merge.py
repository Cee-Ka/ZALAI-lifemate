"""Dense merging is optional, offline, and tested with actual nonzero LoRA."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from scripts.predict import load_or_init_cache, save_cache
from src.agent.model import TransformersActionModel
from src.asr.transcribe import PhoWhisperASR
from src.runtime import merge_inference_adapter


def test_dense_merge_preserves_nonzero_adapter_forward():
    torch.manual_seed(42)
    model = peft.get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(4, 4)),
        peft.LoraConfig(r=2, lora_alpha=4, target_modules=["0"]),
    ).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.15)
        inputs = torch.randn(3, 4)
        expected = model(inputs)
        merged = merge_inference_adapter(model, True, "test")
        actual = merged(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert not any("lora_" in name for name, _ in merged.named_parameters())


@pytest.mark.parametrize("enabled,four_bit,eight_bit", [
    (False, False, False),
    (True, True, False),
    (True, False, True),
])
def test_disabled_or_quantized_merge_preserves_model(enabled, four_bit, eight_bit):
    model = SimpleNamespace(is_loaded_in_4bit=four_bit, is_loaded_in_8bit=eight_bit,
                            merge_and_unload=MagicMock())
    assert merge_inference_adapter(model, enabled, "test") is model
    model.merge_and_unload.assert_not_called()


@pytest.mark.parametrize("component", ["asr", "agent"])
def test_loaders_merge_before_inference(tmp_path, monkeypatch, component):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base, adapter, merged = MagicMock(), MagicMock(), MagicMock()
    base.num_parameters.return_value = 769_000_000 if component == "asr" else 3_090_000_000
    adapter.is_loaded_in_4bit = adapter.is_loaded_in_8bit = False
    adapter.merge_and_unload.return_value = merged
    attach = MagicMock(return_value=adapter)
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", attach)
    if component == "asr":
        base.to.return_value = base
        monkeypatch.setattr(transformers.WhisperForConditionalGeneration, "from_pretrained", MagicMock(return_value=base))
        monkeypatch.setattr(transformers.WhisperProcessor, "from_pretrained", MagicMock())
        instance = PhoWhisperASR(str(tmp_path), device="cpu", adapter_path=str(tmp_path), merge_adapter=True)
        instance._load()
        assert instance._model is merged
    else:
        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", MagicMock(return_value=base))
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", MagicMock())
        instance = TransformersActionModel(str(tmp_path), str(tmp_path), merge_adapter=True)
        assert instance.model is merged
    adapter.merge_and_unload.assert_called_once_with(safe_merge=True)
    merged.eval.assert_called_once()


def test_cache_invalidates_when_asr_merge_setting_changes(tmp_path):
    path = tmp_path / "cache.json"
    cache, _ = load_or_init_cache(path, "asr", "adapter", "policy", merge_adapters=False)
    cache["samples"]["sample"] = {"final_transcript": "unmerged"}
    save_cache(path, cache)
    restored, valid = load_or_init_cache(path, "asr", "adapter", "policy", merge_adapters=False)
    assert valid and restored["samples"]
    merged, valid = load_or_init_cache(path, "asr", "adapter", "policy", merge_adapters=True)
    assert not valid and not merged["samples"]
    assert merged["meta"]["merge_adapters"] is True
    assert json.loads(path.read_text())["samples"]  # Invalidating never overwrites source cache here.
