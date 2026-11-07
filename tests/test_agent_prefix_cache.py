"""Actual small Qwen generation checks; offline CPU only, no ToolEnv states."""

import time

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.agent.model import TransformersActionModel
from src.agent.baseline import run_agent
from src.agent.trace import SampleTrace


class Tokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        ids = torch.tensor([messages[-1]["content"][:kwargs["max_length"]]])
        return transformers.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def decode(self, ids, **kwargs):
        return ",".join(map(str, ids.tolist()))


@pytest.fixture
def models(monkeypatch):
    torch.manual_seed(42)
    tiny = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        eos_token_id=None, bos_token_id=1, pad_token_id=0,
    )).eval()
    forward_lengths, prefill_lengths = [], []
    tiny.register_forward_pre_hook(
        lambda module, args, kwargs: forward_lengths.append(kwargs["input_ids"].shape[-1]),
        with_kwargs=True,
    )
    real_generate = tiny.generate

    def short_generate(**kwargs):
        # Keep tests quick while exercising the production call and actual cache.
        assert kwargs["max_new_tokens"] == 192
        kwargs["max_new_tokens"] = 4
        start = len(forward_lengths)
        output = real_generate(**kwargs)
        prefill_lengths.append(forward_lengths[start])
        return output

    monkeypatch.setattr(tiny, "generate", short_generate)

    def create(enabled):
        action = object.__new__(TransformersActionModel)
        action.torch, action.model, action.tokenizer = torch, tiny, Tokenizer()
        action.max_input_tokens = 8192
        action.reuse_prefix_cache = enabled
        action.begin_sample()
        return action

    return create, prefill_lengths


def generate(model, tokens):
    return model.next_action([{"role": "user", "content": tokens}], time.monotonic() + 30)


def test_cached_and_fresh_qwen_tokens_match_and_skip_prefix_prefill(models):
    create, prefills = models
    cached, plain = create(True), create(False)
    first = [1, 3, 4, 5] * 8
    second = first + [7, 8, 9]
    assert generate(cached, first) == generate(plain, first)
    assert cached._prefix_cache.get_seq_length() == len(first)  # Generated KV was removed.
    assert generate(cached, second) == generate(plain, second)
    assert prefills == [len(first), len(first), 3, len(second)]
    assert cached.sample_generation_stats[-1]["cached_prompt_tokens"] == len(first)
    assert cached.sample_generation_stats[-1]["generated_tokens"] == 4


@pytest.mark.parametrize("change", ["mismatch", "shorter", "same", "sample_reset", "truncated"])
def test_prefix_cannot_be_reused_for_changed_or_new_sample_inputs(models, change):
    create, _ = models
    cached, plain = create(True), create(False)
    first = [1, 3, 4, 5]
    generate(cached, first)
    tokens = {"mismatch": [2, 3, 4, 5, 7], "shorter": [1, 3],
              "same": first, "sample_reset": first + [7], "truncated": first + [7, 8]}[change]
    if change == "sample_reset":
        cached.begin_sample()
    if change == "truncated":
        cached.max_input_tokens = plain.max_input_tokens = 5
    assert generate(cached, tokens) == generate(plain, tokens)
    assert cached.sample_generation_stats[-1]["cached_prompt_tokens"] == 0
    if change == "truncated":
        assert cached._prefix_cache is None
    cached.end_sample()
    assert cached._prefix_cache is None and cached._prefix_ids is None


def test_generation_failure_discards_mutable_cache(models, monkeypatch):
    create, _ = models
    cached = create(True)
    generate(cached, [1, 3, 4, 5])

    def fail(**kwargs):
        raise TimeoutError("generation interrupted")

    monkeypatch.setattr(cached.model, "generate", fail)
    with pytest.raises(TimeoutError, match="interrupted"):
        generate(cached, [1, 3, 4, 5, 7])
    assert cached._prefix_cache is None and cached._prefix_ids is None
    assert cached.sample_generation_stats[-1]["error"] == "TimeoutError"


def test_agent_resets_model_sample_and_exports_generation_statistics():
    class Model:
        def __init__(self):
            self.boundaries = []

        def begin_sample(self):
            self.boundaries.append("begin")
            self.sample_generation_stats = []

        def next_action(self, messages, deadline):
            self.sample_generation_stats.append({"turn_index": 0, "prompt_tokens": 123,
                                                  "cached_prompt_tokens": 0, "generated_tokens": 5})
            return '{"action":"finish"}'

        def end_sample(self):
            self.boundaries.append("end")

    class Env:
        def get_tool_calls(self):
            return []

        def get_state_hash(self):
            return "a" * 64

    model = Model()
    trace = SampleTrace("run", "sample", "asr", "audio", False)
    run_agent({"context": {"installed_apps": {}}}, "hello", {"apps": []},
              Env(), model, time.monotonic() + 10, sample_trace=trace)
    assert model.boundaries == ["begin", "end"]
    assert trace.prompt_tokens == 123
    assert trace.turns[0]["generation"]["generated_tokens"] == 5
