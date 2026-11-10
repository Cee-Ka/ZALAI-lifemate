"""Resume equivalence on a small stochastic CPU model, without downloading weights."""

import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.training.continuation import ContinuationTrainer, preserved_probe_state, seed_training


class TinyAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor(0.25), requires_grad=False)
        self.adapter = torch.nn.Linear(2, 1)
        self.dropout = torch.nn.Dropout(0.2)
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))

    def forward(self, x, y):
        self.calls.add_(1)
        noise = 1 + 0.01 * random.random() + 0.01 * np.random.random()
        prediction = self.dropout(self.adapter(x)) + self.base
        return SimpleNamespace(loss=((prediction - y) ** 2).mean() * noise)


RECORDS = [{"x": [i / 10, 1.0], "y": [i / 20]} for i in range(9)]


def collate(rows):
    return {key: torch.tensor([r[key] for r in rows]) for key in ["x", "y"]}


def runner(path, *, seed=11, records=None, learning_rate=0.01, checkpoint_every=0, **kwargs):
    seed_training(seed)
    model = TinyAdapter()
    scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=16, growth_interval=1)
    return ContinuationTrainer(model, RECORDS if records is None else records, collate, path,
                               epochs=2, batch_size=2, grad_accum=2, learning_rate=learning_rate,
                               seed=11, device="cpu", checkpoint_every=checkpoint_every, scaler=scaler,
                               provenance={"base": "fixed-tiny", "initial_adapter": "seed11"}, **kwargs)


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_tree(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            equal_tree(left, right)
    else:
        assert a == b


@pytest.mark.parametrize("interrupt", [1, 2, 3, 4])
def test_resume_matches_uninterrupted_with_tail_epoch_shuffle_rng_and_scaler(tmp_path, interrupt):
    continuous = runner(tmp_path / "continuous")
    expected_events = continuous.run()
    expected_rng = (random.random(), np.random.random(), torch.rand(3))
    interrupted = runner(tmp_path / "interrupted")
    first = interrupted.run(stop_after_updates=interrupt)
    # Constructor/setup in the new process consumes different RNG and initializes different adapter weights.
    resumed = runner(tmp_path / "resumed", seed=999)
    resumed.load_checkpoint(interrupted.last_checkpoint)
    second = resumed.run()
    actual_rng = (random.random(), np.random.random(), torch.rand(3))
    assert first + second == expected_events
    assert len(second) == 6 - interrupt
    assert sorted(i for e in expected_events[:3] for i in e["sample_indices"]) == list(range(9))
    assert sorted(i for e in expected_events[3:] for i in e["sample_indices"]) == list(range(9))
    equal_tree(continuous.model.state_dict(), resumed.model.state_dict())
    equal_tree(continuous.optimizer.state_dict(), resumed.optimizer.state_dict())
    equal_tree(continuous.scheduler.state_dict(), resumed.scheduler.state_dict())
    equal_tree(continuous.scaler.state_dict(), resumed.scaler.state_dict())
    equal_tree(expected_rng, actual_rng)
    assert continuous.cursor == resumed.cursor == {"epoch": 2, "next_batch": 0, "global_step": 6, "update_attempts": 6}
    assert resumed.run() == []  # A completed resume must not retrain data.


def test_partial_accumulation_has_correct_gradient_scale(tmp_path):
    seed_training(19)
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(0.1)
    class LossModel(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer
        def forward(self, x, y):
            return SimpleNamespace(loss=((self.layer(x) - y) ** 2).mean())
    records = [{"x": [0.2], "y": [0.1]}]  # One microbatch in a group of up to 8.
    trainer = ContinuationTrainer(LossModel(model), records, collate, tmp_path,
                                  batch_size=1, grad_accum=8, epochs=1,
                                  learning_rate=0.01, device="cpu", checkpoint_every=0)
    captured = []
    def inspect_step(optimizer, args, kwargs):
        captured.append(model.weight.grad.clone())
    trainer.optimizer.register_step_pre_hook(inspect_step)
    trainer.run()
    assert torch.allclose(captured[0], torch.tensor([[-0.032]]), atol=1e-7)


def test_probe_restores_weights_buffers_gradients_modes_and_rng_on_error():
    seed_training(7)
    model = TinyAdapter().eval()
    before = copy.deepcopy(model.state_dict())
    model.adapter.weight.grad = torch.ones_like(model.adapter.weight)
    python_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with pytest.raises(RuntimeError, match="probe failed"):
        with preserved_probe_state(model):
            model.train()
            model(**collate(RECORDS[:2])).loss.backward()
            with torch.no_grad():
                model.adapter.weight.add_(5)
            raise RuntimeError("probe failed")
    equal_tree(before, model.state_dict())
    assert not model.training and not model.dropout.training
    assert torch.equal(model.adapter.weight.grad, torch.ones_like(model.adapter.weight))
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], np_state[1])
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_reject_changed_dataset_config_and_incomplete_or_corrupt_checkpoint(tmp_path):
    original = runner(tmp_path / "original")
    original.run(stop_after_updates=1)
    checkpoint = original.last_checkpoint
    changed = runner(tmp_path / "other", records=RECORDS[:-1])
    before = copy.deepcopy(changed.model.state_dict())
    with pytest.raises(ValueError, match="contract mismatch"):
        changed.load_checkpoint(checkpoint)
    equal_tree(before, changed.model.state_dict())
    fresh = runner(tmp_path / "fresh")
    changed_lr = runner(tmp_path / "changed_lr", learning_rate=0.002)
    with pytest.raises(ValueError, match="contract mismatch"):
        changed_lr.load_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="Incomplete"):
        fresh.load_checkpoint(tmp_path)
    state_file = checkpoint / "training_state.pt"
    with state_file.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        fresh.load_checkpoint(checkpoint)


def test_peft_adapter_checkpoint_export_and_resume_without_download(tmp_path):
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from transformers import LlamaConfig, LlamaForCausalLM

    seed_training(3)
    base_path = tmp_path / "tiny_base"
    LlamaForCausalLM(LlamaConfig(vocab_size=24, hidden_size=16, intermediate_size=24,
                                num_hidden_layers=1, num_attention_heads=2,
                                num_key_value_heads=2)).save_pretrained(base_path)
    records = [{"input_ids": [1, i + 2, 4, 5], "labels": [-100, -100, 4, 5]} for i in range(3)]
    def collator(rows):
        return {key: torch.tensor([r[key] for r in rows]) for key in ["input_ids", "labels"]}
    def make_trainer(folder):
        seed_training(8)
        model = get_peft_model(LlamaForCausalLM.from_pretrained(base_path, local_files_only=True),
                               LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        return ContinuationTrainer(model, records, collator, folder, device="cpu",
                                   batch_size=1, grad_accum=2, checkpoint_every=0)
    full = make_trainer(tmp_path / "full")
    expected = full.run()
    interrupted = make_trainer(tmp_path / "part")
    first = interrupted.run(stop_after_updates=1)
    assert (interrupted.last_checkpoint / "adapter_model.safetensors").exists()
    exported = PeftModel.from_pretrained(
        LlamaForCausalLM.from_pretrained(base_path, local_files_only=True), interrupted.last_checkpoint)
    equal_tree(get_peft_model_state_dict(interrupted.model), get_peft_model_state_dict(exported))
    resumed = make_trainer(tmp_path / "resumed")
    resumed.load_checkpoint(interrupted.last_checkpoint)
    assert first + resumed.run() == expected
    equal_tree(full.model.state_dict(), resumed.model.state_dict())


def test_wall_deadline_checkpoints_before_next_group_and_resumes_exactly(tmp_path, monkeypatch):
    from src.training import continuation
    clock = [0.0]
    monkeypatch.setattr(continuation.time, "monotonic", lambda: clock[0])
    continuous = runner(tmp_path / "continuous")
    expected_events = continuous.run()
    interrupted = runner(tmp_path / "interrupted")
    original_forward = interrupted.model.forward

    def timed_forward(**kwargs):
        clock[0] += 2.0
        return original_forward(**kwargs)

    monkeypatch.setattr(interrupted.model, "forward", timed_forward)
    first = interrupted.run(deadline=12, estimated_update_seconds=4, checkpoint_reserve_seconds=3)
    assert len(first) == 1
    assert interrupted.last_run_summary["stop_reason"] == "wall_deadline"
    assert (interrupted.last_checkpoint / "COMPLETE").exists()
    resumed = runner(tmp_path / "resumed", seed=999)
    resumed.load_checkpoint(interrupted.last_checkpoint)
    assert first + resumed.run() == expected_events
    equal_tree(continuous.model.state_dict(), resumed.model.state_dict())
    equal_tree(continuous.optimizer.state_dict(), resumed.optimizer.state_dict())


def test_insufficient_session_budget_saves_initial_state_without_training(tmp_path):
    import time
    trainer = runner(tmp_path / "no-budget")
    before = copy.deepcopy(trainer.model.state_dict())
    events = trainer.run(deadline=time.monotonic() + 5, estimated_update_seconds=4,
                         checkpoint_reserve_seconds=3)
    assert events == [] and trainer.cursor["update_attempts"] == 0
    assert trainer.last_run_summary["stop_reason"] == "wall_deadline"
    assert (trainer.last_checkpoint / "COMPLETE").exists()
    equal_tree(before, trainer.model.state_dict())


def test_retention_keeps_two_complete_checkpoints_in_own_output_only(tmp_path):
    trainer = runner(tmp_path / "run", checkpoint_every=1, keep_checkpoints=2)
    trainer.run()
    checkpoints = sorted(p.name for p in (tmp_path / "run").glob("checkpoint-*"))
    assert checkpoints == ["checkpoint-5", "checkpoint-6"]
    assert (trainer.last_checkpoint / "COMPLETE").is_file()
