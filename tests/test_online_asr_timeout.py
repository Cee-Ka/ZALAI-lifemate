"""Online ASR failures finalize the sole environment and do not abort the run."""

import json
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from scripts import predict
from src.asr import transcribe as asr_module
import zaic_tools


@pytest.mark.parametrize("phase,error_type", [
    ("asr_final", TimeoutError),
    ("asr_history", TimeoutError),
    ("asr_history", RuntimeError),
])
def test_online_asr_failure_emits_record_and_continues(tmp_path, monkeypatch, phase, error_type):
    root = tmp_path / "data"
    (root / "train").mkdir(parents=True)
    (root / "train/train_tools_catalog.json").write_text('{"apps": []}')
    items = [
        {"id": "first", "audio": "first.wav", "context": {"installed_apps": {}},
         "history": [{"role": "user", "audio": "first_history.wav", "audio_text": "gold must not be used"}]},
        {"id": "second", "audio": "second.wav", "context": {"installed_apps": {}}, "history": []},
    ]
    input_file = tmp_path / "input.jsonl"
    input_file.write_text("".join(json.dumps(item) + "\n" for item in items))
    output, trace = tmp_path / "predictions.jsonl", tmp_path / "trace.jsonl"
    events, environments = [], {}

    def make_env(split, sid, root):
        assert sid not in environments, "A second environment was created for the same sample"
        events.append(("env", sid))
        env = MagicMock()
        env.get_tool_calls.return_value = []
        env.get_state_hash.return_value = ("a" if sid == "first" else "b") * 64
        environments[sid] = env
        return env

    def transcribe(path, deadline):
        events.append(("asr", path.name))
        if path.name == ("first.wav" if phase == "asr_final" else "first_history.wav"):
            raise error_type("test ASR failure")
        return "hello"

    model = MagicMock()
    model.parameter_count = 3_090_000_000
    model.next_action.return_value = '{"action":"finish"}'
    model.get_runtime_info.return_value = {
        "requested_quantization": "auto",
        "actual_quantization": "none",
        "actual_agent_merged": False,
        "param_dtype": "torch.float32",
        "compute_dtype": "torch.float32",
        "device": "cpu",
        "gpu_name": None,
        "compute_capability": None,
    }
    asr = MagicMock()
    asr.parameter_count = 769_000_000
    asr.transcribe.side_effect = transcribe
    monkeypatch.setattr(predict, "TransformersActionModel", lambda *args, **kwargs: model)
    monkeypatch.setattr(asr_module, "PhoWhisperASR", lambda *args, **kwargs: asr)
    monkeypatch.setattr(zaic_tools, "ToolEnv", make_env)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # Exercise the exception handling without arming a real 24.5-second timer.
    timer = MagicMock()
    monkeypatch.setattr(predict.signal, "setitimer", timer)

    predict.run_inference(
        split="train", input_file=str(input_file), output_file=str(output),
        asr_model="unused", agent_model="unused", root_data=root,
        mode="online_e2e", asr_device="cpu", trace_file=str(trace), resume=False,
    )
    predictions = [json.loads(line) for line in output.read_text().splitlines()]
    traces = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [r["id"] for r in predictions] == ["first", "second"]
    assert predictions[0] == {"id": "first", "tool_calls": [], "state_hash": "a" * 64}
    assert traces[0]["final_stop_reason"] == ("timeout" if error_type is TimeoutError else "exception")
    assert phase in traces[0]["error"]
    assert traces[0]["timings"][phase + "_ms"] > 0
    assert traces[0]["timings"]["finalize_ms"] >= 0
    assert traces[1]["final_stop_reason"] == "model_finish"
    assert events.index(("env", "first")) < events.index(("asr", "first.wav"))
    assert events.index(("env", "second")) < events.index(("asr", "second.wav"))
    assert model.next_action.call_count == 1
    for env in environments.values():
        env.get_tool_calls.assert_called_once()
        env.get_state_hash.assert_called_once()
        env.call.assert_not_called()
    assert timer.call_args.args == (predict.signal.ITIMER_REAL, 0)


@pytest.mark.parametrize("mode,phase", [
    ("online_e2e", "asr_final"),
    ("online_e2e", "agent"),
    ("cached_diagnostic", "agent"),
])
def test_fatal_cuda_error_flushes_current_sample_then_stops(tmp_path, monkeypatch, mode, phase):
    root = tmp_path / "data"
    (root / "train").mkdir(parents=True)
    (root / "train/train_tools_catalog.json").write_text('{"apps": []}')
    items = [
        {"id": sid, "audio": f"{sid}.wav", "context": {"installed_apps": {}}, "history": []}
        for sid in ["first", "second"]
    ]
    input_file = tmp_path / "input.jsonl"
    input_file.write_text("".join(json.dumps(item) + "\n" for item in items))
    output, trace = tmp_path / "predictions.jsonl", tmp_path / "trace.jsonl"
    fatal = RuntimeError("CUDA error: an illegal memory access was encountered")
    environments = []
    loader_options = {}

    def make_env(split, sid, root):
        environments.append(sid)
        env = MagicMock()
        env.get_tool_calls.return_value = []
        env.get_state_hash.return_value = "a" * 64
        return env

    def transcribe(*args, **kwargs):
        if phase == "asr_final":
            raise fatal
        return "hello"

    model = MagicMock()
    model.parameter_count = 3_090_000_000
    model.next_action.side_effect = fatal
    model.get_runtime_info.return_value = {
        "requested_quantization": "auto",
        "actual_quantization": "none",
        "actual_agent_merged": False,
        "param_dtype": "torch.float32",
        "compute_dtype": "torch.float32",
        "device": "cpu",
        "gpu_name": None,
        "compute_capability": None,
    }
    asr = MagicMock()
    asr.parameter_count = 769_000_000
    asr.transcribe.side_effect = transcribe
    def load_agent(*args, **kwargs):
        loader_options["agent"] = kwargs
        return model

    def load_asr(*args, **kwargs):
        loader_options["asr"] = kwargs
        return asr

    monkeypatch.setattr(predict, "TransformersActionModel", load_agent)
    monkeypatch.setattr(asr_module, "PhoWhisperASR", load_asr)
    monkeypatch.setattr(zaic_tools, "ToolEnv", make_env)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cleanup = MagicMock(side_effect=AssertionError("CUDA cleanup masked the original error"))
    monkeypatch.setattr(torch.cuda, "empty_cache", cleanup)
    monkeypatch.setattr(predict.signal, "setitimer", MagicMock())

    with pytest.raises(RuntimeError, match="illegal memory access") as failure:
        predict.run_inference(
            split="train", input_file=str(input_file), output_file=str(output),
            asr_model="unused", agent_model="unused", root_data=root,
            mode=mode, asr_device="cpu", trace_file=str(trace), resume=False,
            merge_adapters=True,
            reuse_prefix_cache=True,
        )
    assert failure.value is fatal
    assert environments == ["first"]  # No second sample or replacement environment.
    prediction = json.loads(output.read_text())
    record = json.loads(trace.read_text())
    assert prediction == {"id": "first", "tool_calls": [], "state_hash": "a" * 64}
    assert record["final_stop_reason"] == "fatal_cuda_error"
    assert "illegal memory access" in record["error"]
    cleanup.assert_not_called()
    assert loader_options["agent"]["merge_adapter"] is True
    assert loader_options["asr"]["merge_adapter"] is True
    assert loader_options["agent"]["reuse_prefix_cache"] is True
    assert json.loads(output.with_suffix(".run_meta.json").read_text())["merge_adapters"] is True
    assert json.loads(output.with_suffix(".run_meta.json").read_text())["reuse_prefix_cache"] is True
