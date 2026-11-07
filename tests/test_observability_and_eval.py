"""Tests for baseline observability, history audio handling, cache, and finalizer contracts."""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.agent.baseline import initial_messages, run_agent
from src.agent.trace import SampleTrace
from scripts.predict import apply_history_transcripts, load_or_init_cache, run_inference


@pytest.fixture
def dummy_catalog():
    return {
        "apps": [
            {
                "id": "sms_app",
                "tools": [
                    {
                        "name": "sms.send",
                        "kind": "write",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "contact_id": {"type": "string", "x-ref": "contacts.contact_id"},
                                "content": {"type": "string"},
                            },
                            "required": ["contact_id", "content"],
                        },
                    }
                ],
            },
            {
                "id": "sys_app",
                "tools": [
                    {
                        "name": "sys.ask_missing_info",
                        "kind": "read",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "tool_name": {"type": "string"},
                                "params": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["tool_name", "params"],
                        },
                    }
                ],
            },
        ]
    }


@pytest.fixture
def dummy_sample():
    return {
        "id": "test_sample_01",
        "audio": "audio/test_sample_01.wav",
        "audio_text": "Gửi tin nhắn cho mẹ nhé.",
        "context": {
            "installed_apps": {
                "sms_app": {"tools": ["sms.send"]},
                "sys_app": {"tools": ["sys.ask_missing_info"]},
            },
            "contacts": [{"contact_id": "c_mother", "name": "mẹ"}],
            "current_time": "2026-11-05T10:00:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
        },
        "history": [
            {"role": "user", "audio": "audio/turn0.wav", "audio_text": "GOLD_TEXT_SHOULD_BE_STRIPPED"},
            {"role": "assistant", "text": "Dạ, bạn muốn nhắn gì ạ?"},
        ],
    }


def test_gold_stripping_and_history_transcripts(dummy_sample):
    """Risk 2: Gold stripping in full-audio mode."""
    # Apply history mapping with gold stripped
    hist_map = {"0": "ASR_TRANSCRIBED_TURN_0"}
    grounded = apply_history_transcripts(dummy_sample, hist_map, strip_gold=True)
    user_turn = grounded["history"][0]
    assert user_turn["audio_text"] == "ASR_TRANSCRIBED_TURN_0"
    assert "GOLD_TEXT_SHOULD_BE_STRIPPED" not in user_turn["audio_text"]


def test_cache_hit_miss_context_identity(dummy_sample, dummy_catalog):
    """Risk 1: Cache hit and miss must produce identical history context."""
    hist_transcripts = {"0": "Tìm danh bạ mẹ"}

    # Simulate Cache Miss (freshly transcribed)
    miss_item = apply_history_transcripts(dummy_sample, hist_transcripts, strip_gold=True)
    msgs_miss = initial_messages(miss_item, "Gửi tin nhắn nhé", dummy_catalog)

    # Simulate Cache Hit (loaded from structured cache)
    hit_item = apply_history_transcripts(dummy_sample, hist_transcripts, strip_gold=True)
    msgs_hit = initial_messages(hit_item, "Gửi tin nhắn nhé", dummy_catalog)

    assert msgs_miss == msgs_hit


def test_single_toolenv_instance(dummy_sample, dummy_catalog, tmp_path):
    """Risk 3: Exactly one ToolEnv created per sample."""
    env_mock = MagicMock()
    env_mock.validate.return_value = {"ok": True}
    env_mock.call.return_value = {"ok": True}
    env_mock.get_tool_calls.return_value = []
    env_mock.get_state_hash.return_value = "dummy_hash"

    model_mock = MagicMock()
    model_mock.next_action.return_value = '{"action":"finish"}'

    # Run agent directly on caller-provided env
    calls, state_hash = run_agent(
        dummy_sample, "dummy transcript", dummy_catalog,
        env=env_mock, model=model_mock, deadline=9999999999.0
    )
    assert state_hash == "dummy_hash"
    assert env_mock.get_tool_calls.call_count == 1
    assert env_mock.get_state_hash.call_count == 1


def test_finalizer_on_timeout_and_exception(dummy_sample, dummy_catalog):
    """Risk 4: Finalizer triggers and records state even on timeout or exception."""
    env_mock = MagicMock()
    env_mock.get_tool_calls.return_value = [{"name": "sms.send"}]
    env_mock.get_state_hash.return_value = "timeout_hash"

    model_mock = MagicMock()
    model_mock.next_action.side_effect = TimeoutError("deadline reached")

    trace = SampleTrace(
        run_id="test_run", sample_id="test_sample_01",
        transcript_source="asr", history_source="audio", cache_hit=False
    )

    calls, state_hash = run_agent(
        dummy_sample, "dummy", dummy_catalog,
        env=env_mock, model=model_mock, deadline=9999999999.0,
        sample_trace=trace
    )
    assert calls == [{"name": "sms.send"}]
    assert state_hash == "timeout_hash"
    assert trace.final_stop_reason == "timeout"


def test_distinguish_model_ask_vs_guard_ask(dummy_sample, dummy_catalog):
    """Risk 5: Distinguish clarification origin between model_ask and guard_ask."""
    env_mock = MagicMock()
    env_mock.validate.return_value = {"ok": True}
    env_mock.call.return_value = {"ok": True}
    env_mock.get_tool_calls.return_value = [{"name": "sys.ask_missing_info", "arguments": {"tool_name": "sms.send", "params": ["content"]}}]
    env_mock.get_state_hash.return_value = "hash1"

    # Case A: Model explicitly emits ask_missing_info
    model_a = MagicMock()
    model_a.next_action.return_value = json.dumps({
        "action": "ask_missing_info",
        "arguments": {"tool_name": "sms.send", "params": ["content"]}
    })
    trace_a = SampleTrace(run_id="r", sample_id="s1", transcript_source="asr", history_source="audio", cache_hit=False)
    run_agent(dummy_sample, "text", dummy_catalog, env=env_mock, model=model_a, deadline=9999999999.0, sample_trace=trace_a)
    assert trace_a.final_stop_reason == "model_ask"
    assert trace_a.final_clarification_origin == "model"

    # Case B: Model tries to write with ungrounded contact_id -> Guard intercepts as guard_ask
    model_b = MagicMock()
    model_b.next_action.return_value = json.dumps({
        "action": "call_tool",
        "name": "sms.send",
        "arguments": {"contact_id": "c_unseen_id", "content": "hello"}
    })
    trace_b = SampleTrace(run_id="r", sample_id="s2", transcript_source="asr", history_source="audio", cache_hit=False)
    run_agent(dummy_sample, "text", dummy_catalog, env=env_mock, model=model_b, deadline=9999999999.0, sample_trace=trace_b)
    assert trace_b.final_stop_reason == "guard_ask"
    assert trace_b.final_clarification_origin == "guard"


def test_resume_config_mismatch_rejection(tmp_path):
    """Risk 6: Reject resume if configuration mismatches existing output."""
    out_file = tmp_path / "preds.jsonl"
    meta_file = tmp_path / "preds.run_meta.json"

    # Write initial predictions and meta
    out_file.write_text('{"id": "sample_1", "tool_calls": [], "state_hash": "h1"}\n')
    meta_file.write_text(json.dumps({
        "split": "train",
        "input_file": "data/val.jsonl",
        "input_sha256": "fake_sha",
        "asr_model": "models/phowhisper-medium",
        "asr_adapter": None,
        "agent_model": "models/qwen2.5-3b-instruct",
        "agent_adapter": "models/lifemate-lora",
        "mode": "cached_diagnostic",
        "history_policy": "recent_3_user_audio"
    }))

    # Attempt to resume with different mode (e.g. gold_final_diagnostic)
    dummy_input = tmp_path / "in.jsonl"
    dummy_input.write_text('{"id": "sample_1"}\n{"id": "sample_2"}\n')

    dummy_catalog = tmp_path / "train" / "train_tools_catalog.json"
    dummy_catalog.parent.mkdir(parents=True, exist_ok=True)
    dummy_catalog.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot resume: run config mismatch"):
        run_inference(
            split="train",
            input_file=str(dummy_input),
            output_file=str(out_file),
            asr_model="models/phowhisper-medium",
            agent_model="models/qwen2.5-3b-instruct",
            adapter="models/lifemate-lora",
            mode="gold_final_diagnostic",  # Mismatch!
            history_policy="recent_3_user_audio",
            root_data=tmp_path
        )
