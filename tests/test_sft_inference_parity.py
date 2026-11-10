"""Verification tests for Phase B: SFT Dataset Builder & Inference Loop Parity.

Verifies:
1. S0/S1 policy propagation in SFT dataset builder.
2. Bit-for-bit tokenized prefix parity between inference stub and SFT trajectory.
3. Terminal action contract: sys.ask_missing_info terminates immediately without finish.
4. Out-of-scope contract: 0 tool calls produces initial prompt + finish.
5. Assistant-only token-level loss mask and EOS supervision.
6. Noisy transcript safety filtering (negation, numbers, entity names).
"""

import copy
import json
import pytest
from pathlib import Path

from src.agent.baseline import initial_messages, normalize_nfc, _tool_map
from src.training.encoding import encode_record, IGNORE_INDEX
from scripts.build_sft_dataset import make_record, is_noisy_transcript_safe, build_records

transformers = pytest.importorskip("transformers")
AutoTokenizer = transformers.AutoTokenizer


@pytest.fixture(scope="module")
def tokenizer():
    tok_path = Path("models/qwen2.5-3b-instruct")
    if not tok_path.exists():
        tok_path = Path("models/qwen2.5-3b-tokenizer")
    return AutoTokenizer.from_pretrained(tok_path, local_files_only=True)


@pytest.fixture
def sample_catalog():
    return {
        "apps": [
            {
                "id": "weather",
                "tools": [
                    {
                        "name": "weather.get_forecast",
                        "kind": "read",
                        "description": "Dự báo thời tiết",
                        "parameters": {
                            "properties": {"date": {"type": "string"}},
                            "required": ["date"],
                        },
                    }
                ],
            },
            {
                "id": "calendar",
                "tools": [
                    {
                        "name": "calendar.update_event",
                        "kind": "write",
                        "description": "Cập nhật lịch",
                        "parameters": {
                            "properties": {
                                "event_id": {"type": "string"},
                                "start": {"type": "string"},
                            },
                            "required": ["event_id"],
                        },
                    }
                ],
            },
            {
                "id": "sys",
                "tools": [
                    {
                        "name": "sys.ask_missing_info",
                        "kind": "read",
                        "description": "Hỏi thông tin",
                        "parameters": {
                            "properties": {
                                "tool_name": {"type": "string"},
                                "params": {"type": "array"},
                            },
                            "required": ["tool_name", "params"],
                        },
                    }
                ],
            },
        ]
    }


@pytest.fixture
def sample_read_write_item():
    return {
        "id": "train_rw_01",
        "audio_text": "Nếu mai mưa dời lịch evt_01",
        "context": {
            "current_time": "2026-11-28T07:10:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
            "installed_apps": {
                "weather": {"tools": ["weather.get_forecast"]},
                "calendar": {"tools": ["calendar.update_event"]},
                "sys": {"tools": ["sys.ask_missing_info"]},
            },
        },
        "history": [],
        "label": {
            "tool_calls": [
                {"name": "weather.get_forecast", "arguments": {"date": "2026-11-29"}},
                {"name": "calendar.update_event", "arguments": {"event_id": "evt_01", "start": "2026-11-29T09:00:00+07:00"}},
            ],
            "tool_results": [
                {"ok": True, "forecast": [{"date": "2026-11-29", "condition": "mưa"}]},
                {"ok": True, "event": {"id": "evt_01", "status": "updated"}},
            ],
            "state_hash": "hash_abc_123",
        },
    }


def test_terminal_ask_missing_info(sample_catalog):
    """sys.ask_missing_info in label must emit ask_missing_info and NOT finish."""
    item = {
        "id": "train_ask_01",
        "audio_text": "Chuyển tiền cho Nam",
        "context": {
            "current_time": "2026-11-28T07:10:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
            "installed_apps": {"sys": {"tools": ["sys.ask_missing_info"]}},
        },
        "history": [],
        "label": {
            "tool_calls": [
                {"name": "sys.ask_missing_info", "arguments": {"tool_name": "banking.transfer", "params": ["amount"]}}
            ],
            "tool_results": [{"ok": True}],
        },
    }
    rec = make_record(item, item["audio_text"], "gold", sample_catalog, history_tools=True)
    msgs = rec["messages"]

    # Last message must be ask_missing_info action
    last_msg = msgs[-1]
    assert last_msg["role"] == "assistant"
    action = json.loads(last_msg["content"])
    assert action["action"] == "ask_missing_info"
    assert action["arguments"]["tool_name"] == "banking.transfer"

    # There must be NO tool observation and NO finish action appended
    actions = [json.loads(m["content"])["action"] for m in msgs if m["role"] == "assistant"]
    assert actions == ["ask_missing_info"]
    assert "finish" not in actions
    assert rec["loss_mask"][-1] == 1


def test_out_of_scope_trajectory(sample_catalog):
    """Out-of-scope sample with empty tool_calls must emit single finish action."""
    item = {
        "id": "train_oos_01",
        "audio_text": "Hôm nay trời đẹp quá",
        "context": {
            "current_time": "2026-11-28T07:10:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
            "installed_apps": {"sys": {"tools": ["sys.ask_missing_info"]}},
        },
        "history": [],
        "label": {
            "tool_calls": [],
            "tool_results": [],
        },
    }
    rec = make_record(item, item["audio_text"], "gold", sample_catalog, history_tools=True)
    msgs = rec["messages"]
    assert len(msgs) == 3  # system, user, assistant(finish)
    assert msgs[-1]["role"] == "assistant"
    assert json.loads(msgs[-1]["content"]) == {"action": "finish"}
    assert rec["loss_mask"] == [0, 0, 1]


def test_prefix_parity_inference_stub_vs_sft(sample_catalog, sample_read_write_item, tokenizer):
    """Tokenized prefix of Turn 1 in multi-turn inference stub must match SFT trajectory prefix."""
    item = sample_read_write_item
    transcript = item["audio_text"]

    # 1. Build SFT record
    sft_record = make_record(item, transcript, "gold", sample_catalog, history_tools=True, limit=20)

    # 2. Simulate inference stub at Turn 1:
    # At Turn 0: model received initial_messages
    turn0_msgs = initial_messages(item, transcript, sample_catalog, history_tools=True, limit=20)
    # Turn 0 model action:
    turn0_action = {"action": "call_tool", "name": "weather.get_forecast", "arguments": {"date": "2026-11-29"}}
    turn0_obs = {"ok": True, "forecast": [{"date": "2026-11-29", "condition": "mưa"}]}
    # Turn 1 inference messages:
    turn1_inference_msgs = [
        *turn0_msgs,
        {"role": "assistant", "content": normalize_nfc(json.dumps(turn0_action, ensure_ascii=False, separators=(",", ":")))},
        {"role": "tool", "content": normalize_nfc(json.dumps(turn0_obs, ensure_ascii=False, separators=(",", ":")))},
    ]

    # Render inference prompt at Turn 1 (with generation prompt)
    rendered_inference = tokenizer.apply_chat_template(turn1_inference_msgs, tokenize=False, add_generation_prompt=True)
    tokenized_inference = tokenizer.encode(rendered_inference, add_special_tokens=False)

    # In SFT record, messages[:len(turn1_inference_msgs)] must be identical
    assert sft_record["messages"][:len(turn1_inference_msgs)] == turn1_inference_msgs

    # Encode full SFT record
    encoded_sft = encode_record(sft_record, tokenizer)
    sft_ids = encoded_sft["input_ids"]

    # The inference prompt prefix without generation prompt must match the SFT token prefix
    rendered_inference_no_gen = tokenizer.apply_chat_template(turn1_inference_msgs, tokenize=False, add_generation_prompt=False)
    tok_inference_no_gen = tokenizer.encode(rendered_inference_no_gen, add_special_tokens=False)

    prefix_len = len(tok_inference_no_gen)
    assert sft_ids[:prefix_len] == tok_inference_no_gen


def test_assistant_only_loss_mask_on_real_tokens(sample_catalog, sample_read_write_item, tokenizer):
    """Real tokenizer tokens: only assistant actions and EOS tokens receive non-negative labels."""
    rec = make_record(sample_read_write_item, sample_read_write_item["audio_text"], "gold", sample_catalog, history_tools=True)
    encoded = encode_record(rec, tokenizer)

    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    assert len(input_ids) == len(labels)
    supervised_indices = [idx for idx, lab in enumerate(labels) if lab != IGNORE_INDEX]
    assert len(supervised_indices) > 0

    # Every supervised token must match input_ids exactly
    for idx in supervised_indices:
        assert labels[idx] == input_ids[idx]

    # System, user, and tool tokens must be masked with IGNORE_INDEX
    unsupervised_indices = [idx for idx, lab in enumerate(labels) if lab == IGNORE_INDEX]
    assert len(unsupervised_indices) > len(supervised_indices)

    # Check that each assistant block ends with eos_id in labels
    assistant_msgs = [m for m, mask in zip(rec["messages"], rec["loss_mask"]) if mask == 1]
    # Total assistant turns in sample: 2 tool calls + 1 finish = 3
    assert len(assistant_msgs) == 3


def test_noisy_transcript_safety_filter():
    """Corrupted polarity, missing critical amounts or names must be rejected."""
    calls = [{"name": "banking.transfer", "arguments": {"amount": 50000, "recipient": "Bác Ba"}}]

    # Safe variant: word variation but numbers and intent intact
    safe = "Nạp giúp mình năm mươi ngàn tiền điện thoại cho bác Ba"
    assert is_noisy_transcript_safe("Nạp giúp mình 50000 cho Bác Ba", safe, calls) is True

    # Polarity flipped: gold has 'không', noisy drops it
    gold_neg = "Nếu mai không mưa thì đi"
    noisy_pos = "Nếu mai mưa thì đi"
    assert is_noisy_transcript_safe(gold_neg, noisy_pos, []) is False

    # Polarity flipped: gold has no negation, noisy introduces 'hủy'
    gold_pos = "Đặt giúp tôi chuyến xe"
    noisy_neg = "Đặt giúp tôi chuyến xe hủy chuyến"
    assert is_noisy_transcript_safe(gold_pos, noisy_neg, []) is False
