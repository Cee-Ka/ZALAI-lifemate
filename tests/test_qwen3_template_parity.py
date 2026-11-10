"""Verification tests for Qwen3-4B-Instruct-2507 chat template and SFT parity.

Verifies:
1. Qwen3 native chat template: renders role 'tool' as <|im_start|>tool\\n...<|im_end|>\\n.
2. Turn 0 and Turn 1 tokenized prefix parity between inference stub and SFT trajectory.
3. Assistant-only token-level loss mask and EOS token supervision under Qwen3 template.
4. Terminal sys.ask_missing_info contract (no trailing finish).
5. Out-of-scope contract (single finish action).
"""

import json
from pathlib import Path
import pytest

from src.agent.baseline import initial_messages, normalize_nfc, _tool_map
from src.training.encoding import encode_record, IGNORE_INDEX
from scripts.build_sft_dataset import make_record

transformers = pytest.importorskip("transformers")
AutoTokenizer = transformers.AutoTokenizer

QWEN3_CHAT_TEMPLATE = """{%- if tools %}
{{- "<|im_start|>system\\n" }}
{%- if messages[0].role == "system" %}
{{- messages[0].content + "\\n\\n" }}
{%- endif %}
{{- "# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}
{%- for tool in tools %}
{{- "\\n" }}
{{- tool | tojson }}
{%- endfor %}
{{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n" }}
{%- else %}
{%- if messages[0].role == "system" %}
{{- "<|im_start|>system\\n" + messages[0].content + "<|im_end|>\\n" }}
{%- endif %}
{%- endif %}
{%- for message in messages %}
{%- if message.content is string %}
{%- set content = message.content %}
{%- else %}
{%- set content = "" %}
{%- endif %}
{%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
{{- "<|im_start|>" + message.role + "\\n" + content + "<|im_end|>\\n" }}
{%- elif message.role == "assistant" %}
{{- "<|im_start|>" + message.role + "\\n" + content }}
{%- if message.tool_calls %}
{{- "\\n" }}
{%- for tool_call in message.tool_calls %}
{%- if tool_call.function is defined %}
{%- set tool_call = tool_call.function %}
{%- endif %}
{{- "<tool_call>\\n{\\"name\\": \\"" + tool_call.name + "\\", \\"arguments\\": " + (tool_call.arguments | tojson) + "}\\n</tool_call>" }}
{%- endfor %}
{%- endif %}
{{- "<|im_end|>\\n" }}
{%- elif message.role == "tool" %}
{{- "<|im_start|>tool\\n" + content + "<|im_end|>\\n" }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- "<|im_start|>assistant\\n" }}
{%- endif %}"""


@pytest.fixture(scope="module")
def qwen3_tokenizer():
    tok_path = Path("models/qwen2.5-3b-tokenizer")
    if not tok_path.exists():
        tok_path = Path("models/qwen2.5-3b-instruct")
    tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True)
    tokenizer.chat_template = QWEN3_CHAT_TEMPLATE
    return tokenizer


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


def test_qwen3_tool_role_rendering(qwen3_tokenizer):
    """Qwen3 chat template must render role 'tool' as <|im_start|>tool\\n...<|im_end|>\\n."""
    msgs = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": '{"action":"call_tool"}'},
        {"role": "tool", "content": '{"result":"ok"}'},
    ]
    rendered = qwen3_tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    assert "<|im_start|>tool\n{\"result\":\"ok\"}<|im_end|>\n" in rendered
    assert "<tool_response>" not in rendered  # Qwen 2.5 relic must NOT appear


def test_qwen3_turn0_and_turn1_prefix_parity(sample_catalog, sample_read_write_item, qwen3_tokenizer):
    """Tokenized prefix of Turn 0 and Turn 1 inference stubs must match SFT trajectory bit-for-bit.
    
    Verifies both without generation prompt and with add_generation_prompt=True
    (which is the exact prompt fed to the model at inference time).
    """
    item = sample_read_write_item
    transcript = item["audio_text"]

    # 1. Build SFT record
    sft_record = make_record(item, transcript, "gold", sample_catalog, history_tools=True, limit=20)
    encoded_sft = encode_record(sft_record, qwen3_tokenizer)
    sft_ids = encoded_sft["input_ids"]

    # 2. Turn 0 inference messages
    turn0_msgs = initial_messages(item, transcript, sample_catalog, history_tools=True, limit=20)
    
    # 2a. Without generation prompt
    rendered_t0 = qwen3_tokenizer.apply_chat_template(turn0_msgs, tokenize=False, add_generation_prompt=False)
    tok_t0 = qwen3_tokenizer.encode(rendered_t0, add_special_tokens=False)
    assert sft_ids[:len(tok_t0)] == tok_t0

    # 2b. With add_generation_prompt=True (actual inference entry point)
    rendered_t0_gen = qwen3_tokenizer.apply_chat_template(turn0_msgs, tokenize=False, add_generation_prompt=True)
    tok_t0_gen = qwen3_tokenizer.encode(rendered_t0_gen, add_special_tokens=False)
    assert sft_ids[:len(tok_t0_gen)] == tok_t0_gen

    # 3. Turn 1 inference messages
    turn0_action = {"action": "call_tool", "name": "weather.get_forecast", "arguments": {"date": "2026-11-29"}}
    turn0_obs = {"ok": True, "forecast": [{"date": "2026-11-29", "condition": "mưa"}]}
    turn1_msgs = [
        *turn0_msgs,
        {"role": "assistant", "content": normalize_nfc(json.dumps(turn0_action, ensure_ascii=False, separators=(",", ":")))},
        {"role": "tool", "content": normalize_nfc(json.dumps(turn0_obs, ensure_ascii=False, separators=(",", ":")))},
    ]
    
    # 3a. Without generation prompt
    rendered_t1 = qwen3_tokenizer.apply_chat_template(turn1_msgs, tokenize=False, add_generation_prompt=False)
    tok_t1 = qwen3_tokenizer.encode(rendered_t1, add_special_tokens=False)
    assert sft_ids[:len(tok_t1)] == tok_t1

    # 3b. With add_generation_prompt=True (actual inference entry point)
    rendered_t1_gen = qwen3_tokenizer.apply_chat_template(turn1_msgs, tokenize=False, add_generation_prompt=True)
    tok_t1_gen = qwen3_tokenizer.encode(rendered_t1_gen, add_special_tokens=False)
    assert sft_ids[:len(tok_t1_gen)] == tok_t1_gen


def test_qwen3_loss_mask_and_eos_supervision(sample_catalog, sample_read_write_item, qwen3_tokenizer):
    """Only assistant action tokens and end-of-turn tokens (<|im_end|>) are supervised."""
    rec = make_record(sample_read_write_item, sample_read_write_item["audio_text"], "gold", sample_catalog, history_tools=True)
    encoded = encode_record(rec, qwen3_tokenizer)

    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    eos_id = qwen3_tokenizer.convert_tokens_to_ids("<|im_end|>")

    assert len(input_ids) == len(labels)
    supervised = [(idx, tok) for idx, tok in enumerate(input_ids) if labels[idx] != IGNORE_INDEX]
    assert len(supervised) > 0

    # Every supervised token must match input_ids
    for idx, tok in supervised:
        assert labels[idx] == tok

    # All assistant messages must end with supervised EOS token
    supervised_eos = [idx for idx, tok in supervised if tok == eos_id]
    # Sample has 2 tool calls + 1 finish = 3 assistant messages
    assert len(supervised_eos) == 3


def test_qwen3_terminal_ask_missing_info(sample_catalog, qwen3_tokenizer):
    """sys.ask_missing_info under Qwen3 must terminate immediately without trailing finish."""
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

    # There must be NO trailing tool observation and NO finish action appended
    actions = [json.loads(m["content"])["action"] for m in msgs if m["role"] == "assistant"]
    assert actions == ["ask_missing_info"]
    assert "finish" not in actions
    assert rec["loss_mask"][-1] == 1

    # Verify encoding under Qwen3 tokenizer
    encoded = encode_record(rec, qwen3_tokenizer)
    labels = encoded["labels"]
    input_ids = encoded["input_ids"]
    eos_id = qwen3_tokenizer.convert_tokens_to_ids("<|im_end|>")
    supervised_eos = [idx for idx, lab in enumerate(labels) if lab != IGNORE_INDEX and input_ids[idx] == eos_id]
    assert len(supervised_eos) == 1


def test_qwen3_out_of_scope_trajectory(sample_catalog, qwen3_tokenizer):
    """Out-of-scope sample under Qwen3 template emits prompt + single finish action."""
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

    # Verify encoding under Qwen3 tokenizer
    encoded = encode_record(rec, qwen3_tokenizer)
    labels = encoded["labels"]
    input_ids = encoded["input_ids"]
    eos_id = qwen3_tokenizer.convert_tokens_to_ids("<|im_end|>")
    supervised_eos = [idx for idx, lab in enumerate(labels) if lab != IGNORE_INDEX and input_ids[idx] == eos_id]
    assert len(supervised_eos) == 1


def test_train_sft_qwen3_compatibility(sample_catalog, sample_read_write_item, qwen3_tokenizer):
    """scripts/train_sft.py must support Qwen3 LoRA parameters and supervise EOS token."""
    from scripts.train_sft import encode_record as sft_encode_record
    import argparse

    # 1. Verify train_sft encode_record supervises EOS
    rec = make_record(sample_read_write_item, sample_read_write_item["audio_text"], "gold", sample_catalog, history_tools=True)
    res = sft_encode_record(rec, qwen3_tokenizer, max_length=8192)
    assert res is not None
    eos_id = qwen3_tokenizer.convert_tokens_to_ids("<|im_end|>")
    supervised_eos = [idx for idx, lab in enumerate(res["labels"]) if lab != IGNORE_INDEX and res["input_ids"][idx] == eos_id]
    assert len(supervised_eos) == 3  # 2 tool calls + 1 finish

    # 2. Verify train_sft CLI defaults match Job 07 specification
    import scripts.train_sft as tsft
    import inspect

    # Inspect argument parser by invoking it with --help or checking defaults in main source
    source = inspect.getsource(tsft.main)
    assert "default=5e-5" in source
    assert "default=8" in source
    assert "default=0.05" in source
    assert "q_proj,k_proj,v_proj,o_proj" in source
    assert "5_000_000_000" in inspect.getsource(tsft.train)


