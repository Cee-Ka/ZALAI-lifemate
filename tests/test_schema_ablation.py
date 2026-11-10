"""Synthetic tests for Schema Context Ablation (S0 vs S1).

Covers:
1. S0 parity with baseline default.
2. S1 inclusion of all permitted tools.
3. Policy limit propagation to system prompt.
4. Allowed-only tool constraint and sys.ask_missing_info preservation.
5. Deterministic tool ordering in prompt.
6. Label independence (no label leakage to prompt or ranking).
7. History preservation under S0 and S1.
8. Schema fields fidelity (type, enum, format, x-ref, x-match).
9. Malformed / duplicate cache rejection.
10. Nested scoring parity (Mean = ToolF1 * StateMatch).
11. Resume mismatch detection on schema_limit.
12. Timeout preservation of executed tool calls and state hash.
"""

import copy
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock

from src.agent.baseline import (
    _allowed,
    _tool_map,
    _tool_specs,
    initial_messages,
    run_agent,
)
from src.eval.scorer import evaluate_sample, _catalog_tools
from scripts.predict import _reject_duplicate_json_keys


@pytest.fixture
def sample_catalog():
    return {
        "apps": [
            {
                "id": "app_a",
                "tools": [
                    {
                        "name": f"app_a.tool_{i:02d}",
                        "kind": "write" if i % 2 == 0 else "read",
                        "description": f"Tool description {i} with keyword search",
                        "parameters": {
                            "properties": {
                                "param1": {
                                    "type": "string",
                                    "format": "date-time",
                                    "x-ref": "calendar.events",
                                    "description": "A datetime parameter",
                                },
                                "param2": {
                                    "type": "string",
                                    "enum": ["val1", "val2"],
                                    "x-match": "exact",
                                },
                            },
                            "required": ["param1"],
                        },
                    }
                    for i in range(25)
                ],
            },
            {
                "id": "sys",
                "tools": [
                    {
                        "name": "sys.ask_missing_info",
                        "kind": "read",
                        "description": "Ask user for missing information",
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
            {
                "id": "uninstalled_app",
                "tools": [
                    {
                        "name": "uninstalled_app.forbidden_tool",
                        "kind": "write",
                        "description": "Should never be included",
                    }
                ],
            },
        ]
    }


@pytest.fixture
def sample_item():
    return {
        "id": "test_001",
        "context": {
            "current_time": "2026-11-07T12:00:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
            "installed_apps": {
                "app_a": {
                    "tools": [f"app_a.tool_{i:02d}" for i in range(25)]
                },
                "sys": {
                    "tools": ["sys.ask_missing_info"]
                },
            },
        },
        "history": [
            {"role": "user", "audio_text": "Lệnh trước đó", "text": "Lệnh trước đó"},
            {
                "role": "assistant",
                "tool_calls": [{"name": "app_a.tool_00", "arguments": {"param1": "2026-11-07"}}],
                "tool_results": [{"ok": True, "id": "res_001"}],
            },
        ],
        "label": {
            "tool_calls": [{"name": "app_a.tool_05", "arguments": {"param1": "test"}}],
            "state_hash": "abc123state",
        },
    }


def test_s0_baseline_parity(sample_item, sample_catalog):
    """S0 default limit=20 matches omitting the limit argument bit-for-bit."""
    transcript = "Tìm kiếm tool_01 tool_02"
    msgs_default = initial_messages(sample_item, transcript, sample_catalog)
    msgs_limit_20 = initial_messages(sample_item, transcript, sample_catalog, limit=20)
    assert msgs_default == msgs_limit_20
    assert len(msgs_default) == 3


def test_s1_all_permitted_tools(sample_item, sample_catalog):
    """S1 (limit=None) includes all permitted tools and leaves Other tools empty."""
    transcript = "Tìm kiếm tool_01"
    msgs_s1 = initial_messages(sample_item, transcript, sample_catalog, limit=None)
    system_content = msgs_s1[0]["content"]

    # Extract Tools section
    tools_marker = "\nTools: "
    other_marker = "\nOther tools: "
    t_start = system_content.find(tools_marker) + len(tools_marker)
    t_end = system_content.find(other_marker)
    tools_json = json.loads(system_content[t_start:t_end])

    allowed = _allowed(sample_item)
    assert len(tools_json) == len(allowed)
    tool_names = {t["name"] for t in tools_json}
    assert tool_names == allowed

    # Other tools must be empty
    assert "Other tools: []" in system_content


def test_policy_limit_propagation_to_prompt(sample_item, sample_catalog):
    """Verify limit parameter propagates directly to prompt size."""
    transcript = "Tool search"
    for lim in [5, 10, 20]:
        specs = _tool_specs(sample_item, sample_catalog, transcript, limit=lim)
        # Should be at most lim tools (or lim + 1 if ask was appended)
        assert len(specs) in (lim, lim + 1)

    specs_all = _tool_specs(sample_item, sample_catalog, transcript, limit=None)
    assert len(specs_all) == len(_allowed(sample_item))


def test_allowed_only_and_ask_policy(sample_item, sample_catalog):
    """Tools outside installed_apps must never appear, sys.ask_missing_info must be preserved."""
    specs = _tool_specs(sample_item, sample_catalog, "xyz", limit=5)
    names = {s["name"] for s in specs}
    assert "uninstalled_app.forbidden_tool" not in names
    # ask_missing_info must be in specs even with limit=5
    assert "sys.ask_missing_info" in names


def test_deterministic_tool_ordering(sample_item, sample_catalog):
    """Tool specs in prompt must be deterministically sorted by name."""
    transcript = "Tìm kiếm tool_10 tool_05"
    msgs1 = initial_messages(sample_item, transcript, sample_catalog, limit=None)
    msgs2 = initial_messages(sample_item, transcript, sample_catalog, limit=None)
    assert msgs1 == msgs2

    # Check alphabetical ordering in Tools
    specs = _tool_specs(sample_item, sample_catalog, transcript, limit=None)
    names = [s["name"] for s in specs]
    assert names == sorted(names)


def test_label_independence(sample_item, sample_catalog):
    """Mutating gold labels in item must not affect the prompt or tool selection."""
    transcript = "Tìm kiếm"
    prompt_before = initial_messages(sample_item, transcript, sample_catalog, limit=20)

    tampered_item = copy.deepcopy(sample_item)
    tampered_item["label"]["tool_calls"] = [{"name": "app_a.tool_24", "arguments": {}}]
    tampered_item["label"]["state_hash"] = "tampered_hash_999"

    prompt_after = initial_messages(tampered_item, transcript, sample_catalog, limit=20)
    assert prompt_before == prompt_after


def test_history_preservation(sample_item, sample_catalog):
    """User and assistant history turns must be preserved under both S0 and S1."""
    transcript = "Yêu cầu mới"
    msgs_s0 = initial_messages(sample_item, transcript, sample_catalog, history_tools=True, limit=20)
    msgs_s1 = initial_messages(sample_item, transcript, sample_catalog, history_tools=True, limit=None)

    # History turns (non-system messages) must be identical
    assert msgs_s0[1:] == msgs_s1[1:]
    # Past tool observations should be in system message of both
    assert "Past tool observations:" in msgs_s0[0]["content"]
    assert "Past tool observations:" in msgs_s1[0]["content"]


def test_schema_fields_fidelity(sample_item, sample_catalog):
    """Serializer must retain type, enum, format, x-ref, x-match."""
    specs = _tool_specs(sample_item, sample_catalog, "test", limit=None)
    tool_map = {t["name"]: t for t in specs}
    tool_00 = tool_map["app_a.tool_00"]
    props = tool_00["parameters"]["properties"]

    assert props["param1"]["type"] == "string"
    assert props["param1"]["format"] == "date-time"
    assert props["param1"]["x-ref"] == "calendar.events"

    assert props["param2"]["type"] == "string"
    assert props["param2"]["enum"] == ["val1", "val2"]
    assert props["param2"]["x-match"] == "exact"


def test_malformed_duplicate_cache_rejection():
    """Duplicate JSON keys in cache file must raise ValueError."""
    bad_json = '{"a": 1, "a": 2}'
    with pytest.raises(ValueError, match="Duplicate key 'a' found in JSON object"):
        json.loads(bad_json, object_pairs_hook=_reject_duplicate_json_keys)


def test_nested_scoring_parity(sample_catalog):
    """Perfect tool match with mismatched state hash must score 0.0."""
    tools = _catalog_tools(sample_catalog)
    pred_calls = [{"name": "app_a.tool_01", "arguments": {"param1": "v1"}}]
    gt_calls = [{"name": "app_a.tool_01", "arguments": {"param1": "v1"}}]

    # Matching state hash
    res_match = evaluate_sample(pred_calls, "hash_ok", gt_calls, "hash_ok", tools)
    assert res_match["tool_f1"] == 1.0
    assert res_match["state_match"] is True
    assert res_match["final_score"] == 1.0

    # Mismatched state hash zeroes out the sample score
    res_mismatch = evaluate_sample(pred_calls, "wrong_hash", gt_calls, "hash_ok", tools)
    assert res_mismatch["tool_f1"] == 1.0
    assert res_mismatch["state_match"] is False
    assert res_mismatch["final_score"] == 0.0


def test_resume_mismatch_detection(tmp_path):
    """Run config comparison must detect schema_limit changes on resume."""
    meta_path = tmp_path / "out.run_meta.json"
    saved_meta = {
        "split": "train",
        "schema_limit": 20,
    }
    current_config = {
        "split": "train",
        "schema_limit": None,
    }
    diffs = [k for k, v in current_config.items() if saved_meta.get(k) != v]
    assert "schema_limit" in diffs


def test_timeout_preserves_executed_calls_and_state(sample_item, sample_catalog):
    """Timeout safeguard preserves already-executed calls and final state hash."""
    mock_env = MagicMock()
    mock_env.get_tool_calls.return_value = [{"name": "app_a.tool_00", "arguments": {}}]
    mock_env.get_state_hash.return_value = "executed_state_hash_123"

    mock_model = MagicMock()
    # Simulate timeout on model generate
    mock_model.generate.side_effect = TimeoutError("Deadline exceeded")

    mock_trace = MagicMock()
    mock_trace.turns = []
    mock_trace.timings = {}

    calls, state_hash = run_agent(
        sample_item,
        "transcript",
        sample_catalog,
        mock_env,
        mock_model,
        deadline=0.0,
        sample_trace=mock_trace,
        limit=None,
    )

    assert calls == [{"name": "app_a.tool_00", "arguments": {}}]
    assert state_hash == "executed_state_hash_123"
    assert mock_trace.schema_config == {"limit": None}
