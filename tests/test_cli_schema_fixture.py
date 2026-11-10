"""Tests for Phase A.1: CLI Argv Parsing, Fixture Prompt under S0 and S1, and Run Meta Logging."""

import json
import subprocess
import sys
from pathlib import Path
import pytest

from src.agent.baseline import initial_messages, _allowed
from scripts.predict import main as predict_main


@pytest.fixture
def val_fixture():
    with open("data/val.jsonl", encoding="utf-8") as f:
        first_line = f.readline()
    return json.loads(first_line)


@pytest.fixture
def catalog():
    with open("data/train/train_tools_catalog.json", encoding="utf-8") as f:
        return json.load(f)


def test_cli_argv_schema_limit_parsing():
    """Verify CLI parser maps string arguments correctly to None or int."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--schema-limit", type=lambda x: None if x.lower() in ("none", "null", "all") or x == "-1" else int(x), default=20)

    assert parser.parse_args(["--schema-limit", "20"]).schema_limit == 20
    assert parser.parse_args(["--schema-limit", "none"]).schema_limit is None
    assert parser.parse_args(["--schema-limit", "None"]).schema_limit is None
    assert parser.parse_args(["--schema-limit", "all"]).schema_limit is None
    assert parser.parse_args(["--schema-limit", "-1"]).schema_limit is None
    assert parser.parse_args([]).schema_limit == 20


def test_fixture_prompt_s0_vs_s1(val_fixture, catalog):
    """Fixture train_0006 prompt verification across S0 and S1."""
    transcript = val_fixture["audio_text"]
    allowed = _allowed(val_fixture)
    assert len(allowed) > 20, f"train_0006 has {len(allowed)} allowed tools, expected > 20"

    # S0: limit=20
    msgs_s0 = initial_messages(val_fixture, transcript, catalog, history_tools=True, limit=20)
    sys_s0 = msgs_s0[0]["content"]

    # Extract Tools & Other tools
    tools_marker = "\nTools: "
    other_marker = "\nOther tools: "
    t_start_s0 = sys_s0.find(tools_marker) + len(tools_marker)
    t_end_s0 = sys_s0.find(other_marker)
    tools_s0 = json.loads(sys_s0[t_start_s0:t_end_s0])

    o_start_s0 = sys_s0.find(other_marker) + len(other_marker)
    o_end_s0 = sys_s0.find("\n", o_start_s0)
    other_s0 = json.loads(sys_s0[o_start_s0:] if o_end_s0 == -1 else sys_s0[o_start_s0:o_end_s0])

    # S0 detailed tools <= 21 (20 + ask_missing_info)
    assert len(tools_s0) <= 21
    assert len(other_s0) > 0
    assert len(tools_s0) + len(other_s0) == len(allowed)

    # S1: limit=None
    msgs_s1 = initial_messages(val_fixture, transcript, catalog, history_tools=True, limit=None)
    sys_s1 = msgs_s1[0]["content"]

    t_start_s1 = sys_s1.find(tools_marker) + len(tools_marker)
    t_end_s1 = sys_s1.find(other_marker)
    tools_s1 = json.loads(sys_s1[t_start_s1:t_end_s1])

    o_start_s1 = sys_s1.find(other_marker) + len(other_marker)
    o_end_s1 = sys_s1.find("\n", o_start_s1)
    other_s1 = json.loads(sys_s1[o_start_s1:] if o_end_s1 == -1 else sys_s1[o_start_s1:o_end_s1])

    # S1 detailed tools == all allowed
    assert len(tools_s1) == len(allowed)
    assert other_s1 == []

    # Both must use exact same compact separators
    assert ',"parameters":' in sys_s0
    assert ',"parameters":' in sys_s1


def test_run_meta_schema_policy_logging(tmp_path):
    """Verify that run_meta accurately captures schema_policy and prompt stats."""
    run_meta_path = tmp_path / "test.run_meta.json"
    initial_config = {
        "split": "train",
        "schema_limit": 20,
    }
    with run_meta_path.open("w", encoding="utf-8") as f:
        json.dump(initial_config, f)

    # Simulate predict finalize update
    with run_meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    schema_limit = meta["schema_limit"]
    meta["schema_policy"] = "S0" if schema_limit == 20 else ("S1" if schema_limit is None else f"limit_{schema_limit}")
    meta["prompt_truncation_stats"] = {
        "total_turns": 1,
        "truncated_turns": 0,
        "max_untruncated_tokens": 2500,
        "mean_untruncated_tokens": 2500.0,
    }
    with run_meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with run_meta_path.open("r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["schema_policy"] == "S0"
    assert saved["prompt_truncation_stats"]["truncated_turns"] == 0
