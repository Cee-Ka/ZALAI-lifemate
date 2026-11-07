"""Provided history is prompt evidence, never a second environment or gold label."""

import copy
import json

from src.agent.baseline import history_tool_observations, initial_messages
from scripts.build_sft_dataset import make_record


def item():
    return {
        "id": "train-only", "audio_text": "nhắn cho người đó",
        "context": {"installed_apps": {}},
        "history": [
            {"role": "user", "audio_text": "", "audio": "earlier.wav"},
            {"role": "assistant", "text": "Đã tìm thấy", "tool_calls": [
                {"name": "contacts.search", "arguments": {"query": "Lan"}},
                {"name": "calendar.list_events", "arguments": {}},
            ], "tool_results": [
                {"ok": True, "contacts": [{"id": "c_77", "name": "Lan"}]},
                {"ok": False, "event_id": "unverified_evt"},
            ]},
        ],
        "label": {"tool_calls": [{"name": "sms.send", "arguments": {"contact_id": "future_gold_only"}}],
                  "tool_results": [{"ok": True}]},
    }


def test_history_pairing_preserves_provided_results_and_never_adds_gold():
    row = item()
    before = copy.deepcopy(row)
    observations = history_tool_observations(row)
    assert [o["name"] for o in observations] == ["contacts.search", "calendar.list_events"]
    assert observations[0]["result"]["contacts"][0]["id"] == "c_77"
    assert observations[1]["result"]["ok"] is False
    prompt = initial_messages(row, "ASR request", {"apps": []}, history_tools=True)
    assert "c_77" in prompt[0]["content"]
    assert "ok:false" in prompt[0]["content"]
    assert "future_gold_only" not in json.dumps(prompt)
    assert "nhắn cho người đó" not in json.dumps(prompt, ensure_ascii=False)
    assert row == before


def test_mismatched_or_invalid_history_is_not_guessed():
    row = item()
    row["history"][1]["tool_results"] = [{"ok": True}]
    assert history_tool_observations(row) == []
    row["history"][1]["tool_calls"] = [{"name": "malformed", "arguments": {}}]
    assert history_tool_observations(row) == []


def test_history_prompt_is_opt_in_and_limits_keep_whole_recent_records():
    row = item()
    old = initial_messages(row, "request", {"apps": []})
    assert old == initial_messages(row, "request", {"apps": []}, history_tools=False)
    assert "Past tool observations" not in old[0]["content"]
    recent = history_tool_observations(row, max_entries=1)
    assert len(recent) == 1 and recent[0]["name"] == "calendar.list_events"
    limit = len(json.dumps(recent, ensure_ascii=False, separators=(",", ":")))
    capped = history_tool_observations(row, max_chars=limit)
    assert capped == recent


def test_train_record_matches_history_prompt_and_keeps_history_unsupervised():
    row = item()
    record = make_record(row, "ASR request", "gold", {"apps": []}, history_tools=True)
    assert "c_77" in record["messages"][0]["content"]
    first_target = record["loss_mask"].index(1)
    assert all(value == 0 for value in record["loss_mask"][:first_target])
    assert json.loads(record["messages"][first_target]["content"])["arguments"]["contact_id"] == "future_gold_only"
