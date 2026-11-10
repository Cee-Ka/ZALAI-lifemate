"""Grouped split and labeled SFT trajectory contracts; runnable offline."""

import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_sft_dataset import build_records, load_oof, make_record  # noqa: E402
from create_local_val import add_dev_state_hashes, group_samples, split_samples  # noqa: E402


def sample(sample_id, text, history=None, calls=None, results=None):
    return {
        "id": sample_id,
        "audio_text": text,
        "context": {"current_time": "2026-11-04T10:00:00+07:00",
                    "timezone": "Asia/Ho_Chi_Minh",
                    "installed_apps": {"contacts": {"tools": ["contacts.search"]}}},
        "history": history or [],
        "label": {"tool_calls": calls or [], "tool_results": results or []},
    }


class TrainingDataTests(unittest.TestCase):
    def test_near_duplicate_and_shared_conversation_stay_together(self):
        history = [{"role": "user", "audio_text": "Tìm liên hệ của chị Lan"}]
        rows = [sample("a", "Tìm số điện thoại chị Lan"),
                sample("b", "Tìm số điện thoại chị Lân"),
                sample("c", "Xem lịch ngày mai", history),
                sample("d", "Nhắc tôi uống thuốc", history),
                sample("e", "Bật đèn phòng bếp")]
        groups = [{rows[i]["id"] for i in group} for group in group_samples(rows)]
        self.assertTrue(any({"a", "b"} <= group for group in groups))
        self.assertTrue(any({"c", "d"} <= group for group in groups))
        train, dev = split_samples(rows, target_dev=2, seed=7)
        left, right = {x["id"] for x in train}, {x["id"] for x in dev}
        self.assertTrue(all(group <= left or group <= right for group in groups))
        reversed_train, reversed_dev = split_samples(list(reversed(rows)), target_dev=2, seed=7)
        self.assertEqual({x["id"] for x in reversed_dev}, right)
        self.assertEqual({x["id"] for x in reversed_train}, left)

    def test_dev_state_hash_replays_gold_once_per_sample(self):
        created = []

        class FakeEnv:
            def __init__(self, split, sample_id, root):
                created.append((split, sample_id, root))
                self.calls = []

            def call(self, name, arguments):
                self.calls.append((name, arguments))

            def get_state_hash(self):
                return json.dumps(self.calls)

        row = sample("a", "Tìm Lan", calls=[{"name": "contacts.search", "arguments": {"query": "Lan"}}])
        with tempfile.TemporaryDirectory() as directory, patch("create_local_val.ToolEnv", FakeEnv):
            out = add_dev_state_hashes([row], root=Path(directory))
            self.assertEqual(created, [("train", "a", Path(directory))])
        self.assertEqual(out[0]["label"]["state_hash"],
                         '[["contacts.search", {"query": "Lan"}]]')
        self.assertNotIn("state_hash", row["label"])

    def test_sft_full_trajectory_and_assistant_only_mask(self):
        decomposed = "La\u0302n"
        row = sample("a", decomposed,
                     history=[{"role": "user", "audio_text": "Trước đó"},
                              {"role": "assistant", "text": "Đã hiểu"}],
                     calls=[{"name": "contacts.search", "arguments": {"query": decomposed}}],
                     results=[{"ok": True, "contacts": [{"name": decomposed}]}])
        catalog = {"apps": [{"tools": [{"name": "contacts.search", "description": "Tìm liên hệ",
                                          "parameters": {}}]}]}
        record = make_record(row, row["audio_text"], "gold", catalog)
        self.assertEqual((record["id"], record["variant"]), ("a", "gold"))
        self.assertEqual([message["role"] for message in record["messages"]], [
            "system", "user", "assistant", "user", "assistant", "tool", "assistant"])
        self.assertEqual(record["loss_mask"], [0, 0, 0, 0, 1, 0, 1])
        self.assertEqual(json.loads(record["messages"][4]["content"]), {
            "action": "call_tool", "name": "contacts.search", "arguments": {"query": "Lân"}})
        self.assertEqual(json.loads(record["messages"][5]["content"])["contacts"][0]["name"], "Lân")
        self.assertEqual(json.loads(record["messages"][-1]["content"]), {"action": "finish"})
        self.assertTrue(all(unicodedata.normalize("NFC", m["content"]) == m["content"]
                            for m in record["messages"]))

    def test_empty_trajectory_and_mismatched_results(self):
        row = sample("a", "Ngoài phạm vi")
        record = make_record(row, row["audio_text"], "gold", {"apps": []})
        self.assertEqual(record["loss_mask"], [0, 0, 1])
        self.assertEqual(json.loads(record["messages"][-1]["content"]), {"action": "finish"})
        row["label"]["tool_calls"] = [{"name": "contacts.search", "arguments": {}}]
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            make_record(row, row["audio_text"], "gold", {"apps": []})

    def test_oof_variants_and_dev_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oof.jsonl"
            path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in [
                {"id": "train_a", "transcripts": ["nghe nhầm", "nghe nhầm", "nghe khác"]},
                {"id": "dev_b", "transcript": "leak"},
            ]), encoding="utf-8")
            oof = load_oof(path, {"train_a"}, {"dev_b"})
        self.assertEqual(oof, {"train_a": ["nghe nhầm", "nghe khác"]})
        train = [sample("train_a", "lời chuẩn")]
        dev = [sample("dev_b", "lời dev")]
        records = build_records(train, dev, {"apps": []}, oof)
        self.assertEqual([(r["id"], r["variant"]) for r in records], [
            ("train_a", "gold"), ("train_a", "oof_1"), ("train_a", "oof_2")])
        self.assertEqual(records[1]["messages"][-2]["content"], "nghe nhầm")
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_records(train, train, {"apps": []})

    def test_one_per_id_mixes_noisy_without_dropping_samples(self):
        train = [sample(f"train_{i}", f"gold {i}") for i in range(10)]
        oof = {row["id"]: [f"noise {i}"] for i, row in enumerate(train)}
        first = build_records(train, [], {"apps": []}, oof, one_per_id=True,
                              noisy_fraction=0.3, seed=42)
        second = build_records(list(reversed(train)), [], {"apps": []}, oof,
                               one_per_id=True, noisy_fraction=0.3, seed=42)
        self.assertEqual(len(first), 10)
        self.assertEqual(len({row["id"] for row in first}), 10)
        self.assertEqual(sum(row["variant"].startswith("oof") for row in first), 3)
        self.assertEqual({row["id"] for row in first if row["variant"].startswith("oof")},
                         {row["id"] for row in second if row["variant"].startswith("oof")})


if __name__ == "__main__":
    unittest.main()
