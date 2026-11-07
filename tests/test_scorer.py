"""Unit tests for catalog-aware call F1 and the state-hash gate."""

import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from scripts.evaluate import read_jsonl
from src.eval.scorer import compute_token_f1, evaluate_sample, evaluate_split


CATALOG = {"tools": [
    {"name": "notes.create", "parameters": {"properties": {
        "title": {"type": "string", "x-match": "fuzzy"},
        "note_id": {"type": "string"},
    }}},
    {"name": "tasks.add", "parameters": {"properties": {
        "count": {"type": "integer"}, "done": {"type": "boolean"},
    }}},
]}


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def prediction(qid, calls=None, state_hash="hash"):
    return {"id": qid, "tool_calls": [] if calls is None else calls, "state_hash": state_hash}


def truth(qid, calls=None, state_hash="hash"):
    return {"id": qid, "label": {"tool_calls": [] if calls is None else calls, "state_hash": state_hash}}


class TestScorer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        catalog_path = Path(__file__).resolve().parents[1] / "data/train/train_tools_catalog.json"
        if not catalog_path.exists():
            cls._patcher = patch("src.eval.scorer._default_catalog", return_value=CATALOG)
            cls._patcher.start()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_patcher"):
            cls._patcher.stop()

    def test_token_f1_exact(self):
        self.assertEqual(compute_token_f1("mai chạy bộ", "mai chạy bộ"), 1.0)

    def test_token_f1_partial(self):
        # 2 out of 3 tokens match
        f1 = compute_token_f1("mai chạy bộ nhé", "mai chạy bộ dời sang")
        self.assertGreater(f1, 0.4)

    def test_token_f1_normalization_and_multiplicity(self):
        self.assertEqual(compute_token_f1("CÀ PHÊ", "CÀ PHÊ"), 1.0)
        self.assertEqual(compute_token_f1("a a b", "a b b"), 2 / 3)

    def test_evaluate_sample_empty(self):
        res = evaluate_sample(
            pred_calls=[],
            pred_state_hash="abc",
            gt_calls=[],
            gt_state_hash="abc",
        )
        self.assertTrue(res["state_match"])
        self.assertTrue(res["tool_match"])
        self.assertEqual(res["final_score"], 1.0)

    def test_evaluate_sample_state_mismatch(self):
        res = evaluate_sample(
            pred_calls=[{"name": "tool1", "arguments": {}}],
            pred_state_hash="wrong_hash",
            gt_calls=[{"name": "tool1", "arguments": {}}],
            gt_state_hash="correct_hash",
        )
        self.assertFalse(res["state_match"])
        self.assertEqual(res["final_score"], 0.0)

    def test_partial_call_f1_and_state_gate(self):
        gt = [call("tasks.add", count=2, done=False), call("tasks.add", count=3, done=False)]
        pred = [call("tasks.add", count=2, done=False)]
        result = evaluate_sample(pred, "hash", gt, "hash", CATALOG)
        self.assertAlmostEqual(result["tool_f1"], 2 / 3)
        self.assertAlmostEqual(result["final_score"], 2 / 3)
        self.assertFalse(result["tool_match"])
        gated = evaluate_sample(pred, "wrong", gt, "hash", CATALOG)
        self.assertEqual(gated["tool_f1"], result["tool_f1"])
        self.assertEqual(gated["final_score"], 0.0)

    def test_catalog_fuzzy_only_and_exact_types(self):
        expected = [call("notes.create", title="a b c d e f g", note_id="id_1")]
        close = [call("notes.create", title="A B C", note_id="id_1")]
        self.assertEqual(evaluate_sample(close, "h", expected, "h", CATALOG)["tool_f1"], 1.0)
        far = [call("notes.create", title="A B", note_id="id_1")]
        self.assertEqual(evaluate_sample(far, "h", expected, "h", CATALOG)["tool_f1"], 0.0)
        wrong_id = [call("notes.create", title="A B C", note_id="ID_1")]
        self.assertEqual(evaluate_sample(wrong_id, "h", expected, "h", CATALOG)["tool_f1"], 0.0)
        wrong_type = [call("tasks.add", count=True, done=1)]
        strict = [call("tasks.add", count=1, done=True)]
        self.assertEqual(evaluate_sample(wrong_type, "h", strict, "h", CATALOG)["tool_f1"], 0.0)

    def test_extra_arguments_do_not_match(self):
        pred = [call("notes.create", title="hello", note_id="n1", extra="x")]
        gt = [call("notes.create", title="hello", note_id="n1")]
        self.assertEqual(evaluate_sample(pred, "h", gt, "h", CATALOG)["tool_f1"], 0.0)

    def test_one_to_one_matching_and_order(self):
        a = call("tasks.add", count=1, done=False)
        b = call("tasks.add", count=2, done=False)
        self.assertEqual(evaluate_sample([b, a], "h", [a, b], "h", CATALOG)["tool_f1"], 1.0)
        self.assertAlmostEqual(evaluate_sample([a, a], "h", [a, b], "h", CATALOG)["tool_f1"], 0.5)

    def test_split_metrics_and_id_validation(self):
        calls = [call("notes.create", title="hello")]
        metrics = evaluate_split(
            [prediction("b", calls, "wrong"), prediction("a", calls)],
            [truth("a", calls), truth("b", calls)], CATALOG,
        )
        self.assertEqual(metrics["total_samples"], 2)
        self.assertEqual(metrics["state_acc"], 0.5)
        self.assertEqual(metrics["tool_acc"], 1.0)
        self.assertEqual(metrics["tool_f1"], 1.0)
        self.assertEqual(metrics["mean_score"], 0.5)
        cases = [
            ([prediction("a"), prediction("a")], [truth("a")], "duplicate"),
            ([prediction("a")], [truth("a"), truth("a")], "duplicate"),
            ([prediction("a")], [truth("a"), truth("b")], "missing"),
            ([prediction("a"), prediction("c")], [truth("a")], "unknown"),
            ([{"tool_calls": [], "state_hash": "h"}], [truth("a")], "id"),
        ]
        for preds, ground, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                evaluate_split(preds, ground, CATALOG)

    def test_missing_hash_rejected(self):
        with self.assertRaisesRegex(ValueError, "state_hash"):
            evaluate_split([prediction("a", state_hash="")], [truth("a")], CATALOG)

    def test_default_train_catalog_marks_short_fuzzy_fields(self):
        pred = [call("notes.create", title="CHÀO")]
        gt = [call("notes.create", title="chào")]
        self.assertEqual(evaluate_sample(pred, "h", gt, "h")["tool_f1"], 1.0)

    def test_cli_jsonl_reader_rejects_blank_and_invalid_lines(self):
        for content, message in [('\n', "blank"), ('{"id":\n', "Expecting value")]:
            with self.subTest(content=content):
                with patch.object(Path, "open", return_value=StringIO(content)):
                    with self.assertRaisesRegex(ValueError, message):
                        read_jsonl(Path("predictions.jsonl"))


if __name__ == "__main__":
    unittest.main()
