"""Regression tests for Gipformer downstream evaluation runner on CPU."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.eval_gipformer_downstream import (
    apply_history_transcripts,
    compute_paired_metrics,
    extract_user_history_targets,
    verify_cache,
)
from src.eval.scorer import evaluate_sample, evaluate_split


class TestDownstreamRunner(unittest.TestCase):
    def setUp(self):
        self.catalog = {
            "tools": [
                {
                    "name": "smart_home.light_set",
                    "parameters": {
                        "properties": {
                            "device_id": {"type": "string"},
                            "power": {"type": "string"},
                        },
                        "required": ["device_id", "power"],
                    },
                },
                {
                    "name": "gold_price.get_price",
                    "parameters": {
                        "properties": {"type": {"type": "string"}},
                        "required": ["type"],
                    },
                },
            ]
        }

    def test_paired_metrics_nested_gold_and_split_mean_equality(self):
        ground_truth = [
            {
                "id": "sample_1",
                "label": {
                    "tool_calls": [{"name": "smart_home.light_set", "arguments": {"device_id": "light_1", "power": "on"}}],
                    "state_hash": "hash_correct_1",
                },
            },
            {
                "id": "sample_2",
                "label": {
                    "tool_calls": [{"name": "gold_price.get_price", "arguments": {"type": "sjc"}}],
                    "state_hash": "hash_correct_2",
                },
            },
            {
                "id": "sample_3",
                "label": {
                    "tool_calls": [{"name": "gold_price.get_price", "arguments": {"type": "sjc"}}],
                    "state_hash": "hash_correct_3",
                },
            },
        ]

        # Candidate:
        # sample_1: perfect (score 1.0)
        # sample_2: state hash mismatch (score 0.0)
        # sample_3: wrong tool call (score 0.0)
        candidate_predictions = [
            {"id": "sample_1", "tool_calls": [{"name": "smart_home.light_set", "arguments": {"device_id": "light_1", "power": "on"}}], "state_hash": "hash_correct_1"},
            {"id": "sample_2", "tool_calls": [{"name": "gold_price.get_price", "arguments": {"type": "sjc"}}], "state_hash": "hash_WRONG"},
            {"id": "sample_3", "tool_calls": [{"name": "smart_home.light_set", "arguments": {"device_id": "light_1", "power": "on"}}], "state_hash": "hash_correct_3"},
        ]

        # Control:
        # sample_1: wrong state (score 0.0)
        # sample_2: perfect (score 1.0)
        # sample_3: wrong tool call (score 0.0)
        control_predictions = [
            {"id": "sample_1", "tool_calls": [{"name": "smart_home.light_set", "arguments": {"device_id": "light_1", "power": "on"}}], "state_hash": "hash_WRONG"},
            {"id": "sample_2", "tool_calls": [{"name": "gold_price.get_price", "arguments": {"type": "sjc"}}], "state_hash": "hash_correct_2"},
            {"id": "sample_3", "tool_calls": [], "state_hash": "hash_correct_3"},
        ]

        paired = compute_paired_metrics(
            candidate_predictions=candidate_predictions,
            control_predictions=control_predictions,
            ground_truth=ground_truth,
            catalog=self.catalog,
            n_bootstrap=500,
            seed=42,
        )

        cand_split = evaluate_split(candidate_predictions, ground_truth, self.catalog)
        ctrl_split = evaluate_split(control_predictions, ground_truth, self.catalog)

        # 1. Verify candidate and control split means match aggregate evaluate_split
        self.assertAlmostEqual(paired["candidate"]["mean_score"], cand_split["mean_score"])
        self.assertAlmostEqual(paired["control"]["mean_score"], ctrl_split["mean_score"])

        # 2. Verify mean of per-sample scores equals evaluate_split mean_score
        per_sample_cand = [p["candidate_mean"] for p in paired["per_sample"]]
        per_sample_ctrl = [p["control_mean"] for p in paired["per_sample"]]
        self.assertAlmostEqual(sum(per_sample_cand) / len(per_sample_cand), cand_split["mean_score"])
        self.assertAlmostEqual(sum(per_sample_ctrl) / len(per_sample_ctrl), ctrl_split["mean_score"])

        # 3. Verify delta and win/loss/tie tracking
        expected_delta = cand_split["mean_score"] - ctrl_split["mean_score"]
        self.assertAlmostEqual(paired["mean_delta"], expected_delta)
        # sample_1: cand=1.0, ctrl=0.0 -> win (1)
        # sample_2: cand=0.0, ctrl=1.0 -> loss (1)
        # sample_3: cand=0.0, ctrl=0.0 -> tie (1)
        self.assertEqual(paired["wins"], 1)
        self.assertEqual(paired["losses"], 1)
        self.assertEqual(paired["ties"], 1)

    def test_cache_validation_rejections(self):
        items = [
            {
                "id": "sample_1",
                "history": [
                    {"role": "user", "audio": "audio1.wav", "audio_text": "gold 1"},
                    {"role": "assistant", "text": "ok"},
                ],
            }
        ]

        # 1. Missing samples key
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".json") as f:
            json.dump({"meta": {"version": "2.1"}}, f)
            f.flush()
            with self.assertRaises(ValueError):
                verify_cache(Path(f.name), items)

        # 2. Missing sample id
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".json") as f:
            json.dump({"meta": {"version": "2.1"}, "samples": {}}, f)
            f.flush()
            with self.assertRaises(ValueError):
                verify_cache(Path(f.name), items)

        # 3. Empty or whitespace-only final transcript
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".json") as f:
            json.dump({"meta": {"version": "2.1"}, "samples": {"sample_1": {"final_transcript": "   ", "history_transcripts": {"0": "text"}}}}, f)
            f.flush()
            with self.assertRaises(ValueError):
                verify_cache(Path(f.name), items)

        # 4. Missing required history target
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".json") as f:
            json.dump({"meta": {"version": "2.1"}, "samples": {"sample_1": {"final_transcript": "hello", "history_transcripts": {}}}}, f)
            f.flush()
            with self.assertRaises(ValueError):
                verify_cache(Path(f.name), items)

        # 5. Empty required history transcript
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".json") as f:
            json.dump({"meta": {"version": "2.1"}, "samples": {"sample_1": {"final_transcript": "hello", "history_transcripts": {"0": "  "}}}}, f)
            f.flush()
            with self.assertRaises(ValueError):
                verify_cache(Path(f.name), items)

        # 6. Duplicate JSON keys
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".json") as f:
            f.write('{"meta": {"version": "2.1"}, "samples": {"sample_1": {"final_transcript": "a", "final_transcript": "b"}}}')
            f.flush()
            with self.assertRaises(ValueError):
                verify_cache(Path(f.name), items)

    def test_gold_stripping_contract(self):
        item = {
            "id": "sample_1",
            "audio_text": "LEAKED GOLD CURRENT",
            "history": [
                {"role": "user", "audio": "audio1.wav", "audio_text": "LEAKED GOLD TURN 0"},
                {"role": "assistant", "text": "ASSISTANT TURN 1"},
                {"role": "user", "audio": "audio2.wav", "audio_text": "LEAKED GOLD TURN 2"},
            ],
        }
        hist_map = {"0": "grounded user 0", "2": "grounded user 2"}

        grounded = apply_history_transcripts(item, hist_map, strip_gold=True)

        # Ensure current item audio_text is not in grounded history
        self.assertEqual(grounded["history"][0]["audio_text"], "grounded user 0")
        self.assertEqual(grounded["history"][1]["text"], "ASSISTANT TURN 1")
        self.assertEqual(grounded["history"][2]["audio_text"], "grounded user 2")

        # Uncached user turn must strip gold audio_text completely
        grounded_partial = apply_history_transcripts(item, {"0": "grounded user 0"}, strip_gold=True)
        self.assertNotIn("audio_text", grounded_partial["history"][2])


if __name__ == "__main__":
    unittest.main()
