import hashlib
import json
import os
import unittest
from unittest.mock import patch

from lifemate.agent import (
    E1D_PROMPT,
    E1P_PROMPT,
    HISTORY_TIME_GUIDANCE,
    PROMPT,
    execute,
    prompt_for,
    prompt_metadata,
)
from lifemate.ensemble import EnsembleChat
from lifemate.schema_guidance import (
    REMOVED_EXAMPLE_PREFIXES,
    SCHEMA_GUIDANCE_ENV,
    SCHEMA_GUIDANCE_PROMPT,
    apply_schema_guidance,
    schema_guidance_from_env,
)


class _MemoryEnv:
    def __init__(self):
        self.calls = []

    def validate(self, name, args):
        return {"ok": True, "error": None}

    def call(self, name, args):
        self.calls.append({"name": name, "arguments": args})
        return {"ok": True, "done": True}

    def get_tool_calls(self):
        return self.calls[:]

    def get_state_hash(self):
        return "0" * 64


class _CapturingLLM:
    def __init__(self):
        self.messages = []

    def complete(self, messages, tools, timeout=None):
        self.messages.append(json.loads(json.dumps(messages)))
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": []}, "finish_reason": "stop"}]}


class SchemaGuidanceTests(unittest.TestCase):
    def test_off_default_and_zero_preserve_exact_bytes_and_metadata(self):
        expected = {"E1": PROMPT, "E1D": E1D_PROMPT, "E1P": E1P_PROMPT}
        for env_val in (None, "", "0", " 0 "):
            patch_env = {SCHEMA_GUIDANCE_ENV: env_val} if env_val is not None else {}
            with patch.dict(os.environ, patch_env, clear=False):
                if env_val is None:
                    os.environ.pop(SCHEMA_GUIDANCE_ENV, None)
                self.assertFalse(schema_guidance_from_env())
                for orch, base_bytes in expected.items():
                    self.assertEqual(prompt_for(orch), base_bytes)
                    self.assertEqual(prompt_for(orch, True), base_bytes + HISTORY_TIME_GUIDANCE)
                    meta = prompt_metadata(orch, False)
                    self.assertEqual(meta, {
                        "history_prompt": False,
                        "prompt_sha256": hashlib.sha256(base_bytes.encode()).hexdigest(),
                    })

    def test_invalid_env_rejected_in_prompt_for_and_prompt_metadata(self):
        for bad in ("2", "true", "false", "yes", "on", "-1"):
            with self.subTest(value=bad):
                with patch.dict(os.environ, {SCHEMA_GUIDANCE_ENV: bad}, clear=False):
                    with self.assertRaisesRegex(ValueError, SCHEMA_GUIDANCE_ENV):
                        schema_guidance_from_env()
                    with self.assertRaisesRegex(ValueError, SCHEMA_GUIDANCE_ENV):
                        prompt_for("E1P")
                    with self.assertRaisesRegex(ValueError, SCHEMA_GUIDANCE_ENV):
                        prompt_metadata("E1P")

    def test_on_removes_only_two_example_lines_and_appends_guidance_for_e1_e1d_e1p(self):
        baselines = {"E1": PROMPT, "E1D": E1D_PROMPT, "E1P": E1P_PROMPT}
        with patch.dict(os.environ, {SCHEMA_GUIDANCE_ENV: "1"}, clear=False):
            self.assertTrue(schema_guidance_from_env())
            for orch, base_bytes in baselines.items():
                actual = prompt_for(orch)
                expected_kept = "".join(
                    line for line in base_bytes.splitlines(keepends=True)
                    if not line.startswith(REMOVED_EXAMPLE_PREFIXES)
                )
                self.assertEqual(actual, expected_kept + SCHEMA_GUIDANCE_PROMPT)
                self.assertNotIn('"Dời lịch"', actual)
                self.assertNotIn('"Nhắn [người]"', actual)
                self.assertIn("QUY TẮC TỔNG QUÁT DỰA TRÊN SCHEMA", actual)
                self.assertEqual(prompt_for(orch, True), actual + HISTORY_TIME_GUIDANCE)

                meta = prompt_metadata(orch, False)
                self.assertTrue(meta["schema_guidance"])
                self.assertFalse(meta["history_prompt"])
                self.assertEqual(meta["prompt_sha256"], hashlib.sha256(actual.encode()).hexdigest())
                self.assertNotEqual(meta["prompt_sha256"], hashlib.sha256(base_bytes.encode()).hexdigest())

                meta_hist = prompt_metadata(orch, True)
                self.assertTrue(meta_hist["schema_guidance"])
                self.assertTrue(meta_hist["history_prompt"])
                self.assertEqual(meta_hist["prompt_sha256"], hashlib.sha256((actual + HISTORY_TIME_GUIDANCE).encode()).hexdigest())

    def test_apply_schema_guidance_rejects_unexpected_line_count(self):
        with self.assertRaisesRegex(ValueError, "example lines"):
            apply_schema_guidance("no matching lines\n")

    def test_execute_and_ensemble_bind_follow_schema_guidance_flag_for_e1_and_e1p(self):
        item = {"id": "x", "history": [], "context": {"current_time": "2026-11-09T10:00:00+07:00", "installed_apps": {"generic": {}}}}
        specs = [{"name": "generic.read", "kind": "read", "_app": {"id": "generic", "name": "Chung", "description": "mô tả"},
                  "parameters": {"type": "object", "properties": {}}}]

        for flag in ("0", "1"):
            with patch.dict(os.environ, {SCHEMA_GUIDANCE_ENV: flag}, clear=False):
                for orch in ("E1", "E1P"):
                    llm = _CapturingLLM()
                    execute(item, "kiểm tra", specs, _MemoryEnv(), llm, lambda _: "", lambda *_: None, orchestration=orch)
                    self.assertEqual(llm.messages[0][0]["content"], prompt_for(orch))

                ens = EnsembleChat("http://127.0.0.1:8000/v1/chat/completions", [("m1", "E1"), ("m2", "E1P")], vote_mode="exact", adaptive4=False)
                ens.bind(item, "kiểm tra", specs)
                self.assertEqual(ens.heads["E1"][0]["content"], prompt_for("E1"))
                self.assertEqual(ens.heads["E1P"][0]["content"], prompt_for("E1P"))


if __name__ == "__main__":
    unittest.main()
