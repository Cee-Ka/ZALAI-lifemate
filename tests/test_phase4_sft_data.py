"""Unit and manifest tests for Phase 4 SFT data builder (`sft_v4_robust`)."""
from __future__ import annotations

import hashlib
import json
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.colab.checkpoint_state import (
    build_training_identity,
    phase4_fold_spec,
    publish_checkpoint_manifest,
    resolve_trainer_resume_path,
    sft_v4_hyperparams,
)
from scripts.data.build_phase4_sft_data import (
    _asr_drop_reasons,
    _check_polarity_flip,
    _filter_contradictory_asr_v4,
    _has_whole_number,
    _load_verified_asr_map,
    build_fold,
)
from scripts.data.lock_phase0_splits import HELD_APPS
from scripts.data.prepare_agent_sft import ALIASES, rename_apps


class TestPhase4SftData(unittest.TestCase):
    def _item(self, text: str, calls: list[dict], sample_id: str = "t1") -> dict:
        return {
            "id": sample_id,
            "audio": "a.wav",
            "audio_text": text,
            "context": {"current_time": "2026-11-15T10:00:00+07:00", "installed_apps": ["smart_home", "alarm", "bill_payment"]},
            "history": [],
            "label": {"tool_calls": calls},
        }

    def test_colloquial_numbers_preserved_and_wrong_number_dropped(self):
        self.assertTrue(_has_whole_number(27, "điều hòa phòng ngủ hai bảy độ"))
        self.assertTrue(_has_whole_number(30, "tầm ba mươi phần trăm"))
        self.assertFalse(_has_whole_number(30, "tầm năm mươi phần trăm"))
        self.assertFalse(_has_whole_number(1, "nhắc tôi mang laptop 15 phút"))

        it = self._item(
            "Bật đèn phòng khách tầm 30 phần trăm nhé.",
            [{"name": "smart_home.light_set", "arguments": {"brightness": 30}}],
        )
        specs = {"smart_home.light_set": {"parameters": {"properties": {"brightness": {"type": "integer"}}}}}
        reasons_bad = _asr_drop_reasons(it, {("t1", "a.wav"): "bật đèn phòng khách tầm năm mươi phần trăm nhé"}, specs)
        self.assertTrue(any(r["kind"] == "corrupted_number" for r in reasons_bad))
        reasons_ok = _asr_drop_reasons(it, {("t1", "a.wav"): "bật đèn phòng khách tầm ba mươi phần trăm nhé"}, specs)
        self.assertEqual(reasons_ok, [])

    def test_clock_time_corruption_caught(self):
        it = self._item(
            "Đặt báo thức ba giờ rưỡi sáng mai nhé.",
            [{"name": "alarm.create", "arguments": {"time": "2026-11-16T03:30:00+07:00"}}],
        )
        specs = {"alarm.create": {"parameters": {"properties": {"time": {"type": "string", "format": "date-time"}}}}}
        reasons_bad = _asr_drop_reasons(it, {("t1", "a.wav"): "đặt báo thức bay rưỡi sáng mai nhé"}, specs)
        self.assertTrue(any(r["kind"] == "corrupted_clock_hour" for r in reasons_bad))

    def test_polarity_flip_rules(self):
        it_rain = self._item("Nếu mai mưa thì hủy lịch, không mưa thì thôi.", [])
        self.assertEqual(_check_polarity_flip(it_rain, "nếu mai mưa thì hủy lịch không mua thì thôi"), "rain_cond_flip")

        it_bill = self._item("Hóa đơn quá 500 nghìn thì chưa trả nhé.", [])
        self.assertEqual(_check_polarity_flip(it_bill, "hóa đơn quá năm trăm nghìn thì cứ trả nhé"), "bill_unpaid_flipped_to_pay")

        it_dont = self._item("Em ơi đừng tắt đèn bếp nhé.", [])
        self.assertEqual(_check_polarity_flip(it_dont, "em ơi từng lát bếp nhé"), "dropped_dung_negation")

        # Benign phonetic hông -> không must NOT trigger
        self.assertIsNone(_check_polarity_flip(self._item("Hông mưa thì giữ nguyên.", []), "không mưa thì giữ nguyên"))

    def test_aliases_never_collide_with_held_apps(self):
        held = set(HELD_APPS)
        for app, vals in ALIASES.items():
            self.assertFalse(set(vals) & held, f"alias for {app} collides with held app")

    def test_rename_apps_rewrites_schema_and_keeps_sys(self):
        row = {
            "sample_id": "t1",
            "tools": [
                {"type": "function", "function": {"name": "alarm__create", "description": "alarm.create"}},
                {"type": "function", "function": {"name": "sys__ask_missing_info", "description": "ask"}},
            ],
            "messages": [
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "alarm__create", "arguments": {"time": "07:00"}}}]},
            ],
        }
        renamed, mapping = rename_apps(row, {"alarm", "sys"}, random.Random(0))
        self.assertNotIn("sys", mapping)
        self.assertIn("alarm", mapping)
        self.assertEqual(renamed["messages"][0]["tool_calls"][0]["function"]["name"], f"{mapping['alarm']}__create")

    def test_checkpoint_resume_and_identity_guards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "full_sft_v4"
            data_dir.mkdir()
            train_path = data_dir / "train.jsonl"
            train_path.write_text('{"id": 1}\n', encoding="utf-8")

            out_dir = root / "sft_v4_final"
            model_dir = root / "qwen_base"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"model_type":"qwen"}', encoding="utf-8")
            (model_dir / "model.safetensors").write_bytes(b"weights")
            (model_dir / "tokenizer.json").write_text('{"tok":1}', encoding="utf-8")
            trainer_script = root / "train_agent_sft.py"
            trainer_script.write_text("# trainer v1\n", encoding="utf-8")

            identity = build_training_identity(
                data_dir=data_dir,
                model_dir=model_dir,
                trainer_script=trainer_script,
                hyperparams=sft_v4_hyperparams(),
                base_manifest={"qwen_base_revision": "rev-1"},
                dependency_versions={},
            )
            self.assertIsNone(resolve_trainer_resume_path(out_dir, identity, require_resume=False))

            ckpt = out_dir / "checkpoint-200"
            ckpt.mkdir(parents=True)
            hdr = json.dumps({"lora": {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}}).encode("utf-8")
            (ckpt / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00\x01")
            (ckpt / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8")
            (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 200, "epoch": 1.0}), encoding="utf-8")
            (ckpt / "optimizer.pt").write_bytes(b"opt")
            (ckpt / "scheduler.pt").write_bytes(b"sched")
            (ckpt / "training_args.bin").write_bytes(b"args")
            (ckpt / "rng_state.pth").write_bytes(b"rng")

            with self.assertRaises((RuntimeError, FileNotFoundError)):
                resolve_trainer_resume_path(out_dir, identity, require_resume=True)

            publish_checkpoint_manifest(ckpt, step=200, epoch=1.0, identity=identity)
            self.assertEqual(resolve_trainer_resume_path(out_dir, identity, require_resume=True), ckpt)

            bad_data_ident = json.loads(json.dumps(identity))
            bad_data_ident["dataset_sha256"] = "0" * 64
            with self.assertRaises((ValueError, RuntimeError)):
                resolve_trainer_resume_path(out_dir, bad_data_ident, require_resume=True)

            bad_hp_ident = json.loads(json.dumps(identity))
            bad_hp_ident["hyperparams"]["lr"] = 2e-4
            with self.assertRaises((ValueError, RuntimeError)):
                resolve_trainer_resume_path(out_dir, bad_hp_ident, require_resume=True)

    def test_load_verified_asr_map_rejects_mixed_sources_and_missing_keys(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mixed = root / "mixed.jsonl"
            mixed.write_text(
                "\n".join(
                    [
                        json.dumps({"sample_id": "t1", "audio": "a.wav", "raw_transcript": "bật đèn", "model": "/models/base"}),
                        json.dumps({"sample_id": "t2", "audio": "b.wav", "raw_transcript": "tắt đèn", "model": "/models/release"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            items = [self._item("Bật đèn", [], sample_id="t1"), self._item("Tắt đèn", [], sample_id="t2")]
            with self.assertRaises(ValueError):
                _load_verified_asr_map(mixed, items)

            single = root / "single.jsonl"
            single.write_text(
                json.dumps({"sample_id": "t1", "audio": "a.wav", "raw_transcript": "bật đèn", "model": "/models/base"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                _load_verified_asr_map(single, items)

    def test_build_fold_full_synthetic_coverage_and_step_math(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_root = root / "data"
            train_dir = data_root / "train"
            train_dir.mkdir(parents=True)
            catalog_obj = {
                "apps": [
                    {
                        "id": "smart_home",
                        "name_vi": "Nhà thông minh",
                        "tools": [
                            {
                                "name": "smart_home.light_set",
                                "description": "Control light",
                                "parameters": {"type": "object", "properties": {"brightness": {"type": "integer"}}},
                            }
                        ],
                    },
                    {
                        "id": "sys",
                        "name_vi": "Hệ thống",
                        "tools": [
                            {
                                "name": "sys.ask_missing_info",
                                "description": "Ask missing info",
                                "parameters": {"type": "object", "properties": {"message": {"type": "string"}}},
                            }
                        ],
                    },
                ]
            }
            (train_dir / "train_tools_catalog.json").write_text(json.dumps(catalog_obj, ensure_ascii=False), encoding="utf-8")
            raw_items = [
                {
                    "id": f"train_{i:04d}",
                    "audio": f"a_{i}.wav",
                    "audio_text": "Bật đèn phòng khách tầm 30 phần trăm nhé.",
                    "context": {
                        "current_time": "2026-11-15T10:00:00+07:00",
                        "installed_apps": {"smart_home": {"tools": ["smart_home.light_set"]}},
                    },
                    "history": [
                        {"role": "user", "audio": f"h_{i}.wav", "audio_text": "Kiểm tra giúp anh."},
                        {"role": "assistant", "content": "Đã kiểm tra."},
                    ] if i == 0 else [],
                    "label": {"tool_calls": [{"name": "smart_home.light_set", "arguments": {"brightness": 30}}]},
                }
                for i in range(5)
            ]
            (train_dir / "train.jsonl").write_text(
                "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in raw_items),
                encoding="utf-8",
            )
            asr_cache = root / "asr_outputs.jsonl"
            asr_rows = []
            for i, it in enumerate(raw_items):
                asr_rows.append({"sample_id": it["id"], "audio": it["audio"], "raw_transcript": "bật đèn phòng khách tầm ba mươi phần trăm nhé", "model": "base-gip"})
                if i == 0:
                    asr_rows.append({"sample_id": it["id"], "audio": "h_0.wav", "raw_transcript": "kiểm tra giúp anh", "model": "base-gip"})
            asr_cache.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in asr_rows), encoding="utf-8")

            out_root = root / "out"

            class _FakeToolEnv:
                def __init__(self):
                    self.calls = []
                def validate(self, name, arguments):
                    return {"ok": True}
                def call(self, name, arguments):
                    self.calls.append({"name": name, "arguments": arguments})
                    return {"ok": True}
                def get_tool_calls(self):
                    return list(self.calls)

            with mock.patch("scripts.data.build_phase1_sft_data.new_env", side_effect=lambda *a, **kw: _FakeToolEnv()):
                rm = build_fold("full", out_root, asr_cache, seed=42, data_root=data_root)
            self.assertEqual(rm["fold"], "full")
            self.assertEqual(rm["total_tasks"], 5)
            self.assertEqual(rm["isolation"]["train_count"], 5)
            rows = [json.loads(l) for l in (out_root / "full_sft_v4/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rows), rm["total_rows"])
            gold_ids = {r["source_sample_id"] for r in rows if r["variant"] == "gold"}
            self.assertEqual(gold_ids, {f"train_{i:04d}" for i in range(5)})
            self.assertLessEqual(rm["max_rows_per_task"], 3)
            self.assertEqual(rm["isolation"]["validation_excluded"], 0)
            self.assertEqual(rm["isolation"]["holdout_excluded"], 0)

    def test_v4_training_manifests_and_trainer_hash_preserved(self):
        repo = Path(__file__).resolve().parents[1]
        cfg = json.loads((repo / "manifests/training_config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["trajectories"], 3432)
        self.assertEqual(cfg["epochs"], 2.0)
        self.assertEqual(cfg["r"], 16)
        self.assertEqual(cfg["alpha"], 32)
        self.assertTrue(cfg["bf16_base"])
        self.assertEqual(math.ceil(cfg["trajectories"] / cfg["grad_accum"]) * int(cfg["epochs"]), 858)

        ident = json.loads((repo / "manifests/training_identity.json").read_text(encoding="utf-8"))
        trainer_sha = hashlib.sha256((repo / "scripts/train/train_agent_sft.py").read_bytes()).hexdigest()
        self.assertEqual(ident["trainer_code_sha256"], trainer_sha)

        spec = phase4_fold_spec(repo, "full")
        self.assertEqual(spec["model_name"], "sft_v4_final")
        self.assertIsNone(spec["asr_jsonl"])


if __name__ == "__main__":
    unittest.main()
