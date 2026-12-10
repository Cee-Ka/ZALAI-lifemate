"""Lock and verify Phase 0 TRAIN splits (random holdout, app-family holdout, known frozen200) with provenance."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from lifemate.data import DATA_ROOT, VALIDATION_IDS, items  # noqa: E402

HELD_APP_FAMILIES = {
    "health": ["medication", "fitness"],
    "shopping": ["shopping_list", "package_tracking"],
    "travel": ["flights"],
}
HELD_APPS = sorted(app for apps in HELD_APP_FAMILIES.values() for app in apps)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _all_audio(item: dict) -> set[str]:
    return {item["audio"], *(t["audio"] for t in item.get("history", []) if "audio" in t)}


def _touched_apps(item: dict) -> tuple[set[str], set[str]]:
    gold = {c["name"].split(".")[0] for c in item["label"]["tool_calls"]}
    gold |= {
        c["arguments"]["tool_name"].split(".")[0]
        for c in item["label"]["tool_calls"]
        if c["name"] == "sys.ask_missing_info" and isinstance((c.get("arguments") or {}).get("tool_name"), str)
    }
    hist = {c["name"].split(".")[0] for t in item.get("history", []) for c in (t.get("tool_calls") or [])}
    return gold - {"sys"}, hist - {"sys"}


def build_splits(data_root: Path = DATA_ROOT, out_dir: Path = PROJECT / "configs" / "splits") -> dict:
    rows = list(items(data_root, "train"))
    by_id = {r["id"]: r for r in rows}
    frozen = json.loads(VALIDATION_IDS.read_text(encoding="utf-8"))
    frozen_set = set(frozen)
    assert len(frozen) == 200 and len(frozen_set) == 200

    gip_train_path = PROJECT / "outputs/asr_sft/gipformer_data_holdout/train.jsonl"
    gip_dev_path = PROJECT / "outputs/asr_sft/gipformer_data_holdout/dev.jsonl"
    random_train = sorted({json.loads(line)["sample_id"] for line in gip_train_path.open(encoding="utf-8")})
    random_holdout = sorted({json.loads(line)["sample_id"] for line in gip_dev_path.open(encoding="utf-8")})

    assert not (set(random_train) & frozen_set)
    assert not (set(random_holdout) & frozen_set)
    assert not (set(random_train) & set(random_holdout))
    assert set(random_train) | set(random_holdout) | frozen_set == set(by_id)

    audio_frozen = {a for i in frozen for a in _all_audio(by_id[i])}
    audio_rtrain = {a for i in random_train for a in _all_audio(by_id[i])}
    audio_rdev = {a for i in random_holdout for a in _all_audio(by_id[i])}
    assert not (audio_frozen & audio_rtrain)
    assert not (audio_frozen & audio_rdev)
    assert not (audio_rtrain & audio_rdev)

    held_set = set(HELD_APPS)
    app_holdout: list[str] = []
    app_holdout_excluded_history_only: list[str] = []
    app_holdout_train: list[str] = []
    for r in rows:
        sid = r["id"]
        if sid in frozen_set:
            continue
        gold_apps, hist_apps = _touched_apps(r)
        if gold_apps & held_set:
            app_holdout.append(sid)
        elif hist_apps & held_set:
            app_holdout_excluded_history_only.append(sid)
        else:
            app_holdout_train.append(sid)
    app_holdout.sort()
    app_holdout_train.sort()
    app_holdout_excluded_history_only.sort()
    assert not (set(app_holdout) & set(app_holdout_train))
    assert not (set(app_holdout_excluded_history_only) & set(app_holdout_train))

    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "random_holdout_143.json": random_holdout,
        "random_train_1202.json": random_train,
        "app_holdout_133.json": app_holdout,
        "app_holdout_train_1174.json": app_holdout_train,
    }
    for name, payload in files.items():
        (out_dir / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    asr_artifacts = {
        "base_asr_holdout_cache": "outputs/asr/gipformer_holdout_v3_20261112/asr_outputs.jsonl",
        "control_v3_dev_asr_cache": "outputs/asr/gip_v3_control_dev_asr_20261113/asr_outputs.jsonl",
        "control_v3_frozen200_asr_cache": "outputs/asr/frozen200_release_vs_control_v3_20261113/control_v3/asr_outputs.jsonl",
        "release_frozen200_asr_cache_debug_only": "outputs/asr/frozen200_release_vs_control_v3_20261113/release/asr_outputs.jsonl",
        "control_v3_onnx_encoder": "outputs/asr/gip_v3_control_onnx_20261113/encoder.onnx",
    }
    manifest = {
        "notes": {
            "frozen200": "Known/previously-analyzed 200-sample TRAIN validation (configs/splits/validation_ids.json). Not a blind holdout.",
            "random_holdout_143": "Unseen 143-sample random holdout matching gipformer_data_holdout dev; zero audio/task overlap with random_train_1202 and control_v3 ASR.",
            "app_holdout_133": "Unseen app-family holdout (health + shopping + travel); all gold, ask-target, and history touches removed from app_holdout_train_1174; evaluated with oracle text and zero-shot base Gipformer ASR.",
        },
        "counts": {
            "total_train": len(rows),
            "frozen200": len(frozen),
            "random_train": len(random_train),
            "random_holdout": len(random_holdout),
            "app_holdout": len(app_holdout),
            "app_holdout_history_only_excluded": len(app_holdout_excluded_history_only),
            "app_holdout_train": len(app_holdout_train),
        },
        "held_app_families": HELD_APP_FAMILIES,
        "held_apps": HELD_APPS,
        "zero_audio_overlap_verified": True,
        "sha256": {
            "train_jsonl": _sha256(data_root / "train/train.jsonl"),
            "train_tools_catalog": _sha256(data_root / "train/train_tools_catalog.json"),
            "validation_ids": _sha256(VALIDATION_IDS),
            **{name: _sha256(out_dir / name) for name in files},
            **{k: _sha256(PROJECT / v) for k, v in asr_artifacts.items()},
        },
        "artifact_paths": asr_artifacts,
    }
    (out_dir / "phase0_splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_splits(), indent=2))
