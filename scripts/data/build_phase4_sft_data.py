"""Build Phase 4 ASR-robust, schema-generalizing SFT datasets (`sft_v4_robust`) on TRAIN only.

One locked recipe designed from observed Phase 0-1 TRAIN behavior and ASR provenance:
1. Strict fold isolation: zero sample/history_audio overlap with validation_ids or holdout splits,
   and zero held_apps namespace/history/tool/alias exposure on the app fold.
2. Expanded ASR semantic-recoverability filter (`_filter_contradictory_asr_v4`) over clean base ASR rows:
   - non-fuzzy string entity loss (Phase 1 A2 rule),
   - integer/float numeric loss or substitution with whole-word + Vietnamese spoken variants,
   - clock HH:MM hour/minute loss or substitution,
   - targeted conditional, comparison, negation, and cancel-verb polarity flips.
3. Per-task repetition cap (`<= 3` rows per source sample ID):
   - Slot 1: clean `gold` (all eligible TRAIN samples),
   - Slot 2: filtered `asr` (only if recoverable under `_filter_contradictory_asr_v4`),
   - Slot 3 (`<= 1` extra per sample): priority `recovery x1` > verified `gold`-only counterfactuals
     (`cond_flip`, `missing_slot_ask`, capped `date_shift <= 30`; no `pseudo_asr` or suffix-retract noise)
     > deterministic `rename_apps` schema generalization (~25% of remaining samples stratified by behavior).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))

from lifemate.context import normalize_asr  # noqa: E402
from lifemate.data import DATA_ROOT, VALIDATION_IDS, catalog, installed_tools, items  # noqa: E402
from scripts.data.build_phase1_sft_data import (  # noqa: E402
    _behavior_class,
    _build_messages,
    _generate_counterfactuals,
    _observable_words,
    _run_inject_recovery,
    _words,
)
from scripts.data.lock_phase0_splits import HELD_APPS  # noqa: E402
from scripts.data.prepare_agent_sft import ALIASES, _spell, history_audio_ids, rename_apps  # noqa: E402

ONES = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
HHMM_RE = re.compile(r"(?:^|T)(\d{2}):(\d{2})(?::\d{2})?")
DATE_CF_CAP = 30
RENAME_FRAC = 0.25


def _vn_number_token_sets(n: int) -> list[set[str]]:
    """Return acceptable token-sets representing integer n when spoken in Vietnamese."""
    if not (0 <= n <= 999_999_999):
        return []
    res: list[set[str]] = []
    sp = _spell(n).split()
    if sp:
        res.append(set(sp))
        joined = " ".join(sp)
        for a, b in [("nghìn", "ngàn"), ("bốn", "tư"), ("năm", "lăm"), ("một", "mốt"), ("linh", "lẻ")]:
            if a in sp:
                res.append(set(joined.replace(a, b).split()))
        if 20 <= n <= 99 and n % 10 != 0:
            res.append({ONES[n // 10], ONES[n % 10]})
            if n % 10 == 4:
                res.append({ONES[n // 10], "tư"})
            if n % 10 == 5:
                res.append({ONES[n // 10], "lăm"})
            if n % 10 == 1:
                res.append({ONES[n // 10], "mốt"})
        if n >= 1_000_000 and n % 100_000 == 0 and n % 1_000_000 != 0:
            m_part = _spell(n // 1_000_000).split()
            rem = (n % 1_000_000) // 100_000
            res.append(set(m_part + ["triệu", "rưỡi" if rem == 5 else ONES[rem]]))
        if 1000 <= n < 1_000_000 and n % 100 == 0 and n % 1000 != 0:
            k_part = _spell(n // 1000).split()
            rem = (n % 1000) // 100
            if rem == 5:
                res.append(set(k_part + ["nghìn", "rưỡi"]))
                res.append(set(k_part + ["ngàn", "rưỡi"]))
        if 100 <= n < 1000 and n % 100 == 50:
            res.append(set(_spell(n // 100).split() + ["trăm", "rưỡi"]))
        if n >= 1000 and n % 1000 == 0:
            res.append({f"{n // 1000}k"})
    return res


def _has_whole_number(n: int, text: str) -> bool:
    tl = text.lower()
    if re.search(rf"(?<!\d){n}(?!\d)", tl):
        return True
    toks = _words(tl)
    return any(s <= toks for s in _vn_number_token_sets(n))


def _check_polarity_flip(item: dict, asr_text: str) -> str | None:
    """Detect high-precision conditional, comparison, negation, or cancel polarity flips."""
    gl = re.sub(r"\bhông\b", "không", item["audio_text"].lower())
    al = asr_text.lower()
    calls = item["label"]["tool_calls"]

    if "không mưa" in gl and "không mưa" not in al and ("có mưa" in al or "không mua" in al):
        return "rain_cond_flip"
    for a, b in (("trên", "dưới"), ("hơn", "dưới")):
        if re.search(rf"\b{a}\s+(?:\d|{ '|'.join(ONES) })", gl) and re.search(rf"\b{b}\b", al) and not re.search(rf"\b{a}\b", al):
            return f"cmp_{a}_to_{b}"
        if re.search(rf"\b{b}\s+(?:\d|{ '|'.join(ONES) })", gl) and re.search(rf"\b{a}\b", al) and not re.search(rf"\b{b}\b", al):
            return f"cmp_{b}_to_{a}"
    if "chưa trả" in gl and "chưa trả" not in al and ("cứ trả" in al or "sẽ trả" in al):
        return "bill_unpaid_flipped_to_pay"
    if re.search(r"\bđừng\b", gl) and not re.search(r"\b(?:đừng|không|khỏi)\b", al):
        return "dropped_dung_negation"
    if re.search(r"\bkhỏi\b", gl) and re.search(r"\bphải\b", al) and not re.search(r"\b(?:khỏi|không)\b", al):
        return "khoi_flipped_to_phai"
    if any("cancel" in c["name"] or "delete" in c["name"] for c in calls):
        if re.search(r"\b(?:hủy|huỷ)\b", gl) and not re.search(r"\b(?:hủy|huỷ)\b", al):
            return "cancel_verb_lost"
    if any(k in gl for k in ("ở nhà", "đi làm", "ăn cơm")) and "không" not in gl and re.search(r"\bkhông\s+(?:ở nhà|đi làm|ăn cơm)\b", al):
        return "inserted_clause_negation"
    return None


def _asr_drop_reasons(item: dict, asr_map: dict[tuple[str, str], str], specs: dict[str, dict]) -> list[dict]:
    """Return list of semantic-contradiction records for an ASR item; empty means recoverable."""
    reasons: list[dict] = []
    gold_user = " ".join([item["audio_text"], *(t.get("audio_text", "") for t in item.get("history", []) if t.get("role") == "user")])
    asr_user = " ".join([asr_map[(item["id"], item["audio"])], *(asr_map[(item["id"], t["audio"])] for t in item.get("history", []) if t.get("role") == "user" and "audio" in t)])
    gold_words = _words(gold_user)
    obs_words = _observable_words(item, asr_map)
    non_audio_ctx = json.dumps(item.get("history", []) + [{k: v for k, v in item["context"].items() if k != "installed_apps"}], ensure_ascii=False)

    for c in item["label"]["tool_calls"]:
        props = (specs.get(c["name"]) or {}).get("parameters", {}).get("properties", {})
        for k, v in (c.get("arguments") or {}).items():
            p = props.get(k, {})
            if isinstance(v, str) and p.get("x-match") != "fuzzy" and not p.get("x-ref") and "enum" not in p and p.get("format") not in ("date", "date-time"):
                vw = _words(v)
                if vw and (vw <= gold_words) and not (vw <= obs_words):
                    reasons.append({"kind": "missing_nonfuzzy_arg", "tool": c["name"], "arg": k, "val": v})
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v == int(v) and 1 <= v <= 999_999_999:
                iv = int(v)
                if not re.search(rf"(?<!\d){iv}(?!\d)", non_audio_ctx) and _has_whole_number(iv, gold_user) and not _has_whole_number(iv, asr_user):
                    reasons.append({"kind": "corrupted_number", "tool": c["name"], "arg": k, "val": iv})
            if isinstance(v, str):
                for m in HHMM_RE.finditer(v):
                    hh, mm = int(m.group(1)), int(m.group(2))
                    if f"{hh:02d}:{mm:02d}" in non_audio_ctx:
                        continue
                    h12 = hh - 12 if hh > 12 else (12 if hh == 0 else hh)
                    if (_has_whole_number(hh, gold_user) or (h12 != hh and _has_whole_number(h12, gold_user))) and not (
                        _has_whole_number(hh, asr_user) or (h12 != hh and _has_whole_number(h12, asr_user))
                    ):
                        reasons.append({"kind": "corrupted_clock_hour", "tool": c["name"], "arg": k, "val": f"{hh:02d}:{mm:02d}"})
                    elif mm in (15, 30, 45) and ((mm == 30 and ("rưỡi" in gold_user.lower() or _has_whole_number(30, gold_user))) or (mm != 30 and _has_whole_number(mm, gold_user))):
                        if not (
                            _has_whole_number(mm, asr_user)
                            or (mm == 30 and "rưỡi" in asr_user.lower())
                            or (mm == 15 and "lăm" in asr_user.lower())
                            or (mm == 45 and "kém" in gold_user.lower() and "kém" in asr_user.lower())
                        ):
                            reasons.append({"kind": "corrupted_clock_min", "tool": c["name"], "arg": k, "val": f"{hh:02d}:{mm:02d}"})

    flip = _check_polarity_flip(item, asr_map[(item["id"], item["audio"])])
    if flip:
        reasons.append({"kind": "polarity_flip", "detail": flip})
    return reasons


def _filter_contradictory_asr_v4(
    asr_rows: list[dict], items_by_id: dict[str, dict], asr_map: dict[tuple[str, str], str], specs: dict[str, dict]
) -> tuple[list[dict], dict]:
    kept, dropped = [], []
    by_reason: Counter = Counter()
    examples_by_reason: dict[str, list] = defaultdict(list)
    for row in asr_rows:
        it = items_by_id[row["sample_id"]]
        reasons = _asr_drop_reasons(it, asr_map, specs)
        if reasons:
            for r in reasons:
                by_reason[r["kind"]] += 1
                if len(examples_by_reason[r["kind"]]) < 5:
                    examples_by_reason[r["kind"]].append(
                        {"sample_id": it["id"], "reason": r, "gold": it["audio_text"], "asr": asr_map[(it["id"], it["audio"])]}
                    )
            dropped.append({"sample_id": it["id"], "reasons": reasons})
        else:
            kept.append(row)
    return kept, {
        "dropped_total": len(dropped),
        "reason_counts": dict(sorted(by_reason.items())),
        "examples_by_reason": dict(examples_by_reason),
    }


def _assert_full_train_integrity(train_items: list[dict], expected_total: int = 1545) -> dict:
    """Hard assertion that `full` covers exactly all TRAIN tasks without public/private test data."""
    if len(train_items) != expected_total:
        raise ValueError(f"Expected {expected_total} TRAIN tasks for full fold, got {len(train_items)}")
    train_ids = {it["id"] for it in train_items}
    if len(train_ids) != expected_total:
        raise ValueError(f"Duplicate task IDs detected in TRAIN items: {len(train_ids)} != {expected_total}")
    bad_ids = [it["id"] for it in train_items if not str(it["id"]).startswith("train_")]
    if bad_ids:
        raise ValueError(f"Non-TRAIN IDs detected in full fold: {bad_ids[:5]}")
    return {
        "mode": "full_train_1545",
        "train_count": len(train_items),
        "validation_excluded": 0,
        "holdout_excluded": 0,
        "held_apps_excluded": [],
        "public_private_test_accessed": False,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_asr_map(asr_cache_path: Path, train_items: list[dict]) -> tuple[dict[tuple[str, str], str], dict]:
    """Load ASR transcripts and reject mixed-source caches or missing audio keys."""
    asr_map: dict[tuple[str, str], str] = {}
    seen_models: set[str] = set()
    for line in asr_cache_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r["sample_id"], r["audio"])
        if key in asr_map:
            raise ValueError(f"Duplicate ASR cache entry for {key}")
        model_val = r.get("model")
        if model_val:
            seen_models.add(str(model_val))
        asr_map[key] = normalize_asr(r["raw_transcript"])
    if len(seen_models) > 1:
        raise ValueError(f"Mixed ASR models in cache {asr_cache_path}: {sorted(seen_models)}")

    prov_path = asr_cache_path.parent / "asr_cache_provenance.json"
    prov_info: dict = {"model_values": sorted(seen_models)}
    if prov_path.is_file():
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        exp_raw = prov.get("raw_cache_sha256")
        if exp_raw:
            actual_raw = _sha256_file(asr_cache_path)
            if actual_raw != exp_raw:
                raise ValueError(f"ASR cache SHA-256 mismatch vs {prov_path}: {actual_raw} != {exp_raw}")
        prov_info["provenance_file"] = str(prov_path)
        if prov.get("model_repo"):
            prov_info["model_repo"] = prov["model_repo"]
        if prov.get("model_revision"):
            prov_info["model_revision"] = prov["model_revision"]
        if prov.get("source_split"):
            prov_info["source_split"] = prov["source_split"]

    missing: list[tuple[str, str]] = []
    for item in train_items:
        audios = [item["audio"], *(t["audio"] for t in item.get("history", []) if t.get("role") == "user" and "audio" in t)]
        for a in audios:
            if (item["id"], a) not in asr_map:
                missing.append((item["id"], a))
    if missing:
        raise ValueError(f"ASR cache missing {len(missing)} audio entries; first={missing[0]}")
    return asr_map, prov_info


def merge_full_base_asr_cache(
    holdout_dir: Path,
    val200_dir: Path,
    out_dir: Path,
    model_dir: Path,
    data_root: Path = DATA_ROOT,
) -> dict:
    """Verify holdout (1345) + val200 (200) base Gipformer caches share identical model provenance and merge into 1545-task cache."""
    hold_prov_path = holdout_dir / "asr_cache_provenance.json"
    hold_jsonl = holdout_dir / "asr_outputs.jsonl"
    if not hold_prov_path.is_file() or not hold_jsonl.is_file():
        raise FileNotFoundError(f"Missing holdout provenance/cache in {holdout_dir}")
    hold_prov = json.loads(hold_prov_path.read_text(encoding="utf-8"))
    if _sha256_file(hold_jsonl) != hold_prov.get("raw_cache_sha256"):
        raise ValueError(f"Holdout ASR cache SHA-256 mismatch in {hold_jsonl}")

    model_resolved = str(model_dir.resolve())
    model_checks = {
        "model.pt": hold_prov.get("model_pt_sha256"),
        "encoder.onnx": hold_prov.get("encoder_onnx_sha256"),
        "decoder.onnx": hold_prov.get("decoder_onnx_sha256"),
        "joiner.onnx": hold_prov.get("joiner_onnx_sha256"),
        "tokens.txt": hold_prov.get("tokens_sha256"),
    }
    model_hashes: dict[str, str] = {}
    for fname, exp in model_checks.items():
        fpath = model_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing base Gipformer file {fpath}")
        act = _sha256_file(fpath)
        if exp and act != exp:
            raise ValueError(f"Base Gipformer SHA-256 mismatch for {fname}: {act} != {exp}")
        model_hashes[fname] = act

    val_rc = json.loads((val200_dir / "run_config.json").read_text(encoding="utf-8"))
    val_metrics = json.loads((val200_dir / "metrics.json").read_text(encoding="utf-8"))
    if not val_metrics.get("complete") or val_metrics.get("failures", 1) != 0:
        raise ValueError(f"Incomplete or failed val200 ASR decode in {val200_dir}: {val_metrics}")
    if (
        val_rc.get("split") != "train"
        or val_rc.get("method") != hold_prov.get("decode_method", "modified_beam_search")
        or val_rc.get("beam") != hold_prov.get("beam", 4)
        or bool(val_rc.get("context_hotwords")) != bool(hold_prov.get("context_hotwords", False))
        or str(Path(val_rc["model"]).resolve()) != model_resolved
    ):
        raise ValueError(f"val200 run_config mismatches base Gipformer provenance: {val_rc}")

    train_items = sorted(items(data_root, "train"), key=lambda it: it["id"])
    expected_keys = [
        (it["id"], audio)
        for it in train_items
        for audio in dict.fromkeys([it["audio"], *(t["audio"] for t in it.get("history", []) if t.get("role") == "user" and "audio" in t)])
    ]
    expected_set = set(expected_keys)

    def _read_rows(path: Path) -> dict[tuple[str, str], dict]:
        out: dict[tuple[str, str], dict] = {}
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if str(Path(r["model"]).resolve()) != model_resolved:
                raise ValueError(f"Unexpected ASR model in {path}: {r.get('model')} != {model_resolved}")
            if not isinstance(r.get("raw_transcript"), str) or not r["raw_transcript"].strip():
                raise ValueError(f"Empty transcript in {path}: {(r.get('sample_id'), r.get('audio'))}")
            k = (r["sample_id"], r["audio"])
            if k in out:
                raise ValueError(f"Duplicate audio key in {path}: {k}")
            out[k] = r
        return out

    hold_rows = _read_rows(hold_jsonl)
    val_rows = _read_rows(val200_dir / "asr_outputs.jsonl")
    overlap = set(hold_rows) & set(val_rows)
    if overlap:
        raise ValueError(f"Holdout and val200 ASR caches overlap on {len(overlap)} keys: {sorted(overlap)[:5]}")
    merged = {**hold_rows, **val_rows}
    if set(merged) != expected_set:
        missing = sorted(expected_set - set(merged))
        extra = sorted(set(merged) - expected_set)
        raise ValueError(f"Merged cache key mismatch: missing={len(missing)} extra={len(extra)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "asr_outputs.jsonl"
    out_jsonl.write_text("".join(json.dumps(merged[k], ensure_ascii=False) + "\n" for k in expected_keys), encoding="utf-8")
    merged_sha = _sha256_file(out_jsonl)

    prov_out = {
        "source_split": "official LifeMate TRAIN only (all 1545 tasks unified base Gipformer)",
        "model_repo": hold_prov.get("model_repo", "g-group-ai-lab/gipformer1.5-68M-rnnt"),
        "model_revision": hold_prov.get("model_revision", "dd9227dcd8705c13f33bdbe59728d546ab94480f"),
        "decode_method": hold_prov.get("decode_method", "modified_beam_search"),
        "beam": hold_prov.get("beam", 4),
        "context_hotwords": False,
        "provider": "cpu",
        "holdout_cache_dir": str(holdout_dir),
        "holdout_raw_cache_sha256": hold_prov["raw_cache_sha256"],
        "holdout_rows": len(hold_rows),
        "val200_cache_dir": str(val200_dir),
        "val200_raw_cache_sha256": _sha256_file(val200_dir / "asr_outputs.jsonl"),
        "val200_rows": len(val_rows),
        "total_tasks": len(train_items),
        "total_audio_rows": len(expected_keys),
        "missing_audio": 0,
        "overlap_rows": 0,
        "mixed_sources": False,
        "model_sha256": model_hashes,
        "raw_cache_sha256": merged_sha,
    }
    (out_dir / "asr_cache_provenance.json").write_text(json.dumps(prov_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "split": "train",
                "model_name": "gipformer",
                "model": model_resolved,
                "device": "cpu",
                "method": prov_out["decode_method"],
                "beam": prov_out["beam"],
                "hotwords": None,
                "context_hotwords": False,
                "sample_ids": [it["id"] for it in train_items],
                "current_audio": len(train_items),
                "history_audio": len(expected_keys) - len(train_items),
                "no_gold_used": True,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {"samples": len(train_items), "audio": len(expected_keys), "decoded": len(expected_keys), "failures": 0, "complete": True},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return prov_out


def _assert_fold_isolation(fold: str, train_items: list[dict], all_items: dict[str, dict], hidden: frozenset[str]) -> dict:
    """Hard assertion that fold training data has zero sample, history-audio, or held-app leakage."""
    train_ids = {it["id"] for it in train_items}
    val_ids = set(json.loads(VALIDATION_IDS.read_text(encoding="utf-8")))
    hold_path = PROJECT / ("configs/splits/random_holdout_143.json" if fold == "random" else "configs/splits/app_holdout_133.json")
    hold_ids = set(json.loads(hold_path.read_text(encoding="utf-8")))
    excluded = val_ids | hold_ids

    assert not (train_ids & excluded), f"train/holdout ID overlap in {fold}: {sorted(train_ids & excluded)[:5]}"
    train_hist = {aid for it in train_items for aid in history_audio_ids(it)}
    excl_hist = {aid for sid in excluded if sid in all_items for aid in history_audio_ids(all_items[sid])}
    assert not (train_hist & excluded), f"train history audio points to excluded sample: {sorted(train_hist & excluded)[:5]}"
    assert not (excl_hist & train_ids), f"excluded history audio points to train sample: {sorted(excl_hist & train_ids)[:5]}"

    if hidden:
        for it in train_items:
            for c in it["label"]["tool_calls"]:
                assert c["name"].split(".")[0] not in hidden, f"{it['id']} calls hidden app {c['name']}"
            for h in it.get("history", []):
                for tc in h.get("tool_calls") or []:
                    assert tc["name"].split(".")[0] not in hidden, f"{it['id']} history calls hidden app {tc['name']}"
        for vals in ALIASES.values():
            assert not (set(vals) & hidden), f"ALIASES collides with hidden app: {set(vals) & hidden}"

    return {"train_count": len(train_ids), "overlap_excluded": 0, "history_overlap_excluded": 0, "held_apps_excluded": sorted(hidden)}


def _select_clean_cf(train_items: list[dict], specs: dict[str, dict], hidden: frozenset[str], seed: int) -> list[dict]:
    """Generate clean gold-only targeted counterfactuals (no pseudo_asr, no boilerplate retract/read_only)."""
    raw = _generate_counterfactuals(train_items, specs, hidden, seed=seed)
    gold_cf = [r for r in raw if r["variant"].startswith("cf_gold_") and r.get("cf_kind") in ("cond_flip", "missing_slot_ask", "date_shift")]
    cond_ask = [r for r in gold_cf if r["cf_kind"] in ("cond_flip", "missing_slot_ask")]
    dates = [r for r in gold_cf if r["cf_kind"] == "date_shift"][:DATE_CF_CAP]
    return cond_ask + dates


def _assert_row_clean_for_app(row: dict, hidden: frozenset[str]) -> None:
    if not hidden:
        return
    tool_apps = {t["function"]["name"].split("__")[0] for t in row["tools"]}
    assert not (tool_apps & hidden), f"row {row['sample_id']} exposes hidden app tools: {tool_apps & hidden}"
    user_ctx = json.loads(row["messages"][2]["content"]).get("context", {})
    assert not (set(user_ctx.get("apps", {})) & hidden), f"row {row['sample_id']} exposes hidden app in prompt context"
    for m in row["messages"]:
        for tc in m.get("tool_calls") or []:
            app = tc["function"]["name"].split("__")[0]
            assert app not in hidden, f"row {row['sample_id']} invokes hidden app {app}"


def build_fold(fold: str, out_root: Path, asr_cache_path: Path, seed: int = 42, data_root: Path = DATA_ROOT) -> dict:
    assert fold in ("random", "app", "full")
    all_items = {it["id"]: it for it in items(data_root, "train")}
    if fold == "full":
        train_items = [all_items[i] for i in sorted(all_items)]
        hidden = frozenset()
        iso_check = _assert_full_train_integrity(train_items, expected_total=1545 if data_root == DATA_ROOT else len(train_items))
        train_ids_label = "data/train+public_test/train/train.jsonl"
    else:
        ids_path = PROJECT / ("configs/splits/random_train_1202.json" if fold == "random" else "configs/splits/app_holdout_train_1174.json")
        train_ids = set(json.loads(ids_path.read_text(encoding="utf-8")))
        hidden = frozenset(HELD_APPS) if fold == "app" else frozenset()
        train_items = [all_items[i] for i in sorted(train_ids)]
        iso_check = _assert_fold_isolation(fold, train_items, all_items, hidden)
        train_ids_label = str(ids_path.relative_to(PROJECT))

    gold_texts = {it["id"]: it["audio_text"] for it in train_items}
    specs = catalog(data_root, "train")
    asr_map, asr_prov_info = _load_verified_asr_map(asr_cache_path, train_items)

    # Slot 1 & raw Slot 2
    gold_rows: list[dict] = []
    raw_asr_rows: list[dict] = []
    for item in train_items:
        audios = [item["audio"], *(t["audio"] for t in item.get("history", []) if t.get("role") == "user" and "audio" in t)]
        gmap = {item["audio"]: item["audio_text"], **{t["audio"]: t["audio_text"] for t in item.get("history", []) if t.get("role") == "user" and "audio" in t}}
        amap = {x: asr_map[(item["id"], x)] for x in audios}
        beh = _behavior_class(item["label"]["tool_calls"], specs)
        gold_built = _build_messages(item, specs, gmap, item["label"]["tool_calls"], hidden)
        gold_rows.append({"sample_id": item["id"], "source_sample_id": item["id"], "variant": "gold", "behavior": beh, "renamed": {}, **gold_built})
        asr_built = _build_messages(item, specs, amap, item["label"]["tool_calls"], hidden)
        raw_asr_rows.append({"sample_id": item["id"], "source_sample_id": item["id"], "variant": "asr", "behavior": beh, "renamed": {}, **asr_built})

    kept_asr_rows, asr_filter_stats = _filter_contradictory_asr_v4(raw_asr_rows, all_items, asr_map, specs)

    # Slot 3: at most 1 extra row per source sample ID (rec x1 > clean cf > stratified rename_apps)
    extra_by_sid: dict[str, dict] = {}

    # Priority A: Recovery x1 (preferring asr_rec_asr_name over gold/asr honorific/long_query)
    rec_pool = _run_inject_recovery(gold_rows + kept_asr_rows, gold_texts)
    rec_priority = {"asr_rec_asr_name": 0, "asr_rec_honorific": 1, "gold_rec_honorific": 2, "asr_rec_long_query": 3, "gold_rec_long_query": 4}
    rec_pool.sort(key=lambda r: (rec_priority.get(r["variant"], 9), r["sample_id"]))
    for r in rec_pool:
        sid = r["sample_id"]
        if sid not in extra_by_sid:
            extra_by_sid[sid] = {**r, "source_sample_id": sid}

    # Priority B: Clean gold-only counterfactuals
    for r in _select_clean_cf(train_items, specs, hidden, seed=seed):
        sid = r["source_sample_id"]
        if sid not in extra_by_sid:
            extra_by_sid[sid] = r

    # Priority C: Stratified schema-grounded rename_apps (~25% of remaining samples across behaviors)
    rng = random.Random(seed)
    rem_by_beh: dict[str, list[dict]] = defaultdict(list)
    for r in gold_rows:
        if r["sample_id"] not in extra_by_sid:
            apps = {t["function"]["name"].split("__")[0] for t in r["tools"]} - {"sys"}
            if apps:
                rem_by_beh[r["behavior"]].append(r)
    for beh, cands in sorted(rem_by_beh.items()):
        cands_copy = list(cands)
        rng.shuffle(cands_copy)
        take = max(1, round(len(cands_copy) * RENAME_FRAC))
        for r in cands_copy[:take]:
            apps = {t["function"]["name"].split("__")[0] for t in r["tools"]} - {"sys"}
            renamed_row, mapping = rename_apps(r, apps, rng)
            # Also align context["apps"] keys in E1P user message with renamed app aliases
            u_msg = json.loads(renamed_row["messages"][2]["content"])
            if "apps" in u_msg.get("context", {}):
                u_msg["context"]["apps"] = {mapping.get(k, k): v for k, v in u_msg["context"]["apps"].items()}
                renamed_row["messages"][2]["content"] = json.dumps(u_msg, ensure_ascii=False)
            renamed_row["variant"] = "gold_renamed"
            renamed_row["renamed"] = mapping
            renamed_row["source_sample_id"] = r["sample_id"]
            if hidden:
                assert not (set(mapping.values()) & hidden), "rename_apps produced hidden app alias"
            extra_by_sid[r["sample_id"]] = renamed_row

    dataset = gold_rows + kept_asr_rows + [extra_by_sid[k] for k in sorted(extra_by_sid)]
    rng.shuffle(dataset)

    # Hard verification of gold coverage, max_rep <= 3, and app cleanliness
    rep_counts = Counter(r["source_sample_id"] for r in dataset)
    expected_sids = {it["id"] for it in train_items}
    gold_sids = {r["source_sample_id"] for r in dataset if r["variant"] == "gold"}
    assert gold_sids == expected_sids, f"Missing gold rows for {len(expected_sids - gold_sids)} task(s)"
    assert set(rep_counts) == expected_sids, f"Task coverage mismatch: {len(rep_counts)} != {len(expected_sids)}"
    assert max(rep_counts.values()) <= 3, f"max repetition exceeded 3: {max(rep_counts.values())}"
    for r in dataset:
        _assert_row_clean_for_app(r, hidden)

    ddir = out_root / f"{fold}_sft_v4"
    ddir.mkdir(parents=True, exist_ok=True)
    out_jsonl = ddir / "train.jsonl"
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dataset), encoding="utf-8")

    asr_sha = hashlib.sha256(asr_cache_path.read_bytes()).hexdigest()
    train_sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    beh_counts = Counter(r["behavior"] for r in dataset)
    var_counts = Counter(r["variant"] for r in dataset)
    asr_rel = str(asr_cache_path.relative_to(PROJECT)) if asr_cache_path.is_relative_to(PROJECT) else str(asr_cache_path)
    steps_per_epoch = math.ceil(len(dataset) / 8)
    locked_hp = {
        "base_model": "Qwen/Qwen3.5-4B",
        "base_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "precision": "bf16_base",
        "lora": {"r": 16, "alpha": 32},
        "max_len": 16384,
        "epochs": 2.0,
        "lr": 1e-4,
        "batch": 1,
        "grad_accum": 8,
        "effective_batch": 8,
        "fuzzy_weight": 0.3,
        "grad_ckpt": "on",
        "save_steps": 50 if fold == "full" else 200,
        "seed": 3407,
        "estimated_optimizer_steps": (2 * steps_per_epoch) if fold == "full" else round(len(dataset) * 2.0 / 8),
    }
    if fold == "full":
        locked_hp["trainer_steps_per_epoch"] = steps_per_epoch
        locked_hp["max_steps"] = -1

    manifest = {
        "recipe_name": "sft_v4_robust",
        "fold": fold,
        "seed": seed,
        "train_ids_file": train_ids_label,
        "isolation": iso_check,
        "asr_cache": asr_rel,
        "asr_cache_sha256": asr_sha,
        "asr_provenance": "base_pretrained_gipformer1.5_zero_train_audio",
        "asr_provenance_detail": asr_prov_info,
        "total_tasks": len(train_items),
        "total_rows": len(dataset),
        "max_rows_per_task": max(rep_counts.values()),
        "rows_per_task_dist": dict(sorted(Counter(rep_counts.values()).items())),
        "clean_rows": sum(1 for r in dataset if r["variant"] in ("gold", "gold_renamed", "gold_rec_honorific", "gold_rec_long_query") or r["variant"].startswith("cf_gold_")),
        "asr_or_asr_rec_rows": sum(1 for r in dataset if r["variant"].startswith("asr")),
        "behavior_counts": dict(sorted(beh_counts.items())),
        "variant_counts": dict(sorted(var_counts.items())),
        "asr_filter": asr_filter_stats,
        "locked_hyperparams": locked_hp,
        "train_jsonl_sha256": train_sha,
    }
    (ddir / "recipe_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", choices=["random", "app", "both", "full"], default="both")
    ap.add_argument("--out-root", type=Path, default=PROJECT / "outputs/phase4_sft/data")
    ap.add_argument("--asr-cache", type=Path, default=PROJECT / "outputs/asr/gipformer_holdout_v3_20261112/asr_outputs.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prepare-full-asr-out", type=Path, help="verify & merge holdout(1345) + val200 base Gipformer caches into this directory")
    ap.add_argument("--val200-asr-dir", type=Path, default=PROJECT / "outputs/final_v4/asr_val200_base")
    ap.add_argument("--base-asr-model-dir", type=Path, default=PROJECT / "models/gipformer1.5-68m-rnnt")
    a = ap.parse_args()
    if a.prepare_full_asr_out is not None:
        prov = merge_full_base_asr_cache(
            PROJECT / "outputs/asr/gipformer_holdout_v3_20261112",
            a.val200_asr_dir,
            a.prepare_full_asr_out,
            a.base_asr_model_dir,
        )
        print(json.dumps(prov, ensure_ascii=False, indent=2))
        if a.fold != "full":
            return
    folds = ["random", "app"] if a.fold == "both" else [a.fold]
    res = {f: build_fold(f, a.out_root, a.asr_cache, seed=a.seed) for f in folds}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
