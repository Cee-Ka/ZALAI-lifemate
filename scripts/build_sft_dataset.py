"""Build assistant-masked ChatML-style full trajectories from grouped training data.

Usage: uv run --offline python scripts/build_sft_dataset.py [--oof OOF.jsonl]
OOF JSONL rows use {"id": "train_...", "transcript": "..."} or
{"id": "train_...", "transcripts": ["variant 1", "variant 2"]}.
Each output row has id, variant, messages, and a message-aligned loss_mask:
1 trains the assistant turn; 0 masks system, user, tool, and history turns.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.agent.baseline import initial_messages  # noqa: E402


def _nfc(value):
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [_nfc(part) for part in value]
    if isinstance(value, dict):
        return {_nfc(key): _nfc(part) for key, part in value.items()}
    return value


def _json(value: dict) -> str:
    return json.dumps(_nfc(value), ensure_ascii=False, separators=(",", ":"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_oof(path: Path | None, train_ids: set[str], dev_ids: set[str]) -> dict[str, list[str]]:
    variants: dict[str, list[str]] = {}
    if path is None:
        return variants
    if str(path).endswith(".json"):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        samples = data.get("samples", {}) if isinstance(data, dict) else {}
        for sample_id, entry in samples.items():
            if sample_id in dev_ids:
                continue
            if sample_id not in train_ids:
                continue
            text = entry.get("final_transcript") if isinstance(entry, dict) else None
            if text and isinstance(text, str) and text.strip():
                norm_text = _nfc(text)
                if norm_text not in variants.setdefault(sample_id, []):
                    variants[sample_id].append(norm_text)
        return variants
    for row in read_jsonl(path):
        sample_id = row["id"]
        if sample_id in dev_ids:
            continue
        if sample_id not in train_ids:
            raise ValueError(f"OOF sample is not in training split: {sample_id}")
        texts = row.get("transcripts", [row.get("transcript")])
        if not isinstance(texts, list):
            raise ValueError(f"transcripts must be a list: {sample_id}")
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"empty or invalid OOF transcript: {sample_id}")
            text = _nfc(text)
            if text not in variants.setdefault(sample_id, []):
                variants[sample_id].append(text)
    return variants


def is_noisy_transcript_safe(gold_text: str, noisy_text: str, calls: list[dict]) -> bool:
    """Validate that noisy transcript preserves polarity, numbers, and key entities."""
    from src.itn.normalizer import normalize_vietnamese_numbers

    gold_norm = _nfc(gold_text).lower()
    noisy_norm = _nfc(noisy_text).lower()

    import re
    # 1. Polarity / Negation preservation
    # Mask out non-negation occurrences such as 'hàng không' (airline/aviation)
    g_neg = re.sub(r"\bhàng\s+không\b", "", gold_norm)
    n_neg = re.sub(r"\bhàng\s+không\b", "", noisy_norm)
    negation_words = ["không", "đừng", "chưa", "hủy", "thôi"]
    for neg in negation_words:
        in_gold = bool(re.search(r"\b" + re.escape(neg) + r"\b", g_neg))
        in_noisy = bool(re.search(r"\b" + re.escape(neg) + r"\b", n_neg))
        if in_gold != in_noisy:
            return False
    g_num_text = normalize_vietnamese_numbers(gold_norm)
    g_num_text = re.sub(r"\b(\d+)\s*(ngàn|nghìn|k)\b", r"\g<1>000", g_num_text)
    n_num_text = normalize_vietnamese_numbers(noisy_norm)
    n_num_text = re.sub(r"\b(\d+)\s*(ngàn|nghìn|k)\b", r"\g<1>000", n_num_text)

    gold_numbers = set(re.findall(r"\b\d+\b", g_num_text))
    if gold_numbers:
        noisy_numbers = set(re.findall(r"\b\d+\b", n_num_text))
        for call in calls:
            for k, v in call.get("arguments", {}).items():
                if isinstance(v, (int, float)) and v > 0:
                    str_v = str(int(v) if isinstance(v, float) and v.is_integer() else v)
                    if str_v in gold_numbers and str_v not in noisy_numbers:
                        return False

    # 3. Critical contact / recipient names check
    for call in calls:
        query = call.get("arguments", {}).get("query")
        if isinstance(query, str) and len(query.strip()) >= 2:
            q_norm = _nfc(query).lower()
            if q_norm in gold_norm and q_norm not in noisy_norm:
                return False

    return True


def make_record(item: dict, transcript: str, variant: str, catalog: dict,
                history_tools: bool = False, limit: int | None = 20,
                lowercase_user: bool = True, include_weekday: bool = True) -> dict:
    label = item["label"]
    calls = label["tool_calls"]
    results = label["tool_results"]
    if len(calls) != len(results):
        raise ValueError(f"tool calls/results length mismatch: {item['id']}")
    messages = _nfc(initial_messages(item, _nfc(transcript), catalog, history_tools=history_tools, limit=limit,
                                     lowercase_user=lowercase_user, include_weekday=include_weekday))
    loss_mask = [0] * len(messages)

    terminated_by_ask = False
    for call, result in zip(calls, results):
        call_name = call.get("name", "")
        call_args = call.get("arguments", {})
        if call_name == "sys.ask_missing_info":
            action = {"action": "ask_missing_info", "arguments": call_args}
            messages.append({"role": "assistant", "content": _json(action)})
            loss_mask.append(1)
            terminated_by_ask = True
            break
        else:
            action = {"action": "call_tool", "name": call_name, "arguments": call_args}
            messages.append({"role": "assistant", "content": _json(action)})
            loss_mask.append(1)
            messages.append({"role": "tool", "content": _json(result)})
            loss_mask.append(0)

    if not terminated_by_ask:
        messages.append({"role": "assistant", "content": _json({"action": "finish"})})
        loss_mask.append(1)

    return {"id": item["id"], "variant": variant,
            "messages": messages, "loss_mask": loss_mask}


def build_records(train: list[dict], dev: list[dict], catalog: dict,
                  oof: dict[str, list[str]] | None = None,
                  one_per_id: bool = False, noisy_fraction: float = 0.3,
                  seed: int = 42, history_tools: bool = False,
                  limit: int | None = 20, exclude_ids: set[str] | None = None,
                  lowercase_user: bool = True, include_weekday: bool = True) -> list[dict]:
    train_ids = [item["id"] for item in train]
    dev_ids = {item["id"] for item in dev}
    if len(train_ids) != len(set(train_ids)) or len(dev_ids) != len(dev):
        raise ValueError("duplicate sample IDs")
    if dev_ids.intersection(train_ids):
        raise ValueError("train/dev ID overlap")
    variants = oof or {}
    if set(variants) - set(train_ids):
        raise ValueError("OOF contains non-training IDs")
    if not 0 <= noisy_fraction <= 1:
        raise ValueError("noisy_fraction must be between 0 and 1")

    filtered_train = [it for it in train if not (exclude_ids and it["id"] in exclude_ids)]

    eligible = [item["id"] for item in filtered_train if any(
        _nfc(text) != _nfc(item["audio_text"]) for text in variants.get(item["id"], [])
    )]
    ranked = sorted(eligible, key=lambda sample_id: hashlib.sha256(
        f"{seed}:{sample_id}".encode()).hexdigest())
    noisy_ids = set(ranked[:round(len(filtered_train) * noisy_fraction)]) if one_per_id else set()
    records = []
    dropped_noisy_count = 0

    for item in filtered_train:
        gold = _nfc(item["audio_text"])
        calls = item.get("label", {}).get("tool_calls", [])
        if one_per_id and item["id"] in noisy_ids:
            noisy_cand = next((text for text in variants[item["id"]] if _nfc(text) != gold), None)
            if noisy_cand and is_noisy_transcript_safe(gold, noisy_cand, calls):
                records.append(make_record(item, noisy_cand, "oof_1", catalog, history_tools=history_tools,
                                           limit=limit, lowercase_user=lowercase_user, include_weekday=include_weekday))
                continue
            else:
                dropped_noisy_count += 1
                records.append(make_record(item, gold, "gold_fallback", catalog, history_tools=history_tools,
                                           limit=limit, lowercase_user=lowercase_user, include_weekday=include_weekday))
                continue

        records.append(make_record(item, gold, "gold", catalog, history_tools=history_tools,
                                   limit=limit, lowercase_user=lowercase_user, include_weekday=include_weekday))
        if one_per_id:
            continue
        for number, transcript in enumerate(variants.get(item["id"], []), 1):
            if _nfc(transcript) != gold:
                if is_noisy_transcript_safe(gold, transcript, calls):
                    records.append(make_record(item, transcript, f"oof_{number}", catalog, history_tools=history_tools,
                                               limit=limit, lowercase_user=lowercase_user, include_weekday=include_weekday))
                else:
                    dropped_noisy_count += 1

    if dropped_noisy_count > 0:
        print(f"Noisy transcript safety filter: fell back to gold for {dropped_noisy_count} noisy variants", file=sys.stderr)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/train_sub.jsonl")
    parser.add_argument("--dev", type=Path, default=ROOT / "data/val.jsonl")
    parser.add_argument("--catalog", type=Path,
                        default=ROOT / "data/train/train_tools_catalog.json")
    parser.add_argument("--oof", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/sft_train.jsonl")
    parser.add_argument("--one-per-id", action="store_true", help="One trajectory per ID for a faster first SFT run")
    parser.add_argument("--noisy-fraction", type=float, default=0.3, help="Fraction of IDs using OOF transcript with --one-per-id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-tools", action="store_true", help="Match provided-history-observation inference policy")
    parser.add_argument("--schema-limit", type=lambda x: None if x.lower() in ("none", "null", "all") or x == "-1" else int(x), default=20,
                        help="Max detailed tool specs in prompt (default: 20 for S0, 'none' for S1)")
    parser.add_argument("--exclude-ids", type=Path, default=None, help="Optional JSON file containing list of IDs to exclude")
    parser.add_argument("--no-lowercase-user", action="store_true", help="Disable lowercasing user transcripts (Slide 27)")
    parser.add_argument("--no-weekday", action="store_true", help="Disable weekday table in context (Slide 27)")
    args = parser.parse_args()
    train, dev = read_jsonl(args.train), read_jsonl(args.dev)
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    oof = load_oof(args.oof, {item["id"] for item in train},
                   {item["id"] for item in dev})
    exclude_set = None
    if args.exclude_ids and args.exclude_ids.exists():
        exclude_raw = json.loads(args.exclude_ids.read_text(encoding="utf-8"))
        exclude_set = set(exclude_raw if isinstance(exclude_raw, list) else exclude_raw.get("excluded_ids", []))
    records = build_records(train, dev, catalog, oof, args.one_per_id,
                            args.noisy_fraction, args.seed, history_tools=args.history_tools,
                            limit=args.schema_limit, exclude_ids=exclude_set,
                            lowercase_user=not args.no_lowercase_user,
                            include_weekday=not args.no_weekday)
    with args.output.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"SFT records={len(records)} samples={len(train)} output={args.output}")


if __name__ == "__main__":
    main()
