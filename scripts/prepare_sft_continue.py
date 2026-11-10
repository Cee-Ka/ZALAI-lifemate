"""Rebuild an existing train-only trajectory selection under a checked prompt policy."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_sft_dataset import make_record, read_jsonl
from src.training.encoding import encode_record


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source, train, dev, catalog_path, tokenizer_path, output, history_tools=False):
    from transformers import AutoTokenizer
    import numpy as np

    raw_train, raw_dev, existing = read_jsonl(train), read_jsonl(dev), read_jsonl(source)
    train_map = {row["id"]: row for row in raw_train}
    dev_ids = {row["id"] for row in raw_dev}
    if len(train_map) != len(raw_train) or len(dev_ids) != len(raw_dev):
        raise ValueError("Duplicate train/dev IDs")
    if set(train_map) & dev_ids:
        raise ValueError("Train/dev ID overlap")
    if not existing or any(row["id"] not in train_map or row["id"] in dev_ids for row in existing):
        raise ValueError("Training source must contain only non-dev training IDs")
    catalog = json.loads(Path(catalog_path).read_text())
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / "sft.jsonl", output / "encoded.jsonl"]
    if any(path.exists() for path in paths):
        raise FileExistsError("Choose a fresh prepared-data directory")
    lengths, target_tokens, rebuilt = [], 0, []
    with paths[0].open("w", encoding="utf-8") as sft, paths[1].open("w", encoding="utf-8") as tokens:
        for old in existing:
            first = old["loss_mask"].index(1)
            previous = old["messages"][first-1]
            if previous["role"] != "user":
                raise ValueError("Existing trajectory has no final user message before its target")
            row = make_record(train_map[old["id"]], previous["content"], old.get("variant", "unknown"),
                              catalog, history_tools=history_tools)
            # Prompts may change; target action JSON must not be relabeled.
            old_targets = [m["content"] for m, mask in zip(old["messages"], old["loss_mask"]) if mask]
            new_targets = [m["content"] for m, mask in zip(row["messages"], row["loss_mask"]) if mask]
            if [json.loads(x) for x in old_targets] != [json.loads(x) for x in new_targets]:
                raise ValueError("Rebuilding changed target actions")
            enc = encode_record(row, tokenizer, max_length=8192)
            sft.write(json.dumps(row, ensure_ascii=False) + "\n")
            tokens.write(json.dumps(enc, ensure_ascii=False, separators=(",", ":")) + "\n")
            lengths.append(len(enc["input_ids"]))
            target_tokens += sum(value != -100 for value in enc["labels"])
            rebuilt.append(row)
    manifest = {"format": 1, "records": len(existing), "unique_train_ids": len({r['id'] for r in rebuilt}),
                "dev_overlap": 0, "history_tools": history_tools,
                "variants": dict(Counter(r['variant'] for r in rebuilt)),
                "input_tokens": sum(lengths), "supervised_tokens": target_tokens,
                "length_percentiles": {str(q): float(np.percentile(lengths, q)) for q in [0,50,90,95,99,100]},
                "source_sha256": {str(p): sha(p) for p in [source,train,dev,catalog_path]},
                "output_sha256": {p.name: sha(p) for p in paths},
                "chat_template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
                "train_ids": sorted(train_map), "dev_ids": sorted(dev_ids)}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('train_ids','dev_ids')}, ensure_ascii=False, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/sft_train_fast.jsonl")
    parser.add_argument("--train", type=Path, default=ROOT / "data/train_sub.jsonl")
    parser.add_argument("--dev", type=Path, default=ROOT / "data/val.jsonl")
    parser.add_argument("--catalog", type=Path, default=ROOT / "data/train/train_tools_catalog.json")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "models/qwen2.5-3b-instruct")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-tools", action="store_true")
    args = parser.parse_args()
    prepare(args.source,args.train,args.dev,args.catalog,args.tokenizer,args.output,args.history_tools)


if __name__ == "__main__":
    main()
