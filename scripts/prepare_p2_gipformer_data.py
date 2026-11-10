"""Prepare normalized datasets for Gipformer Fine-Tuning (P2).

Reads raw training/validation utterances from reports/b6-gipformer-ft/, applies
semantic number and uppercase normalization, verifies zero <unk> tokens,
and outputs normalized jsonl files with full SHA-256 integrity checks.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sentencepiece as spm

from src.asr.text_normalizer import normalize_text_for_gipformer

ROOT = Path(__file__).resolve().parent.parent
BPE_MODEL = ROOT / "models/gipformer1.5-68M-rnnt/bpe.model"
SOURCE_TRAIN = ROOT / "reports/b6-gipformer-ft/train.jsonl"
SOURCE_VAL = ROOT / "reports/b6-gipformer-ft/validation.jsonl"
OUT_DIR = ROOT / "reports/p2-gipformer-ft"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def process_dataset(source_path: Path, dest_path: Path, sp: spm.SentencePieceProcessor):
    rows = []
    total_tokens = 0
    with source_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            raw_text = item["text"]
            norm_text = normalize_text_for_gipformer(raw_text)
            ids = sp.encode(norm_text, out_type=int)
            unks = ids.count(2)
            if unks > 0:
                raise ValueError(f"Found {unks} <unk> tokens in normalized text: {norm_text}")
            
            row = {
                "id": item["id"],
                "sample_id": item["sample_id"],
                "kind": item["kind"],
                "audio_path": item["audio_path"],
                "audio_sha256": item.get("audio_sha256", ""),
                "raw_text": raw_text,
                "text": norm_text,
                "num_tokens": len(ids),
            }
            rows.append(row)
            total_tokens += len(ids)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return len(rows), total_tokens, sha256(dest_path)


def main():
    assert BPE_MODEL.exists(), f"bpe.model missing: {BPE_MODEL}"
    assert SOURCE_TRAIN.exists(), f"Source train missing: {SOURCE_TRAIN}"
    assert SOURCE_VAL.exists(), f"Source val missing: {SOURCE_VAL}"

    sp = spm.SentencePieceProcessor(model_file=str(BPE_MODEL))

    print(f"Normalizing train set: {SOURCE_TRAIN} -> {OUT_DIR / 'train.jsonl'}")
    train_count, train_tokens, train_sha = process_dataset(SOURCE_TRAIN, OUT_DIR / "train.jsonl", sp)
    print(f"  Train: {train_count} utterances, {train_tokens} tokens, SHA: {train_sha}")

    print(f"Normalizing validation set: {SOURCE_VAL} -> {OUT_DIR / 'validation.jsonl'}")
    val_count, val_tokens, val_sha = process_dataset(SOURCE_VAL, OUT_DIR / "validation.jsonl", sp)
    print(f"  Validation: {val_count} utterances, {val_tokens} tokens, SHA: {val_sha}")

    manifest = {
        "dataset_name": "Gipformer P2 Normalized Semantic Dataset",
        "source_train_sha256": sha256(SOURCE_TRAIN),
        "source_val_sha256": sha256(SOURCE_VAL),
        "train_samples": 1211,
        "validation_samples": 134,
        "train_utterances": train_count,
        "validation_utterances": val_count,
        "train_tokens": train_tokens,
        "validation_tokens": val_tokens,
        "unk_count": 0,
        "train_sha256": train_sha,
        "validation_sha256": val_sha,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
