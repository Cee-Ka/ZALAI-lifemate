"""Produce a one-record probe, using the actual local model tokenizer."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.training.encoding import encode_record
from src.agent.baseline import QWEN3_CHAT_TEMPLATE
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument('--model-path', required=True)
p.add_argument('--train-jsonl', default='data/sft_train_track1_gold.jsonl')
p.add_argument('--output', default='runs/longest.jsonl')
args = p.parse_args()
tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
tok.chat_template = QWEN3_CHAT_TEMPLATE
lengths = []
rows = []
for n, line in enumerate(Path(args.train_jsonl).read_text(encoding='utf-8').splitlines(), 1):
    if not line.strip():
        continue
    row = json.loads(line)
    encoded = encode_record(row, tok, max_length=16384)
    if encoded is None:
        raise RuntimeError(f'No supervised target at line {n}')
    lengths.append(len(encoded['input_ids']))
    rows.append(row)
if not rows:
    raise RuntimeError('Dataset empty')
idx = max(range(len(rows)), key=lambda i: lengths[i])
out = Path(args.output)
if out.exists():
    raise FileExistsError(out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows[idx], ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps({'rows': len(rows), 'p95_tokens': sorted(lengths)[int(.95*(len(lengths)-1))], 'max_tokens': lengths[idx], 'longest_id': rows[idx].get('id'), 'output': str(out)}, ensure_ascii=False))
