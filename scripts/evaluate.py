"""Evaluation script for LifeMate local validation."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.eval.scorer import evaluate_split


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank JSONL line")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate LifeMate predictions")
    parser.add_argument("--predictions", type=str, required=True, help="Path to predictions JSONL")
    parser.add_argument("--ground-truth", type=str, default="data/val.jsonl", help="Path to ground truth JSONL")
    parser.add_argument("--catalog", type=str, default=str(ROOT / "data/train/train_tools_catalog.json"), help="Tool catalog JSON for this split")
    parser.add_argument("--subset", action="store_true", help="Allow evaluating a subset of ground truth matching predictions")
    parser.add_argument("--output", type=str, help="Path to export metrics as JSON")
    args = parser.parse_args()

    pred_file = Path(args.predictions)
    gt_file = Path(args.ground_truth)

    try:
        predictions = read_jsonl(pred_file)
        ground_truth = read_jsonl(gt_file)
        if args.subset:
            pred_ids = {p["id"] for p in predictions if isinstance(p, dict) and "id" in p}
            ground_truth = [g for g in ground_truth if isinstance(g, dict) and g.get("id") in pred_ids]
        with Path(args.catalog).open("r", encoding="utf-8") as stream:
            catalog = json.load(stream)
        metrics = evaluate_split(predictions, ground_truth, catalog)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Evaluating {len(predictions)} predictions against {len(ground_truth)} ground truth samples...")

    print("\n" + "=" * 40)
    print("      LIFEMATE EVALUATION RESULTS      ")
    print("=" * 40)
    print(f"Total Samples     : {metrics['total_samples']}")
    print(f"State Accuracy    : {metrics['state_acc'] * 100:.2f}%")
    print(f"Tool Match Rate   : {metrics['tool_acc'] * 100:.2f}%")
    print(f"Tool-Call F1      : {metrics['tool_f1'] * 100:.2f}%")
    print(f"Mean Score        : {metrics['mean_score'] * 100:.2f}%")
    print("=" * 40 + "\n")

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as stream:
            json.dump(metrics, stream, indent=2, ensure_ascii=False)
        print(f"Metrics saved to {args.output}")


if __name__ == "__main__":
    main()
