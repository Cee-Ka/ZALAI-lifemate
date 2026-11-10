"""Offline analysis of agent traces and per-sample metric exports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.scorer import evaluate_sample, _catalog_tools
from src.agent.baseline import _tool_specs, _allowed, _tool_map


def analyze_run(predictions_path: Path, trace_path: Path, gt_path: Path,
                catalog_path: Path, output_csv: Path, output_summary: Path) -> dict[str, Any]:
    preds = {json.loads(line)["id"]: json.loads(line) for line in predictions_path.open(encoding="utf-8")}
    traces = {json.loads(line)["sample_id"]: json.loads(line) for line in trace_path.open(encoding="utf-8")}
    gts = [json.loads(line) for line in gt_path.open(encoding="utf-8")]
    catalog = json.load(catalog_path.open(encoding="utf-8"))
    tools = _catalog_tools(catalog)
    tool_map = _tool_map(catalog)

    records = []
    stop_reason_counts = Counter()
    clarif_origin_counts = Counter()

    for item in gts:
        sid = item["id"]
        pred = preds.get(sid, {"tool_calls": [], "state_hash": ""})
        trace = traces.get(sid, {})
        label = item.get("label", {})

        p_calls = pred.get("tool_calls", [])
        p_hash = pred.get("state_hash", "")
        g_calls = label.get("tool_calls", [])
        g_hash = label.get("state_hash", "")

        eval_res = evaluate_sample(p_calls, p_hash, g_calls, g_hash, tools)

        final_stop = trace.get("final_stop_reason", "unknown")
        clarif_origin = trace.get("final_clarification_origin") or ""
        stop_reason_counts[final_stop] += 1
        if clarif_origin:
            clarif_origin_counts[clarif_origin] += 1

        p_reads = sum(1 for c in p_calls if tool_map.get(c.get("name"), {}).get("kind") == "read")
        p_writes = sum(1 for c in p_calls if tool_map.get(c.get("name"), {}).get("kind") == "write")
        g_reads = sum(1 for c in g_calls if tool_map.get(c.get("name"), {}).get("kind") == "read")
        g_writes = sum(1 for c in g_calls if tool_map.get(c.get("name"), {}).get("kind") == "write")

        # Offline schema coverage analysis
        transcript = trace.get("transcript") or item.get("audio_text", "")
        detailed_specs = _tool_specs(item, catalog, transcript)
        detailed_names = {t["name"] for t in detailed_specs}
        allowed = _allowed(item)
        other_names = sorted(allowed - detailed_names)

        g_tool_names = [c.get("name") for c in g_calls]
        gold_in_detailed = sum(1 for name in g_tool_names if name in detailed_names)
        gold_in_other = sum(1 for name in g_tool_names if name in other_names)
        gold_missing_from_prompt = sum(1 for name in g_tool_names if name not in allowed)

        timings = trace.get("timings", {})
        total_ms = timings.get("total_sample_ms", 0.0)
        repaired_turns = sum(1 for t in trace.get("turns", []) if t.get("repaired"))

        record = {
            "id": sid,
            "state_match": eval_res["state_match"],
            "tool_match": eval_res["tool_match"],
            "tool_f1": round(eval_res["tool_f1"], 4),
            "final_score": round(eval_res["final_score"], 4),
            "stop_reason": final_stop,
            "clarification_origin": clarif_origin,
            "num_pred_calls": len(p_calls),
            "num_gold_calls": len(g_calls),
            "pred_reads": p_reads,
            "pred_writes": p_writes,
            "gold_reads": g_reads,
            "gold_writes": g_writes,
            "gold_in_detailed_schemas": gold_in_detailed,
            "gold_in_other_tools": gold_in_other,
            "gold_uninstalled": gold_missing_from_prompt,
            "turns_count": len(trace.get("turns", [])),
            "repaired_turns": repaired_turns,
            "asr_final_ms": round(timings.get("asr_final_ms", 0.0), 1),
            "asr_history_ms": round(timings.get("asr_history_ms", 0.0), 1),
            "agent_ms": round(timings.get("agent_ms", 0.0), 1),
            "guard_ms": round(timings.get("guard_ms", 0.0), 1),
            "tool_ms": round(timings.get("tool_ms", 0.0), 1),
            "finalize_ms": round(timings.get("finalize_ms", 0.0), 1),
            "total_sample_ms": round(total_ms, 1),
        }
        records.append(record)

    # Write CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    total_samples = len(records)
    perfect_samples = sum(1 for r in records if r["final_score"] == 1.0)
    non_max_samples = total_samples - perfect_samples
    state_matches = sum(1 for r in records if r["state_match"])

    # Overlapping symptom analysis for non-max samples
    fewer_calls = [r["id"] for r in records if r["final_score"] < 1.0 and r["num_pred_calls"] < r["num_gold_calls"]]
    more_calls = [r["id"] for r in records if r["final_score"] < 1.0 and r["num_pred_calls"] > r["num_gold_calls"]]
    ends_with_ask = [r["id"] for r in records if r["final_score"] < 1.0 and r["stop_reason"] in {"model_ask", "guard_ask"}]

    summary = {
        "total_samples": total_samples,
        "state_acc": state_matches / total_samples,
        "tool_acc": perfect_samples / total_samples,
        "tool_f1": sum(r["tool_f1"] for r in records) / total_samples,
        "mean_score": sum(r["final_score"] for r in records) / total_samples,
        "stop_reasons": dict(stop_reason_counts),
        "clarification_origins": dict(clarif_origin_counts),
        "symptoms_non_max": {
            "fewer_calls_than_gold": len(fewer_calls),
            "more_calls_than_gold": len(more_calls),
            "ends_with_ask": len(ends_with_ask),
        },
    }

    with output_summary.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Analyze agent traces")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--ground-truth", default="data/val.jsonl")
    parser.add_argument("--catalog", default="data/train/train_tools_catalog.json")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-summary", required=True)
    args = parser.parse_args()

    analyze_run(
        predictions_path=Path(args.predictions),
        trace_path=Path(args.trace),
        gt_path=Path(args.ground_truth),
        catalog_path=Path(args.catalog),
        output_csv=Path(args.output_csv),
        output_summary=Path(args.output_summary),
    )


if __name__ == "__main__":
    main()
