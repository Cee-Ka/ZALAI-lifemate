#!/usr/bin/env python3
"""Independent Downstream Diagnostic Runner for Gipformer ASR Transcripts with Agent-89.

Runs Qwen2.5-3B-Instruct + Agent-89 adapter against a verified immutable transcript cache.
Follows all LifeMate competition rules:
- Strictly single ToolEnv per sample
- 24.5s hard timeout guard
- Deterministic inference (seed=42, temp=0.0)
- Preserves prefix cache (reuse_prefix_cache=True) with clean begin/end sample lifecycle
- Uses TraceLogger and SampleTrace API for per-turn provenance
- Aborts immediately on fatal CUDA error
- Paired sample-level delta, wins/losses/ties, and bootstrap CI against Medium control
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent.baseline import run_agent
from src.agent.model import TransformersActionModel
from src.agent.trace import SampleTrace, TraceLogger
from src.eval.scorer import evaluate_sample, evaluate_split
from src.runtime import is_fatal_cuda_error


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key found: {key!r}")
        result[key] = value
    return result


def compute_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def extract_user_history_targets(item: dict[str, Any], max_recent: int = 3) -> list[int]:
    history = item.get("history") or []
    user_audio_indices = [
        i for i, turn in enumerate(history)
        if turn.get("role") == "user" and turn.get("audio")
    ]
    return user_audio_indices[-max_recent:]


def apply_history_transcripts(
    item: dict[str, Any],
    history_transcripts: dict[str, str],
    strip_gold: bool = True,
) -> dict[str, Any]:
    item_copy = dict(item)
    if strip_gold:
        item_copy.pop("audio_text", None)
    history = item.get("history") or []
    new_history = []
    for idx, turn in enumerate(history):
        t_copy = dict(turn)
        if strip_gold and t_copy.get("role") == "user" and t_copy.get("audio"):
            t_copy.pop("audio_text", None)
            if str(idx) in history_transcripts:
                t_copy["audio_text"] = history_transcripts[str(idx)]
        elif str(idx) in history_transcripts:
            t_copy["audio_text"] = history_transcripts[str(idx)]
        new_history.append(t_copy)
    item_copy["history"] = new_history
    return item_copy


def verify_cache(
    cache_path: Path,
    items: list[dict[str, Any]],
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    if not cache_path.is_file():
        raise FileNotFoundError(f"Cache file not found: {cache_path}")

    actual_sha = compute_sha256(cache_path)
    if expected_sha256 is not None:
        if actual_sha.lower() != expected_sha256.strip().lower():
            raise ValueError(
                f"Cache SHA256 mismatch for {cache_path}:\n"
                f"  Expected: {expected_sha256.lower()}\n"
                f"  Actual:   {actual_sha.lower()}"
            )

    with open(cache_path, encoding="utf-8") as f:
        cache_data = json.load(f, object_pairs_hook=_reject_duplicate_json_keys)

    samples = cache_data.get("samples")
    if not isinstance(samples, dict):
        raise ValueError("Cache missing 'samples' container dictionary")

    for it in items:
        sid = it.get("id")
        if not sid or sid not in samples:
            raise ValueError(f"Sample {sid!r} missing from cache {cache_path}")
        entry = samples[sid]
        if not isinstance(entry, dict):
            raise ValueError(f"Sample {sid!r} entry in cache is not a dictionary")

        final_tx = entry.get("final_transcript")
        if not isinstance(final_tx, str) or not final_tx.strip():
            raise ValueError(f"Sample {sid!r} has missing or empty final_transcript in {cache_path}")

        hist_map = entry.get("history_transcripts")
        if not isinstance(hist_map, dict):
            raise ValueError(f"Sample {sid!r} missing history_transcripts dict in {cache_path}")

        targets = extract_user_history_targets(it)
        for hidx in targets:
            h_key = str(hidx)
            if h_key not in hist_map:
                raise ValueError(f"Sample {sid!r} missing required history target {h_key} in {cache_path}")
            h_val = hist_map[h_key]
            if not isinstance(h_val, str) or not h_val.strip():
                raise ValueError(f"Sample {sid!r} has empty history transcript for turn {h_key} in {cache_path}")

    return cache_data


def compute_paired_metrics(
    candidate_predictions: list[dict[str, Any]],
    control_predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    catalog: dict[str, Any],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    gt_map = {g["id"]: g for g in ground_truth}
    cand_map = {p["id"]: p for p in candidate_predictions}
    ctrl_map = {p["id"]: p for p in control_predictions}

    matched_ctrl = [p for p in control_predictions if p["id"] in gt_map]
    matched_cand = [p for p in candidate_predictions if p["id"] in gt_map]

    cand_split = evaluate_split(matched_cand, ground_truth, catalog)
    ctrl_split = evaluate_split(matched_ctrl, ground_truth, catalog)

    sample_comparisons = []
    wins = 0
    losses = 0
    ties = 0

    cand_scores = []
    ctrl_scores = []
    deltas = []

    for sid, gt in gt_map.items():
        if sid not in cand_map or sid not in ctrl_map:
            raise ValueError(f"Sample {sid!r} missing from predictions")

        c_pred = cand_map[sid]
        r_pred = ctrl_map[sid]

        label = gt.get("label")
        if not isinstance(label, dict) or not isinstance(label.get("tool_calls"), list):
            raise ValueError(f"Ground truth sample {sid!r} is missing label.tool_calls")

        gt_calls = label["tool_calls"]
        gt_state_hash = label.get("state_hash", "")

        c_eval = evaluate_sample(
            c_pred.get("tool_calls", []),
            c_pred.get("state_hash", ""),
            gt_calls,
            gt_state_hash,
            catalog,
        )
        r_eval = evaluate_sample(
            r_pred.get("tool_calls", []),
            r_pred.get("state_hash", ""),
            gt_calls,
            gt_state_hash,
            catalog,
        )

        c_mean = c_eval["final_score"]
        r_mean = r_eval["final_score"]
        delta = c_mean - r_mean

        cand_scores.append(c_mean)
        ctrl_scores.append(r_mean)
        deltas.append(delta)

        if delta > 1e-6:
            wins += 1
            verdict = "win"
        elif delta < -1e-6:
            losses += 1
            verdict = "loss"
        else:
            ties += 1
            verdict = "tie"

        sample_comparisons.append({
            "id": sid,
            "candidate_mean": c_mean,
            "control_mean": r_mean,
            "delta": delta,
            "verdict": verdict,
            "candidate_state_match": c_eval["state_match"],
            "control_state_match": r_eval["state_match"],
            "candidate_tool_f1": c_eval["tool_f1"],
            "control_tool_f1": r_eval["tool_f1"],
            "candidate_tool_match": c_eval["tool_match"],
            "control_tool_match": r_eval["tool_match"],
        })

    # Paired bootstrap CI for mean delta
    rng = random.Random(seed)
    boot_means = []
    n = len(deltas)
    for _ in range(n_bootstrap):
        sample_deltas = [deltas[rng.randint(0, n - 1)] for _ in range(n)]
        boot_means.append(sum(sample_deltas) / n)
    boot_means.sort()
    ci_lower = boot_means[int(n_bootstrap * 0.025)]
    ci_upper = boot_means[int(n_bootstrap * 0.975)]

    return {
        "candidate": cand_split,
        "control": ctrl_split,
        "mean_delta": sum(deltas) / max(1, len(deltas)),
        "ci_95": [ci_lower, ci_upper],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "total_samples": len(deltas),
        "per_sample": sample_comparisons,
    }


def run_downstream_eval(
    split: str,
    input_file: Path,
    cache_path: Path,
    output_dir: Path,
    agent_model_path: Path,
    agent_adapter_path: Path,
    agent_quantization: str = "nf4",
    history_tools: bool = True,
    expected_cache_sha256: str | None = None,
    control_predictions_path: Path | None = None,
    max_samples: int | None = None,
    lowercase_user: bool = False,
) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    random.seed(42)

    import numpy as np
    import torch

    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    with open(input_file, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    # 1. Strict pre-flight cache validation BEFORE output mutation
    initial_cache_sha = compute_sha256(cache_path)
    cache_data = verify_cache(cache_path, items, expected_sha256=expected_cache_sha256)
    cached_samples = cache_data["samples"]
    print(f"Verified {len(cached_samples)} cached samples from {cache_path} (SHA: {initial_cache_sha})", flush=True)

    if max_samples is not None:
        items = items[:max_samples]
        print(f"Subsetting to first {max_samples} samples as requested", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    trace_path = output_dir / "trace.jsonl"
    run_meta_path = output_dir / "predictions.run_meta.json"

    split_dir = ROOT / "data" / split
    sys.path.insert(0, str(split_dir))
    from zaic_tools import ToolEnv

    catalog = json.loads((split_dir / f"{split}_tools_catalog.json").read_text(encoding="utf-8"))

    print(f"Loading Agent model from {agent_model_path} with adapter {agent_adapter_path}...", flush=True)
    model = TransformersActionModel(
        model_path=str(agent_model_path),
        adapter_path=str(agent_adapter_path),
        merge_adapter=(agent_quantization == "none"),
        reuse_prefix_cache=True,
        agent_quantization=agent_quantization,
    )
    observed_runtime = model.get_runtime_info()
    print("Observed runtime:", observed_runtime, flush=True)

    run_id = f"gipformer_downstream_{int(time.time())}_{random.randint(1000, 9999)}"
    trace_logger = TraceLogger(trace_path)

    predictions = []
    fatal_cuda_exc = None

    print(f"--- Running Agent inference on {len(items)} samples (history_tools={history_tools}, reuse_prefix_cache=True) ---", flush=True)
    with open(predictions_path, "w", encoding="utf-8") as fout:
        for idx, item in enumerate(items, 1):
            sid = item["id"]
            t_start = time.monotonic()
            deadline = t_start + 24.0

            def alarm_handler(signum, frame):
                raise TimeoutError("Sample exceeded 24.5 seconds")

            old_handler = signal.signal(signal.SIGALRM, alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, 24.5)

            c_entry = cached_samples[sid]
            final_tx = c_entry["final_transcript"]
            hist_map = c_entry.get("history_transcripts", {})
            item_grounded = apply_history_transcripts(item, hist_map, strip_gold=True)

            sample_trace = SampleTrace(
                run_id=run_id,
                sample_id=sid,
                transcript_source="cache",
                history_source="cache",
                cache_hit=True,
            )

            env = None
            calls = []
            state_hash = ""
            try:
                env = ToolEnv(split, sid, root=ROOT / "data")
                if time.monotonic() >= deadline:
                    calls, state_hash = env.get_tool_calls(), env.get_state_hash()
                    sample_trace.final_stop_reason = "timeout"
                else:
                    calls, state_hash = run_agent(
                        item_grounded,
                        final_tx,
                        catalog,
                        env,
                        model,
                        deadline,
                        sample_trace=sample_trace,
                        history_tools=history_tools,
                        lowercase_user=lowercase_user,
                    )
            except Exception as exc:
                signal.setitimer(signal.ITIMER_REAL, 0)
                print(f"{sid}: {type(exc).__name__}: {exc}", file=sys.stderr)
                if is_fatal_cuda_error(exc):
                    fatal_cuda_exc = exc
                if env is not None:
                    calls, state_hash = env.get_tool_calls(), env.get_state_hash()
                sample_trace.final_stop_reason = (
                    "fatal_cuda_error" if fatal_cuda_exc else
                    "timeout" if isinstance(exc, TimeoutError) else "exception"
                )
                sample_trace.error = f"{type(exc).__name__}: {exc}"
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old_handler)
                # Lifecycle cleanup: clear per-sample prefix cache
                if hasattr(model, "end_sample"):
                    model.end_sample()

            elapsed_ms = (time.monotonic() - t_start) * 1000.0
            sample_trace.tool_calls = calls
            sample_trace.state_hash = state_hash
            asr_f_ms = c_entry.get("asr_final_ms", 0.0)
            asr_h_ms = c_entry.get("asr_history_ms", 0.0)
            sample_trace.timings.update({
                "asr_final_ms": asr_f_ms,
                "asr_history_ms": asr_h_ms,
                "stage2_ms": elapsed_ms,
                "total_sample_ms": elapsed_ms,
                "e2e_estimated_ms": elapsed_ms + asr_f_ms + asr_h_ms,
            })
            trace_logger.log_sample(sample_trace)

            pred_rec = {"id": sid, "tool_calls": calls, "state_hash": state_hash}
            predictions.append(pred_rec)
            fout.write(json.dumps(pred_rec, ensure_ascii=False) + "\n")
            fout.flush()

            if idx % 25 == 0 or idx == len(items):
                print(f"[{idx}/{len(items)}] {sid} ({elapsed_ms/1000.0:.2f}s, reason: {sample_trace.final_stop_reason})", flush=True)

            if fatal_cuda_exc is not None:
                trace_logger.close()
                raise fatal_cuda_exc

    trace_logger.close()

    # Verify cache immutability after run
    final_cache_sha = compute_sha256(cache_path)
    if final_cache_sha.lower() != initial_cache_sha.lower():
        raise RuntimeError(
            f"FATAL: Cache mutated during inference!\n"
            f"  Before: {initial_cache_sha}\n"
            f"  After:  {final_cache_sha}"
        )

    # Evaluate against ground truth
    metrics = evaluate_split(predictions, items, catalog)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write run meta
    adapter_file = Path(agent_adapter_path) / "adapter_model.safetensors"
    run_meta = {
        "cache_path": str(cache_path),
        "cache_sha256": final_cache_sha,
        "agent_model": str(agent_model_path),
        "agent_adapter": str(agent_adapter_path),
        "agent_adapter_sha256": compute_sha256(adapter_file) if adapter_file.is_file() else None,
        "agent_quantization": agent_quantization,
        "history_tools": history_tools,
        "lowercase_user": lowercase_user,
        "reuse_prefix_cache": True,
        "observed_runtime": observed_runtime,
        "metrics": metrics,
    }
    run_meta_path.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Paired metrics vs control predictions
    paired_result = None
    if control_predictions_path and control_predictions_path.is_file():
        with open(control_predictions_path, encoding="utf-8") as f:
            control_preds = [json.loads(line) for line in f if line.strip()]
        paired_result = compute_paired_metrics(
            candidate_predictions=predictions,
            control_predictions=control_preds,
            ground_truth=items,
            catalog=catalog,
        )
        paired_path = output_dir / "paired.json"
        paired_path.write_text(json.dumps(paired_result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Paired metrics written to: {paired_path}", flush=True)

    return {"metrics": metrics, "paired": paired_result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Path to transcript cache JSON")
    parser.add_argument("--expected-cache-sha256", type=str, default=None)
    parser.add_argument("--input-file", type=Path, default=ROOT / "data/val.jsonl")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--agent-model", type=Path, default=ROOT / "models/qwen2.5-3b-instruct")
    parser.add_argument(
        "--agent-adapter",
        type=Path,
        default=ROOT / "reports/goal-40-45/jobs/lifemate-goal-train-c18b9aa9-2/local-screen/adapter",
    )
    parser.add_argument("--agent-quantization", default="nf4", choices=["auto", "none", "nf4"])
    parser.add_argument("--history-tools", action="store_true", default=True)
    parser.add_argument("--lowercase-user", action="store_true", default=False, help="NFC + lowercase user transcript (Slide 27)")
    parser.add_argument("--control-predictions", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of samples for testing/smoke runs")
    parser.add_argument("--dry-run-verify-cache", action="store_true")
    args = parser.parse_args()

    with open(args.input_file, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    if args.dry_run_verify_cache:
        print(f"Verifying cache: {args.cache} against {len(items)} samples...")
        verify_cache(args.cache, items, expected_sha256=args.expected_cache_sha256)
        print("Cache verification SUCCESS: 100% sample coverage and valid history targets.")
        return

    if not args.output_dir:
        parser.error("--output-dir is required when not in dry-run mode")

    run_downstream_eval(
        split=args.split,
        input_file=args.input_file,
        cache_path=args.cache,
        output_dir=args.output_dir,
        agent_model_path=args.agent_model,
        agent_adapter_path=args.agent_adapter,
        agent_quantization=args.agent_quantization,
        history_tools=args.history_tools,
        expected_cache_sha256=args.expected_cache_sha256,
        control_predictions_path=args.control_predictions,
        max_samples=args.max_samples,
        lowercase_user=args.lowercase_user,
    )


if __name__ == "__main__":
    main()
