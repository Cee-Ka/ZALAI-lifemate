#!/usr/bin/env python3
"""Benchmark Gipformer 1.5 ONNX (FP32 & INT8) on LifeMate validation dataset.

Operates strictly on CPU with explicit thread limit (num_threads=2) and greedy search.
Generates isolated FP32 and INT8 caches, computes WER/CER against Medium control cache,
measures latency, RTF, RSS memory, and writes manifests for Codex audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.asr.gipformer import GipformerASR

PROBE_5_IDS = ["train_0006", "train_0069", "train_0070", "train_0097", "train_0100"]


def compute_sha256(file_path: Path | str) -> str:
    path = Path(file_path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return unicodedata.normalize("NFC", text).strip().casefold()


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = curr
    return prev[-1]


def compute_wer_cer(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    w_err, w_ref = 0, 0
    c_err, c_ref = 0, 0
    per_item = []

    for ref_str, hyp_str in pairs:
        r_norm = normalize_text(ref_str)
        h_norm = normalize_text(hyp_str)
        r_words = r_norm.split()
        h_words = h_norm.split()

        we = edit_distance(r_words, h_words)
        ce = edit_distance(list(r_norm), list(h_norm))
        wr = len(r_words)
        cr = len(r_norm)

        w_err += we
        w_ref += wr
        c_err += ce
        c_ref += cr

        per_item.append({
            "ref_raw": ref_str,
            "hyp_raw": hyp_str,
            "ref_norm": r_norm,
            "hyp_norm": h_norm,
            "item_wer": we / wr if wr > 0 else 0.0,
            "item_cer": ce / cr if cr > 0 else 0.0,
            "word_errors": we,
            "ref_words": wr,
            "char_errors": ce,
            "ref_chars": cr,
        })

    return {
        "wer": w_err / max(1, w_ref),
        "cer": c_err / max(1, c_ref),
        "word_errors": w_err,
        "word_ref": w_ref,
        "char_errors": c_err,
        "char_ref": c_ref,
        "utterances": len(pairs),
        "items": per_item,
    }


def extract_user_history_targets(item: dict[str, Any], max_recent: int = 3) -> list[int]:
    history = item.get("history") or []
    user_audio_indices = [
        i for i, turn in enumerate(history)
        if turn.get("role") == "user" and turn.get("audio")
    ]
    return user_audio_indices[-max_recent:]


def run_probe_5(
    model_dir: Path,
    val_items: list[dict[str, Any]],
    output_dir: Path,
    num_threads: int = 2,
) -> dict[str, Any]:
    print("\n--- Running P0 Probe on 5 Fixed Dev IDs ---", flush=True)
    probe_dict = {it["id"]: it for it in val_items if it["id"] in PROBE_5_IDS}

    probe_results = {
        "sample_ids": PROBE_5_IDS,
        "num_threads": num_threads,
        "models": {},
    }

    for quant in ["fp32", "int8"]:
        print(f"Testing {quant.upper()} on 5 probe samples...", flush=True)
        t_init_start = time.monotonic()
        asr = GipformerASR(
            model_dir=model_dir,
            quantize=quant,
            num_threads=num_threads,
            decoding_method="greedy_search",
        )
        asr.load()
        init_time = time.monotonic() - t_init_start

        samples_data = []
        latencies = []
        durations = []

        for sid in PROBE_5_IDS:
            item = probe_dict[sid]
            final_audio_path = ROOT / "data/train" / item["audio"]
            res_final = asr.transcribe_audio_data(
                *asr.preprocess_audio(
                    *__import__("soundfile").read(str(final_audio_path), dtype="float32", always_2d=False)
                )
            )
            latencies.append(res_final.latency_s)
            durations.append(res_final.audio_duration_s)

            hist_targets = extract_user_history_targets(item)
            hist_res = {}
            for hidx in hist_targets:
                h_audio_path = ROOT / "data/train" / item["history"][hidx]["audio"]
                h_out = asr.transcribe_audio_data(
                    *asr.preprocess_audio(
                        *__import__("soundfile").read(str(h_audio_path), dtype="float32", always_2d=False)
                    )
                )
                latencies.append(h_out.latency_s)
                durations.append(h_out.audio_duration_s)
                hist_res[str(hidx)] = {
                    "gold": item["history"][hidx].get("audio_text"),
                    "pred": h_out.text,
                    "latency_s": h_out.latency_s,
                    "duration_s": h_out.audio_duration_s,
                }

            samples_data.append({
                "id": sid,
                "gold_final": item.get("audio_text"),
                "pred_final": res_final.text,
                "final_latency_s": res_final.latency_s,
                "final_duration_s": res_final.audio_duration_s,
                "history": hist_res,
                "nonempty": bool(res_final.text.strip()),
            })

        total_audio_time = sum(durations)
        total_proc_time = sum(latencies)
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        probe_results["models"][quant] = {
            "init_time_s": init_time,
            "total_audio_s": total_audio_time,
            "total_proc_s": total_proc_time,
            "rtf": total_proc_time / max(1e-6, total_audio_time),
            "peak_rss_mb": peak_rss_mb,
            "all_nonempty": all(s["nonempty"] for s in samples_data),
            "samples": samples_data,
        }

    output_path = output_dir / "preflight.json"
    output_path.write_text(json.dumps(probe_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Preflight results written to: {output_path}", flush=True)
    return probe_results


def run_full_benchmark(
    model_dir: Path,
    val_items: list[dict[str, Any]],
    medium_control_path: Path,
    output_dir: Path,
    num_threads: int = 2,
) -> dict[str, Any]:
    print("\n--- Running P1 Full 200 Dev Benchmark (FP32 & INT8) ---", flush=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # Load Medium Control Cache for reference comparison
    print(f"Loading Medium control cache from: {medium_control_path}", flush=True)
    with open(medium_control_path, encoding="utf-8") as f:
        medium_data = json.load(f)
    medium_samples = medium_data["samples"]

    # Verify input items
    assert len(val_items) == 200, f"Expected 200 val items, got {len(val_items)}"

    caches = {}
    metrics = {}
    per_audio_times = {}

    import soundfile as sf

    for quant in ["fp32", "int8"]:
        print(f"\nProcessing Gipformer 1.5 {quant.upper()} on 200 dev samples...", flush=True)
        t_init_0 = time.monotonic()
        asr = GipformerASR(
            model_dir=model_dir,
            quantize=quant,
            num_threads=num_threads,
            decoding_method="greedy_search",
        )
        asr.load()
        init_time = time.monotonic() - t_init_0

        cache_samples = {}
        raw_transcripts = []
        final_pairs = []
        hist_pairs = []
        timing_records = []

        total_audio_duration = 0.0
        total_latency = 0.0

        for idx, item in enumerate(val_items):
            sid = item["id"]
            final_audio_path = ROOT / "data/train" / item["audio"]
            audio_sha = compute_sha256(final_audio_path)

            # Transcribe final audio
            final_samples, final_sr = sf.read(str(final_audio_path), dtype="float32", always_2d=False)
            res_final = asr.transcribe_audio_data(final_samples, final_sr)

            total_audio_duration += res_final.audio_duration_s
            total_latency += res_final.latency_s
            timing_records.append({
                "id": sid,
                "type": "final",
                "audio": item["audio"],
                "duration_s": res_final.audio_duration_s,
                "latency_s": res_final.latency_s,
                "rtf": res_final.latency_s / max(1e-6, res_final.audio_duration_s),
            })

            final_pairs.append((item["audio_text"], res_final.text))
            raw_transcripts.append({
                "id": sid,
                "type": "final",
                "gold": item["audio_text"],
                "pred": res_final.text,
            })

            # Transcribe history audios
            hist_targets = extract_user_history_targets(item)
            hist_map = {}
            hist_latency = 0.0

            for hidx in hist_targets:
                h_turn = item["history"][hidx]
                h_audio_path = ROOT / "data/train" / h_turn["audio"]
                h_samples, h_sr = sf.read(str(h_audio_path), dtype="float32", always_2d=False)
                res_hist = asr.transcribe_audio_data(h_samples, h_sr)

                total_audio_duration += res_hist.audio_duration_s
                total_latency += res_hist.latency_s
                hist_latency += res_hist.latency_s

                timing_records.append({
                    "id": sid,
                    "type": f"history_{hidx}",
                    "audio": h_turn["audio"],
                    "duration_s": res_hist.audio_duration_s,
                    "latency_s": res_hist.latency_s,
                    "rtf": res_hist.latency_s / max(1e-6, res_hist.audio_duration_s),
                })

                hist_map[str(hidx)] = res_hist.text
                if h_turn.get("audio_text"):
                    hist_pairs.append((h_turn["audio_text"], res_hist.text))
                raw_transcripts.append({
                    "id": sid,
                    "type": f"history_{hidx}",
                    "gold": h_turn.get("audio_text"),
                    "pred": res_hist.text,
                })

            cache_samples[sid] = {
                "final_transcript": res_final.text,
                "history_transcripts": hist_map,
                "audio_sha256": audio_sha,
                "asr_final_ms": res_final.latency_s * 1000.0,
                "asr_history_ms": hist_latency * 1000.0,
            }

            if (idx + 1) % 50 == 0 or (idx + 1) == len(val_items):
                print(f"[{quant.upper()}] Processed {idx + 1}/200 samples", flush=True)

        encoder_file = model_dir / ("encoder.onnx" if quant == "fp32" else "encoder.int8.onnx")
        cache_manifest = {
            "meta": {
                "version": "2.1",
                "asr_model": "models/gipformer1.5-68M-rnnt",
                "asr_adapter": None,
                "asr_weights_sha256": compute_sha256(encoder_file),
                "architecture": "ZipformerRnntModel",
                "backend": "sherpa-onnx",
                "precision": quant,
                "decoding_method": "greedy_search",
                "num_threads": num_threads,
                "history_policy": "recent_3_user_audio",
                "merge_adapters": False,
            },
            "samples": cache_samples,
        }

        cache_file = output_dir / f"{quant}-cache.json"
        cache_file.write_text(json.dumps(cache_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        caches[quant] = {
            "path": str(cache_file),
            "sha256": compute_sha256(cache_file),
        }

        # Write raw transcripts jsonl
        raw_tx_path = output_dir / f"raw_transcripts_{quant}.jsonl"
        with open(raw_tx_path, "w", encoding="utf-8") as f:
            for r in raw_transcripts:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Compute WER/CER
        m_final = compute_wer_cer(final_pairs)
        m_hist = compute_wer_cer(hist_pairs)
        m_overall = compute_wer_cer(final_pairs + hist_pairs)

        lat_values = [r["latency_s"] for r in timing_records]
        lat_values.sort()
        p50 = lat_values[len(lat_values) // 2]
        p95 = lat_values[int(len(lat_values) * 0.95)]
        max_lat = max(lat_values)

        metrics[quant] = {
            "wer_final": m_final["wer"],
            "cer_final": m_final["cer"],
            "wer_history": m_hist["wer"],
            "cer_history": m_hist["cer"],
            "wer_overall": m_overall["wer"],
            "cer_overall": m_overall["cer"],
            "total_audio_s": total_audio_duration,
            "total_latency_s": total_latency,
            "rtf": total_latency / max(1e-6, total_audio_duration),
            "init_time_s": init_time,
            "latency_p50_s": p50,
            "latency_p95_s": p95,
            "latency_max_s": max_lat,
            "num_utterances": len(timing_records),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "items_final": m_final["items"],
            "items_history": m_hist["items"],
        }
        per_audio_times[quant] = timing_records

    # Compute Medium Control metrics for exact side-by-side comparison
    med_final_pairs = []
    med_hist_pairs = []
    for item in val_items:
        sid = item["id"]
        med_entry = medium_samples[sid]
        med_final_pairs.append((item["audio_text"], med_entry["final_transcript"]))
        for hidx_str, hyp in med_entry.get("history_transcripts", {}).items():
            ref = item["history"][int(hidx_str)].get("audio_text")
            if ref:
                med_hist_pairs.append((ref, hyp))

    med_final = compute_wer_cer(med_final_pairs)
    med_hist = compute_wer_cer(med_hist_pairs)
    med_overall = compute_wer_cer(med_final_pairs + med_hist_pairs)

    med_metrics = {
        "wer_final": med_final["wer"],
        "cer_final": med_final["cer"],
        "wer_history": med_hist["wer"],
        "cer_history": med_hist["cer"],
        "wer_overall": med_overall["wer"],
        "cer_overall": med_overall["cer"],
        "num_utterances": len(med_final_pairs) + len(med_hist_pairs),
        "source_cache_sha256": compute_sha256(medium_control_path),
    }

    # Find top 10 entity/number divergence examples vs gold
    divergences = []
    for f_fp32, f_int8, f_med, item in zip(
        metrics["fp32"]["items_final"],
        metrics["int8"]["items_final"],
        med_final["items"],
        val_items,
    ):
        gold = f_fp32["ref_raw"]
        pred_fp32 = f_fp32["hyp_raw"]
        pred_int8 = f_int8["hyp_raw"]
        pred_med = f_med["hyp_raw"]

        # Check if contains numbers, entity names, or prices
        if any(w in gold.lower() for w in ["sjc", "sms", "triệu", "nghìn", "zalo", "giờ", "đèn", "ví"]):
            divergences.append({
                "id": item["id"],
                "gold": gold,
                "gipformer_fp32": pred_fp32,
                "gipformer_int8": pred_int8,
                "medium_control": pred_med,
                "wer_fp32": f_fp32["item_wer"],
                "wer_int8": f_int8["item_wer"],
                "wer_med": f_med["item_wer"],
            })
            if len(divergences) >= 10:
                break

    # Strip large per-item arrays from summary metrics before writing json
    summary_metrics = {
        "dataset": {
            "val_path": "data/val.jsonl",
            "val_sha256": compute_sha256(ROOT / "data/val.jsonl"),
            "num_samples": 200,
            "num_history_entries": 280,
            "total_utterances": 480,
        },
        "medium_control": med_metrics,
        "gipformer_fp32": {k: v for k, v in metrics["fp32"].items() if not k.startswith("items_")},
        "gipformer_int8": {k: v for k, v in metrics["int8"].items() if not k.startswith("items_")},
        "caches": caches,
        "sample_divergences_top10": divergences,
    }

    asr_metrics_path = output_dir / "asr_metrics.json"
    asr_metrics_path.write_text(json.dumps(summary_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ASR metrics written to: {asr_metrics_path}", flush=True)

    per_audio_path = output_dir / "per_audio_times.json"
    per_audio_path.write_text(json.dumps(per_audio_times, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary_metrics


def write_manifests(
    model_dir: Path,
    output_dir: Path,
    num_threads: int = 2,
) -> None:
    # Model Manifest
    upstream_commit = "0cac5b183d2e1a9e3429ff69080e09cc62ebdf9b"
    hf_repo = "g-group-ai-lab/gipformer1.5-68M-rnnt"
    hf_commit = "dd9227dcd8705c13f33bdbe59728d546ab94480f"

    import sherpa_onnx
    import soundfile as sf
    import numpy as np

    file_hashes = {}
    for p in model_dir.iterdir():
        if p.is_file():
            file_hashes[p.name] = compute_sha256(p)

    model_manifest = {
        "model_name": "Gipformer 1.5",
        "huggingface_repo": hf_repo,
        "huggingface_commit": hf_commit,
        "upstream_git_repo": "https://github.com/ggroup-ai-lab/gipformer",
        "upstream_commit": upstream_commit,
        "architecture": "ZipformerRnntModel (RNN-Transducer)",
        "num_parameters": 68625511,
        "vocab_size": 2000,
        "license": "MIT",
        "sample_rate": 16000,
        "feature_dim": 80,
        "decoding_method": "greedy_search",
        "num_threads": num_threads,
        "packages": {
            "sherpa-onnx": getattr(sherpa_onnx, "__version__", "unknown"),
            "soundfile": getattr(sf, "__version__", "unknown"),
            "numpy": getattr(np, "__version__", "unknown"),
        },
        "files_sha256": file_hashes,
    }
    (output_dir / "model-manifest.json").write_text(
        json.dumps(model_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Resource Manifest
    resource_manifest = {
        "execution_target": "CPU (Offline ONNX Runtime)",
        "num_threads": num_threads,
        "os": sys.platform,
        "python_version": sys.version,
        "gpu_guard": {
            "gpu_used": False,
            "competing_job_protected": "reports/submission-checkpoint89/local/",
            "gpu_allocated_for_asr": 0,
        },
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (output_dir / "resource-manifest.json").write_text(
        json.dumps(resource_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/gipformer1.5-68M-rnnt")
    parser.add_argument("--input", type=Path, default=ROOT / "data/val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/gipformer")
    parser.add_argument(
        "--medium-control-cache",
        type=Path,
        default=ROOT / "reports/asr-large/runtime-dataset/medium-control-cache.json",
    )
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--probe-5-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.input, encoding="utf-8") as f:
        val_items = [json.loads(line) for line in f if line.strip()]

    # 1. Always run probe 5 first (P0)
    run_probe_5(args.model_dir, val_items, args.output_dir, num_threads=args.num_threads)

    # 2. Manifests
    write_manifests(args.model_dir, args.output_dir, num_threads=args.num_threads)

    if args.probe_5_only:
        print("Completed probe-5 only.")
        return

    # 3. Full 200 benchmark (P1)
    run_full_benchmark(
        args.model_dir,
        val_items,
        args.medium_control_cache,
        args.output_dir,
        num_threads=args.num_threads,
    )
    # Refresh manifests with updated peak RSS
    write_manifests(args.model_dir, args.output_dir, num_threads=args.num_threads)
    print("\nBenchmark completed successfully!")


if __name__ == "__main__":
    main()
