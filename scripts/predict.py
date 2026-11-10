"""Offline baseline inference and submission generator."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent.baseline import run_agent
from src.agent.model import TransformersActionModel
from src.agent.trace import SampleTrace, TraceLogger
from src.runtime import is_fatal_cuda_error, cuda_compute_dtype


def resolve_agent_runtime(agent_quantization: str, merge_adapters: bool, has_adapter: bool) -> dict[str, Any]:
    """Resolve expected runtime configuration and actual merge status."""
    if agent_quantization not in {"auto", "none", "nf4"}:
        raise ValueError(f"Invalid agent_quantization: {agent_quantization!r}. Must be 'auto', 'none', or 'nf4'.")
    try:
        import torch
        cuda_avail = torch.cuda.is_available()
    except ImportError:
        cuda_avail = False

    if not cuda_avail:
        if agent_quantization == "nf4":
            raise ValueError("Explicit agent_quantization='nf4' requires CUDA; no GPU available.")
        return {
            "requested_quantization": agent_quantization,
            "actual_quantization": "none",
            "param_dtype": "torch.float32",
            "compute_dtype": "torch.float32",
            "bnb_quant_type": None,
            "device": "cpu",
            "gpu_name": None,
            "compute_capability": None,
            "actual_agent_merged": False,
        }

    compute_dtype = cuda_compute_dtype(torch)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if agent_quantization == "nf4":
        actual_quant = "nf4"
    elif agent_quantization == "none":
        actual_quant = "none"
    else:  # auto
        actual_quant = "nf4" if vram_gb < 8.0 else "none"

    actual_merged = bool(has_adapter and merge_adapters and actual_quant != "nf4")
    return {
        "requested_quantization": agent_quantization,
        "actual_quantization": actual_quant,
        "param_dtype": str(compute_dtype),
        "compute_dtype": str(compute_dtype),
        "bnb_quant_type": "nf4" if actual_quant == "nf4" else None,
        "device": "cuda:0",
        "gpu_name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "actual_agent_merged": actual_merged,
    }


def verify_agent_runtime(expected: dict[str, Any], observed: dict[str, Any]) -> None:
    """Verify observed model runtime against expected configuration.

    Checks requested_quantization, actual_quantization, actual_agent_merged,
    and compute_dtype consistency. For NF4, also verifies bnb_quant_type == 'nf4'.
    """
    for key in ("requested_quantization", "actual_quantization", "actual_agent_merged"):
        if expected.get(key) != observed.get(key):
            raise RuntimeError(
                f"Agent runtime verification failed for {key}: expected {expected.get(key)!r}, observed {observed.get(key)!r}"
            )
    # For NF4 models, verify bnb_quant_type if present in observed
    if observed.get("actual_quantization") == "nf4":
        obs_qt = observed.get("bnb_quant_type")
        if obs_qt is not None and obs_qt != "nf4":
            raise RuntimeError(
                f"Agent runtime verification failed: NF4 expected but bnb_quant_type is {obs_qt!r}"
            )
    exp_dtype = str(expected.get("compute_dtype", "")).replace("torch.", "")
    obs_dtype = str(observed.get("compute_dtype", "")).replace("torch.", "")
    if exp_dtype and obs_dtype and exp_dtype != obs_dtype:
        raise RuntimeError(
            f"Agent runtime verification failed for compute_dtype: expected {exp_dtype!r}, observed {obs_dtype!r}"
        )


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for k, v in pairs:
        if k in res:
            raise ValueError(f"Duplicate key {k!r} found in JSON object")
        res[k] = v
    return res


def _persist_observed_runtime(run_meta_path: Path, observed_runtime: dict[str, Any]) -> None:
    """Persist observed runtime into run_meta.json. Raises on failure — provenance is required."""
    if run_meta_path.exists():
        with run_meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["observed_runtime"] = observed_runtime
        with run_meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    else:
        raise RuntimeError(f"Cannot persist observed_runtime: {run_meta_path} does not exist")


def _compute_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _compute_weights_sha256(model_dir: str | Path | None) -> str | None:
    if not model_dir:
        return None
    p = Path(model_dir)
    if not p.exists():
        return None
    if p.is_file():
        return _compute_sha256(p)
    for candidate_name in [
        "adapter_model.safetensors",
        "adapter_model.bin",
        "model.safetensors",
        "pytorch_model.bin"
    ]:
        cand = p / candidate_name
        if cand.exists():
            return _compute_sha256(cand)
    files = sorted([f for f in p.glob("*") if f.is_file() and not f.name.startswith(".")])
    if not files:
        return None
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.name}:{_compute_sha256(f)}".encode())
    return h.hexdigest()


def _extract_user_history_targets(item: dict, max_recent: int = 3) -> list[int]:
    history = item.get("history") or []
    user_audio_indices = [
        i for i, turn in enumerate(history)
        if turn.get("role") == "user" and turn.get("audio")
    ]
    return user_audio_indices[-max_recent:]


def load_or_init_cache(cache_path: Path, asr_model: str, asr_adapter: str | None,
                       history_policy: str, asr_weights_sha: str | None = None,
                       merge_adapters: bool = False) -> tuple[dict[str, Any], bool]:
    if not cache_path.exists():
        return {"meta": {"version": "2.1", "asr_model": asr_model, "asr_adapter": asr_adapter,
                         "asr_weights_sha256": asr_weights_sha,
                         "history_policy": history_policy, "merge_adapters": merge_adapters}, "samples": {}}, False
    try:
        with cache_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        meta = data.get("meta", {})
        if "version" in meta and meta.get("version") in {"2.0", "2.1"}:
            valid = (
                meta.get("asr_model") == asr_model and
                meta.get("asr_adapter") == asr_adapter and
                meta.get("history_policy") == history_policy and
                meta.get("merge_adapters", False) == merge_adapters
            )
            if asr_weights_sha and meta.get("asr_weights_sha256"):
                valid = valid and (meta.get("asr_weights_sha256") == asr_weights_sha)
            if valid:
                return data, True
            print("Cache meta mismatch (model/adapter/weights/policy changed); invalidating cache.", file=sys.stderr)
        else:
            print("Legacy cache lacking verified provenance; refusing automatic upgrade. Starting fresh.", file=sys.stderr)
    except Exception as exc:
        print(f"Error reading cache ({exc}); starting fresh.", file=sys.stderr)
    return {"meta": {"version": "2.1", "asr_model": asr_model, "asr_adapter": asr_adapter,
                     "asr_weights_sha256": asr_weights_sha,
                     "history_policy": history_policy, "merge_adapters": merge_adapters}, "samples": {}}, False


def save_cache(cache_path: Path, cache_data: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        tmp.replace(cache_path)
    except Exception as exc:
        print(f"Warning: could not write transcript cache: {exc}", file=sys.stderr)


def apply_history_transcripts(item: dict, history_transcripts: dict[str, str],
                              strip_gold: bool = True) -> dict:
    item_copy = dict(item)
    if not item.get("history"):
        return item_copy
    new_history = []
    for idx, turn in enumerate(item["history"]):
        t_copy = dict(turn)
        if turn.get("role") == "user":
            if strip_gold:
                t_copy["audio_text"] = ""
            if str(idx) in history_transcripts:
                t_copy["audio_text"] = history_transcripts[str(idx)]
        new_history.append(t_copy)
    item_copy["history"] = new_history
    return item_copy


def run_inference(split: str, input_file: str, output_file: str,
                  asr_model: str, agent_model: str, adapter: str | None = None,
                  root_data: Path = ROOT / "data", max_samples: int | None = None,
                  mode: str = "cached_diagnostic", asr_adapter: str | None = None,
                  history_policy: str = "recent_3_user_audio",
                  trace_file: str | None = None, cache_file_override: str | None = None,
                  resume: bool = True, legacy_history: bool = False,
                  asr_device: str | None = None, merge_adapters: bool = False,
                  reuse_prefix_cache: bool = False, history_tools: bool = False,
                  agent_quantization: str = "auto",
                  frozen_cache_sha256: str | None = None,
                  schema_limit: int | None = 20,
                  lowercase_user: bool = False,
                  include_weekday: bool = False) -> None:
    if mode == "gold_final_diagnostic" and split != "train":
        raise ValueError("gold_final_diagnostic mode is restricted to the train split")
    if mode not in {"cached_diagnostic", "online_e2e", "gold_final_diagnostic"}:
        raise ValueError(f"Unknown mode: {mode}")
    if agent_quantization not in {"auto", "none", "nf4"}:
        raise ValueError(f"Invalid agent_quantization: {agent_quantization!r}. Must be 'auto', 'none', or 'nf4'.")
    if frozen_cache_sha256 is not None:
        if mode != "cached_diagnostic":
            raise ValueError("--frozen-cache-sha256 is allowed only in cached_diagnostic mode")
        if not cache_file_override:
            raise ValueError("--frozen-cache-sha256 requires --cache PATH")
        if legacy_history:
            raise ValueError("legacy_history=True is prohibited with frozen cache mode to enforce the no-gold-history contract")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    random.seed(42)
    try:
        import numpy as np
        np.random.seed(42)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass

    split_dir = root_data / split
    sys.path.insert(0, str(split_dir))
    from zaic_tools import ToolEnv

    catalog = json.loads((split_dir / f"{split}_tools_catalog.json").read_text(encoding="utf-8"))

    input_path = Path(input_file)
    output_path = Path(output_file)
    input_sha = _compute_sha256(input_path)

    items = []
    with input_path.open(encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    if max_samples is not None:
        items = items[:max_samples]

    asr_weights_sha = _compute_weights_sha256(asr_adapter or asr_model)
    agent_weights_sha = _compute_weights_sha256(adapter or agent_model)

    # Pre-flight strict immutable transcript-artifact validation BEFORE output deletion/writing
    initial_cache_sha = None
    cache_data = None
    cache_valid = False
    if frozen_cache_sha256 is not None:
        cache_path = Path(cache_file_override)
        if not cache_path.is_file():
            raise FileNotFoundError(f"Frozen cache file not found: {cache_path}")
        initial_cache_sha = _compute_sha256(cache_path)
        expected_cache_sha = frozen_cache_sha256.strip().lower()
        if initial_cache_sha.lower() != expected_cache_sha:
            raise ValueError(
                f"Frozen cache SHA-256 mismatch for {cache_path}:\n"
                f"  Expected: {expected_cache_sha}\n"
                f"  Actual:   {initial_cache_sha}"
            )
        try:
            cache_text = cache_path.read_text(encoding="utf-8")
            cache_data = json.loads(cache_text, object_pairs_hook=_reject_duplicate_json_keys)
        except Exception as e:
            raise ValueError(f"Failed to read or parse frozen cache JSON ({cache_path}): {e}")

        meta = cache_data.get("meta")
        if not isinstance(meta, dict):
            raise ValueError("Frozen cache 'meta' container is missing or not a dictionary")
        if meta.get("version") not in {"2.0", "2.1"}:
            raise ValueError(f"Frozen cache version {meta.get('version')!r} is not supported; requires 2.0 or 2.1")
        if meta.get("history_policy") != history_policy:
            raise ValueError(
                f"Frozen cache history_policy mismatch: expected {history_policy!r}, got {meta.get('history_policy')!r}"
            )
        if meta.get("merge_adapters", False) != merge_adapters:
            raise ValueError(
                f"Frozen cache merge_adapters mismatch: expected {merge_adapters}, got {meta.get('merge_adapters')}"
            )

        cache_asr_sha = meta.get("asr_weights_sha256")
        if not cache_asr_sha or not isinstance(cache_asr_sha, str) or not cache_asr_sha.strip():
            raise ValueError("Frozen cache metadata is missing valid nonempty 'asr_weights_sha256'")
        if not asr_weights_sha or not isinstance(asr_weights_sha, str) or not asr_weights_sha.strip():
            raise ValueError("Selected ASR model/adapter lacks verifiable weights SHA-256")
        if cache_asr_sha.strip().lower() != asr_weights_sha.strip().lower():
            raise ValueError(
                f"Frozen cache ASR adapter weights SHA-256 mismatch:\n"
                f"  Expected: {asr_weights_sha}\n"
                f"  Actual:   {cache_asr_sha}"
            )

        cached_samples = cache_data.get("samples")
        if not isinstance(cached_samples, dict):
            raise ValueError("Frozen cache 'samples' container is missing or not a dictionary")

        input_ids = [it.get("id") for it in items]
        if len(input_ids) != len(set(input_ids)):
            raise ValueError("Duplicate sample IDs found in input items")

        for it in items:
            sid = it.get("id")
            if not sid or sid not in cached_samples:
                raise ValueError(f"Sample {sid!r} missing from frozen cache")
            c_entry = cached_samples[sid]
            if not isinstance(c_entry, dict):
                raise ValueError(f"Sample {sid!r} entry in frozen cache is not a dictionary")
            final_tx = c_entry.get("final_transcript")
            if not final_tx or not isinstance(final_tx, str) or not final_tx.strip():
                raise ValueError(f"Sample {sid!r} has missing or empty final_transcript in frozen cache")

            needed_history = _extract_user_history_targets(it)
            hist_map = c_entry.get("history_transcripts")
            if not isinstance(hist_map, dict):
                raise ValueError(f"Sample {sid!r} history_transcripts in frozen cache is not a dictionary")
            for h_idx in needed_history:
                if str(h_idx) not in hist_map:
                    raise ValueError(f"Sample {sid!r} missing history transcript for turn {h_idx} in frozen cache")
                h_val = hist_map[str(h_idx)]
                if not h_val or not isinstance(h_val, str) or not h_val.strip():
                    raise ValueError(f"Sample {sid!r} turn {h_idx} history transcript is missing or empty in frozen cache")
        cache_valid = True

    expected_runtime = resolve_agent_runtime(agent_quantization, merge_adapters, bool(adapter))

    code_files = [
        ROOT / "src/agent/baseline.py",
        ROOT / "src/agent/model.py",
        ROOT / "src/asr/transcribe.py",
        ROOT / "src/guard/schema_guard.py",
        ROOT / "scripts/predict.py",
        ROOT / "src/runtime.py",
    ]
    code_hashes = {str(p.relative_to(ROOT)): _compute_sha256(p) for p in code_files if p.exists()}

    run_id = f"run_{int(time.time())}_{random.randint(1000, 9999)}"
    run_meta_path = output_path.with_suffix(".run_meta.json")
    current_config = {
        "split": split,
        "input_file": str(input_path),
        "input_sha256": input_sha,
        "asr_model": asr_model,
        "asr_adapter": asr_adapter,
        "asr_adapter_sha256": asr_weights_sha,
        "agent_model": agent_model,
        "agent_adapter": adapter,
        "agent_adapter_sha256": agent_weights_sha,
        "agent_quantization": agent_quantization,
        "legacy_history": legacy_history,
        "expected_runtime": expected_runtime,
        "mode": mode,
        "asr_device": asr_device,
        "merge_adapters": merge_adapters,
        "reuse_prefix_cache": reuse_prefix_cache,
        "history_tools": history_tools,
        "history_policy": history_policy,
        "schema_limit": schema_limit,
        "schema_policy": "S0" if schema_limit == 20 else ("S1" if schema_limit is None else f"limit_{schema_limit}"),
        "frozen_cache_sha256": frozen_cache_sha256,
        "decoding": {
            "temperature": 0.0,
            "max_new_tokens": 192,
            "max_turns": 6,
            "sample_timeout_seconds": 24.5,
            "decision_deadline_seconds": 24.0,
        },
        "code_hashes": code_hashes,
    }

    saved_meta = None
    completed_ids = set()
    fresh_start = False  # Deferred: output/meta/trace deletion happens after model verification
    if output_path.exists() and resume:
        if not run_meta_path.exists():
            raise ValueError(f"Output file {output_path} exists but lacks .run_meta.json provenance. Refusing to append.")
        try:
            with run_meta_path.open("r", encoding="utf-8") as f:
                saved_meta = json.load(f)
            def _is_config_diff(k: str, current_val: Any) -> bool:
                if k not in saved_meta:
                    if k == "schema_limit" and current_val == 20:
                        return False
                    if k == "schema_policy" and current_val == "S0":
                        return False
                return saved_meta.get(k) != current_val

            diffs = [k for k, v in current_config.items() if _is_config_diff(k, v)]
            if diffs:
                raise ValueError(f"Cannot resume: run config mismatch on keys {diffs} in {run_meta_path}")
        except json.JSONDecodeError:
            raise ValueError(f"Corrupted run meta file: {run_meta_path}")

        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        completed_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
        if completed_ids:
            print(f"Resuming: found {len(completed_ids)} completed samples in {output_path}", file=sys.stderr)
    else:
        fresh_start = True
        output_path.parent.mkdir(parents=True, exist_ok=True)

    if frozen_cache_sha256 is None:
        cache_path = Path(cache_file_override) if cache_file_override else output_path.with_suffix(".transcripts.json")
        cache_data, cache_valid = load_or_init_cache(
            cache_path, asr_model, asr_adapter, history_policy,
            asr_weights_sha=asr_weights_sha, merge_adapters=merge_adapters,
        )
        cached_samples = cache_data.setdefault("samples", {})

    # Deferred output mutation: called after model construction and runtime verification.
    # This ensures existing output/meta/trace files are preserved if model loading or
    # runtime verification fails.
    trace_logger = None

    def _commit_fresh_start():
        """Delete existing output/meta/trace and write initial run_meta. Only called after model is verified."""
        nonlocal trace_logger
        if fresh_start:
            if output_path.exists():
                output_path.unlink()
            if run_meta_path.exists():
                run_meta_path.unlink()
            if trace_file and Path(trace_file).exists():
                Path(trace_file).unlink()
            with run_meta_path.open("w", encoding="utf-8") as f:
                json.dump({**current_config, "run_id": run_id, "start_time": time.time()}, f, indent=2)
        trace_logger = TraceLogger(trace_file) if trace_file else None

    # --- Mode Execution Branches ---
    if mode in {"cached_diagnostic", "gold_final_diagnostic"}:
        # Stage 1: Batch ASR
        needed_asr = []
        for it in items:
            sid = it["id"]
            c_entry = cached_samples.get(sid, {})
            has_final = bool(c_entry.get("final_transcript")) if mode != "gold_final_diagnostic" else True
            needed_history = [
                i for i in _extract_user_history_targets(it)
                if not (legacy_history and it["history"][i].get("audio_text"))
            ]
            has_history = all(str(idx) in c_entry.get("history_transcripts", {}) for idx in needed_history)
            if not (has_final and has_history):
                needed_asr.append(it)

        asr_param_count = 0
        if needed_asr:
            if frozen_cache_sha256 is not None:
                raise RuntimeError("Incompatible frozen cache required ASR fallback, which is strictly prohibited.")
            print(f"--- Stage 1: Transcribing {len(needed_asr)} audio samples with PhoWhisper ---", file=sys.stderr)
            from src.asr.transcribe import PhoWhisperASR
            asr = PhoWhisperASR(asr_model, adapter_path=asr_adapter, merge_adapter=merge_adapters)
            asr._load()
            asr_param_count = asr.parameter_count
            t0 = time.monotonic()
            for idx, it in enumerate(needed_asr):
                sid = it["id"]
                c_entry = cached_samples.setdefault(sid, {
                    "final_transcript": "",
                    "history_transcripts": {},
                    "audio_sha256": None,
                    "asr_final_ms": 0.0,
                    "asr_history_ms": 0.0,
                })
                audio_file = split_dir / it["audio"]
                if audio_file.exists():
                    c_entry["audio_sha256"] = _compute_sha256(audio_file)
                if mode != "gold_final_diagnostic" and not c_entry.get("final_transcript"):
                    try:
                        t_fa0 = time.monotonic()
                        c_entry["final_transcript"] = asr.transcribe(audio_file)
                        c_entry["asr_final_ms"] = (time.monotonic() - t_fa0) * 1000.0
                    except Exception as e:
                        if is_fatal_cuda_error(e):
                            raise
                        print(f"ASR error on {sid}: {e}", file=sys.stderr)
                        c_entry["final_transcript"] = ""
                history_map = c_entry.setdefault("history_transcripts", {})
                t_h_total = 0.0
                for h_idx in _extract_user_history_targets(it):
                    if str(h_idx) not in history_map:
                        try:
                            t_ha0 = time.monotonic()
                            history_map[str(h_idx)] = asr.transcribe(split_dir / it["history"][h_idx]["audio"])
                            t_h_total += (time.monotonic() - t_ha0) * 1000.0
                        except Exception as e:
                            if is_fatal_cuda_error(e):
                                raise
                            print(f"ASR history error on {sid} turn {h_idx}: {e}", file=sys.stderr)
                            history_map[str(h_idx)] = ""
                if t_h_total > 0:
                    c_entry["asr_history_ms"] = t_h_total
                if (idx + 1) % 20 == 0 or (idx + 1) == len(needed_asr):
                    print(f"Transcribed {idx + 1}/{len(needed_asr)} samples (elapsed: {time.monotonic() - t0:.1f}s)", file=sys.stderr)
            del asr
            gc.collect()
            if "torch" in sys.modules:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print("PhoWhisper unloaded, VRAM cleared for Agent.", file=sys.stderr)
            if frozen_cache_sha256 is None:
                save_cache(cache_path, cache_data)
        else:
            print("All transcripts verified from cache.", file=sys.stderr)

        # Stage 2: Agent loop
        print(f"--- Stage 2: Running Agent on {len(items)} samples ---", file=sys.stderr)
        model = TransformersActionModel(agent_model, adapter, merge_adapter=merge_adapters,
                                        reuse_prefix_cache=reuse_prefix_cache,
                                        agent_quantization=agent_quantization)
        observed_runtime = model.get_runtime_info()
        verify_agent_runtime(expected_runtime, observed_runtime)
        if saved_meta is not None and "observed_runtime" in saved_meta:
            saved_obs = saved_meta["observed_runtime"]
            for rk in ("actual_quantization", "actual_agent_merged", "gpu_name", "compute_capability"):
                if saved_obs.get(rk) != observed_runtime.get(rk):
                    raise ValueError(
                        f"Cannot resume: observed hardware/runtime mismatch on {rk}: "
                        f"saved {saved_obs.get(rk)!r} vs current {observed_runtime.get(rk)!r}"
                    )
        # Runtime verified — now safe to commit output mutation
        _commit_fresh_start()
        _persist_observed_runtime(run_meta_path, observed_runtime)
        if asr_param_count and (model.parameter_count + asr_param_count >= 6_000_000_000):
            raise ValueError(f"Combined models exceed <6B parameter limit ({model.parameter_count + asr_param_count})")

        with output_path.open("a" if completed_ids else "w", encoding="utf-8") as fout:
            for n, it in enumerate(items, 1):
                sid = it["id"]
                if sid in completed_ids:
                    continue
                start = time.monotonic()
                deadline = start + 24.0

                def alarm_handler(signum, frame):
                    raise TimeoutError("sample exceeded 24.5 seconds")

                old_handler = signal.signal(signal.SIGALRM, alarm_handler)
                signal.setitimer(signal.ITIMER_REAL, 24.5)

                c_entry = cached_samples.get(sid, {})
                if mode == "gold_final_diagnostic":
                    transcript = it.get("audio_text", "")
                    transcript_source = "gold_diagnostic"
                else:
                    transcript = c_entry.get("final_transcript", "")
                    transcript_source = "cache" if cache_valid else "asr"

                hist_map = c_entry.get("history_transcripts", {})
                item_grounded = apply_history_transcripts(it, hist_map, strip_gold=not legacy_history)

                sample_trace = None
                if trace_logger:
                    sample_trace = SampleTrace(
                        run_id=run_id,
                        sample_id=sid,
                        transcript_source=transcript_source,
                        history_source="cache" if cache_valid else "audio",
                        cache_hit=cache_valid,
                    )

                env = None
                calls = []
                state_hash = ""
                fatal_cuda_exc = None
                try:
                    env = ToolEnv(split, sid, root=root_data)
                    if time.monotonic() >= deadline:
                        calls, state_hash = env.get_tool_calls(), env.get_state_hash()
                        if sample_trace:
                            sample_trace.final_stop_reason = "timeout"
                    else:
                        calls, state_hash = run_agent(item_grounded, transcript, catalog, env, model, deadline, sample_trace=sample_trace, limit=schema_limit, history_tools=history_tools, lowercase_user=lowercase_user, include_weekday=include_weekday)
                except Exception as exc:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    print(f"{sid}: {type(exc).__name__}: {exc}", file=sys.stderr)
                    if is_fatal_cuda_error(exc):
                        fatal_cuda_exc = exc
                    if env is None:
                        raise
                    calls, state_hash = env.get_tool_calls(), env.get_state_hash()
                    if sample_trace:
                        sample_trace.final_stop_reason = (
                            "fatal_cuda_error" if fatal_cuda_exc else
                            "timeout" if isinstance(exc, TimeoutError) else "exception"
                        )
                        sample_trace.error = f"{type(exc).__name__}: {exc}"
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, old_handler)

                elapsed_ms = (time.monotonic() - start) * 1000.0
                if sample_trace:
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

                fout.write(json.dumps({"id": sid, "tool_calls": calls, "state_hash": state_hash}, ensure_ascii=False) + "\n")
                fout.flush()
                print(f"[{n}/{len(items)}] {sid} {elapsed_ms/1000.0:.2f}s", file=sys.stderr)
                if fatal_cuda_exc is not None:
                    if trace_logger:
                        trace_logger.close()
                    raise fatal_cuda_exc

    elif mode == "online_e2e":
        # Pure Online End-to-End mode: global timer per sample covering ASR + Agent
        print(f"--- Running Online E2E on {len(items)} samples ---", file=sys.stderr)
        if asr_device is None:
            if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 8 * (1024**3):
                asr_device = "cuda"
            else:
                asr_device = "cpu"
                print(f"Auto-selected ASR device='{asr_device}' to preserve GPU VRAM for Agent.", file=sys.stderr)
        from src.asr.transcribe import PhoWhisperASR
        asr = PhoWhisperASR(asr_model, device=asr_device, adapter_path=asr_adapter, merge_adapter=merge_adapters)
        asr._load()
        model = TransformersActionModel(agent_model, adapter, merge_adapter=merge_adapters,
                                        reuse_prefix_cache=reuse_prefix_cache,
                                        agent_quantization=agent_quantization)
        observed_runtime = model.get_runtime_info()
        verify_agent_runtime(expected_runtime, observed_runtime)
        if saved_meta is not None and "observed_runtime" in saved_meta:
            saved_obs = saved_meta["observed_runtime"]
            for rk in ("actual_quantization", "actual_agent_merged", "gpu_name", "compute_capability"):
                if saved_obs.get(rk) != observed_runtime.get(rk):
                    raise ValueError(
                        f"Cannot resume: observed hardware/runtime mismatch on {rk}: "
                        f"saved {saved_obs.get(rk)!r} vs current {observed_runtime.get(rk)!r}"
                    )
        # Runtime verified — now safe to commit output mutation
        _commit_fresh_start()
        _persist_observed_runtime(run_meta_path, observed_runtime)
        if model.parameter_count + asr.parameter_count >= 6_000_000_000:
            raise ValueError("Combined ASR and Agent exceed <6B parameter limit")

        with output_path.open("a" if completed_ids else "w", encoding="utf-8") as fout:
            for n, it in enumerate(items, 1):
                sid = it["id"]
                if sid in completed_ids:
                    continue
                start = time.monotonic()
                deadline = start + 24.0

                def alarm_handler(signum, frame):
                    raise TimeoutError("sample exceeded 24.5 seconds")

                old_handler = signal.signal(signal.SIGALRM, alarm_handler)
                signal.setitimer(signal.ITIMER_REAL, 24.5)

                sample_trace = None
                if trace_logger:
                    sample_trace = SampleTrace(
                        run_id=run_id,
                        sample_id=sid,
                        transcript_source="asr",
                        history_source="audio",
                        cache_hit=False,
                    )

                env = None
                calls = []
                state_hash = ""
                t_asr_final = 0.0
                t_asr_hist = 0.0
                active_phase = "env_init"
                fatal_cuda_exc = None
                try:
                    # The sole environment must exist even if ASR times out,
                    # so finalization never needs a replacement/reset session.
                    env = ToolEnv(split, sid, root=root_data)
                    active_phase = "asr_final"
                    t_a0 = time.monotonic()
                    try:
                        transcript = asr.transcribe(split_dir / it["audio"], deadline=deadline)
                    finally:
                        t_asr_final = (time.monotonic() - t_a0) * 1000.0

                    # Transcribe history
                    active_phase = "asr_history"
                    t_h0 = time.monotonic()
                    hist_map = {}
                    try:
                        for h_idx in _extract_user_history_targets(it):
                            if deadline - time.monotonic() < 3.0:
                                break
                            hist_map[str(h_idx)] = asr.transcribe(split_dir / it["history"][h_idx]["audio"], deadline=deadline)
                    finally:
                        t_asr_hist = (time.monotonic() - t_h0) * 1000.0
                    item_grounded = apply_history_transcripts(it, hist_map, strip_gold=True)

                    active_phase = "agent"
                    if time.monotonic() >= deadline:
                        calls, state_hash = env.get_tool_calls(), env.get_state_hash()
                        if sample_trace:
                            sample_trace.final_stop_reason = "timeout"
                    else:
                        calls, state_hash = run_agent(item_grounded, transcript, catalog, env, model, deadline, sample_trace=sample_trace, limit=schema_limit, history_tools=history_tools, lowercase_user=lowercase_user, include_weekday=include_weekday)
                except Exception as exc:
                    # The sample budget has already expired. Disarm the alarm
                    # before capturing its committed calls/hash.
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    print(f"{sid}: {type(exc).__name__} during {active_phase}: {exc}", file=sys.stderr)
                    if is_fatal_cuda_error(exc):
                        fatal_cuda_exc = exc
                    if env is None:
                        raise
                    t_finalize = time.monotonic()
                    calls, state_hash = env.get_tool_calls(), env.get_state_hash()
                    if sample_trace:
                        sample_trace.final_stop_reason = (
                            "fatal_cuda_error" if fatal_cuda_exc else
                            "timeout" if isinstance(exc, TimeoutError) else "exception"
                        )
                        sample_trace.error = f"{type(exc).__name__} during {active_phase}: {exc}"
                        sample_trace.timings["finalize_ms"] = (time.monotonic() - t_finalize) * 1000.0
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, old_handler)

                elapsed_ms = (time.monotonic() - start) * 1000.0
                if sample_trace:
                    sample_trace.tool_calls = calls
                    sample_trace.state_hash = state_hash
                    sample_trace.timings.update({
                        "asr_final_ms": t_asr_final,
                        "asr_history_ms": t_asr_hist,
                        "total_sample_ms": elapsed_ms,
                        "e2e_estimated_ms": elapsed_ms,
                    })
                    trace_logger.log_sample(sample_trace)

                fout.write(json.dumps({"id": sid, "tool_calls": calls, "state_hash": state_hash}, ensure_ascii=False) + "\n")
                fout.flush()
                print(f"[{n}/{len(items)}] {sid} {elapsed_ms/1000.0:.2f}s", file=sys.stderr)
                if fatal_cuda_exc is not None:
                    if trace_logger:
                        trace_logger.close()
                    raise fatal_cuda_exc

    if trace_logger:
        trace_logger.close()

    try:
        if run_meta_path.exists():
            with run_meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["schema_policy"] = "S0" if schema_limit == 20 else ("S1" if schema_limit is None else f"limit_{schema_limit}")
            if hasattr(model, "get_prompt_summary") and callable(getattr(model, "get_prompt_summary", None)):
                summary = model.get_prompt_summary()
                if isinstance(summary, dict):
                    meta["prompt_truncation_stats"] = summary
            if "torch" in sys.modules:
                import torch
                if torch.cuda.is_available():
                    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
                    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)
                    obs = meta.setdefault("observed_runtime", {})
                    obs["peak_vram_mb"] = peak_alloc_mib
                    obs["peak_vram_allocated_mib"] = peak_alloc_mib
                    obs["peak_vram_reserved_mib"] = peak_reserved_mib
            with run_meta_path.open("w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to record final run_meta: {exc}") from exc

    if frozen_cache_sha256 is not None and initial_cache_sha is not None:
        final_cache_sha = _compute_sha256(cache_path)
        if final_cache_sha.lower() != initial_cache_sha.lower():
            raise RuntimeError(
                f"Frozen cache was mutated during inference! Initial: {initial_cache_sha}, Final: {final_cache_sha}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="LifeMate offline baseline inference")
    parser.add_argument("--split", default="public_test", choices=["train", "public_test"])
    parser.add_argument("--input")
    parser.add_argument("--output", default="submission.jsonl")
    default_asr_adapter = "models/phowhisper-medium-lora/best" if Path("models/phowhisper-medium-lora/best").exists() else None
    default_agent_adapter = "models/lifemate-lora" if Path("models/lifemate-lora").exists() else None
    parser.add_argument("--asr-model", default="models/phowhisper-medium")
    parser.add_argument("--asr-adapter", default=default_asr_adapter)
    parser.add_argument("--agent-model", default="models/qwen2.5-3b-instruct")
    parser.add_argument("--adapter", default=default_agent_adapter)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--mode", default="cached_diagnostic",
                        choices=["cached_diagnostic", "online_e2e", "gold_final_diagnostic"])
    parser.add_argument("--history-policy", default="recent_3_user_audio")
    parser.add_argument("--trace", help="Optional path to output trace JSONL")
    parser.add_argument("--cache", help="Path to transcript cache file")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--legacy-history", action="store_true", help="Preserve legacy v0 history behavior")
    parser.add_argument("--asr-device", choices=["cuda", "cpu"], default=None, help="Device for PhoWhisper ASR (default: auto, cpu if GPU VRAM < 8GB)")
    parser.add_argument("--merge-adapters", action="store_true",
                        help="Merge dense LoRA in memory before inference; skip quantized agent weights")
    parser.add_argument("--reuse-prefix-cache", action="store_true",
                        help="Reuse exact agent input-prefix KV cache within each sample")
    parser.add_argument("--history-tools", action="store_true",
                        help="Expose provided paired history observations to the agent; never replay them")
    parser.add_argument("--agent-quantization", choices=["auto", "none", "nf4"], default="auto",
                        help="Quantization mode for Agent model (default: auto, nf4 if GPU VRAM < 8GB)")
    parser.add_argument("--frozen-cache-sha256", default=None,
                        help="Pinned SHA-256 hex digest for strict immutable transcript cache mode")
    parser.add_argument("--schema-limit", type=lambda x: None if x.lower() in ("none", "null", "all") or x == "-1" else int(x), default=20,
                        help="Max detailed tool specs in prompt (default: 20, use 'none' or -1 for S1 all-tools)")
    parser.add_argument("--lowercase-user", action="store_true", help="Lowercase user transcripts in prompts (Slide 27)")
    parser.add_argument("--include-weekday", action="store_true", help="Include dynamic weekday calendar table in context (Slide 27)")
    args = parser.parse_args()

    run_inference(
        split=args.split,
        input_file=args.input or f"data/{args.split}/{args.split}.jsonl",
        output_file=args.output,
        asr_model=args.asr_model,
        agent_model=args.agent_model,
        adapter=args.adapter,
        max_samples=args.max_samples,
        mode=args.mode,
        asr_adapter=args.asr_adapter,
        history_policy=args.history_policy,
        trace_file=args.trace,
        cache_file_override=args.cache,
        resume=args.resume,
        legacy_history=args.legacy_history,
        asr_device=args.asr_device,
        merge_adapters=args.merge_adapters,
        reuse_prefix_cache=args.reuse_prefix_cache,
        history_tools=args.history_tools,
        agent_quantization=args.agent_quantization,
        frozen_cache_sha256=args.frozen_cache_sha256,
        schema_limit=args.schema_limit,
        lowercase_user=args.lowercase_user,
        include_weekday=args.include_weekday,
    )


if __name__ == "__main__":
    main()
