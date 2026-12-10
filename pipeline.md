# LifeMate Pipeline Architecture (`v4_sg1`)

This document describes the **final submitted `v4_sg1` pipeline** for Zalo AI Challenge 2026 (Track 1: LifeMate).

> [!NOTE]
> For earlier baseline designs (PhoWhisper + multi-branch ablation proposals and `baseline-v2` experiments), refer to `pipeline.md` on the [`baseline-0`](../../tree/baseline-0) and [`baseline-v2`](../../tree/baseline-v2) branches.

---

## 1. System Constraints & Runtime Configuration

Configured in [`configs/final_v4.sh`](configs/final_v4.sh) and enforced by [`docker/flags.sh`](docker/flags.sh):

- **Total Model Footprint**: `Qwen/Qwen3.5-4B` (`--language-model-only`, `bfloat16`, 4.21B params) + single LoRA adapter `sft_v4_final` (32.5M params) + `asr-gipformer` ONNX (69.7M params) — well under the 6.0B total / 5.0B LLM limits.
- **Offline Execution**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`, container tested with `--network none`.
- **Single `ToolEnv` Invariant**: `lifemate.docker_predict.Predictor.predict` creates exactly one `ToolEnv` per sample via `new_env(self.root, self.split, item["id"])`, importing `zaic_tools` directly from `/data/<split>`.
- **Per-Sample Deadline**: `LIFEMATE_DEADLINE=27` seconds (covering audio read + ASR + LLM turns + `ToolEnv`), leaving a 3s margin under the 30s competition cutoff.
- **Deterministic Inference**: `--seed 42`, `PYTHONHASHSEED=0`, greedy decoding (`temperature=0`).

---

## 2. Scoring-Time Inference Pipeline

```text
/data/<split> (audio, context, history, zaic_tools)
  │
  ▼
ToolEnv Initialization (new_env, 1 per sample)
  │
  ▼
GipformerASR (CPU, 8 threads, modified_beam_search)
  ├─ Transcribes sample audio + lazily transcribes history audio
  └─ normalize_asr (Unicode NFC + lowercase)
  │
  ▼
E1P Prompt Builder + Schema Guidance (LIFEMATE_SCHEMA_GUIDANCE=1)
  ├─ Merged system prompt (LIFEMATE_MERGE_SYSTEM=1)
  ├─ User context (time, location, profile, weekday calendar, installed apps)
  ├─ Read-only conversation history
  └─ Tool JSON schemas + schema guidance constraints
  │
  ▼
Qwen3.5-4B + Single LoRA (sft_v4_final) via Local vLLM (127.0.0.1:8000)
  ├─ Max turns: 10
  ├─ Duplicate call prevention (--dedup-calls)
  ├─ Schema + x-ref validation before ToolEnv execution
  └─ Read retry cap: 2
  │
  ▼
Unified Finalizer → /result/submission.jsonl + /result/logs/trace.jsonl
```

### Key Runtime Modules (`src/lifemate/`)

- [`docker_predict.py`](src/lifemate/docker_predict.py): Container entrypoint (`Predictor`), discovers `<split>_tools_catalog.json`, initializes `GipformerASR` and `LocalChat`, enforces the 27s deadline, and flushes `submission.jsonl` after every sample.
- [`asr.py`](src/lifemate/asr.py): `GipformerASR` wrapper around `sherpa-onnx` (`OfflineRecognizer.from_transducer`) for 16 kHz audio.
- [`agent.py`](src/lifemate/agent.py): `E1P` orchestration loop (`execute`), prompt construction (`prompt_for`), tool call parsing, duplicate call guard, and retry cap handling.
- [`schema_guidance.py`](src/lifemate/schema_guidance.py): Enforces schema-level and `x-ref` constraints when `LIFEMATE_SCHEMA_GUIDANCE=1`.

---

## 3. Offline Data Preparation & Training Pipeline (V4)

*(Executed offline to produce `llm-lora-v4`; not run during Docker scoring.)*

1. **Data Builder** ([`scripts/data/build_phase4_sft_data.py`](scripts/data/build_phase4_sft_data.py)):
   - Builds `full_sft_v4` from `1,545` TRAIN tasks into `3,432` trajectories (`22,183,842` tokens, `0` dropped over `max_len=16384`).
   - Applies strict fold isolation and the V4 ASR semantic-recoverability filter (`_filter_contradictory_asr_v4`), capping repetitions at `<= 3` rows per source sample ID (clean `gold`, filtered `asr`, and at most one counterfactual/recovery/`rename_apps` row).
2. **SFT Training** ([`scripts/train/train_agent_sft.py`](scripts/train/train_agent_sft.py)):
   - Trains `sft_v4_final` on `Qwen/Qwen3.5-4B` (`r=16`, `alpha=32`, `lr=1e-4`, `2.0` epochs, `batch=1`, `grad_accum=8`, `bf16_base=true`, `fuzzy_weight=0.3`, `seed=3407`).
   - Exact training hyperparameters and dependency versions are recorded in [`manifests/training_config.json`](manifests/training_config.json) and [`manifests/training_identity.json`](manifests/training_identity.json).
