# LifeMate Baseline 0 — Handoff Report

## 1. Executive Summary

- **Deliverable Name**: **LifeMate baseline 0**
- **Git Branch**: `handoff/baseline-0`
- **Worktree**: `.worktrees/handoff-baseline-0` (Base HEAD: `1126550ed4ff8c26cb8390d2be5405ce3fac1c53`)
- **Status**: Ready for Codex audit. **No commits or pushes have been performed** (user confirmation rule preserved).
- **Target Hardware**: NVIDIA T4 verified; NVIDIA A30 target (24GB VRAM, 16 vCPU, 64GB RAM).
- **Allowlisted Files**: 47 files, 1,327,746 bytes (~1.27 MiB uncompressed).
- **Pruned Files in Worktree**: 2,371 non-runtime files removed from worktree index.
- **Source Archive**: `reports/delegation/baseline-0-handoff/source-only.tar.gz`.
- **Focused Test Suite**: **95/95 passed in 5.39s** on CPU inside the pruned worktree.
- **Active Submission Guard**: Ongoing local submission inference (`reports/submission-checkpoint89/local/`) left 100% undisturbed.

---

## 2. Core Architecture & Checkpoint Selection

```
Audio Input (.wav)
       │
       ▼
[Stage 1: PhoWhisper-medium + LoRA (FP16)]
       │ (Greedy transcription, ITN + NFC normalization)
       ▼
[Turn History + Current Transcript Assembly]
       │ (recent_3_user_audio policy, --history-tools schema)
       ▼
[Stage 2: Qwen2.5-3B-Instruct + Checkpoint-89 (FP16 Merged)]
       │ (Prompt prefix-caching enabled, greedy temp=0.0, seed=42)
       ▼
[Schema Guard & ITN Validator]
       │ (Format enforcement, parameter correction)
       ▼
[ToolEnv Execution (Single Instance per Sample)]
       │
       ▼
Final Predictions (predictions.jsonl + state_hash)
```

### Component Details & Identities

| Component | Model / Artifact | Weight SHA-256 | Source / Path |
|---|---|---|---|
| **Base SLM** | `Qwen2.5-3B-Instruct` | Verified via manifest | `models/qwen2.5-3b-instruct` |
| **Agent Adapter** | `checkpoint-89` | `31215767f2c653fea8712f9001f82f681835008078892a27de08defd30f265bc` | `reports/goal-40-45/jobs/lifemate-goal-train-c18b9aa9-2/local-screen/adapter/` |
| **Base ASR** | `PhoWhisper-medium` | Verified via manifest | `models/phowhisper-medium` |
| **ASR Adapter** | `phowhisper-medium-lora/best` | `4f7ccb86432644b599a7e05c4bc4b8c7212b4cde97622737e1cc6d745864498b` | `models/phowhisper-medium-lora/best` |
| **Standard Package** | `lifemate_adapters.tar.gz` | `bf8049aba066fcf31426fb4e00928e284531d472f471ee954d41ce9180bb35a9` | `reports/delegation/checkpoint89-packaging/package/` |

---

## 3. Evaluation Milestones & Performance Highlights

> [!IMPORTANT]
> **Clarification on Performance Metrics**:
> We report two distinct evaluation regimes on the same checkpoint-89. They must **never** be conflated:
> 1. **Best Local Diagnostic (Cached NF4)**: **39.5861%** Mean Score (dev split, sequential ASR, pre-cached transcripts). This is **not** an online score.
> 2. **Verified Online E2E (Dense FP16 on T4)**: **37.2679%** Mean Score (dev split, live audio transcription, joint memory).

### Metric Overview (200 Dev Samples)

| Metric | Online E2E (Dense FP16, T4) | Cached Diagnostic (Dense FP16, History=True) | Cached Diagnostic (NF4, History=True) |
|---|---|---|---|
| **Mean Score** | **37.2679%** | **37.7679%** | **39.5861%** |
| **State Accuracy** | 44.50% (89/200) | 45.00% (90/200) | 49.50% (99/200) |
| **Tool Exact Match**| 32.50% (65/200) | 33.00% (66/200) | 33.00% (66/200) |
| **Tool F1** | 51.9860% | 52.4702% | 52.7501% |
| **Crash Count** | **0** | **0** | **0** |
| **Logical Timeouts**| 2 (prior calls preserved) | 0 | 0 |

### Scoring Formula
$$\text{Mean Score} = \frac{1}{N} \sum_{i=1}^N \left( \text{ToolF1}_i \times \mathbb{I}(\text{state\_hash}_i == \text{gold\_hash}_i) \right)$$
*Note: Evaluated with repo scorer `src/eval/scorer.py`. Independent equivalence to BTC official leaderboard scoring has not been established. Public test score reported by the user:26.34; see public-result.md for provenance.*
*Note on Gold Final Diagnostic: This intervention replaces only the final turn transcript with gold text while dialogue history remains audio-derived; it is a diagnostic probe, not an achievable ceiling.*

---

## 4. In-Depth Operational & Diagnostic Findings

### 4.1. Online E2E Latency & Hardware Behavior (T4 GPU)
- **Sample Count**: 200/200 dev samples completed without system crash or OOM.
- **Latency Distribution**:
  - Minimum: 1.83s
  - p50: 11.81s
  - p95: 20.51s
  - Maximum: 23.83s (enforced within the 24.5s sample timeout guard)
- **Logical Timeouts**: 2 samples hit the decision budget safeguard. Both traces preserved prior executed calls and environment state: `train_0156` preserved 4 tool calls, and `train_0810` preserved 3 tool calls. Partial calls and state hash were recorded cleanly without system crash.
- **Joint Resident VRAM**:
  - Peak Allocated Memory: **10,008.8 MiB** (~9.77 GiB)
  - Peak Reserved Memory: **10,324.0 MiB** (~10.08 GiB)
  - *Context*: Both PhoWhisper-medium and Qwen2.5-3B-Instruct (FP16 merged) reside concurrently in memory on a single 16GB T4. Measured memory is T4-specific; formal A30 hardware and memory acceptance remains pending.

### 4.2. Exact Reproducibility & Prediction Concordance
- **Online E2E Concordance**: The new verification run achieved **200/200 exact prediction matches** (100% text-identical tool calls and arguments) compared with historical reference run `history_e2e/online_e2e`.
- **Cached Diagnostic Concordance**: The cached dense verification achieved **200/200 metric score ties**, with **197/200 exact prediction records matching the reference run textually**; 3 records had differing prediction text despite producing identical evaluation scores. The root cause for these 3 differences has not been isolated.
- **History Tools Impact**: Enabling `--history-tools` (`history_tools=true`) recovered **+5.64%** Mean Score (37.77% vs 32.13% with `history_tools=false`).

### 4.3. Acoustic Noise & Transcript Robustness
- **Training Transcripts**: Agent checkpoint-89 was trained on a mixture of gold transcripts and noisy ASR transcripts (from PhoWhisper output).
- **Audio Processing**: Baseline 0 does **not** include an acoustic audio denoiser. Acoustic noise robustness has not been formally benchmarked on degraded speech signals.

### 4.4. ASR Model Selection: PhoWhisper-Large Ablation
We conducted a controlled 200-sample ablation comparing zero-shot PhoWhisper-large (`vinai/PhoWhisper-large` pinned in Large manifest) against adapted PhoWhisper-medium LoRA:
- **Medium LoRA**: 37.7679% Mean Score.
- **PhoWhisper-large (Zero-shot/pretrained)**: 32.5512% Mean Score (15 wins, 30 losses, 155 ties).
- **Conclusion**: Under this experimental setup, PhoWhisper-large yielded a lower observed task score; the root cause (e.g. lack of domain adapter, decoding differences) has not been isolated. LoRA Large is not included in baseline 0.

---

## 5. Known Limitations & Open Gaps

1. **Hardware Acceptance**: All GPU evidence was gathered on NVIDIA T4 (16GB). Formal acceptance testing on NVIDIA A30 (24GB) remains pending.
2. **Logical Timeouts**: 2/200 online samples timed out under the decision budget safeguard (partial calls preserved).
3. **Public Test Score**: Public submission completed:634 samples; user-reported public score26.34. See public-result.md.
4. **Source-Only Dependencies**: The source repository does not bundle model weights or datasets. They must be downloaded according to `docs/handoff/artifact-index.json`.
5. **Not Production-Ready**: This baseline is intended as an evaluation milestone and foundational baseline, not a hardened production service.
6. **Test Suite Boundary**: The 95-test suite runs against unit test stubs (`zaic_tools` stub and synthetic tool catalog fixture when external data is not mounted) to verify internal agent logic, ITN, guards, scorers, and runtime resolution. It verifies codebase integrity in an isolated environment, but does not prove official SDK integration or live competition E2E acceptance.

---

## 6. Runbook & Execution Instructions

### 6.1. Prerequisites & Environment Setup
```bash
# Set offline enforcement
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

# Ensure uv environment is prepared with ML and eval dependencies
uv sync --offline --extra ml --extra eval
```

### 6.2. Verified Online E2E Inference
```bash
# Preflight check: verify canonical adapter weight and config hashes
echo "31215767f2c653fea8712f9001f82f681835008078892a27de08defd30f265bc  models/lifemate-lora/adapter_model.safetensors" | sha256sum -c -
echo "848d8280b7bec3904db3e62e4f56e6727d0e171155edb10d841aa03f41ee6ee2  models/lifemate-lora/adapter_config.json" | sha256sum -c -
echo "4f7ccb86432644b599a7e05c4bc4b8c7212b4cde97622737e1cc6d745864498b  models/phowhisper-medium-lora/best/adapter_model.safetensors" | sha256sum -c -
echo "5ef80e544868f7b092e6e6b53446023034ea538c37f546bd7f81db4d8d4a67a9  models/phowhisper-medium-lora/best/adapter_config.json" | sha256sum -c -

# Run Online E2E
python scripts/predict.py \
  --split train \
  --input data/val.jsonl \
  --output runs/baseline0_online_preds.jsonl \
  --trace runs/baseline0_online_trace.jsonl \
  --asr-model models/phowhisper-medium \
  --asr-adapter models/phowhisper-medium-lora/best \
  --agent-model models/qwen2.5-3b-instruct \
  --adapter models/lifemate-lora \
  --mode online_e2e \
  --agent-quantization none \
  --asr-device cuda \
  --merge-adapters \
  --reuse-prefix-cache \
  --history-tools \
  --no-resume
```
*(Lưu ý: Ngưỡng timeout 24s/24.5s và history policy `recent_3_user_audio` được áp dụng mặc định cố định trong predictor policy; mã băm adapter được kiểm tra qua lệnh preflight trước khi chạy thay vì cờ CLI)*.

### 6.3. Cached Diagnostic Inference (4GB VRAM / Local Diagnostic)
```bash
python scripts/predict.py \
  --split train \
  --input data/val.jsonl \
  --cache data/asr_phowhisper_medium_dev.json \
  --output runs/baseline0_cached_preds.jsonl \
  --agent-model models/qwen2.5-3b-instruct \
  --adapter models/lifemate-lora \
  --mode cached_diagnostic \
  --agent-quantization nf4 \
  --reuse-prefix-cache \
  --history-tools
```

### 6.4. Scorer Evaluation
```bash
python scripts/evaluate.py \
  --predictions runs/baseline0_online_preds.jsonl \
  --ground-truth data/val.jsonl \
  --catalog data/train/train_tools_catalog.json \
  --output runs/baseline0_eval_report.json
```

### 6.5. Validating Submission Without ToolEnv Mutation
To validate a 634-sample submission file (`submission.jsonl`) without re-instantiating `ToolEnv` or probing environment files:
```bash
python -c '
import json, sys

lines = [json.loads(line) for line in open("submission.jsonl", encoding="utf-8")]
assert len(lines) == 634, f"Expected 634 rows, found {len(lines)}"

for idx, row in enumerate(lines):
    assert "id" in row and isinstance(row["id"], str), f"Row {idx} missing id"
    assert "tool_calls" in row and isinstance(row["tool_calls"], list), f"Row {idx} missing tool_calls"
    assert "state_hash" in row and isinstance(row["state_hash"], str), f"Row {idx} missing state_hash"
    assert len(row["state_hash"]) == 64, f"Row {idx} state_hash length != 64"
    for tc in row["tool_calls"]:
        assert "tool_name" in tc and "arguments" in tc, f"Malformed tool call in row {idx}"

print("Submission schema validation passed: 634 valid rows.")
'
```

---

## 7. Delivery File Inventory & Provenance

### 7.1. Package Contents
All deliverables are staged in `reports/delegation/baseline-0-handoff/`:
1. `result.json`: Machine-readable execution and audit summary.
2. `report.md`: Complete baseline 0 report (this document).
3. `file-list.txt`: Checksum, byte size, and path of all 47 allowlisted source files.
4. `source-manifest.json`: Full source vs worktree provenance mapping.
5. `source-only.tar.gz`: Clean, portable source-only archive.

### 7.2. External Artifacts Required (Transferred Separately)
Refer to `docs/handoff/artifact-index.json` in the worktree for exact download URLs and storage locations:
- `models/qwen2.5-3b-instruct/`
- `models/phowhisper-medium/`
- `models/phowhisper-medium-lora/best/`
- `models/lifemate-lora/` (checkpoint-89 adapter)
- `data/val.jsonl` + dev audio files
- `data/train/` (official SDK & catalog)
