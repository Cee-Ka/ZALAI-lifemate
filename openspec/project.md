# LifeMate: Agentic AI That Turns Your Voice Into Action
Zalo AI Challenge 2026 — Track: LifeMate

## 1. Project Context
LifeMate is an end-to-end voice-driven agentic system capable of listening to Vietnamese user voice commands, interpreting contextual requirements, and accurately invoking third-party application tools through a multi-turn ReAct loop while updating the environment state.

## 2. Hard Constraints & Budgets
- **Parameter Ceiling**:
  - Total system parameters $< 6.0\text{B}$.
  - LLM / Agent SLM component $< 5.0\text{B}$.
  - Context window budget $\le 16,384$ tokens.
- **Hardware Target**:
  - 1x NVIDIA A30 GPU (24GB VRAM).
  - 16-core Xeon Gold, 64GB RAM.
- **Latency & Timeout**:
  - Hard competition limit: 30 seconds / sample.
  - Internal safety guard cutoff: 24–25 seconds / sample.
- **Inference Determinism**:
  - `temperature = 0.0`, fixed random seeds across all engines.
- **Environment Invariant**:
  - Exactly **1 `ToolEnv` instance** per sample. No resets, no exploratory executions.
  - `state_hash` must match 100% with the ground truth to earn points.
- **Text Normalization**:
  - Unicode NFC mandatory for all text, prompts, and tool arguments.

## 3. Technology Stack
- **Language / Environment**: Python 3.11 managed via `uv`.
- **ASR**: Gipformer1.5-68M P2 tuned decoder/joiner with ONNX/sherpa-onnx; see retained ASR results.
- **ITN**: Rule-based Regex Inverse Text Normalization for Vietnamese numbers, currency, dates, times.
- **Agent SLM**: Target Qwen3.5-4B BF16 LoRA; trained target adapter is not yet supplied. Recorded cached results used historical Qwen2.5 Agent89.
- **Inference Engine**: Target vLLM; retained completed diagnostic runner uses Transformers. Offline execution required (`HF_HUB_OFFLINE=1`).
- **Scoring & Verification**: `zaic_tools` (BTC local execution package).
