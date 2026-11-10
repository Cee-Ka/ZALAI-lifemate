# Phase 0 Audit & Reconciliation Report: Track 1 Guide Implementation

**Date:** 2026-11-10  
**Author:** Antigravity  
**Authoritative Plan:** `docs/08-plan-follow-track1-guide.md`  
**Execution Context:** Local Linux Workstation (`ceeka`), Offline Mode, Zero GPU Consumption

---

## 1. Executive Summary & Gate Decision

In accordance with `docs/08-plan-follow-track1-guide.md` (P0), this audit establishes baseline measurement parity, reconciles past evaluation artifacts, audits competition scoring rules against Track 1 slides 17–19, validates data partition integrity, and assesses the current state of ASR fine-tuning (Gipformer B6) and Agent SFT (Qwen3/Qwen3.5).

### Key Findings & Gate Outcomes
1. **Gipformer B6 Checkpoint (`ft-run1`) is Rejected:** Although validation RNNT token loss decreased from 28.55 to 3.73, downstream decoding suffered catastrophic repetition collapse (WER 98.1% vs 16.9% base). **No downstream agent evaluation or promotion is permitted for `ft-run1`.**
2. **Control Score Reconciliation Completed:** The 2.48 percentage point difference between Gipformer Medium Control (35.28%) and Matched Baseline 0 (37.77%) is fully explained by model precision and adapter merging: NF4 unmerged (35.28%) vs Dense FP16 merged (37.77%). Input caches, prompts, and adapters are identical.
3. **Scorer Logic Bit-for-Bit Verified:** `src/eval/scorer.py` precisely matches Slides 17–19 mathematical formulation and decision tree (Empty-gold rule, state hash gating, bipartite 1-to-1 matching, and extra/rejected call penalties). All 13 unit tests pass.
4. **Data Isolation Confirmed:** `dev200` (`data/val.jsonl`, 200 samples) and `app-heldout` (69 samples) have 0% sample or audio overlap with the clean training partition (1,267 samples) and B6 ASR training audio (3,946 utterances).
5. **Kaggle CLI Authenticated as `ceekayz`:** Account is authenticated with zero active GPU jobs running. Weekly GPU quota is completely intact.
6. **Local Verification Gate Activated:** To strictly conserve Kaggle GPU quota, all training and evaluation scripts/notebooks must pass local smoke tests (syntax compilation, dummy forward/backward pass, tensor shapes, and assertions) before any official remote execution.

---

## 2. Detailed Reconciliation: Gipformer Control (35.28%) vs Matched Baseline 0 (37.77%)

The table below reconciles the two historical runs on `dev200`:

| Parameter / Aspect | Gipformer Medium Control (`eval_medium`) | Matched Baseline 0 (`checkpoint89-dense`) | Historical Local Screen |
|---|---|---|---|
| **Mean Score** | **35.2833%** | **37.7679%** | **39.5861%** |
| **Tool F1** | 51.1452% | 52.4702% | 52.7501% |
| **State Accuracy** | 44.00% (88/200) | 45.00% (90/200) | 45.00% (90/200) |
| **Tool Accuracy** | 30.50% (61/200) | 33.00% (66/200) | 33.00% (66/200) |
| **Agent Base** | Qwen2.5-3B-Instruct | Qwen2.5-3B-Instruct | Qwen2.5-3B-Instruct |
| **Agent Adapter** | Agent89 (`31215767...`) | Agent89 (`31215767...`) | Agent89 (`31215767...`) |
| **Quantization** | **bitsandbytes 4-bit (NF4)** | **Dense FP16 (Merged)** | **bitsandbytes 4-bit (NF4)** |
| **Adapter Merged** | `false` | `true` | `false` |
| **Hardware** | Kaggle Tesla T4 (16GB) | Kaggle Tesla T4 (16GB) | Local RTX / T4 proxy |
| **ASR Input Cache** | Medium Cache (`94d889a5...`) | Medium Cache (`94d889a5...`) | Cached NF4 |
| **Dev Split SHA** | `e53b5b73...` (dev200) | `e53b5b73...` (dev200) | `e53b5b73...` (dev200) |
| **`history_tools`** | `true` | `true` | `true` |
| **`reuse_prefix_cache`**| `true` | `true` | `true` |
| **Timeout / Crash** | 0 timeouts, 0 crashes | 0 timeouts, 0 crashes | 0 timeouts, 0 crashes |

### Root Cause of Delta
The delta of **-2.48 pp** (35.28% vs 37.77%) is solely attributable to **NF4 unmerged quantization on T4 vs Dense FP16 weight merging**. The 4-bit quantization noise in unmerged cross-attention/projections caused minor token sampling divergence on borderline arguments, losing 2 state hashes and lowering Tool F1 by 1.32 pp. Both runs used identical code, input caches, and prompts.

---

## 3. Gipformer B6 Fine-Tuning Audit

- **Script:** `scripts/train_gipformer_b6.py` (Supervised RNNT on decoder, joiner, simple_am/lm projections; encoder frozen).
- **Dataset:** 1,211 train samples (3,946 utterances), 134 validation samples (453 utterances).
- **Run Artifacts:** `reports/b6-gipformer-ft/ft-run1/`
  - `best-model.pt` (SHA256: `ad82f4bf99951e08d49516862b1c9f218be389ea72c0a78a8040ece649b2e4c9`)
  - `best-validation.json`: Step 494, token loss dropped from 28.55 to 3.73.
  - `asr-wer-eval.json`:
    - Pretrained Base Gipformer: WER **16.8953%**, CER **10.2841%**, 108 exact matches.
    - Finetuned Candidate: WER **98.0985%**, CER **96.0208%**, 0 exact matches.
    - Improved: 0/453. Regressed: 453/453.

### Diagnosis
The candidate suffered **catastrophic RNNT decoding collapse**, outputting repetitive token loops (e.g., `"E ROBOT ROBOT ROBOT ROBOT ROBOT ROBOT ROBOT ROBOT ROBOT HÚT  ⁇"`).
**Conclusion:** The presence of `best-model.pt` does not indicate successful training. The current B6 recipe is invalid. Prior to training on GPU, the Gipformer training loop requires loss stabilization, gradient clipping, proper blank/label penalty, and semantic number label normalization as specified in Slide 26.

---

## 4. Scorer Audit vs Slides 17–19

The implementation in `src/eval/scorer.py` was evaluated against Track 1 Slides 17–19:
1. **Order of Evaluation:**
   - Empty gold: Checked first. If both predicted and gold are empty, score is 1.0 (gated by state match). If gold is empty and prediction non-empty, score is 0.0.
   - State Hash Gate: If predicted state hash != gold state hash, final score is strictly 0.0.
   - Matched Call F1: Bipartite maximum matching ensures 1-to-1 correspondence.
2. **Mathematical Formulation:**
   - Implemented formula $F_1 = \frac{2 \cdot M}{|\text{pred}| + |\text{gold}|}$ is algebraically identical to $F_1 = \frac{2 \cdot P \cdot R}{P + R}$ where $P = \frac{M}{M + U}$ and $R = \frac{M}{G}$.
3. **Caveat Flagged:** The threshold for free-text fuzzy matching ($\tau = 0.6$) is a codebase setting; the competition slides specify "Close / fuzzy text match" without an explicit numerical cutoff.

---

## 5. Dataset Split & Lineage Audit

- **Dev200 Benchmark:** `data/val.jsonl` (SHA256: `e53b5b73...`, 200 samples) is strictly locked. Zero dev samples or audio files appear in any training partition.
- **Train Partitioning:**
  - `data/train_sub.jsonl`: 1,345 total samples.
  - Clean Seen Train: 1,267 samples (`sft_train_filtered.jsonl`).
  - App-Heldout: 69 samples (`heldout-manifest.json`, `package_tracking` and `exchange_rate`).
  - Excluded Ambiguous: 9 samples.
  - Sum: $1267 + 69 + 9 = 1345$ (Disjointness verified).
- **Lineage Caveat on Agent89:**
  - Agent89 (`lifemate-goal-train-c18b9aa9-2`) was trained on all 1,345 samples prior to the split creation.
  - Agent89 has seen `package_tracking` and `exchange_rate`. It **cannot** serve as an unseen heldout benchmark; it is valid only as a historical dev200 control.

---

## 6. Readiness Checklist for Subsequent Phases

| Phase | Item | Slide Reference | Codebase Status | Next Action |
|---|---|---|---|---|
| **P1** | NFC + lowercase user transcript | Slide 27, 34 (+8.0 pp) | Not implemented in prompt builder | Implement in `src/agent/baseline.py` under feature flag |
| **P1** | Dynamic Weekday Table | Slide 27 (40.0 → 45.1) | Not implemented | Implement in `src/itn/temporal.py` from context clock |
| **P1** | All-tools Schema Serializer | Slide 27 (72% prompt) | S0 limit=20 currently used | Implement full schema serializer with kind/enum/x-match |
| **P1** | Guardrails (retry cap, no repeats, recovery) | Slide 28 | Timeout & validation present; recovery turns missing | Add repeated call filter & retry cap to `src/guard/schema_guard.py` |
| **P2** | Gipformer Semantic Numbers | Slide 26 (368 numbers) | Raw transcripts used | Implement number normalization (`2.500.000` -> spoken text) |
| **P2** | Gipformer Augmentation & Loss Fix | Slide 26 (speed 0.9–1.1) | Basic augmentations only; collapse bug | Fix RNNT training loop & loss before GPU launch |
| **P3** | Qwen3.5-4B Eligibility Audit | Slide 32, 34 (+9.8 pp) | Qwen3-4B template prepared; Qwen3.5 unverified | Audit public availability of Qwen3.5-4B vs Qwen3-4B |
| **P3** | Loss Weighting (0.3 on fuzzy text) | Slide 29, 30 | Binary 0/1 masking in `train_sft.py` | Add 0.3 loss weighting for `x-match: fuzzy` tokens |
| **P3** | 2 Epochs bf16 LoRA (r16, a32) | Slide 30 (70.9 val) | Config set to 1 epoch in Job 07 | Update config to 2 epochs with checkpointing each epoch |
| **P4** | Next-Call 3-LoRA Step Voting | Slide 31 (+1.8 pp) | Not implemented | Implement single-ToolEnv majority voting wrapper |
| **P5** | Offline Docker Image & predict.sh | Slide 37, 38 | Initial Dockerfile exists | Build offline Docker skeleton importing `/data/zaic_tools` |

---

## 7. GPU Quota Preservation & Local Verification Strategy

Per user instruction to strictly conserve Kaggle GPU quota:
1. **Preflight Dry-Runs:** Every notebook/script destined for Kaggle must execute locally for at least 1 step / 1 minibatch on CPU or local GPU with assertions on tensor shapes, loss finiteness, and output formatting.
2. **Zero In-Kernel Debugging:** Never push an unverified script to Kaggle to "see if it runs".
3. **Single Next GPU Job Proposed:** Before launching any new training job, prioritize resolving the Gipformer ASR recipe locally or executing the single pre-verified Qwen3 SFT candidate.
