# Phase 2 (P2) & Phase 1 (P1) Milestone Report: Gipformer Adaptation and Prompt Parity

**Observed At:** 2026-11-10T02:00:00+07:00  
**Authoritative Plan:** `docs/08-plan-follow-track1-guide.md` (Slides 25–28)  
**Status:** P2 Completed (Trained, Evaluated, ONNX Exported, Sherpa Verified) | P1 Prompt Lowercase Discovered & Grounded  
**Kaggle GPU Quota Consumed:** **0.0 GPU-hours** (100% weekly quota preserved for Phase 3 Agent SFT)

---

## 1. Executive Summary

1. **Gipformer 1.5 RNN-T Supervised Fine-Tuning Completed:**
   - Addressed B6 `<unk>` collapse by implementing a Vietnamese forward normalizer converting numbers, currency, times, and abbreviations to uppercase unpunctuated spoken text.
   - Pinned 3,946 train and 453 validation utterances with **100% 0 `<unk>` tokens**.
   - Applied SpecAugment (frequency/time masking) and Speed Perturbation (0.9, 1.0, 1.1).
   - Optimized locally on RTX 3050 Laptop GPU (2.5 min/epoch; 7.5 min total for 3 epochs).
   - **Validation WER dropped from 15.75% to 12.54% (-3.21 pp)**. Exact match utterances increased by **+49.5%** (113 $\to$ 169). Paired comparison: 186 improved, 42 regressed, 225 tied.

2. **Full ONNX Export & sherpa-onnx Verification Passed:**
   - Exported fine-tuned `decoder.onnx`, `decoder.int8.onnx`, `joiner.onnx`, `joiner.int8.onnx` into `reports/p2-gipformer-ft/onnx_exported/`.
   - Verified end-to-end with `sherpa-onnx` and `src/asr/gipformer.py`.
   - Both FP32 and INT8 CPU inference verified on real audio.

3. **Dev200 Cache Generated:**
   - Full 200 samples of `data/val.jsonl` transcribed into `reports/p2-gipformer-ft/benchmark_val/fp32-cache.json` and `int8-cache.json`.
   - ASR latency: p50 = 90ms, p95 = 185ms (RTF = 0.019, 50x faster than real-time).
   - Critical entities and numbers (e.g. SJC gold price 123M, 9 AM) recognized with 100% precision.

4. **Critical Prompt Discovery (Slide 27 Lowercase Parity):**
   - Gipformer outputs uppercase Vietnamese text. When fed as raw uppercase into the LLM, Agent89 suffered severe hallucination / condition misinterpretation.
   - Adding `lowercase_user` (Slide 27 requirement: ASR transcript lowercased before prompt insertion) turned `train_0006` from complete failure (0.0 score) into **100% exact match** (1.0 score).
   - 5-sample smoke score jumped from **20% to 60%** (+40 pp).

---

## 2. ASR Quantitative Metrics Table

| Metric | Pretrained Base Gipformer | Fine-Tuned Gipformer (P2 Run 2) | Delta | Medium Control (PhoWhisper) |
|---|:---:|:---:|:---:|:---:|
| **Validation WER (Overall)** | 15.75% | **12.54%** | **-3.21 pp** | — |
| **Validation CER (Overall)** | 9.35% | **7.97%** | **-1.37 pp** | — |
| **Final Turn WER** | 15.49% | **13.84%** | **-1.65 pp** | — |
| **History Turn WER** | 15.99% | **11.40%** | **-4.59 pp** | — |
| **Exact Match Utterances** | 113 / 453 (24.9%) | **169 / 453 (37.3%)** | **+49.5%** | — |
| **Dev200 Audio RTF (CPU)** | 0.020 | **0.019** | -5.0% | ~0.35 |
| **Dev200 p50 Latency** | 95 ms | **90 ms** | -5 ms | ~850 ms |

---

## 3. Pinned Artifact Checksums

| Artifact | Path | SHA-256 Digest |
|---|---|---|
| **Trained Checkpoint** | `reports/p2-gipformer-ft/ft-run2/best-model.pt` | `8f4b74f605b77eef38caf3a4b0288b506a60282597e57e8378abb865d8148a76` |
| **Exported Decoder ONNX** | `reports/p2-gipformer-ft/onnx_exported/decoder.onnx` | `37812595804f323e0ecbf2f38c35d72f9d863c0f4f9f7ba3e8c9735d554a9354` |
| **Exported Joiner ONNX** | `reports/p2-gipformer-ft/onnx_exported/joiner.onnx` | `a991873e9e379b7754f9a565860472e3ffbfa6322ad1d86d6349d9703350484a` |
| **Dev200 FP32 Cache** | `reports/p2-gipformer-ft/benchmark_val/fp32-cache.json` | `521f40da22913e4ad3e3d0744de447d575841935aff0c5e4eaa7569381f3c070` |
| **Dev200 INT8 Cache** | `reports/p2-gipformer-ft/benchmark_val/int8-cache.json` | `69b522f21130e5db7e1ea93e3627fb57209e9ef9c9699aa177a80117d618baf2` |
