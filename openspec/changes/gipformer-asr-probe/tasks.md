# Tasks: Gipformer 1.5 ONNX CPU & Downstream Evaluation

## P0: Setup, Adapter & Preflight
- [x] Create isolated `.venv-gipformer` and download `g-group-ai-lab/gipformer1.5-68M-rnnt` ONNX weights.
- [x] Build standalone `GipformerASR` adapter supporting FP32/INT8 CPU inference with 2 threads, greedy search, NFC Unicode normalization, and offline enforcement (`HF_HUB_OFFLINE=1`).
- [x] Implement unit tests in `tests/test_gipformer_adapter.py` verifying audio loading, stereo-to-mono, resampling, stream isolation, and offline failure handling.
- [x] Run 5-sample fixed ID probe (`train_0006`, `train_0069`, `train_0070`, `train_0097`, `train_0100`) and emit `reports/gipformer/preflight.json`.

## P1: Full 200 Dev ASR Benchmark
- [x] Implement `scripts/benchmark_gipformer.py` to transcribe all 200 dev samples (final audio + 280 history audios) for both FP32 and INT8 models.
- [x] Save separate immutable caches `reports/gipformer/fp32-cache.json` and `reports/gipformer/int8-cache.json` with full metadata and provenance.
- [x] Compute WER/CER against dev references and compare with Medium control cache (`reports/asr-large/runtime-dataset/medium-control-cache.json`).
- [x] Record timing (cold/warm, p50, p95, max), RSS memory, and emit `reports/gipformer/asr_metrics.json`, `reports/gipformer/model-manifest.json`, and `reports/gipformer/resource-manifest.json`.

## Codex Audit Adjustments
- [x] Fix paired scoring bug in `scripts/eval_gipformer_downstream.py` to extract `label["tool_calls"]` and `label["state_hash"]` matching repo scorer.
- [x] Preserve prefix cache (`reuse_prefix_cache=True`) and clean sample lifecycle (`begin_sample`/`end_sample`).
- [x] Integrate `TraceLogger` and `SampleTrace` recording per-turn stop reasons and provenance.
- [x] Validate cache immutability and duplicate JSON keys rejection.
- [x] Add regression tests in `tests/test_gipformer_runner.py` on CPU.

## P2: Downstream Agent-89 Evaluation
- [x] Protect local GPU and execute downstream evaluation on Kaggle Tesla T4 GPU (`pckhanh/lifemate-gipformer-downstream-eval`).
- [x] Run sequential downstream evaluation with Agent-89 adapter (`31215767f2c653fea8712f9001f82f681835008078892a27de08defd30f265bc`) across Medium control, FP32, and INT8 caches using standard ToolEnv environment.
- [x] Compute paired sample-level delta, wins/losses/ties, F1, and State match vs Medium control.

## P3: Audit & Delivery
- [x] Update `reports/gipformer/result.json` and `reports/gipformer/report.md` with matched downstream metrics.
- [x] Ensure baseline 0, shared files, and submission jobs remain unmodified.
- [x] Deliver concise handoff summary (<200 words) for Codex audit.
