# Proposal: Pretrained Gipformer 1.5 ONNX CPU ASR Evaluation vs Baseline 0

## Context & Motivation
LifeMate currently relies on `PhoWhisper-medium` + LoRA for speech-to-text. While PhoWhisper yields strong transcription performance, it requires significant VRAM and GPU inference resources.
The `g-group-ai-lab/gipformer1.5-68M-rnnt` model is a lightweight (~68.6M parameter) RNN-Transducer (Zipformer) architecture optimized for Vietnamese speech recognition on edge hardware.
This experiment probes whether pretrained Gipformer 1.5 ONNX on CPU can deliver viable transcription and downstream task performance on the frozen 200-sample validation split, without fine-tuning, promoting, or modifying the baseline pipeline.

## Scope of Experiment
1. **Isolated Execution**: Dedicated virtual environment (`.venv-gipformer`), ONNX CPU inference with `num_threads=2`, zero interference with local GPU submission jobs (`reports/submission-checkpoint89/local/`).
2. **P0 Smoke & Adapter Verification**: Unit tests for audio loading/stereo-to-mono/resampling, stream isolation, offline model-dir enforcement, and a 5-sample probe across challenging entity, number, and history types.
3. **P1 Full 200-sample Dev ASR**: Generate FP32 and INT8 transcript caches for all 200 dev samples (including 280 history entries), measure WER/CER under LifeMate's exact normalization vs the Medium control cache, and record latency/RSS profiles.
4. **P2 Downstream Agent-89 Evaluation**: Paired downstream evaluation against Agent-89 adapter with standard ToolEnv metrics (Mean score, Tool F1, State hash match). If local GPU remains occupied, CPU artifacts are finalized and downstream phase is explicitly deferred or executed upon GPU clearance.
5. **P3 Audit & Handoff**: Deliver all manifests, caches, paired metrics, and a comprehensive markdown report for Codex audit. Baseline 0 remains strictly intact.
