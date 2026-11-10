# Track1 pipeline specification and implementation status

Authority: root `Zalo_AI_Track1_2026.md`, slides23–38 and AGENTS.md.

## Completed stages
- Gipformer1.5 semantic text normalization and P2 supervised adaptation; preserve numerical meaning in ASR labels.
- FP32/INT8 decoder/joiner ONNX with compatible pretrained encoder/tokenizer, inference through sherpa-onnx.
- Prompt options for NFC/lowercase transcripts, context-clock weekday table, full installed-tool schemas; history observations are evidence and must not be replayed. Verify flags per run.
- Cached diagnostic next-action agent loop, schema/ID guard and state capture; prepared gold/noisy SFT trajectories and token weights.

## Target stages not yet accepted
- Qwen3.5-4B frozen BF16 base + rank16 LoRA,2epochs, decision weight1/fuzzy text0.3/context0.
- Complete recovery/repeat/retry policies and audited all-tool prompt parity.
- Three adapters vote next call, shared observation, majority with p1 tie-break. Exactly one execution environment per sample; no state/hash voting.
- vLLM plus sherpa-onnx offline serving, final predict.sh/notebook/Docker and SDK import from /data.

## Invariants
Total parameters<6B,LLM<5B,context<=16384; greedy fixed seeds,NFC,context-based ITN; one ToolEnv/sample,validate before call,retain every executed call/final state; no protected state reading/cloning or history replay; enforce24–25s total safeguard. Do not mark online/deployment passed from cached results or CPU unit tests.
