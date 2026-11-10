# Baseline observability and evaluation contract standardization

## Problem
The baseline evaluation pipeline currently produces only flat prediction records (`id`, `tool_calls`, `state_hash`). Without turn-level traces, stopping reasons, raw model outputs, and timing breakdowns:
1. Failure analysis cannot distinguish between premature `finish`, parser errors, guard rejections, unknown tools, or timeouts.
2. The current timing in `scripts/predict.py` separates Stage 1 (batch ASR) from Stage 2 (agent loop), so sample deadlines do not cover full audio transcription.
3. Dev validation inputs contain gold user history transcripts (`audio_text`), which are retained during evaluation rather than transcribed from audio, leading to optimistic history grounding.
4. Cache files only store final transcripts without history turns or model provenance, creating risks of cache poisoning and context drift between cache hit and miss.

## Proposal
1. Add optional, structured JSONL action and decision tracing separated from submission predictions. Record per-turn raw output, parsed action, normalized arguments, schema validation, guard decisions, clarification origins (`model` vs `guard`), executed calls, observations, stop reasons, and per-stage timings.
2. Standardize execution modes:
   - `online_e2e`: Global timer per sample covering ASR (final + history audio), agent loop, ToolEnv calls, and finalizer within 24.5s.
   - `cached_diagnostic`: Sequenced 2-stage mode for resource-constrained hardware (e.g. 4GB RTX 3050), with explicit mode labeling.
   - `gold_final_diagnostic`: Paired comparator substituting only the final-turn transcript with gold text, keeping identical history audio and execution policies.
3. Enforce full-audio history policy: in full-audio mode, transcribe user history turns from audio even when `audio_text` is present in dev inputs, preventing gold transcript leakage.
4. Upgrade the transcript cache format to store sample-level metadata (audio hash, model/adapter paths, history policy) and both final and history transcripts. Validate cache provenance to invalidate mismatched entries.
5. Add safe resume verification based on input and configuration hashes rather than simple line counting.

## Trade-offs
- Full-audio history transcription increases total evaluation time when transcribing history turns from audio; a bounded policy (e.g., up to 3 most recent user history turns) with deadline guards prevents exceeding latency budgets.
- Tracing adds lightweight JSON serialization overhead per turn, but keeps submission output format untouched.
- On 4GB VRAM hardware, `online_e2e` mode cannot run concurrently without risk of OOM; the `cached_diagnostic` mode is preserved for local execution while strictly documenting hardware limits.
