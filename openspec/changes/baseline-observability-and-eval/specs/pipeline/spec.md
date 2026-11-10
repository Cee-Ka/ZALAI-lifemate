# Pipeline Specification Delta: Observability, History Audio, and Provenance Cache

## 1. Action & Turn Tracing
- When `--trace <path>` is provided, the pipeline writes one JSON line per turn or finalized sample to the trace file, without modifying predictions JSONL.
- Each trace record must contain:
  - `run_id`: UUID or string identifier for the inference run.
  - `sample_id`: Target sample ID (e.g. `train_0006`).
  - `turn_index`: 0-indexed turn number.
  - `transcript_source`: `"asr"` | `"cache"` | `"gold_diagnostic"`.
  - `history_source`: `"audio"` | `"cache"` | `"gold_diagnostic"`.
  - `cache_hit`: boolean indicating whether transcripts were retrieved from cache.
  - `raw_model_output`: unparsed model string response.
  - `parsed_action`: structured dict after JSON extraction.
  - `normalized_arguments`: arguments after NFC, type coercion, and temporal/entity grounding.
  - `schema_validation`: `{"valid": bool, "error": str | None}`.
  - `guard_decision`: `{"action": "allow" | "ask_missing_info" | "reject", "reason": str, "evidence_used": list}`.
  - `clarification_origin`: `"model"` (agent generated `sys.ask_missing_info`) | `"guard"` (guard converted invalid write to ask) | `None`.
  - `executed_call`: `{"name": str, "arguments": dict}` or `None`.
  - `tool_observation`: observation object returned by `env.call()`.
  - `stop_reason`: one of `["model_finish", "parse_error", "unknown_tool", "schema_reject", "guard_ask", "model_ask", "max_turns", "timeout", "generation_limit", "exception", "completed"]`.
  - `timings`: `{"asr_final_ms": float, "asr_history_ms": float, "model_ms": float, "env_guard_ms": float, "total_sample_ms": float}`.

## 2. Full-Audio History Policy
- In `full_audio` mode, user history turns must have their transcripts derived from `turn["audio"]`, stripping any pre-existing `turn["audio_text"]` present in dev files.
- The history policy processes up to 3 most recent user history turns that have valid audio files.
- If time remaining in the sample budget is $<3.0$s, history transcription halts and fallback empty string or available context is used.

## 3. Provenance-Aware Cache
- Cache files store:
  ```json
  {
    "meta": {
      "asr_model": "...",
      "asr_adapter": "...",
      "audio_sha256": "...",
      "history_policy": "..."
    },
    "samples": {
      "<id>": {
        "final_transcript": "...",
        "history_transcripts": {"<turn_idx>": "..."},
        "audio_sha256": "..."
      }
    }
  }
  ```
- Any mismatch in `asr_model`, `asr_adapter`, or `history_policy` invalidates cache loading.
- Cache hit and cache miss must construct identical history contexts in the agent prompt.

## 4. Run Configuration & Safe Resume
- Resuming a run requires matching `run_config` (split, models, adapter, decoding, prompt hash). If configuration differs, appending to existing prediction output is refused.
