# Tasks: Baseline Observability and Evaluation Standardization

- [x] P0: Establish immutable baseline-v0 manifest, backup predictions and cache, verify 4 metrics, categorize error groups.
- [x] P1.1: Implement action & turn tracing in `scripts/predict.py` and `src/agent/baseline.py` (`--trace`).
- [x] P1.2: Implement full-audio history policy (stripping gold `audio_text` from user history turns in full-audio mode).
- [x] P1.3: Implement provenance-aware structured cache format preserving final and history audio transcripts.
- [x] P1.4: Implement safe resume with configuration hash validation.
- [x] P1.5: Add unit tests for P1 features (cache hit/miss context identity, gold stripping, single ToolEnv, finalizer on timeout, model vs guard ask, resume mismatch).
- [x] P2.1: Run smoke test on 5-10 diverse samples (history, missing-info, OOS, multi-step).
- [x] P2.2: Run full-audio baseline with trace on 200 dev samples under same checkpoint.
- [x] P2.3: Run paired `gold_final_transcript` diagnostic with same history audio and execution settings.
- [x] P2.4: Export per-sample CSV and error bottleneck analysis (inspecting 45 ask endings, missing calls, schema coverage).
- [x] P3: Execute isolated, evidenced fixes (parser, guard/grounding, tool representation, loop/stop) with paired comparisons.
  - [x] P3-E1: Guard grounding with conversation history evidence (4 wins, 0 losses, +2.00% state acc, +1.83% mean score) -> KEPT.
  - [x] P3-E2: Robust JSON parser with string protection & timeout attribution (eliminated parse_error 5 -> 0, rescued train_0212) -> KEPT.
  - [x] P3-E3: Tool schema representation limit expanded to 35 (8 timeouts, 11 regressions, exceeded latency safeguard) -> REJECTED.
  - [x] Delivery of manifest, tables, paired analysis, and README in `reports/baseline-v1/`.
