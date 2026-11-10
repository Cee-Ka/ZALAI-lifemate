- [x] Implement exact input-prefix cache and token statistics.
- [x] Reset at sample boundaries and record statistics in turn traces.
- [x] Wire opt-in CLI/resume metadata and isolated notebook experiment outputs.
- [x] Validate tiny Qwen equivalence/invalidation and all required checks.
  108 tests and 7 subtests pass. Tiny Qwen actually forwards only suffix tokens
  on reuse; local Qwen tokenizer confirms tool turns extend the ChatML prefix.
- [x] Package code and document manual T4 validation.
- [ ] User confirms the normal T4 smoke and full dev quality/latency results.
