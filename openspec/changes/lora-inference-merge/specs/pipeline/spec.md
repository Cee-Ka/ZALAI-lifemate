# Delta: optional inference merging

- --merge-adapters defaults to false. When true, a dense LoRA adapter is merged
  once after loading, with safe_merge=True and before the per-sample timer.
- Quantized 4/8-bit models remain unmerged. No weight/checkpoint files change.
- ASR cache and prediction resume metadata include the merge setting. A change
  invalidates cached transcripts/refuses mixed prediction resume.
- The notebook exposes MERGE_ADAPTERS, passes the flag to smoke/full commands,
  and separates merged/debug/unmerged outputs. Timeouts remain failures in normal
  smoke checks even when predictions exist or total time is below 25s.
- Exhausted generation budget must report timeout rather than a synthetic model
  finish, so the smoke gate cannot accept premature termination as completion.
- Validate dense mathematical equivalence on a small actual PEFT CPU model with
  nonzero adapter weights, quantized skipping, and ASR/agent flag wiring.
