# Delta: within-sample exact prefix reuse

- CLI defaults to no prefix reuse; notebook exposes REUSE_PREFIX_CACHE.
- Cache only the previous input prompt. Remove all generated KV entries before
  retaining it. Validate resulting cache length against stored prompt token IDs.
- Reuse only for a strict extension whose prefix tokens are exactly equal and
  whose attention mask has no padding. Reset on mismatch, context truncation,
  generation failure, sample start and agent finalization; never share across IDs.
- Record per-turn prompt_tokens, cached_prompt_tokens, uncached_prompt_tokens,
  generated_tokens and generation wall timing without synchronizing CUDA solely
  for profiling. Preserve existing deadline and fatal-CUDA behavior.
- Record the flag in run metadata; refuse mixed prediction resume. ASR caches
  are unaffected by this agent-only setting. Keep experiment reports separate.
- Test against actual small Qwen greedy generation, prefix mismatch/truncation
  and sample reset. Validate normal and merged paths without downloading models.
