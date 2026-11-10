# Reuse the exact agent prompt prefix within a sample

The merged T4 smoke improves the first four latencies by about 27%, but
train_0069 still times out during its fifth generation (finish). The trace has
four distinct tool calls, not a tool loop. Each generate call currently prefills
the whole conversation again. A gold-text-only local size diagnostic is 2576
initial tokens; actual audio-derived prompt size must be recorded in traces.

Add an opt-in --reuse-prefix-cache experiment. Retain only KV entries for the
previous input prompt, excluding generated tokens. Reuse them only when the new
prompt strictly extends that exact token prefix. Otherwise discard the cache.
Reset at every sample boundary, generation failure and agent finalization. Keep
all prompts, schemas, history, limits and ToolEnv behavior unchanged.

Record prompt, cached/uncached and generated token counts for each generation.
Verify actual tiny Qwen cached/fresh greedy equality and prefix invalidation on
CPU. The manual notebook uses separate experiment output directories. Cache
speed and finite-precision behavior still require a normal T4 smoke and full dev
evaluation. The observed guessed contact ID is a separate model-quality issue;
do not change tool calls or add a sample-specific shortcut to pass this gate.
