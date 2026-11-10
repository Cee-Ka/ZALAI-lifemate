# Optional dense LoRA merging for inference

Kaggle T4 smoke now completes five samples without a CUDA crash, but train_0069
times out after 23.78s. Its ASR takes 3.56s and four agent generations take 20.22s;
the final JSON is truncated. Keep the 24/24.5s decision/alarm safeguards and the
smoke timeout gate. Do not train further to address this runtime bottleneck yet.

Add an opt-in --merge-adapters inference experiment. Merge dense ASR/agent LoRA
in memory before timing samples using PEFT merge_and_unload(safe_merge=True).
Skip merging NF4/8-bit models, preserving their quantized weights. Default CLI
behavior remains unmerged. Do not write merged weights back to disk or change
tool behavior, prompts, history policy, schemas or decoding limits.

The manual eval notebook selects the merged experiment and separates its outputs
from existing unmerged reports. Record the setting in cache and resume provenance.
Merging reduces extra adapter computation, but finite-precision rounding may
change transcripts/actions, so five-sample latency and full-dev scoring remain
required before adopting the configuration. No speedup on T4 is claimed yet.
