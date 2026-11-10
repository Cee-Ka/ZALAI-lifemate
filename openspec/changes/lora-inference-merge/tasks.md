- [x] Add guarded dense merge support to both inference model loaders.
- [x] Wire CLI, cache and resume metadata; separate notebook experiment outputs.
- [x] Test real small-model merging, quantized guards and inference wiring.
  Full suite: 92 tests and 7 subtests pass. Includes the 23.78s partial-JSON
  timeout gate, native dtype/NF4 branches and actual nonzero PEFT merge math.
- [x] Rebuild code bundle and document the manual Kaggle experiment.
- [ ] User reruns normal five-sample smoke on T4, then full dev scoring if it passes.
  User's merged-only run completes 5 predictions without CUDA failure, but
  train_0069 still times out at 23.84s (four calls plus truncated finish).
  First four mean times improve 13.87s -> 10.09s; no passing runtime gate yet.
