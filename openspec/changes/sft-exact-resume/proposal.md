# Exact SFT continuation resume

The SFT notebook reloads optimizer/scheduler state but restarts adapter weights,
shuffle order, counters and data iteration. Replace the notebook's manual loop
with a tested single-device continuation engine. Save only at completed gradient
accumulation boundaries, with trainable weights, optimizer, scheduler, scaler,
Python/NumPy/Torch RNG, epoch and next batch. Reject incomplete or incompatible
checkpoints. Use deterministic epoch permutations independent of global RNG.
Keep the speed probe reversible and normalize partial accumulation groups by
their actual number of microbatches. No Kaggle execution or full training is
part of this change; the user runs Kaggle manually.
