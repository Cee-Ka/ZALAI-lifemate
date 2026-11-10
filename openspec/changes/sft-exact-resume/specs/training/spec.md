# SFT checkpoint contract

- Checkpoint at optimizer boundaries; resume at the next unconsumed batch.
- Restore trainable adapter parameters, optimizer, scheduler, GradScaler and all
  RNG streams before the next training forward pass.
- Persist epoch, next batch, successful optimizer updates and update attempts.
- Validate dataset/encoding, base/initial adapter identity, hyperparameters,
  training implementation, parameter signatures and software runtime. Reject
  missing, partial, corrupt or mismatched checkpoints before mutating the model.
- Use deterministic per-epoch permutations and preserve their seed and cursor.
- The final partial accumulation group divides each loss by its actual group
  size. Checkpoints contain no pending gradients.
- Speed probes restore trainable parameters, buffers, gradients, mode and RNG
  even on failure; no probe optimizer/scaler is reused by the training loop.
- Claim numerical resume equivalence only for the same deterministic runtime;
  CPU tests do not certify CUDA/bitsandbytes kernels on Kaggle.
