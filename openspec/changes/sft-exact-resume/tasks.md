# Tasks

- [x] Implement reusable continuation/checkpoint engine.
- [x] Update SFT notebook generator and regenerate notebook.
- [x] Verify uninterrupted vs interrupted/resumed parameters, losses, optimizer,
      scheduler, scaler, sample order and RNG; cover epoch/tail boundaries.
- [x] Reject mismatched/corrupt checkpoints and test probe restoration.
- [x] Update manual instructions and rebuild existing Kaggle code package.
- [x] Run notebook syntax and project test gates; no commit or full training.

Local verification: 51 passed, 7 subtests passed. Eight new tests cover four
interruption positions across accumulation/epoch boundaries, an enabled CPU
GradScaler, stochastic losses/dropout, tail gradient scale, probe rollback,
checkpoint corruption/config mismatch, and tiny PEFT adapter export/resume.
Notebook regeneration is byte-for-byte stable; all code cells parse.
Kaggle CUDA/bitsandbytes equivalence smoke remains a manual hardware check.
