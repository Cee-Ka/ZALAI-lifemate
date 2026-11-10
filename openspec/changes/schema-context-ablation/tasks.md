# Tasks: Schema Context Ablation

- [x] Analyze tool catalogs (train 147 tools vs public test 122 tools).
- [x] Measure gold-call coverage on `train_1545` (373/3541 missed) and `dev200` (57/455 missed).
- [x] Measure token lengths under Qwen2.5 chat template on Dev 200 (S0 max 4183, S1 max 6568; 0 overflows).
- [x] Patch `src/agent/baseline.py` to propagate `limit: int | None = 20` to `_tool_specs` and `initial_messages`.
- [x] Implement synthetic regression tests in `tests/test_schema_ablation.py`.
- [x] Build train-only heldout dataset manifest and leakage audit.
- [x] Write reproducible experiment plan `experiment-plan.md`.
