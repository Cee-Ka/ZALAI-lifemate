# Track1 repository cleanup

Local archive: `/home/ceeka/Documents/Challenges/ZaloAIC/.local-archive/team-track1-cleanup-20261110-133026`. Removed paths and SHA256 identities of retained assets: archive `cleanup-manifest.json`.

Removed 68 files/directories from the team tree: obsolete PhoWhisper/Large training, Kaggle launch/monitor tooling, notebook builders, baseline0 handoff tarballs, duplicate/historical docs, generated old SFT/eval outputs and upstream demo audio. Core prediction compatibility code was retained to avoid breaking imports.

Verified 70 retained model/report/data-annotation file hashes unchanged. Original data/audio/state fixtures were not pruned; protected state was not inspected. Existing staged/unstaged changes were preserved; no git reset,commit or push.

Kept completed Gipformer P2 artifacts, full200 evidence, current SFT dataset/preparation/trainer, dependent tests and one Track1 document. README and specs distinguish completed stages from planned Qwen3.5/vote3/vLLM deployment. See completed-results.md and assets.md.

Final removed path count: 70. Future roadmap/training proposals also archived, so the team docs describe completed stages only. Added tokenizer-only reference fixture for offline encoding regression tests; no LLM weights were copied.

## Verification

- `git diff --check`: passed after removing an existing extra blank line at temporal.py EOF (no semantic change).
- Full retained CPU suite in the existing research uv environment: **153 passed, 2 skipped, 2 failed, 7 subtests passed**.
- Failures: `test_qwen3_turn0_and_turn1_prefix_parity` and `test_prefix_parity_inference_stub_vs_sft`. Both reproduced unchanged in the original research repo, so they predate cleanup. The tests show SFT/inference prompt mismatch; do not declare SFT parity passed or train the next target agent before addressing it. No tests were deleted or relaxed to conceal this finding.
- Command from team repo: `UV_CACHE_DIR=/tmp/lifemate-uv-cache PYTHONDONTWRITEBYTECODE=1 /home/ceeka/Documents/Challenges/ZaloAIC/bin/uv run --offline --no-sync --project /home/ceeka/Documents/Challenges/ZaloAIC python -m pytest -q -p no:cacheprovider --tb=short tests/`. This reused the existing Python environment, not an independently installed team environment.
- No model training, live Kaggle monitoring, SDK E2E acceptance, commit or push performed.
