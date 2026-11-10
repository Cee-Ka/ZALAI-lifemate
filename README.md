# ZALAI LifeMate — Track 1 baseline v3

Team research repository following [Track 1](Zalo_AI_Track1_2026.md).

Hướng dẫn chạy từng bước: **[baseline → submission.jsonl](docs/run-baseline.md)**. The completed snapshot is Gipformer P2 ASR fine-tuning/export plus agent prompt/data preparation. It is not yet the completed Qwen3.5/vote3/vLLM Docker system described in the slides.

## Verified artifact results

- ASR run2: WER 15.7529 → **12.5405%** on 453 ASR-validation utterances.
- Cached dev200 with tuned Gipformer + lowercase + reference Agent89: Mean **36.8861%**, State **47%**. Medium NF4 control **35.2833%**; paired CI crosses zero. These are local repo-scorer results, not public leaderboard scores.
- Prepared P3 SFT dataset: **1,486 trajectories**. Code exists for fuzzy-text weighted loss. A completed Qwen3.5 adapter, vote3 implementation, vLLM serving acceptance and final Docker are not included.

See [completed results and limitations](docs/completed-results.md), [asset map](docs/assets.md). Historic reports retain their original wording/provenance; the limitations document takes precedence over unsupported claims.

## Layout

- `src/`: agent loop, guard, ITN, Gipformer inference/normalizer and SFT encoding. The PhoWhisper loader remains only because the existing prediction CLI imports it; it is not the target Track1 ASR.
- `scripts/`: Gipformer P2 prepare/train/eval/export, cached downstream evaluation, SFT data/trainer and scoring.
- `data/`: original TRAIN/public files and audio, opaque SDK fixtures, train/dev manifests. Never inspect protected environment state or train/label public test.
- `models/gipformer1.5-68M-rnnt/`: base weights/encoder/tokenizer.
- `reports/p2-gipformer-ft/`: normalized manifests, trained checkpoint, ONNX export, caches and full200 predictions/traces.
- `reports/track1-guide/`: audit, P2 report and prepared P3 data.

## Reproduce safely

Use `uv run` in a suitable environment; the lockfile is the historical project environment, not an independently verified Gipformer/Qwen3.5 GPU stack. ASR training needs compatible k2/kaldifeat/sentencepiece; ONNX inference needs sherpa-onnx. Pin a tested environment before training.

```bash
uv run python scripts/eval_gipformer_downstream.py --help
uv run python scripts/eval_gipformer_downstream.py --cache reports/p2-gipformer-ft/benchmark_val/fp32-cache.json --dry-run-verify-cache
uv run pytest tests/
```

Matching Agent89/base weights are now supplied locally under `models/agent89/` and `models/qwen2.5-3b-instruct/`, with SHA256 verification in `models/agent89-local-manifest.json`. Explicitly pass these model/adapter paths. `scripts/predict.py` still has legacy defaults and a PhoWhisper online path; do not use its defaults as a Track1 online recipe. Use the Gipformer adapter/benchmark and downstream runner for completed-stage reproduction.

Original ASR manifests contain absolute paths to the research workspace and pinned hashes. Keep them unchanged as evidence; generate a separate relocated copy with verified audio hashes before training on another machine, and explicitly update pinned training inputs rather than silently editing frozen records.

Large assets under data/models/reports stay local and are ignored by Git. Back them up separately for the team. Final inference must import the official SDK from `/data`, use one ToolEnv per sample and run offline. No GPU job, commit or push is implied by this cleanup.

`models/qwen2.5-3b-tokenizer/` contains only the reference tokenizer used by the retained offline prompt/masking tests; it is not target Qwen3.5 weights or an adapter.
