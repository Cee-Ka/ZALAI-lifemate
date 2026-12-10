# LifeMate Final V4 (`v4_sg1`) — Zalo AI Challenge 2026 (Track 1)

Public source repository for the **final submitted Docker solution (`v4_sg1`)** of **Team ZALAI** for **Zalo AI Challenge 2026 — Track 1 (LifeMate)**.

> [!NOTE]
> This `main` branch contains the frozen final submission codebase (`v4_sg1`). Earlier development snapshots and handoff documents are preserved on the historical branches [`baseline-0`](../../tree/baseline-0) and [`baseline-v2`](../../tree/baseline-v2).

Unlike earlier multi-LoRA ensemble prototypes, the final submission runs **a single V4 LoRA adapter (`sft_v4_final` / `llm-lora-v4`)** on top of **`Qwen/Qwen3.5-4B`** with **`E1P` orchestration** and **schema guidance enabled (`LIFEMATE_SCHEMA_GUIDANCE=1`)**.

---

## Submission Results & Execution Statistics

| Metric | Value | Scope / Notes |
| --- | --- | --- |
| **Public Score (V4)** | `59.12000` | `634` samples, `0` caught errors |
| **Private Test Execution** | `625 / 625` samples completed | `0` caught errors, `0` timeouts > `27s` |

*The private test numbers above are runtime execution statistics (completed samples, caught errors, and deadline adherence), not an accuracy count or leaderboard ranking.*

---

## Inference Flow (`v4_sg1`)

At scoring time, the container runs strictly offline (`--network none`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) via [`docker/predict.sh`](docker/predict.sh) and [`src/lifemate/docker_predict.py`](src/lifemate/docker_predict.py):

1. **Local vLLM Server Startup**: [`docker/flags.sh`](docker/flags.sh) sources [`configs/final_v4.sh`](configs/final_v4.sh) and launches `vllm.entrypoints.openai.api_server` on `127.0.0.1:8000` serving `Qwen/Qwen3.5-4B` (`--language-model-only`, `bfloat16`, `--max-model-len 16384`, `--seed 42`) with the single LoRA adapter `sft_v4_final=/code/models/llm-lora-v4` (`--max-loras 1`, `--max-lora-rank 32`).
2. **Per-Sample `ToolEnv` Initialization**: Samples from `/data/<split>` are processed sequentially in file order. For each sample, `zaic_tools` is imported from `/data/<split>` and `ToolEnv` is instantiated **once** (`new_env`).
3. **CPU ASR (`GipformerASR`)**: [`src/lifemate/asr.py`](src/lifemate/asr.py) transcribes the current sample audio (and lazily transcribes any referenced history audio) using `asr-gipformer` (`sherpa-onnx` RNN-T ONNX, `modified_beam_search`, CPU, `LIFEMATE_ASR_THREADS=8`), then normalizes transcripts with NFC + lowercase (`normalize_asr`).
4. **`E1P` Agent Loop + Schema Guidance**: [`src/lifemate/agent.py`](src/lifemate/agent.py) builds a single merged system prompt (`LIFEMATE_MERGE_SYSTEM=1`) containing conversation history, user context (time, location, profile, weekday calendar, installed app descriptions), tool JSON schemas, and schema guidance constraints ([`src/lifemate/schema_guidance.py`](src/lifemate/schema_guidance.py), `LIFEMATE_SCHEMA_GUIDANCE=1`).
5. **Tool Execution & Deadline**: The agent runs greedy decoding (`temperature=0`) up to `max_turns=10` within a `27s` per-sample deadline (covering ASR + LLM + `ToolEnv`), enforcing schema/`x-ref` validation, duplicate call prevention (`--dedup-calls`), and a read retry cap of `2` (`retry_cap=2`).
6. **Output**: After each sample finishes (or catches an error), `docker_predict.py` flushes one JSONL line to `/result/submission.jsonl` containing `id`, `tool_calls`, `state_hash`, and `time` (ms, measured from before audio read), plus execution traces to `/result/logs/trace.jsonl`.

### Scoring-Time vs. Data-Prep / Training Separation

- **Scoring-time runtime**: `src/lifemate/`, `configs/final_v4.sh`, `docker/` (`Dockerfile`, `build.sh`, `flags.sh`, `predict.sh`, `predict_notebook.ipynb`, `requirements.txt`).
- **Offline data preparation & training** (not executed during scoring): `scripts/data/` (builds 3,432-row V4 SFT dataset from 1,545 TRAIN tasks), `scripts/train/train_agent_sft.py` (QLoRA/bf16 SFT trainer), `scripts/colab/checkpoint_state.py`, and `scripts/infer/` (local evaluation utilities).

For a detailed architectural walkthrough, see [`pipeline.md`](pipeline.md).

---

## Artifact Provenance & Required External Dependencies

All frozen submission metadata and checksums are recorded in:
- [`manifests/docker_submission_manifest.json`](manifests/docker_submission_manifest.json)
- [`manifests/frozen_files_manifest.json`](manifests/frozen_files_manifest.json)
- [`manifests/image_metadata.json`](manifests/image_metadata.json)
- [`manifests/training_config.json`](manifests/training_config.json)
- [`manifests/training_identity.json`](manifests/training_identity.json)

| Artifact / Setting | Value |
| --- | --- |
| Submitted Archive | `zac2026_ZALAI.tar.gz` (`17,106,177,614` bytes) |
| Archive SHA-256 | `7c4e2c1cc866cf1851425ba367fb4ab6b7a6cfbe2923a3a853b811a09f2dd573` |
| Archive MD5 | `ca1ee541b3fae762ea05bfc4caeba7db` |
| Docker Image Tag & ID | `zac2026_lifemate_zalai:v1` (`sha256:79db8d88aac7fa8b1342ae6900da4385919332ee2c1b41f2d8497c8db66b3f33`) |
| Base LLM | `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Single LoRA Adapter | `sft_v4_final` (`adapter_model.safetensors` SHA-256 `a4dced8fd30cade7c9ca91e486e17f8d23a4bd714361feacead8d058f3f86f5f`) |
| ASR Model | `asr-gipformer` (Gipformer 1.5 68M RNN-T ONNX, fine-tuned) |

### What This Public Clone Includes vs. What You Must Supply

- **Included in Git**: All inference code (`src/lifemate/`), Docker build/runtime scripts (`docker/`), frozen V4 config (`configs/final_v4.sh`), validation split IDs (`configs/splits/validation_ids.json`), training/data/setup scripts (`scripts/`), unit tests (`tests/`), and provenance manifests (`manifests/`).
- **Not Included in Git (Must Be Supplied Locally)**:
  - Model weights (`models/`, `outputs/`, and the 17 GB archive `zac2026_ZALAI.tar.gz` are excluded via `.gitignore`; no public download link is hosted for the submitted archive or fine-tuned weights).
  - Competition dataset splits and `zaic_tools` (`data/train+public_test/<split>`).
  - *Note on `configs/release.sh`*: `manifests/frozen_files_manifest.json` records `configs/release.sh` from inside the submitted image, and comments in `configs/final_v4.sh` / `docker/predict_notebook.ipynb` mention it historically. `configs/final_v4.sh` is self-contained and `docker/flags.sh` sources `configs/final_v4.sh` directly, so `configs/release.sh` is not required at runtime.

---

## How to Run

### 1. Run CPU Unit Tests (Clean Checkout)

No GPU, model weights, or competition data are required for the unit test suite:

```bash
PYTHONPATH=src:. python3 -m unittest discover -s tests -v
```

### 2. Restore Model Weights

**Option A — Extract from the submitted Docker archive (recommended if you have `zac2026_ZALAI.tar.gz`):**

```bash
python3 scripts/setup/restore_weights_from_archive.py \
  --archive /path/to/zac2026_ZALAI.tar.gz \
  --out outputs/final_v4/zalai_v4_sg1_stage
```

This loads the image, extracts `llm_base`, `asr-gipformer`, and `llm-lora-v4` via `docker create` + `docker cp` (without starting a container), and verifies every SHA-256 against `manifests/frozen_files_manifest.json`. Add `--skip-load` if `zac2026_lifemate_zalai:v1` is already loaded in Docker.

**Option B — Download pinned Hugging Face base models + stage local fine-tuned weights:**

```bash
bash scripts/setup/get_models.sh
python3 scripts/setup/stage_zalai_v4_docker.py \
  --base models/qwen3.5-4b \
  --v4-release outputs/final_v4/docker_release \
  --out outputs/final_v4/zalai_v4_sg1_stage
```

*(Option B requires `outputs/final_v4/docker_release/{asr-gipformer,llm-lora-v4}` to be present locally with matching SHA-256 checksums.)*

### 3. Build, Test Offline, and Export the Docker Image

Requires NVIDIA GPU + Docker (`--gpus '"device=0"'`), staged weights in `outputs/final_v4/zalai_v4_sg1_stage`, and a local dataset split directory (e.g., `/path/to/public_test` containing `public_test_tools_catalog.json` and `zaic_tools`):

```bash
# Build zac2026_lifemate_zalai:v1
TEAM=ZALAI bash docker/build.sh build

# Run offline container inference (--network none)
TEAM=ZALAI DATA=/path/to/public_test OUT_DIR=./result_docker_v1 bash docker/build.sh test

# Export reproducible archive + .md5 + .sha256
TEAM=ZALAI ARCHIVE=./zac2026_ZALAI.tar.gz bash docker/build.sh export
```

### 4. Reproducing V4 SFT Data & Training (Optional)

Requires the competition `TRAIN` split and pre-computed OOF/base ASR caches:

```bash
PYTHONPATH=src:. python3 scripts/data/build_phase4_sft_data.py \
  --fold full \
  --out-root outputs/final_v4/data \
  --asr-cache outputs/asr_cache

PYTHONPATH=src:. python3 scripts/train/train_agent_sft.py \
  --data-dir outputs/final_v4/data/full_sft_v4 \
  --out outputs/final_v4/sft_v4_final \
  --model models/qwen3.5-4b \
  --max-len 16384 --r 16 --alpha 32 --lr 1e-4 --epochs 2.0 \
  --grad-accum 8 --batch 1 --bf16-base --grad-ckpt on --fuzzy-weight 0.3 --seed 3407
```

---

## Repository Structure

```text
.
├── configs/
│   ├── final_v4.sh                 # Frozen V4 single-LoRA runtime & vLLM flags
│   └── splits/validation_ids.json  # Frozen 200-sample validation IDs
├── docker/
│   ├── Dockerfile                  # Single-target V4 image (vLLM 0.32.0 base)
│   ├── build.sh                    # Isolated build, --network none test, atomic export
│   ├── flags.sh                    # Container runtime environment & vLLM launcher
│   ├── predict.sh                  # Container entrypoint (/data -> /result)
│   ├── predict_notebook.ipynb      # Notebook entrypoint
│   ├── start_jupyter.sh            # Optional JupyterLab launcher
│   ├── requirements.txt            # Pinned runtime Python packages
│   └── README.md                   # In-container runtime documentation
├── manifests/                      # Frozen checksums, image metadata, & training identity
├── scripts/
│   ├── colab/checkpoint_state.py   # Training identity & checkpoint resume guard
│   ├── data/                       # Full-TRAIN V4 SFT data builder (3,432 rows)
│   ├── infer/                      # Local vLLM serving, sharded eval, ASR cache, merge/compare
│   ├── setup/                      # Base model download, V4 staging, & archive weight recovery
│   └── train/train_agent_sft.py    # QLoRA/bf16 SFT trainer
├── src/lifemate/                   # Frozen inference package
├── tests/                          # Unit tests for core, schema guidance, V4 data, & Docker build
├── AGENTS.md                       # Workspace rules (with baseline-0 vs V4 applicability notes)
├── pipeline.md                     # Detailed V4 architecture & training pipeline documentation
└── pyproject.toml
```
