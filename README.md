# LifeMate Final V4 (`v4_sg1`) — Zalo AI Challenge 2026 (Track 1)

Official repository for **Team ZALAI**'s final Docker submission (`v4_sg1`) for **Zalo AI Challenge 2026 — Track 1 (LifeMate)**.

The final solution pairs **`Qwen/Qwen3.5-4B`** with **a single V4 LoRA adapter (`sft_v4_final`)**, **Gipformer 1.5 68M RNN-T ASR** on CPU, **`E1P` orchestration**, and **schema guidance enabled (`LIFEMATE_SCHEMA_GUIDANCE=1`)**, running strictly offline (`--network none`).

> Earlier development snapshots and handoff docs are preserved on [`baseline-0`](../../tree/baseline-0) and [`baseline-v2`](../../tree/baseline-v2).

---

## Results

| Split | Score | Execution Stats |
| --- | --- | --- |
| **Public Test** | **59.12000** | `634` samples, `0` caught errors |
| **Private Test** | **55.20000** | `625 / 625` samples completed, `0` caught errors, `0` timeouts > `27s` |

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Audio + Context + History<br/>(/data/&lt;split&gt;)"] --> B["ToolEnv Init<br/>(1 instance / sample)"]
    B --> C["GipformerASR<br/>(CPU, 8 threads, NFC + lower)"]
    C --> D["E1P Prompt + Schema Guidance<br/>(LIFEMATE_SCHEMA_GUIDANCE=1)"]
    D --> E["Qwen3.5-4B + sft_v4_final<br/>(Local vLLM, 127.0.0.1:8000)"]
    E -->|"Tool Call (max 10 turns,<br/>dedup + x-ref, retry_cap=2)"| F["ToolEnv Execute"]
    F -->|Observation| D
    F -->|"Done / 27s Deadline"| G["submission.jsonl + trace.jsonl"]
```

- **Scoring-time runtime** ([`src/lifemate/`](src/lifemate/), [`configs/final_v4.sh`](configs/final_v4.sh), [`docker/`](docker/)): starts loopback vLLM (`bfloat16`, `max_model_len=16384`, `--max-loras 1`, `--seed 42`), runs `GipformerASR` (`sherpa-onnx`, `modified_beam_search`) on CPU, and executes the `E1P` agent loop with `temperature=0` inside a `27s` per-sample deadline.
- **Offline data prep & training** ([`scripts/data/`](scripts/data/), [`scripts/train/train_agent_sft.py`](scripts/train/train_agent_sft.py)): builds `3,432` SFT trajectories from `1,545` `TRAIN` tasks and trains `sft_v4_final` (`r=16`, `alpha=32`, `lr=1e-4`, `2` epochs, `bf16_base=true`, `seed=3407`). Not executed at scoring time.

See [`pipeline.md`](pipeline.md) for the full module-by-module breakdown.

---

## Artifact Provenance & External Dependencies

Frozen checksums and build metadata:
[`docker_submission_manifest.json`](manifests/docker_submission_manifest.json) · [`frozen_files_manifest.json`](manifests/frozen_files_manifest.json) · [`image_metadata.json`](manifests/image_metadata.json) · [`training_config.json`](manifests/training_config.json) · [`training_identity.json`](manifests/training_identity.json)

| Artifact | Details |
| --- | --- |
| Submitted Archive | `zac2026_ZALAI.tar.gz` (`17,106,177,614` bytes) |
| Archive SHA-256 | `7c4e2c1cc866cf1851425ba367fb4ab6b7a6cfbe2923a3a853b811a09f2dd573` |
| Archive MD5 | `ca1ee541b3fae762ea05bfc4caeba7db` |
| Docker Image | `zac2026_lifemate_zalai:v1` (`sha256:79db8d88aac7fa8b1342ae6900da4385919332ee2c1b41f2d8497c8db66b3f33`) |
| Base LLM | `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| LoRA Adapter | `sft_v4_final` (`adapter_model.safetensors` SHA-256 `a4dced8fd30cade7c9ca91e486e17f8d23a4bd714361feacead8d058f3f86f5f`) |
| ASR Model | `asr-gipformer` (Gipformer 1.5 68M RNN-T ONNX, fine-tuned) |

- **Included in Git**: `src/lifemate/`, `configs/final_v4.sh`, `configs/splits/validation_ids.json`, `docker/`, `scripts/`, `tests/`, and `manifests/`.
- **Required Locally (excluded from Git)**: model weights (`models/`, `outputs/`, or `zac2026_ZALAI.tar.gz` — no public download link hosted) and the competition dataset/`zaic_tools`. *(Note: `configs/release.sh` in `frozen_files_manifest.json` and historical comments is not needed at runtime; `docker/flags.sh` sources `configs/final_v4.sh` directly.)*

---

## Quickstart

### 1. Run CPU Unit Tests

```bash
PYTHONPATH=src:. python3 -m unittest discover -s tests -v
```

### 2. Restore Weights

**From the submitted Docker archive:**

```bash
python3 scripts/setup/restore_weights_from_archive.py \
  --archive /path/to/zac2026_ZALAI.tar.gz \
  --out outputs/final_v4/zalai_v4_sg1_stage
```

*(Add `--skip-load` if `zac2026_lifemate_zalai:v1` is already loaded, or `--only lora` / `--only asr` for a subset.)*

**Or from Hugging Face base + local V4 release folder:**

```bash
bash scripts/setup/get_models.sh
python3 scripts/setup/stage_zalai_v4_docker.py \
  --base models/qwen3.5-4b \
  --v4-release outputs/final_v4/docker_release \
  --out outputs/final_v4/zalai_v4_sg1_stage
```

### 3. Build, Offline Test & Export (Docker + GPU)

```bash
TEAM=ZALAI bash docker/build.sh build
TEAM=ZALAI DATA=/path/to/public_test OUT_DIR=./result_docker_v1 bash docker/build.sh test
TEAM=ZALAI ARCHIVE=./zac2026_ZALAI.tar.gz bash docker/build.sh export
```

### 4. Reproduce V4 SFT Data & Training (Optional)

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

## Repository Layout

```text
.
├── configs/        # Frozen V4 config (final_v4.sh) & validation split IDs
├── docker/         # Dockerfile, build/test/export, flags, predict.sh & notebook
├── manifests/      # Checksums, image metadata, & training identity
├── scripts/        # Data builders, QLoRA/bf16 trainer, setup, & local eval
├── src/lifemate/   # Frozen inference package
├── tests/          # Unit tests (core, schema guidance, V4 data, Docker build)
├── AGENTS.md       # Workspace rules (with baseline-0 vs V4 notes)
├── pipeline.md     # Detailed pipeline & training documentation
└── pyproject.toml
```
