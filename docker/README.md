# LifeMate Final V4 Solution (Zalo AI Challenge 2026, Track 1)

Final submitted image (`zac2026_lifemate_zalai:v1`, `v4_sg1`): single-LoRA **Qwen3.5-4B** (`sft_v4_final` / `llm-lora-v4`) + **Gipformer 1.5 68M RNN-T** ASR + `E1P` orchestration with schema guidance (`LIFEMATE_SCHEMA_GUIDANCE=1`).

## Run

```bash
bash /code/predict.sh        # no arguments: reads /data/<split>, writes /result/submission.jsonl
bash /code/start_jupyter.sh  # JupyterLab on port 9777 (password zac2026) for predict_notebook.ipynb
```

Configuration is frozen via `/code/configs/final_v4.sh` and `/code/flags.sh` (`LIFEMATE_SUBMISSION_CONFIG=v4`, `LIFEMATE_SCHEMA_GUIDANCE=1`, `--dtype bfloat16`, `--max-model-len 16384`, `--seed 42`, `--max-loras 1`).

1. `predict.sh` starts a local vLLM server on `127.0.0.1:8000` (loopback only; container runs with `--network none`) serving the base model and single LoRA adapter `sft_v4_final`.
2. It runs samples sequentially in file order with `python3 -m lifemate.docker_predict`.
3. `predict_notebook.ipynb` executes the same code path cell by cell and writes `/result/jupyter_submission.jsonl`.

| Output | Content |
| --- | --- |
| `/result/submission.jsonl` | One line per sample: `id`, `tool_calls`, `state_hash`, `time` (ms). Flushed after every sample |
| `/result/logs/trace.jsonl` | Every LLM turn, proposed/executed tool calls, memory/context events, and sample termination |
| `/result/logs/vllm.log` | vLLM server log |

## Models

| Model | Source / Role | Parameters / Precision |
| --- | --- | ---: |
| Base LLM (`--language-model-only`) | `Qwen/Qwen3.5-4B` @ `851bf6e8`, Apache-2.0 | 4.21B (`bfloat16`, 16,384 ctx) |
| Single LoRA adapter `llm-lora-v4` (`sft_v4_final`) | Full-TRAIN V4 SFT (3,432 rows, 858 steps, r=16, alpha=32) | 32.5M |
| ASR `asr-gipformer` | `g-group-ai-lab/gipformer1.5-68M-rnnt` fine-tuned ONNX (CPU, 8 threads) | 69.7M |

## Pipeline

1. **ASR:** Gipformer ONNX on CPU (`sherpa-onnx`, modified beam search, 8 threads), lower-cased transcripts.
2. **Prompt (`E1P` + Schema Guidance):** Single merged system prompt (`LIFEMATE_MERGE_SYSTEM=1`), read-only conversation history, context (time, location, profile, weekday calendar, installed Vietnamese app descriptions), schema guidance constraints, and tool JSON schemas.
3. **Agent Loop:** Up to 10 turns, greedy decoding (`temperature=0`), 27s per-sample deadline (ASR included), schema + `x-ref` validation, duplicate call prevention, and read retry cap = 2.
