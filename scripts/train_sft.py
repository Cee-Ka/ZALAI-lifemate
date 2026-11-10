"""Offline LoRA SFT on JSONL conversations from build_sft_dataset.py.

Each line must contain ``messages`` in the same system/user/assistant/tool
format used by ``src.agent.baseline.initial_messages``. Only assistant JSON
action content contributes to the loss; other turns provide context.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.encoding import encode_record as canonical_encode_record, IGNORE_INDEX, ActionCollator

MAX_CONTEXT = 16_384
ACTION_NAMES = {"call_tool", "ask_missing_info", "finish"}


def _messages(record: dict) -> list[dict[str, str]]:
    raw = record.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("record must contain a nonempty messages list")
    messages = []
    for message in raw:
        if not isinstance(message, dict) or message.get("role") not in {
            "system", "user", "assistant", "tool"
        }:
            raise ValueError("each message needs a system/user/assistant/tool role")
        content = message.get("content")
        if isinstance(content, (dict, list)):
            content = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        if not isinstance(content, str):
            raise ValueError("message content must be text or JSON")
        messages.append({"role": message["role"], "content": unicodedata.normalize("NFC", content)})
    return messages


def _is_json_action(content: str) -> bool:
    try:
        action = json.loads(content)
    except (ValueError, TypeError):
        return False
    return isinstance(action, dict) and action.get("action") in ACTION_NAMES


def encode_record(record: dict, tokenizer, max_length: int) -> dict | None:
    """Tokenize a full trajectory and label assistant JSON content and EOS."""
    rec = dict(record)
    messages = _messages(rec)
    rec["messages"] = messages
    loss_mask = rec.get("loss_mask")
    if loss_mask is not None:
        if (not isinstance(loss_mask, list) or len(loss_mask) != len(messages)
                or any(value not in (0, 1) for value in loss_mask)):
            raise ValueError("loss_mask must have one 0/1 value per message")
    else:
        loss_mask = [int(message["role"] == "assistant" and _is_json_action(message["content"]))
                     for message in messages]
    for message, enabled in zip(messages, loss_mask):
        if enabled and (message["role"] != "assistant" or not _is_json_action(message["content"])):
            raise ValueError("loss_mask may select only assistant JSON actions")
    rec["loss_mask"] = loss_mask

    try:
        return canonical_encode_record(rec, tokenizer, max_length=max_length)
    except ValueError as exc:
        msg = str(exc).lower()
        if "exceeds" in msg or "no supervised assistant actions" in msg:
            return None
        raise


def load_records(path: Path, tokenizer, max_length: int) -> tuple[list[dict], int]:
    records = []
    skipped = 0
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                encoded = encode_record(json.loads(line), tokenizer, max_length)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if encoded is None:
                skipped += 1
            else:
                records.append(encoded)
    return records, skipped


def train(args: argparse.Namespace) -> None:
    if args.local_files_only:
        if not args.model_path.is_dir():
            raise FileNotFoundError(f"Local Qwen model directory not found: {args.model_path}")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    if not args.train_jsonl.is_file():
        raise FileNotFoundError(f"Training JSONL not found: {args.train_jsonl}")

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        import numpy as np
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError("LoRA SFT requires torch, transformers, accelerate and peft (the ml extra)") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("LoRA SFT requires a CUDA GPU; CPU training is unsupported")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    source = str(args.model_path.resolve()) if args.model_path.exists() else str(args.model_path)
    config = AutoConfig.from_pretrained(source, local_files_only=args.local_files_only, trust_remote_code=False)
    if config.model_type not in {"qwen2", "qwen3", "qwen3_5"}:
        raise ValueError(f"Expected local Qwen weights, found {config.model_type}")
    tokenizer = AutoTokenizer.from_pretrained(
        source, local_files_only=args.local_files_only, trust_remote_code=False, use_fast=True
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for assistant-only token offsets")
    if config.model_type in {"qwen3", "qwen3_5"} or "qwen3" in source.lower() or "qwen3" in getattr(config, "_name_or_path", "").lower():
        from src.agent.baseline import QWEN3_CHAT_TEMPLATE
        tokenizer.chat_template = QWEN3_CHAT_TEMPLATE
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = args.max_length

    records, skipped = load_records(args.train_jsonl, tokenizer, args.max_length)
    if not records:
        raise ValueError("No usable assistant JSON action records found")
    print(f"Loaded {len(records)} trajectories; skipped {skipped} with no action or overlong context")
    lengths = sorted(len(record["input_ids"]) for record in records)
    print(f"Token lengths: p50={statistics.median(lengths):.0f} "
          f"p90={lengths[int(0.9 * (len(lengths) - 1))]} max={lengths[-1]}")

    has_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability()[0] >= 8
    )
    dtype = torch.bfloat16 if has_bf16 else torch.float16

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    if args.unsloth:
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
        print(f"Loading Qwen model with Unsloth fast kernel acceleration on GPU {local_rank}...")
        try:
            from unsloth import FastLanguageModel
            model, _ = FastLanguageModel.from_pretrained(
                model_name=source,
                max_seq_length=args.max_length,
                dtype=dtype,
                load_in_4bit=args.qlora,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                target_modules=target_modules,
                use_gradient_checkpointing="unsloth",
                random_state=args.seed,
            )
            FastLanguageModel.for_training(model)
        except Exception as exc:
            print(f"FastLanguageModel load failed ({exc}); falling back to FastVisionModel...", flush=True)
            from unsloth import FastVisionModel
            model, _ = FastVisionModel.from_pretrained(
                model_name=source,
                max_seq_length=args.max_length,
                dtype=dtype,
                load_in_4bit=args.qlora,
            )
            model = FastVisionModel.get_peft_model(
                model,
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                finetune_vision_layers=False,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                target_modules=target_modules,
                use_gradient_checkpointing="unsloth",
                random_state=args.seed,
            )
            FastVisionModel.for_training(model)
    elif args.qlora:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig
        print(f"Loading Qwen with QLoRA 4-bit NF4 quantization on GPU {local_rank}...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            source,
            local_files_only=args.local_files_only,
            trust_remote_code=False,
            quantization_config=bnb_config,
            device_map={"": local_rank},
            dtype=dtype,
            attn_implementation="sdpa",
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        for name, module in model.named_modules():
            if "norm" in name.lower() or "embed" in name.lower():
                module.to(dtype)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model = AutoModelForCausalLM.from_pretrained(
            source,
            local_files_only=args.local_files_only,
            trust_remote_code=False,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    parameter_count = model.num_parameters()
    if not 2_500_000_000 <= parameter_count < 5_000_000_000:
        raise ValueError(
            f"Expected a Qwen model with 2.5B-5B parameters (<5B SLM limit); found {parameter_count:,} parameters"
        )

    if not args.unsloth:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            bias="none", task_type="CAUSAL_LM",
            target_modules=target_modules,
        ))

    # Optional Hugging Face Checkpoint Sync Callback
    callbacks = []
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if args.hf_repo and hf_token:
        try:
            from transformers import TrainerCallback
            import huggingface_hub

            class HfCheckpointCallback(TrainerCallback):
                def __init__(self, repo_id: str, token: str):
                    self.repo_id = repo_id
                    self.token = token
                    self.api = huggingface_hub.HfApi(token=token)

                def on_save(self, c_args, state, control, **kwargs):
                    if int(os.environ.get("LOCAL_RANK", 0)) != 0:
                        return
                    checkpoint_dir = Path(c_args.output_dir) / f"checkpoint-{state.global_step}"
                    if checkpoint_dir.is_dir():
                        print(f"[HF_SYNC] Uploading {checkpoint_dir.name} to {self.repo_id}...", flush=True)
                        try:
                            self.api.upload_folder(
                                folder_path=str(checkpoint_dir),
                                path_in_repo=f"checkpoints/{checkpoint_dir.name}",
                                repo_id=self.repo_id,
                                repo_type="model",
                            )
                            print(f"[HF_SYNC] Uploaded {checkpoint_dir.name} successfully!", flush=True)
                        except Exception as e:
                            print(f"[HF_SYNC] Warning: Failed to upload {checkpoint_dir.name}: {e}", flush=True)

                def on_train_end(self, c_args, state, control, **kwargs):
                    if int(os.environ.get("LOCAL_RANK", 0)) != 0:
                        return
                    output_dir = Path(c_args.output_dir)
                    print(f"[HF_SYNC] Uploading final adapter to {self.repo_id}...", flush=True)
                    try:
                        self.api.upload_folder(
                            folder_path=str(output_dir),
                            path_in_repo="final_adapter",
                            repo_id=self.repo_id,
                            repo_type="model",
                        )
                        print("[HF_SYNC] Final adapter uploaded successfully to Hugging Face!", flush=True)
                    except Exception as e:
                        print(f"[HF_SYNC] Warning: Failed to upload final adapter: {e}", flush=True)

            callbacks.append(HfCheckpointCallback(args.hf_repo, hf_token))
            print(f"Configured automatic Hugging Face checkpoint sync to {args.hf_repo}")
        except Exception as e:
            print(f"Warning: Could not initialize HF sync callback: {e}", flush=True)

    class WeightedLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            shift_labels = inputs.pop("shift_labels", None)
            shift_weights = inputs.pop("shift_weights", None)
            loss_weights = inputs.pop("loss_weights", None)

            if shift_labels is not None:
                inputs.pop("labels", None)
                try:
                    outputs = model(**inputs)
                except TypeError:
                    inputs.pop("logits_to_keep", None)
                    outputs = model(**inputs)
                logits = outputs.logits
                loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=IGNORE_INDEX)
                flat_logits = logits.view(-1, logits.size(-1))
                flat_labels = shift_labels.view(-1)
                per_token_loss = loss_fct(flat_logits, flat_labels)
                if shift_weights is not None:
                    flat_weights = shift_weights.view(-1)
                    loss = (per_token_loss * flat_weights).sum() / (flat_weights.sum() + 1e-8)
                else:
                    loss = per_token_loss.mean()
            else:
                inputs.pop("logits_to_keep", None)
                outputs = model(**inputs)
                if loss_weights is not None and "labels" in inputs:
                    logits = outputs.logits
                    labels = inputs["labels"]
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    shift_weights = loss_weights[..., 1:].contiguous()
                    loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=IGNORE_INDEX)
                    flat_logits = shift_logits.view(-1, shift_logits.size(-1))
                    flat_labels = shift_labels.view(-1)
                    flat_weights = shift_weights.view(-1)
                    per_token_loss = loss_fct(flat_logits, flat_labels)
                    loss = (per_token_loss * flat_weights).sum() / (flat_weights.sum() + 1e-8)
                else:
                    loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

    steps_per_epoch = max(1, math.ceil(len(records) / (args.gradient_accumulation_steps * args.per_device_batch_size)))
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        save_strategy="steps" if args.save_steps else "epoch",
        save_steps=args.save_steps if args.save_steps else 500,
        save_total_limit=2,
        logging_steps=10,
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False,
        report_to="none",
        push_to_hub=False,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Ensure model and all submodules are in training mode so gradient checkpointing activates
    model.train()
    torch.cuda.empty_cache()

    # Step 0 Warmup Batch Probe per Job 07 specification
    collator = ActionCollator(tokenizer.pad_token_id, supervised_logits=True)
    probe_batch = collator([records[0]])
    shift_labels = probe_batch.pop("shift_labels", None)
    shift_weights = probe_batch.pop("shift_weights", None)
    probe_batch.pop("labels", None)
    probe_batch = {k: v.to(local_rank) if torch.is_tensor(v) else v for k, v in probe_batch.items()}
    if shift_labels is not None:
        shift_labels = shift_labels.to(local_rank)
    if shift_weights is not None:
        shift_weights = shift_weights.to(local_rank)

    t_probe_start = time.monotonic()
    try:
        probe_out = model(**probe_batch)
    except TypeError:
        probe_batch.pop("logits_to_keep", None)
        probe_out = model(**probe_batch)
    logits = probe_out.logits
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=IGNORE_INDEX)
    flat_logits = logits.view(-1, logits.size(-1))
    flat_labels = shift_labels.view(-1)
    per_token_loss = loss_fct(flat_logits, flat_labels)
    if shift_weights is not None:
        flat_weights = shift_weights.view(-1)
        probe_loss = (per_token_loss * flat_weights).sum() / (flat_weights.sum() + 1e-8)
    else:
        probe_loss = per_token_loss.mean()
    probe_loss_val = float(probe_loss.item())
    if not torch.isfinite(probe_loss):
        raise ValueError(f"Preflight probe loss is not finite: {probe_loss_val}")
    probe_loss.backward()
    t_probe_sec = time.monotonic() - t_probe_start

    lora_grads = sum(1 for n, p in model.named_parameters() if "lora" in n.lower() and p.grad is not None)
    base_grads = sum(1 for n, p in model.named_parameters() if "lora" not in n.lower() and p.grad is not None)
    if lora_grads == 0:
        raise RuntimeError("No gradients reached LoRA modules!")
    if base_grads != 0:
        raise RuntimeError(f"Base model parameters received gradients: {base_grads}")
    model.zero_grad()
    torch.cuda.empty_cache()

    vram_alloc = torch.cuda.max_memory_allocated(local_rank) / (1024**2)
    vram_res = torch.cuda.max_memory_reserved(local_rank) / (1024**2)
    print(f"PREFLIGHT_PROBE_PASSED loss={probe_loss_val:.4f} time={t_probe_sec:.3f}s vram_alloc={vram_alloc:.1f}MiB vram_res={vram_res:.1f}MiB lora_grads={lora_grads}", flush=True)
    warmup_report = {
        "status": "PASSED_FINITE_GRADIENTS",
        "initial_loss": probe_loss_val,
        "probe_seconds": round(t_probe_sec, 3),
        "peak_vram_allocated_mib": round(vram_alloc, 1),
        "peak_vram_reserved_mib": round(vram_res, 1),
        "lora_grads_count": lora_grads,
        "base_grads_count": base_grads,
    }
    (args.output_dir / "warmup_probe.json").write_text(json.dumps(warmup_report, indent=2))

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=records,
        data_collator=collator,
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline assistant-action LoRA SFT for Qwen models (<5B)")
    parser.add_argument("--model-path", type=Path, required=True, help="Local Qwen weight directory")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="JSONL from build_sft_dataset.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="LoRA adapter output directory")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--per-device-batch-size", type=int, default=1, help="Per-device batch size (default: 1)")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8, help="Gradient accumulation steps (default: 8 per Job 07)")
    parser.add_argument("--max-steps", type=int, default=-1, help="Use 20 for a short speed check; -1 trains full epochs")
    parser.add_argument("--save-steps", type=int, default=50, help="Checkpoint interval; set 0 to save only at epoch end")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Learning rate (default: 5e-5 per Job 07)")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Warmup ratio (default: 0.05 per Job 07)")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank (default: 16 per Job 07)")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (default: 32 per Job 07)")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout (default: 0.05 per Job 07)")
    parser.add_argument("--target-modules", type=str, default="q_proj,k_proj,v_proj,o_proj",
                        help="Target attention modules (default: q_proj,k_proj,v_proj,o_proj per Job 07)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qlora", action="store_true", help="Enable 4-bit NF4 QLoRA quantization for memory-constrained GPUs (e.g. Kaggle T4 or local GPU)")
    parser.add_argument("--no-local-files", action="store_true", help="Allow downloading weights from HuggingFace hub instead of strictly requiring local files")
    parser.add_argument("--unsloth", action="store_true", help="Enable Unsloth fast kernel acceleration")
    parser.add_argument("--hf-repo", type=str, default=None, help="Hugging Face repo ID for automated checkpoint syncing")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token (or use HF_TOKEN env var)")
    args = parser.parse_args()
    args.local_files_only = not args.no_local_files
    if not 1 <= args.max_length <= MAX_CONTEXT:
        parser.error(f"--max-length must be between 1 and {MAX_CONTEXT}")
    if args.epochs <= 0 or args.gradient_accumulation_steps <= 0 or args.lora_rank <= 0:
        parser.error("epochs, accumulation steps and LoRA rank must be positive")
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be -1 or positive")
    if args.save_steps < 0:
        parser.error("--save-steps must be nonnegative")
    try:
        train(args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        import traceback
        traceback.print_exc()
        parser.exit(1, f"train_sft: {exc}\n")


if __name__ == "__main__":
    main()
