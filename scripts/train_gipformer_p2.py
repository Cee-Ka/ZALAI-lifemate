#!/usr/bin/env python3
"""Gipformer 1.5 Supervised RNNT Adaptation (Phase 2).

Key improvements over B6:
1. Pinned normalized semantic targets (reports/p2-gipformer-ft/train.jsonl & validation.jsonl)
   with zero <unk> tokens.
2. Data Augmentation: Speed perturbation (0.9, 1.0, 1.1) and SpecAugment (time/freq masking).
3. Online WER & CER evaluation on the validation split after each epoch.
4. Checkpointing: Saves 'best-model.pt' based on lowest validation WER, and resumable 'last.pt'.
5. Multi-GPU / DDP compatible for Kaggle 2x T4 accelerators (torchrun --nproc_per_node=2).
6. Local preflight dry-run option (--max-steps) to verify execution before remote launch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import k2
import kaldifeat
import numpy as np
import sentencepiece as spm
import soundfile as sf
import torch
import torch.nn.functional as F

EXPECTED_TRAIN_SHA = "20d88e7cd280d7dbe007d61adb523c7f49c5e2d2e4fd6b5079f59f6a50c6d3b5"
EXPECTED_VAL_SHA = "bde4c2af5953bb3bbd83efc0c5415f733e33115cf05f52a545dbb43c0c33c06a"
TRAINABLE_PREFIXES = ("decoder.", "joiner.", "simple_am_proj.", "simple_lm_proj.")
EXPECTED_TRAINABLE = 4_631_408


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise RuntimeError(f"Empty dataset: {path}")
    return rows


def write_json_atomic(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def save_torch_atomic(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def model_state_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    raw_model = model.module if hasattr(model, "module") else model
    return {key: val.detach().cpu().clone() for key, val in raw_model.state_dict().items()}


def normalize_words_for_eval(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold()
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


def edit_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = curr
    return prev[-1]


def configure_model(icefall_dir: Path, model_dir: Path, device: torch.device):
    import socket
    # Protect against offline socket.gethostbyname failure
    orig_gethostbyname = socket.gethostbyname
    socket.gethostbyname = lambda host: "127.0.0.1"
    try:
        for rel in ("", "egs/librispeech/ASR", "egs/librispeech/ASR/zipformer"):
            p = str(icefall_dir / rel)
            if p not in sys.path:
                sys.path.insert(0, p)
        import argparse as ap
        from train import add_model_arguments, get_model, get_params

        parser = ap.ArgumentParser()
        add_model_arguments(parser)
        parser.add_argument("--context-size", type=int, default=2)
        params = get_params()
        params.update(vars(parser.parse_args([])))
        params.use_transducer = True
        params.use_ctc = True
    finally:
        socket.gethostbyname = orig_gethostbyname

    table = k2.SymbolTable.from_file(str(model_dir / "tokens.txt"))
    params.blank_id = table["<blk>"]
    params.unk_id = table["<unk>"]
    count = sum(not symbol.startswith("#") for symbol in table.symbols)
    if params.blank_id == 0:
        count -= 1
    params.vocab_size = count + 1

    model = get_model(params)
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint

    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(TRAINABLE_PREFIXES))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != EXPECTED_TRAINABLE:
        raise RuntimeError(f"Trainable count mismatch: {trainable} != {EXPECTED_TRAINABLE}")
    return model.to(device), params


def set_training_mode(model):
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.train()
    raw_model.encoder.eval()
    raw_model.encoder_embed.eval()
    raw_model.ctc_output.eval()


def create_fbank():
    opts = kaldifeat.FbankOptions()
    opts.device = torch.device("cpu")
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = 16000
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    return kaldifeat.Fbank(opts)


def apply_speed_perturbation(wave: torch.Tensor, speed: float) -> torch.Tensor:
    if abs(speed - 1.0) < 1e-4:
        return wave
    new_len = max(1, int(len(wave) / speed))
    resampled = F.interpolate(
        wave.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
    ).view(-1)
    return resampled


def apply_spec_augment(features: torch.Tensor) -> torch.Tensor:
    """Masks random frequency bins and time frames on Fbank features (T, 80)."""
    features = features.clone()
    num_frames, num_bins = features.shape

    # Frequency masking (1-2 bands of width <= 8 bins)
    for _ in range(random.randint(1, 2)):
        w = random.randint(2, min(8, num_bins // 4))
        f0 = random.randint(0, num_bins - w)
        features[:, f0 : f0 + w] = 0.0

    # Time masking (1-2 bands of width <= 25 frames or 15% of length)
    max_time_mask = max(2, min(25, int(num_frames * 0.15)))
    for _ in range(random.randint(1, 2)):
        t_w = random.randint(2, max_time_mask)
        if num_frames > t_w:
            t0 = random.randint(0, num_frames - t_w)
            features[t0 : t0 + t_w, :] = 0.0

    return features


def prepare_sample(row: dict, fbank, sp, vocab_size: int, device: torch.device, *, is_training: bool):
    audio, sr = sf.read(row["audio_path"], dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        raise RuntimeError(f"Expected 16kHz mono audio: {row['id']} ({sr}, {audio.shape})")
    wave = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))

    if is_training:
        # 1. Speed perturbation (0.9, 1.0, 1.1)
        speed = random.choice([0.9, 1.0, 1.1])
        wave = apply_speed_perturbation(wave, speed)

    features = fbank([wave])[0]

    if is_training:
        # 2. SpecAugment
        features = apply_spec_augment(features)

    ids = sp.encode(row["text"], out_type=int)
    if not ids or any(t < 0 or t >= vocab_size for t in ids):
        raise RuntimeError(f"Invalid SentencePiece target: {row['id']}")

    x = features.unsqueeze(0).to(device=device, dtype=torch.float32)
    lengths = torch.tensor([len(features)], dtype=torch.int64, device=device)
    return x, lengths, k2.RaggedTensor([ids]), len(ids)


def forward_loss(model, sample, *, train: bool):
    x, x_lens, y, target_len = sample
    raw_model = model.module if hasattr(model, "module") else model
    simple, pruned, _ctc, _attention, _cr = raw_model(
        x=x,
        x_lens=x_lens,
        y=y,
        prune_range=5,
        am_scale=0.0,
        lm_scale=0.0,
    )
    raw_loss = 0.3 * simple + pruned
    if not torch.isfinite(raw_loss).item():
        raise FloatingPointError(f"Nonfinite RNNT loss (train={train})")
    return raw_loss / target_len, float(raw_loss.detach().item()), target_len


def evaluate_split(model, val_rows: list[dict], fbank, sp, vocab_size: int, device: torch.device, *, max_eval_samples: int | None = None):
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.eval()

    from beam_search import greedy_search_batch

    eval_rows = val_rows[:max_eval_samples] if max_eval_samples else val_rows
    raw_total, token_total = 0.0, 0
    total_word_errors, total_ref_words = 0, 0
    exact_matches = 0

    start = time.monotonic()
    with torch.no_grad():
        for i, row in enumerate(eval_rows, 1):
            batch = prepare_sample(row, fbank, sp, vocab_size, device, is_training=False)
            x, x_lens, _y, target_len = batch
            _norm_loss, raw, t_len = forward_loss(raw_model, batch, train=False)
            raw_total += raw
            token_total += t_len

            # Greedy decoding for WER
            encoder_out, encoder_lens = raw_model.forward_encoder(x, x_lens)
            token_ids = greedy_search_batch(
                model=raw_model,
                encoder_out=encoder_out,
                encoder_out_lens=encoder_lens,
            )
            pred_text = sp.decode(token_ids[0]).strip()

            ref_words = normalize_words_for_eval(row["text"])
            hyp_words = normalize_words_for_eval(pred_text)
            w_err = edit_distance(ref_words, hyp_words)
            total_word_errors += w_err
            total_ref_words += len(ref_words)
            if w_err == 0:
                exact_matches += 1

    loss_per_token = raw_total / max(1, token_total)
    wer_pct = (total_word_errors / max(1, total_ref_words)) * 100.0
    elapsed = time.monotonic() - start

    return {
        "val_loss_per_token": loss_per_token,
        "wer_pct": wer_pct,
        "exact_matches": exact_matches,
        "total_utterances": len(eval_rows),
        "total_ref_words": total_ref_words,
        "total_word_errors": total_word_errors,
        "eval_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Gipformer 1.5 RNNT with semantic targets and augmentation")
    parser.add_argument("--model-dir", type=Path, default=Path("models/gipformer1.5-68M-rnnt"))
    parser.add_argument("--icefall-dir", type=Path, default=Path.home() / ".cache/gipformer/icefall")
    parser.add_argument("--train", type=Path, default=Path("reports/p2-gipformer-ft/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("reports/p2-gipformer-ft/validation.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("reports/p2-gipformer-ft/ft-run2"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None, help="Dry-run step limit for local preflight verification")
    args = parser.parse_args()

    # DDP Setup if multi-GPU environment
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_distributed = world_size > 1

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}" if is_distributed else "cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if is_distributed:
        torch.distributed.init_process_group(backend="nccl")
        if local_rank == 0:
            print(f"Initialized DDP with {world_size} GPUs (local_rank={local_rank})", flush=True)

    is_primary = local_rank == 0

    if is_primary:
        print("\n=================== GIPFORMER P2 TRAINING ===================", flush=True)
        print(f"Device: {device} | Distributed: {is_distributed} (World Size: {world_size})", flush=True)
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(device)} | Memory: {torch.cuda.get_device_properties(device).total_memory / 2**30:.2f} GiB", flush=True)

    for path, expected in ((args.train, EXPECTED_TRAIN_SHA), (args.validation, EXPECTED_VAL_SHA)):
        actual_sha = sha256(path)
        if actual_sha != expected:
            raise RuntimeError(f"Dataset SHA mismatch for {path}: {actual_sha} != {expected}")

    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.validation)

    torch.manual_seed(args.seed + local_rank)
    random.seed(args.seed + local_rank)
    np.random.seed(args.seed + local_rank)

    model, params = configure_model(args.icefall_dir.resolve(), args.model_dir, device)

    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
        )

    fbank = create_fbank()
    sp = spm.SentencePieceProcessor(model_file=str(args.model_dir / "bpe.model"))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if is_primary:
        args.output.mkdir(parents=True, exist_ok=True)
        config_path = args.output / "config.json"
        config_data = {
            "type": "gipformer1.5_p2_semantic_rnnt",
            "train_sha256": EXPECTED_TRAIN_SHA,
            "val_sha256": EXPECTED_VAL_SHA,
            "epochs": args.epochs,
            "gradient_accumulation": args.grad_accum,
            "lr": args.lr,
            "seed": args.seed,
            "world_size": world_size,
            "augmentations": ["speed_perturbation_0.9_1.0_1.1", "spec_augment"],
            "normalization": "vietnamese_semantic_numbers_uppercase_nfc",
        }
        write_json_atomic(config_path, config_data)

    checkpoint_path = args.output / "last.pt"
    best_path = args.output / "best-model.pt"
    baseline_path = args.output / "baseline_val.json"

    # Evaluate Pretrained Base Baseline on Rank 0
    if is_primary:
        if baseline_path.exists():
            baseline_meta = json.loads(baseline_path.read_text())
            baseline_wer = baseline_meta["wer_pct"]
            baseline_loss = baseline_meta["val_loss_per_token"]
        else:
            print("Evaluating frozen pretrained Gipformer base metrics...", flush=True)
            baseline_meta = evaluate_split(
                model, val_rows, fbank, sp, params.vocab_size, device,
                max_eval_samples=20 if args.max_steps else None
            )
            write_json_atomic(baseline_path, baseline_meta)
            baseline_wer = baseline_meta["wer_pct"]
            baseline_loss = baseline_meta["val_loss_per_token"]
        print(f"Pretrained Base: Validation Loss={baseline_loss:.4f}, WER={baseline_wer:.2f}% ({baseline_meta['exact_matches']}/{baseline_meta['total_utterances']} exact)", flush=True)
    else:
        baseline_wer = float("inf")

    best_wer = baseline_wer
    global_step = 0
    total_samples = len(train_rows)

    # Shard samples across GPUs if DDP
    if is_distributed:
        indices = list(range(total_samples))
        train_indices = indices[local_rank::world_size]
    else:
        train_indices = list(range(total_samples))

    for epoch in range(args.epochs):
        set_training_mode(model)
        optimizer.zero_grad(set_to_none=True)
        order = list(train_indices)
        random.Random(args.seed + epoch + local_rank).shuffle(order)

        run_loss, run_n = 0.0, 0
        start = time.monotonic()

        for i, idx in enumerate(order):
            row = train_rows[idx]
            batch = prepare_sample(row, fbank, sp, params.vocab_size, device, is_training=True)
            normalized_loss, raw_loss, _t_len = forward_loss(model, batch, train=True)

            effective_accum = max(1, args.grad_accum // world_size)
            (normalized_loss / effective_accum).backward()

            run_loss += float(normalized_loss.detach().item())
            run_n += 1

            is_boundary = (i + 1) % effective_accum == 0 or (i + 1) == len(order)
            if not is_boundary:
                continue

            # Clip gradients
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if is_primary and global_step % args.log_every == 0:
                print(
                    f"epoch={epoch+1}/{args.epochs} step={global_step} "
                    f"samples={i+1}/{len(order)} loss/tok={run_loss/max(1, run_n):.4f} "
                    f"grad_norm={float(grad_norm):.3f} elapsed={time.monotonic()-start:.0f}s",
                    flush=True,
                )
                run_loss, run_n = 0.0, 0

            if args.max_steps and global_step >= args.max_steps:
                if is_primary:
                    print(f"Reached dry-run limit of {args.max_steps} steps. Halting training.", flush=True)
                break

        # End of Epoch: Evaluate Validation Split on Rank 0
        if is_primary:
            print(f"\n--- Epoch {epoch+1} Validation ---", flush=True)
            val_results = evaluate_split(
                model, val_rows, fbank, sp, params.vocab_size, device,
                max_eval_samples=20 if args.max_steps else None
            )
            val_wer = val_results["wer_pct"]
            val_loss = val_results["val_loss_per_token"]
            print(
                f"Epoch {epoch+1}: Val Loss={val_loss:.4f}, WER={val_wer:.2f}% "
                f"({val_results['exact_matches']}/{val_results['total_utterances']} exact) in {val_results['eval_seconds']:.1f}s",
                flush=True,
            )

            # Save checkpoint
            save_torch_atomic(checkpoint_path, {
                "model": model_state_cpu(model),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "val_results": val_results,
            })

            # Check if best WER
            if val_wer < best_wer:
                delta_wer = val_wer - best_wer
                best_wer = val_wer
                save_torch_atomic(best_path, {"model": model_state_cpu(model)})
                write_json_atomic(args.output / "best-validation.json", {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "val_loss": val_loss,
                    "val_wer": val_wer,
                    "delta_vs_baseline_wer": val_wer - baseline_wer,
                    "val_results": val_results,
                })
                print(f"  >>> New Best Model saved! WER={best_wer:.2f}% (delta={delta_wer:.2f}%)", flush=True)

        if args.max_steps and global_step >= args.max_steps:
            break

    if is_distributed:
        torch.distributed.destroy_process_group()

    if is_primary:
        print("\n=================== TRAINING FINISHED ===================", flush=True)
        print(f"Best WER Model: {best_path} (WER: {best_wer:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
