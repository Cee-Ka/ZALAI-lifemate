#!/usr/bin/env python3
"""Gipformer P2 Paired Evaluation: Pretrained Base vs P2 Finetuned.

Evaluates both models on reports/p2-gipformer-ft/validation.jsonl,
computing paired WER/CER, exact match counts, final vs history breakdown,
and individual sample transcriptions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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

EXPECTED_VAL_SHA = "bde4c2af5953bb3bbd83efc0c5415f733e33115cf05f52a545dbb43c0c33c06a"
EXPECTED_MODEL_PARAMETERS = 69_651_511


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_words(text: str) -> list[str]:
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


def score_pair(reference: str, prediction: str) -> dict:
    ref_words = normalize_words(reference)
    hyp_words = normalize_words(prediction)
    if not ref_words:
        raise RuntimeError("Empty normalized gold reference")
    ref_chars = list(" ".join(ref_words))
    hyp_chars = list(" ".join(hyp_words))
    return {
        "word_errors": edit_distance(ref_words, hyp_words),
        "ref_words": len(ref_words),
        "char_errors": edit_distance(ref_chars, hyp_chars),
        "ref_chars": len(ref_chars),
        "exact": int(ref_words == hyp_words),
    }


def build_model(icefall_dir: Path, model_dir: Path, checkpoint_path: Path, device: torch.device):
    for rel in ("", "egs/librispeech/ASR", "egs/librispeech/ASR/zipformer"):
        p = str(icefall_dir / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    import argparse as ap
    import socket
    orig_gethostbyname = socket.gethostbyname
    socket.gethostbyname = lambda host: "127.0.0.1"
    try:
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
    packed = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = packed["model"] if isinstance(packed, dict) and "model" in packed else packed
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()
    return model


def make_fbank():
    opts = kaldifeat.FbankOptions()
    opts.device = torch.device("cpu")
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = 16000
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    return kaldifeat.Fbank(opts)


def transcribe(model, file_path: Path, fbank, device: torch.device, sp) -> str:
    from beam_search import greedy_search_batch

    audio, sr = sf.read(str(file_path), dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        raise RuntimeError(f"Expected 16kHz mono audio: {file_path}")
    wave = torch.from_numpy(np.ascontiguousarray(audio))
    features = fbank([wave])[0]
    x = features.unsqueeze(0).to(device)
    lengths = torch.tensor([features.shape[0]], dtype=torch.int64, device=device)
    with torch.no_grad():
        encoder_out, encoder_lens = model.forward_encoder(x, lengths)
        token_ids = greedy_search_batch(
            model=model,
            encoder_out=encoder_out,
            encoder_out_lens=encoder_lens,
        )
    return sp.decode(token_ids[0]).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/gipformer1.5-68M-rnnt"))
    parser.add_argument("--candidate", type=Path, default=Path("reports/p2-gipformer-ft/ft-run2/best-model.pt"))
    parser.add_argument("--validation", type=Path, default=Path("reports/p2-gipformer-ft/validation.jsonl"))
    parser.add_argument("--icefall-dir", type=Path, default=Path.home() / ".cache/gipformer/icefall")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/p2-gipformer-ft/ft-run2"))
    args = parser.parse_args()

    assert sha256(args.validation) == EXPECTED_VAL_SHA, "Validation SHA mismatch"
    rows = [json.loads(line) for line in args.validation.read_text(encoding="utf-8").splitlines() if line.strip()]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    fbank = make_fbank()
    sp = spm.SentencePieceProcessor(model_file=str(args.model_dir / "bpe.model"))

    # 1. Evaluate Pretrained
    print("Evaluating Pretrained Base Gipformer...", flush=True)
    base_model = build_model(args.icefall_dir, args.model_dir, args.model_dir / "model.pt", device)
    base_results = []
    t0 = time.monotonic()
    for r in rows:
        pred = transcribe(base_model, Path(r["audio_path"]), fbank, device, sp)
        sc = score_pair(r["text"], pred)
        base_results.append({**r, "prediction": pred, **sc})
    base_time = time.monotonic() - t0
    del base_model
    torch.cuda.empty_cache()

    # 2. Evaluate Candidate
    print("Evaluating P2 Finetuned Candidate...", flush=True)
    cand_model = build_model(args.icefall_dir, args.model_dir, args.candidate, device)
    cand_results = []
    t0 = time.monotonic()
    for r in rows:
        pred = transcribe(cand_model, Path(r["audio_path"]), fbank, device, sp)
        sc = score_pair(r["text"], pred)
        cand_results.append({**r, "prediction": pred, **sc})
    cand_time = time.monotonic() - t0
    del cand_model
    torch.cuda.empty_cache()

    # Compute Aggregate Metrics
    def agg(res_list):
        w_err = sum(r["word_errors"] for r in res_list)
        ref_w = sum(r["ref_words"] for r in res_list)
        c_err = sum(r["char_errors"] for r in res_list)
        ref_c = sum(r["ref_chars"] for r in res_list)
        exact = sum(r["exact"] for r in res_list)
        return {
            "utterances": len(res_list),
            "word_errors": w_err,
            "reference_words": ref_w,
            "character_errors": c_err,
            "reference_characters": ref_c,
            "wer_pct": round((w_err / ref_w) * 100.0, 4),
            "cer_pct": round((c_err / ref_c) * 100.0, 4),
            "exact_matches": exact,
        }

    # Final vs History breakdown
    base_final = [r for r in base_results if r["kind"] == "final"]
    base_hist = [r for r in base_results if r["kind"] != "final"]
    cand_final = [r for r in cand_results if r["kind"] == "final"]
    cand_hist = [r for r in cand_results if r["kind"] != "final"]

    # Paired comparisons
    improved, regressed, tied = 0, 0, 0
    for b, c in zip(base_results, cand_results):
        b_wer = b["word_errors"] / b["ref_words"]
        c_wer = c["word_errors"] / c["ref_words"]
        if c_wer < b_wer:
            improved += 1
        elif c_wer > b_wer:
            regressed += 1
        else:
            tied += 1

    summary = {
        "phase": "P2",
        "dataset": "P2 Gipformer Semantic Validation (453 utterances, 0 <unk>)",
        "pretrained_checkpoint_sha256": sha256(args.model_dir / "model.pt"),
        "finetuned_checkpoint_sha256": sha256(args.candidate),
        "pretrained": agg(base_results),
        "finetuned": agg(cand_results),
        "delta_wer_pp": round(agg(cand_results)["wer_pct"] - agg(base_results)["wer_pct"], 4),
        "delta_cer_pp": round(agg(cand_results)["cer_pct"] - agg(base_results)["cer_pct"], 4),
        "paired_utterances_improved": improved,
        "paired_utterances_regressed": regressed,
        "paired_utterances_tied": tied,
        "final_vs_history": {
            "final": {
                "pretrained": agg(base_final),
                "finetuned": agg(cand_final),
                "delta_wer_pp": round(agg(cand_final)["wer_pct"] - agg(base_final)["wer_pct"], 4),
            },
            "history": {
                "pretrained": agg(base_hist),
                "finetuned": agg(cand_hist),
                "delta_wer_pp": round(agg(cand_hist)["wer_pct"] - agg(base_hist)["wer_pct"], 4),
            },
        },
        "runtime_seconds": {
            "pretrained": round(base_time, 2),
            "finetuned": round(cand_time, 2),
        },
    }

    # Save outputs
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "asr-wer-eval.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (out_dir / "asr-wer-eval-pretrained.jsonl").open("w", encoding="utf-8") as f:
        for r in base_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (out_dir / "asr-wer-eval-finetuned.jsonl").open("w", encoding="utf-8") as f:
        for r in cand_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n================== P2 ASR EVALUATION SUMMARY ==================")
    print(f"Pretrained WER: {summary['pretrained']['wer_pct']}% | Exact: {summary['pretrained']['exact_matches']}/453")
    print(f"Finetuned WER:  {summary['finetuned']['wer_pct']}% | Exact: {summary['finetuned']['exact_matches']}/453")
    print(f"Overall Delta WER: {summary['delta_wer_pp']} pp")
    print(f"Final Turn Delta WER:   {summary['final_vs_history']['final']['delta_wer_pp']} pp ({summary['final_vs_history']['final']['pretrained']['wer_pct']}% -> {summary['final_vs_history']['final']['finetuned']['wer_pct']}%)")
    print(f"History Turn Delta WER: {summary['final_vs_history']['history']['delta_wer_pp']} pp ({summary['final_vs_history']['history']['pretrained']['wer_pct']}% -> {summary['final_vs_history']['history']['finetuned']['wer_pct']}%)")
    print(f"Paired comparison: {improved} improved, {regressed} regressed, {tied} tied")


if __name__ == "__main__":
    main()
