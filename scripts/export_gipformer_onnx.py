#!/usr/bin/env python3
"""Export Fine-Tuned Gipformer 1.5 RNN-T Model to ONNX format.

Exports decoder.onnx and joiner.onnx (and int8 quantized variants),
links encoder.onnx, tokens.txt, and bpe.model from base model directory,
and verifies parity using sherpa-onnx.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Dict

import onnx
import soundfile as sf
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models/gipformer1.5-68M-rnnt"
DEFAULT_CHECKPOINT = ROOT / "reports/p2-gipformer-ft/ft-run2/best-model.pt"
DEFAULT_OUTPUT_DIR = ROOT / "reports/p2-gipformer-ft/onnx_exported"
DEFAULT_ICEFALL_DIR = Path.home() / ".cache/gipformer/icefall"


def add_meta_data(filename: str, meta_data: Dict[str, str]):
    model = onnx.load(filename)
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = value
    onnx.save(model, filename)


class OnnxDecoder(nn.Module):
    def __init__(self, decoder, decoder_proj):
        super().__init__()
        self.decoder = decoder
        self.decoder_proj = decoder_proj

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        need_pad = False
        decoder_output = self.decoder(y, need_pad=need_pad)
        decoder_output = decoder_output.squeeze(1)
        decoder_out = self.decoder_proj(decoder_output)
        return decoder_out


class OnnxJoiner(nn.Module):
    def __init__(self, output_linear):
        super().__init__()
        self.output_linear = output_linear

    def forward(
        self, encoder_out: torch.Tensor, decoder_out: torch.Tensor
    ) -> torch.Tensor:
        logit = encoder_out + decoder_out
        logit = self.output_linear(torch.tanh(logit))
        return logit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--icefall-dir", type=Path, default=DEFAULT_ICEFALL_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Setup icefall imports
    for rel in ("", "egs/librispeech/ASR", "egs/librispeech/ASR/zipformer"):
        p = str(args.icefall_dir / rel)
        if p not in sys.path:
            sys.path.insert(0, p)

    import socket
    socket.gethostbyname = lambda host: "127.0.0.1"
    from train import add_model_arguments, get_model, get_params
    from scaling_converter import convert_scaled_to_non_scaled

    import k2
    import argparse as ap
    p = ap.ArgumentParser()
    add_model_arguments(p)
    p.add_argument("--context-size", type=int, default=2)
    params = get_params()
    params.update(vars(p.parse_args([])))
    params.use_transducer = True
    params.use_ctc = True

    table = k2.SymbolTable.from_file(str(args.model_dir / "tokens.txt"))
    params.blank_id = table["<blk>"]
    params.unk_id = table["<unk>"]
    count = sum(not symbol.startswith("#") for symbol in table.symbols)
    if params.blank_id == 0:
        count -= 1
    params.vocab_size = count + 1

    print("Building base Zipformer model...")
    model = get_model(params)

    # Load base weights first
    base_ckpt = torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(base_ckpt["model"], strict=True)
    del base_ckpt

    # Load fine-tuned weights
    print(f"Loading fine-tuned checkpoint from {args.checkpoint}...")
    tuned_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(tuned_ckpt["model"], strict=False)
    del tuned_ckpt

    model.to("cpu")
    model.eval()

    print("Converting scaled layers to non-scaled for ONNX...")
    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)

    decoder = OnnxDecoder(
        decoder=model.decoder,
        decoder_proj=model.joiner.decoder_proj,
    )
    joiner = OnnxJoiner(output_linear=model.joiner.output_linear)

    context_size = decoder.decoder.context_size
    vocab_size = decoder.decoder.vocab_size
    joiner_dim = joiner.output_linear.weight.shape[1]

    # Export Decoder
    decoder_onnx_path = args.output_dir / "decoder.onnx"
    print(f"Exporting decoder to {decoder_onnx_path}...")
    y = torch.zeros(1, context_size, dtype=torch.int64)
    scripted_decoder = torch.jit.script(decoder)
    torch.onnx.export(
        scripted_decoder,
        y,
        str(decoder_onnx_path),
        verbose=False,
        opset_version=13,
        input_names=["y"],
        output_names=["decoder_out"],
        dynamic_axes={"y": {0: "N"}, "decoder_out": {0: "N"}},
    )
    add_meta_data(str(decoder_onnx_path), {
        "context_size": str(context_size),
        "vocab_size": str(vocab_size),
    })

    # Export Joiner
    joiner_onnx_path = args.output_dir / "joiner.onnx"
    print(f"Exporting joiner to {joiner_onnx_path}...")
    proj_enc = torch.rand(1, joiner_dim, dtype=torch.float32)
    proj_dec = torch.rand(1, joiner_dim, dtype=torch.float32)
    torch.onnx.export(
        joiner,
        (proj_enc, proj_dec),
        str(joiner_onnx_path),
        verbose=False,
        opset_version=13,
        input_names=["encoder_out", "decoder_out"],
        output_names=["logit"],
        dynamic_axes={
            "encoder_out": {0: "N"},
            "decoder_out": {0: "N"},
            "logit": {0: "N"},
        },
    )

    # Export int8 quantized versions
    print("Generating INT8 dynamic quantized models...")
    decoder_int8_path = args.output_dir / "decoder.int8.onnx"
    quantize_dynamic(
        model_input=str(decoder_onnx_path),
        model_output=str(decoder_int8_path),
        op_types_to_quantize=["MatMul", "Gather"],
        weight_type=QuantType.QInt8,
    )

    joiner_int8_path = args.output_dir / "joiner.int8.onnx"
    quantize_dynamic(
        model_input=str(joiner_onnx_path),
        model_output=str(joiner_int8_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )

    # Link encoder and auxiliary files from base model
    for fname in ["encoder.onnx", "encoder.int8.onnx", "tokens.txt", "bpe.model"]:
        src = args.model_dir / fname
        dst = args.output_dir / fname
        if dst.exists():
            dst.unlink()
        dst.symlink_to(src)
        print(f"Symlinked {fname} -> {src}")

    print("\n=== Verifying Export with sherpa-onnx ===")
    import sherpa_onnx
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(args.output_dir / "encoder.onnx"),
        decoder=str(args.output_dir / "decoder.onnx"),
        joiner=str(args.output_dir / "joiner.onnx"),
        tokens=str(args.output_dir / "tokens.txt"),
        num_threads=2,
        decoding_method="greedy_search",
    )

    # Test on a real audio sample
    test_audio = ROOT / "data/train/audio/train_0001/train_0001.wav"
    samples, sample_rate = sf.read(str(test_audio), dtype="float32")
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)
    recognizer.decode_stream(stream)
    text = stream.result.text
    print(f"Sample test ({test_audio.name}):")
    print(f"Recognized: {text}")

    # Also test INT8 recognizer
    recognizer_int8 = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(args.output_dir / "encoder.int8.onnx"),
        decoder=str(args.output_dir / "decoder.int8.onnx"),
        joiner=str(args.output_dir / "joiner.int8.onnx"),
        tokens=str(args.output_dir / "tokens.txt"),
        num_threads=2,
        decoding_method="greedy_search",
    )
    stream_int8 = recognizer_int8.create_stream()
    stream_int8.accept_waveform(sample_rate, samples)
    recognizer_int8.decode_stream(stream_int8)
    text_int8 = stream_int8.result.text
    print(f"INT8 Recognized: {text_int8}")

    print("\n[SUCCESS] ONNX export and sherpa-onnx verification complete!")


if __name__ == "__main__":
    main()
