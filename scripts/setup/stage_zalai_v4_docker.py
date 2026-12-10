#!/usr/bin/env python3
"""Create a clean, isolated Docker staging tree for ZALAI V4 + schema guidance."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

BASE_MODEL_FILES = (
    "LICENSE",
    "README.md",
    "chat_template.jinja",
    "config.json",
    "merges.txt",
    "model.safetensors-00001-of-00002.safetensors",
    "model.safetensors-00002-of-00002.safetensors",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)

EXPECTED_BASE_SHA256 = {
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}

EXPECTED_ASR_SHA256 = {
    "bpe.model": "289dbb44527c13c419ae3a4d8ce6a349f01a97f8777e69934a77e3692d2f10db",
    "config.json": "c14c8b1b7f54c329eb7a96f0729f4c4ae3687b91b65a4816b7386e34fc6192c2",
    "decoder.onnx": "b716980989e5357c8d8c955713d46b23de3127a43307f473be549ca3732f4df6",
    "encoder.onnx": "0635fd70fb209a5467edd7375e2f71ea562f57c1ba9eea9378fc5a4be46477b9",
    "joiner.onnx": "695a42490790a37bc680161a112c43c695608f2fa5e4b61a558cb465a8931913",
    "lifemate_manifest.json": "84591419bb4ffa8636236aa6c48e4174417852ac4faa2d04649840fe965f695a",
    "tokens.txt": "f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15",
}

EXPECTED_LORA_SHA256 = {
    "README.md": "9aefe9a233469f20931bb12cd652fa6cd7195c755e7bbf805d20526e73f7ebe0",
    "adapter_config.json": "b679a932f965cd29dbf8e3ced120ec33804c6395e2aeabd58dc1169a06e0e3a3",
    "adapter_model.safetensors": "a4dced8fd30cade7c9ca91e486e17f8d23a4bd714361feacead8d058f3f86f5f",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "tokenizer_config.json": "ed91dbfe24abeb87d9617a90571b13cf4c5a0e485a3e602b36ee14fe09b62380",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_verified_dir(src_dir: Path, dst_dir: Path, expected_hashes: dict[str, str], check_hashes: bool) -> dict[str, dict]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"missing source directory: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    recorded: dict[str, dict] = {}
    for name, expected_sha in sorted(expected_hashes.items()):
        src = src_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"missing required artifact file: {src}")
        actual_sha = sha256_file(src)
        if check_hashes and actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {src}: expected {expected_sha}, got {actual_sha}")
        dst = dst_dir / name
        shutil.copyfile(src, dst)
        dst.chmod(0o644)
        recorded[name] = {"sha256": actual_sha, "bytes": dst.stat().st_size}
    return recorded


def stage(stage_root: Path, base_dir: Path, v4_release: Path, check_hashes: bool = True, copy_base: bool = False) -> dict:
    """Populate a clean staging directory with only pinned base, one V4 LoRA, and release ASR."""
    if not base_dir.is_dir():
        raise FileNotFoundError(f"missing base model dir: {base_dir}")
    meta_file = base_dir / ".cache/huggingface/download/config.json.metadata"
    meta_revision = meta_file.read_text(encoding="utf-8").splitlines()[0].strip() if meta_file.is_file() else None
    if meta_revision is not None and meta_revision != BASE_REVISION:
        raise ValueError(f"base revision mismatch: expected {BASE_REVISION}, got {meta_revision}")

    if stage_root.exists():
        shutil.rmtree(stage_root)
    llm_base_dst = stage_root / "llm_base"
    models_dst = stage_root / "models"
    llm_base_dst.mkdir(parents=True, exist_ok=True)
    models_dst.mkdir(parents=True, exist_ok=True)

    base_manifest: dict[str, dict] = {}
    for name in BASE_MODEL_FILES:
        src = (base_dir / name).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"missing base model file: {base_dir / name}")
        if check_hashes and name in EXPECTED_BASE_SHA256:
            actual_sha = sha256_file(src)
            if actual_sha != EXPECTED_BASE_SHA256[name]:
                raise ValueError(f"SHA-256 mismatch for {src}: expected {EXPECTED_BASE_SHA256[name]}, got {actual_sha}")
            base_manifest[name] = {"sha256": actual_sha, "bytes": src.stat().st_size}
        else:
            base_manifest[name] = {"bytes": src.stat().st_size}
        dst = llm_base_dst / name
        if copy_base:
            shutil.copyfile(src, dst)
            dst.chmod(0o644)
        else:
            os.symlink(os.path.relpath(src, llm_base_dst.resolve()), dst)

    asr_manifest = _copy_verified_dir(v4_release / "asr-gipformer", models_dst / "asr-gipformer", EXPECTED_ASR_SHA256, check_hashes)
    lora_manifest = _copy_verified_dir(v4_release / "llm-lora-v4", models_dst / "llm-lora-v4", EXPECTED_LORA_SHA256, check_hashes)

    manifest = {
        "stage_root": str(stage_root),
        "base_model_source": str(base_dir),
        "base_model_revision": meta_revision or BASE_REVISION,
        "base_revision_verified_from_metadata": meta_revision == BASE_REVISION,
        "v4_release_source": str(v4_release),
        "asr_provenance_note": "Release ASR copied with unchanged ONNX checksums; upstream origin/cutoff compliance unverified.",
        "models_subdirs": sorted(p.name for p in models_dst.iterdir()),
        "llm_base": base_manifest,
        "asr_gipformer": asr_manifest,
        "llm_lora_v4": lora_manifest,
    }
    (stage_root / "stage_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, default=Path("outputs/final_v4/zalai_v4_sg1_stage"))
    parser.add_argument("--base-dir", type=Path, default=Path("models/qwen3.5-4b"))
    parser.add_argument("--v4-release", type=Path, default=Path("outputs/final_v4/docker_release"))
    parser.add_argument("--copy-base", action="store_true")
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()
    manifest = stage(args.stage_root, args.base_dir, args.v4_release, check_hashes=not args.skip_hash_check, copy_base=args.copy_base)
    print(json.dumps({"stage_root": manifest["stage_root"], "models_subdirs": manifest["models_subdirs"], "base_revision_verified": manifest["base_revision_verified_from_metadata"]}, indent=2))


if __name__ == "__main__":
    main()
