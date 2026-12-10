#!/usr/bin/env python3
"""Restore frozen V4 weights (llm-lora-v4, asr-gipformer, llm_base) from zac2026_ZALAI.tar.gz."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "manifests" / "frozen_files_manifest.json"
DEFAULT_STAGE_DIR = REPO_ROOT / "outputs" / "final_v4" / "zalai_v4_sg1_stage"
DEFAULT_IMAGE = "zac2026_lifemate_zalai:v1"

SCOPE_PREFIXES = {
    "lora": ("models/llm-lora-v4/",),
    "asr": ("models/asr-gipformer/",),
    "base": ("models/llm_base/",),
    "all": ("models/llm-lora-v4/", "models/asr-gipformer/", "models/llm_base/"),
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}")
    return proc


def verify_extracted_weights(out_dir: Path, manifest_path: Path, only: str) -> dict[str, str]:
    """Verify SHA-256 hashes of extracted weight files against frozen_files_manifest.json."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prefixes = SCOPE_PREFIXES[only]
    verified: dict[str, str] = {}
    for entry in manifest["files"]:
        rel = entry["relpath"]
        if not any(rel.startswith(p) for p in prefixes):
            continue
        target = out_dir / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing extracted weight file: {target}")
        actual = sha256_file(target)
        if actual != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {target}: expected {entry['sha256']}, got {actual}")
        verified[rel] = actual
    if not verified:
        raise ValueError(f"No matching weight entries found in {manifest_path} for scope '{only}'")
    return verified


def restore_from_archive(
    archive: Path | None,
    out_dir: Path,
    image: str = DEFAULT_IMAGE,
    only: str = "all",
    skip_load: bool = False,
    manifest_path: Path = DEFAULT_MANIFEST,
    docker_bin: str = "docker",
) -> dict[str, object]:
    """Load the submitted archive (unless skip_load), extract weights via stopped container, and verify hashes."""
    if only not in SCOPE_PREFIXES:
        raise ValueError(f"Unsupported --only value '{only}'; choose from {sorted(SCOPE_PREFIXES)}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")

    if not skip_load:
        if archive is None or not archive.is_file():
            raise FileNotFoundError(f"Missing Docker archive: {archive}")
        _run([docker_bin, "load", "-i", str(archive)])

    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    container_id = _run([docker_bin, "create", image]).stdout.strip()
    if not container_id:
        raise RuntimeError(f"docker create returned empty container ID for image {image}")

    try:
        copy_targets = []
        if only in ("all", "lora"):
            copy_targets.append(("/code/models/llm-lora-v4", models_dir / "llm-lora-v4"))
        if only in ("all", "asr"):
            copy_targets.append(("/code/models/asr-gipformer", models_dir / "asr-gipformer"))
        if only in ("all", "base"):
            copy_targets.append(("/code/models/llm_base", out_dir / "llm_base"))

        for src_in_ctr, dst_local in copy_targets:
            if dst_local.exists():
                shutil.rmtree(dst_local)
            _run([docker_bin, "cp", f"{container_id}:{src_in_ctr}", str(dst_local)])

        # Verify against manifest layout: verify_extracted_weights expects models/llm_base when checking base.
        if only in ("all", "base"):
            base_link = models_dir / "llm_base"
            if base_link.is_symlink() or base_link.exists():
                base_link.unlink() if base_link.is_symlink() else shutil.rmtree(base_link)
            base_link.symlink_to(out_dir / "llm_base")
            try:
                verified = verify_extracted_weights(out_dir, manifest_path, only)
            finally:
                if base_link.is_symlink():
                    base_link.unlink()
        else:
            verified = verify_extracted_weights(out_dir, manifest_path, only)
    finally:
        subprocess.run([docker_bin, "rm", "-f", container_id], capture_output=True, text=True)

    return {
        "image": image,
        "out_dir": str(out_dir),
        "only": only,
        "verified_files": len(verified),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=None, help="Path to zac2026_ZALAI.tar.gz")
    parser.add_argument("--out", type=Path, default=DEFAULT_STAGE_DIR, help="Target staging directory")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="Docker image tag inside archive")
    parser.add_argument("--only", choices=("all", "lora", "asr", "base"), default="all", help="Which weight group to restore")
    parser.add_argument("--skip-load", action="store_true", help="Skip docker load if image is already loaded")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to frozen_files_manifest.json")
    parser.add_argument("--docker-bin", default="docker", help="Docker binary path")
    args = parser.parse_args()

    result = restore_from_archive(
        archive=args.archive,
        out_dir=args.out,
        image=args.image,
        only=args.only,
        skip_load=args.skip_load,
        manifest_path=args.manifest,
        docker_bin=args.docker_bin,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
