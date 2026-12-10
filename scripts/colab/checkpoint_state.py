"""Pure-Python checkpoint manifest, integrity, provenance, and resume validator for Phase 4 SFT.

Zero heavy ML dependencies (no torch/transformers/unsloth imports, no pickle loading) so both
Colab runtime scripts and CPU/mock test suites share the exact same validation code paths.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CHECKPOINT_MANIFEST_NAME = "lifemate_checkpoint_manifest.json"
CHECKPOINT_COMPLETE_MARKER = "lifemate_checkpoint.complete"
TRAINING_COMPLETE_MARKER = "lifemate_training_complete.json"
STOP_REQUESTED_FILE = "STOP_REQUESTED.json"
STOP_EXIT_CODE = 75

CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")

CANONICAL_HYPERPARAM_KEYS = (
    "r",
    "alpha",
    "lr",
    "epochs",
    "max_steps",
    "batch",
    "grad_accum",
    "max_len",
    "fuzzy_weight",
    "bf16_base",
    "seed",
    "init_adapter",
)

REQUIRED_CHECKPOINT_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "training_args.bin",
)

TRACKED_DEPENDENCY_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "datasets",
    "bitsandbytes",
    "unsloth",
    "unsloth_zoo",
)

TOKENIZER_IDENTITY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _ensure_no_symlink_components(base: Path, target: Path) -> None:
    """Reject symlinks at base, intermediate segments, or target itself."""
    if base.is_symlink():
        raise ValueError(f"Symlink path rejected: {base}")
    rel = target.relative_to(base) if target != base else Path(".")
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink component rejected: {cur}")


def safe_join_under(root: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside root without symlinks or parent-directory traversal."""
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    p = Path(rel_path)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts):
        raise ValueError(f"Path traversal or invalid segment in {rel_path!r}")
    root_real = root.resolve()
    if root.is_symlink():
        raise ValueError(f"Root directory must not be a symlink: {root}")
    candidate = root / p
    _ensure_no_symlink_components(root, candidate)
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_real):
        raise ValueError(f"Path escapes root directory: {rel_path!r}")
    return candidate


def collect_dependency_versions(
    packages: tuple[str, ...] = TRACKED_DEPENDENCY_PACKAGES,
    *,
    python_executable: Path | str | None = None,
    timeout_sec: float = 30.0,
) -> dict[str, str | None]:
    """Collect installed distribution versions from the specified Python environment (or current interpreter)."""
    if python_executable is not None:
        py_path = Path(python_executable)
        if not py_path.is_file():
            raise FileNotFoundError(f"Training python executable not found: {py_path}")
        # Do not resolve symlinks: two virtualenvs sharing one base binary have distinct pyvenv.cfg/site-packages.
        if os.path.abspath(str(py_path)) != os.path.abspath(sys.executable):
            probe = (
                "import importlib.metadata, json, sys\n"
                "pkgs = json.loads(sys.argv[1])\n"
                "out = {}\n"
                "for p in pkgs:\n"
                "    try:\n"
                "        out[p] = importlib.metadata.version(p)\n"
                "    except importlib.metadata.PackageNotFoundError:\n"
                "        out[p] = None\n"
                "print(json.dumps(out))\n"
            )
            proc = subprocess.run(
                [str(py_path), "-c", probe, json.dumps(list(packages))],
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to inspect dependency versions using {py_path} (rc={proc.returncode}): {proc.stderr.strip()}"
                )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError(f"Empty dependency probe output from {py_path}")
            parsed = json.loads(lines[-1])
            if not isinstance(parsed, dict):
                raise RuntimeError(f"Invalid dependency probe payload from {py_path}: {parsed!r}")
            return {pkg: parsed.get(pkg) for pkg in packages}

    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def canonical_hyperparams(params: dict[str, Any]) -> dict[str, Any]:
    """Extract only learning-recipe parameters; directory paths and save_steps are intentionally excluded."""
    out: dict[str, Any] = {}
    for k in CANONICAL_HYPERPARAM_KEYS:
        v = params.get(k)
        if k == "lr" and v is not None:
            v = float(v)
        elif k == "epochs" and v is not None:
            v = float(v)
        elif k == "fuzzy_weight" and v is not None:
            v = float(v)
        elif k == "init_adapter" and v is not None:
            v = str(v)
        out[k] = v
    return out


def collect_tokenizer_hashes(model_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for fname in TOKENIZER_IDENTITY_FILES:
        p = model_dir / fname
        if p.is_file():
            out[fname] = sha256_file(p)
    if not out:
        raise FileNotFoundError(f"No tokenizer identity files found in {model_dir}")
    return out


def collect_base_model_hashes(model_dir: Path, base_manifest: dict[str, Any] | None = None) -> tuple[str | None, dict[str, str]]:
    """Compute/verify SHA-256 of base config + weight files without relying on directory path."""
    if base_manifest and base_manifest.get("qwen_expected_sha256"):
        hashes: dict[str, str] = {}
        for fname, expected in sorted(base_manifest["qwen_expected_sha256"].items()):
            fpath = model_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing expected base model file: {fpath}")
            actual = sha256_file(fpath)
            if actual != expected:
                raise ValueError(f"Base model SHA-256 mismatch for {fname}: {actual} != {expected}")
            hashes[fname] = actual
        return base_manifest.get("qwen_base_revision"), hashes

    cfg = model_dir / "config.json"
    if not cfg.is_file():
        raise FileNotFoundError(f"Missing base model config.json in {model_dir}")
    hashes = {"config.json": sha256_file(cfg)}
    weight_files = sorted(
        p for p in model_dir.iterdir()
        if p.is_file() and (p.name.endswith(".safetensors") or p.name.endswith(".bin"))
    )
    if not weight_files:
        raise FileNotFoundError(f"No base model weight files found in {model_dir}")
    for wf in weight_files:
        hashes[wf.name] = sha256_file(wf)
    rev = base_manifest.get("qwen_base_revision") if base_manifest else None
    return rev, hashes


def sft_v4_hyperparams(max_steps: int = -1) -> dict[str, Any]:
    """Single source of truth for locked SFT v4 hyperparameters."""
    return {
        "r": 16,
        "alpha": 32,
        "lr": 1e-4,
        "epochs": 2.0,
        "max_steps": max_steps,
        "batch": 1,
        "grad_accum": 8,
        "max_len": 16384,
        "fuzzy_weight": 0.3,
        "bf16_base": True,
        "seed": 3407,
        "init_adapter": None,
    }


def phase4_fold_spec(repo_root: Path, phase: str) -> dict[str, Any]:
    """Resolve locked local/remote paths for a Phase 4 SFT fold (`random`, `app`, or `full`)."""
    if phase == "random":
        return {
            "phase": "random",
            "model_name": "sft_v4_rand",
            "default_run_id": "sft_v4_rand_r143_asr",
            "data_dir": repo_root / "outputs/phase4_sft/data/random_sft_v4",
            "ids_file": repo_root / "configs/splits/random_holdout_143.json",
            "asr_model_dir": repo_root / "models/asr_control_v3",
            "asr_jsonl": repo_root / "outputs/asr/relocated_control_dev/asr_outputs.jsonl",
            "model_dir": repo_root / "models/qwen3.5-4b",
            "trainer_script": repo_root / "scripts/train/train_agent_sft.py",
        }
    if phase == "app":
        return {
            "phase": "app",
            "model_name": "sft_v4_app",
            "default_run_id": "sft_v4_app_a133_asr",
            "data_dir": repo_root / "outputs/phase4_sft/data/app_sft_v4",
            "ids_file": repo_root / "configs/splits/app_holdout_133.json",
            "asr_model_dir": repo_root / "models/asr_base",
            "asr_jsonl": repo_root / "outputs/asr/relocated_base_holdout/asr_outputs.jsonl",
            "model_dir": repo_root / "models/qwen3.5-4b",
            "trainer_script": repo_root / "scripts/train/train_agent_sft.py",
        }
    if phase == "full":
        return {
            "phase": "full",
            "model_name": "sft_v4_final",
            "default_run_id": "sft_v4_full",
            "data_dir": repo_root / "outputs/final_v4/data/full_sft_v4",
            "ids_file": repo_root / "outputs/final_v4/smoke_5_ids.json",
            "asr_model_dir": repo_root / "outputs/release/lifemate-final/asr-gipformer",
            "asr_jsonl": None,
            "model_dir": repo_root / "models/qwen3.5-4b",
            "trainer_script": repo_root / "scripts/train/train_agent_sft.py",
        }
    raise ValueError(f"Unsupported Phase 4 fold: {phase!r}")


def build_training_identity(
    *,
    data_dir: Path,
    model_dir: Path,
    trainer_script: Path,
    hyperparams: dict[str, Any],
    base_manifest: dict[str, Any] | None = None,
    dependency_versions: dict[str, str | None] | None = None,
    include_runtime_deps: bool = True,
    python_executable: Path | str | None = None,
) -> dict[str, Any]:
    """Build deterministic training provenance/identity independent of host directory or save_steps."""
    train_jsonl = data_dir / "train.jsonl"
    if not train_jsonl.is_file():
        raise FileNotFoundError(f"Missing dataset train.jsonl in {data_dir}")
    dataset_sha256 = sha256_file(train_jsonl)
    recipe_path = data_dir / "recipe_manifest.json"
    fold = None
    if recipe_path.is_file():
        rm = json.loads(recipe_path.read_text(encoding="utf-8"))
        if rm.get("train_jsonl_sha256") and rm["train_jsonl_sha256"] != dataset_sha256:
            raise ValueError(f"Dataset SHA-256 mismatch vs recipe_manifest.json: {dataset_sha256} != {rm['train_jsonl_sha256']}")
        fold = rm.get("fold")

    base_rev, base_hashes = collect_base_model_hashes(model_dir, base_manifest=base_manifest)
    tok_hashes = collect_tokenizer_hashes(model_dir)
    if not trainer_script.is_file():
        raise FileNotFoundError(f"Missing trainer script: {trainer_script}")

    if dependency_versions is not None:
        deps = dict(dependency_versions)
    elif include_runtime_deps:
        deps = collect_dependency_versions(python_executable=python_executable)
    else:
        deps = {}

    return {
        "schema_version": 1,
        "fold": fold,
        "dataset_sha256": dataset_sha256,
        "base_model_revision": base_rev,
        "base_model_hashes": base_hashes,
        "tokenizer_hashes": tok_hashes,
        "trainer_code_sha256": sha256_file(trainer_script),
        "dependency_versions": deps,
        "hyperparams": canonical_hyperparams(hyperparams),
    }


def build_host_training_identity(
    repo_root: Path,
    *,
    phase: str,
    manifest_path: Path,
    max_steps: int = -1,
    data_dir: Path | None = None,
    model_dir: Path | None = None,
    trainer_script: Path | None = None,
) -> dict[str, Any]:
    """Build host-side expected training identity from locked repo files without inspecting local .venv packages."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = phase4_fold_spec(repo_root, phase)
    eff_data = data_dir or spec["data_dir"]
    eff_model = model_dir or spec["model_dir"]
    eff_trainer = trainer_script or spec["trainer_script"]

    rm_path = eff_data / "recipe_manifest.json"
    if rm_path.is_file():
        rm = json.loads(rm_path.read_text(encoding="utf-8"))
        if rm.get("fold") != phase:
            raise ValueError(f"Dataset fold mismatch in {rm_path}: {rm.get('fold')} != {phase}")

    pinned_deps = manifest.get("locked_dependency_versions")
    if pinned_deps is not None and not isinstance(pinned_deps, dict):
        raise ValueError("manifest locked_dependency_versions must be a JSON object if present")

    return build_training_identity(
        data_dir=eff_data,
        model_dir=eff_model,
        trainer_script=eff_trainer,
        hyperparams=sft_v4_hyperparams(max_steps=max_steps),
        base_manifest=manifest,
        dependency_versions=pinned_deps if isinstance(pinned_deps, dict) else {},
        include_runtime_deps=False,
    )


def _check_identity_match(actual: Any, expected: Any, context: str = "identity") -> None:
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"Invalid expected {context}: must be a non-empty dict (got {type(expected).__name__})")
    if not isinstance(actual, dict):
        raise ValueError(f"Invalid {context}: expected dict")
    required_keys = (
        "dataset_sha256",
        "base_model_revision",
        "base_model_hashes",
        "tokenizer_hashes",
        "trainer_code_sha256",
        "hyperparams",
    )
    for key in required_keys:
        if actual.get(key) != expected.get(key):
            raise ValueError(f"{context} mismatch on '{key}': {actual.get(key)!r} != {expected.get(key)!r}")
    # Dependency versions are checked strictly whenever expected specifies dependency_versions (host leaves {} unless manifest pins them)
    exp_deps = expected.get("dependency_versions")
    act_deps = actual.get("dependency_versions")
    if isinstance(exp_deps, dict) and exp_deps:
        if not isinstance(act_deps, dict):
            raise ValueError(f"{context} missing dependency_versions dict")
        for pkg, exp_ver in exp_deps.items():
            if act_deps.get(pkg) != exp_ver:
                raise ValueError(f"{context} dependency mismatch for {pkg}: {act_deps.get(pkg)!r} != {exp_ver!r}")


def _validate_safetensors_header(path: Path) -> None:
    data = path.read_bytes() if path.stat().st_size <= 2 * 1024 * 1024 else None
    with path.open("rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (hdr_len,) = struct.unpack("<Q", head)
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or hdr_len + 8 > path.stat().st_size:
            raise ValueError(f"Invalid safetensors header length ({hdr_len}) in {path}")
        hdr_raw = f.read(hdr_len) if data is None else data[8 : 8 + hdr_len]
    try:
        hdr = json.loads(hdr_raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(hdr, dict) or not hdr:
        raise ValueError(f"Empty safetensors tensor map in {path}")


def _validate_adapter_config(path: Path, expected_hyperparams: dict[str, Any]) -> dict[str, Any]:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"adapter_config.json must be a JSON object: {path}")
    if cfg.get("r") != expected_hyperparams.get("r"):
        raise ValueError(f"adapter_config r mismatch: {cfg.get('r')} != {expected_hyperparams.get('r')}")
    if cfg.get("lora_alpha") != expected_hyperparams.get("alpha"):
        raise ValueError(f"adapter_config lora_alpha mismatch: {cfg.get('lora_alpha')} != {expected_hyperparams.get('alpha')}")
    return cfg


def _has_rng_file(ckpt_dir: Path, listed_files: dict[str, Any] | None = None) -> list[str]:
    names = list(listed_files.keys()) if listed_files is not None else [p.name for p in ckpt_dir.iterdir() if p.is_file()]
    return sorted(n for n in names if n == "rng_state.pth" or re.fullmatch(r"rng_state_\d+\.pth", n))


def publish_checkpoint_manifest(
    ckpt_dir: Path,
    *,
    step: int,
    epoch: float | None,
    identity: dict[str, Any],
) -> Path:
    """Hash all artifacts in ckpt_dir, write manifest atomically, and publish completion marker LAST."""
    m = CKPT_DIR_RE.fullmatch(ckpt_dir.name)
    if not m or int(m.group(1)) != step or step <= 0:
        raise ValueError(f"Checkpoint dir {ckpt_dir.name!r} does not match step={step}")

    if not ckpt_dir.is_dir() or ckpt_dir.is_symlink():
        raise FileNotFoundError(f"Invalid checkpoint directory: {ckpt_dir}")

    tstate_path = ckpt_dir / "trainer_state.json"
    if not tstate_path.is_file():
        raise FileNotFoundError(f"Missing trainer_state.json in {ckpt_dir}")
    tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
    if tstate.get("global_step") != step:
        raise ValueError(f"trainer_state global_step={tstate.get('global_step')} != step={step}")

    for req in REQUIRED_CHECKPOINT_FILES:
        rp = ckpt_dir / req
        if not rp.is_file() or rp.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty checkpoint file: {rp}")
    rng_files = _has_rng_file(ckpt_dir)
    if not rng_files:
        raise FileNotFoundError(f"Missing RNG state file (rng_state*.pth) in {ckpt_dir}")

    files_meta: dict[str, dict[str, Any]] = {}
    for p in sorted(ckpt_dir.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Symlink not allowed in checkpoint: {p}")
        if not p.is_file():
            continue
        rel = p.relative_to(ckpt_dir).as_posix()
        if rel in (CHECKPOINT_MANIFEST_NAME, CHECKPOINT_COMPLETE_MARKER):
            continue
        if rel.startswith("."):
            continue
        files_meta[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    manifest = {
        "schema_version": 1,
        "step": int(step),
        "epoch": float(epoch) if epoch is not None else tstate.get("epoch"),
        "identity": identity,
        "files": files_meta,
    }
    manifest_path = ckpt_dir / CHECKPOINT_MANIFEST_NAME
    atomic_write_json(manifest_path, manifest)
    marker = {
        "schema_version": 1,
        "step": int(step),
        "manifest_sha256": sha256_file(manifest_path),
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    marker_path = ckpt_dir / CHECKPOINT_COMPLETE_MARKER
    atomic_write_json(marker_path, marker)
    return marker_path


def validate_checkpoint_dir(ckpt_dir: Path, expected_identity: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate completion marker, manifest, SHA-256 hashes, step consistency, RNG/config, and identity."""
    if not isinstance(expected_identity, dict) or not expected_identity:
        raise ValueError(f"expected_identity must be a non-empty dict (got {type(expected_identity).__name__})")
    if not ckpt_dir.exists() or not ckpt_dir.is_dir() or ckpt_dir.is_symlink():
        raise FileNotFoundError(f"Invalid checkpoint directory: {ckpt_dir}")
    m = CKPT_DIR_RE.fullmatch(ckpt_dir.name)
    if not m:
        raise ValueError(f"Invalid checkpoint directory name (expected checkpoint-<step>): {ckpt_dir.name}")
    dir_step = int(m.group(1))
    if dir_step <= 0:
        raise ValueError(f"Checkpoint step must be positive, got {dir_step}")

    marker_path = safe_join_under(ckpt_dir, CHECKPOINT_COMPLETE_MARKER)
    manifest_path = safe_join_under(ckpt_dir, CHECKPOINT_MANIFEST_NAME)
    if not marker_path.is_file():
        raise FileNotFoundError(f"Missing completion marker {CHECKPOINT_COMPLETE_MARKER} in {ckpt_dir}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest {CHECKPOINT_MANIFEST_NAME} in {ckpt_dir}")

    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt marker/manifest JSON in {ckpt_dir}: {exc}") from exc

    if not isinstance(marker, dict) or not isinstance(manifest, dict):
        raise ValueError(f"Marker/manifest must be JSON objects in {ckpt_dir}")
    if marker.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError(f"Manifest SHA-256 mismatch vs completion marker in {ckpt_dir}")
    if marker.get("step") != dir_step or manifest.get("step") != dir_step:
        raise ValueError(
            f"Step mismatch in {ckpt_dir}: dir={dir_step}, marker={marker.get('step')}, manifest={manifest.get('step')}"
        )

    _check_identity_match(manifest.get("identity"), expected_identity, context="checkpoint identity")

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"Manifest files map missing or empty in {ckpt_dir}")

    for req in REQUIRED_CHECKPOINT_FILES:
        if req not in files:
            raise FileNotFoundError(f"Required checkpoint file {req!r} missing from manifest in {ckpt_dir}")
    if not _has_rng_file(ckpt_dir, files):
        raise FileNotFoundError(f"Missing RNG state file (rng_state*.pth) in manifest of {ckpt_dir}")

    for rel_path, meta in files.items():
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid file metadata entry for {rel_path!r}")
        fpath = safe_join_under(ckpt_dir, rel_path)
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing checkpoint artifact {fpath}")
        sz = fpath.stat().st_size
        if sz <= 0 or sz != meta.get("bytes"):
            raise ValueError(f"Size mismatch for {fpath}: actual={sz}, expected={meta.get('bytes')}")
        actual_sha = sha256_file(fpath)
        if actual_sha != meta.get("sha256"):
            raise ValueError(f"SHA-256 mismatch for {fpath}: actual={actual_sha}, expected={meta.get('sha256')}")

    # Structural JSON / binary header checks without unpickling untrusted objects
    tstate_path = safe_join_under(ckpt_dir, "trainer_state.json")
    try:
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid trainer_state.json in {ckpt_dir}: {exc}") from exc
    if not isinstance(tstate, dict) or tstate.get("global_step") != dir_step:
        raise ValueError(
            f"trainer_state global_step ({tstate.get('global_step') if isinstance(tstate, dict) else None}) != dir_step ({dir_step})"
        )

    _validate_safetensors_header(safe_join_under(ckpt_dir, "adapter_model.safetensors"))
    _validate_adapter_config(safe_join_under(ckpt_dir, "adapter_config.json"), expected_identity["hyperparams"])

    return manifest


def list_checkpoint_dirs(out_dir: Path) -> list[Path]:
    if not out_dir.is_dir():
        return []
    pairs: list[tuple[int, Path]] = []
    for p in out_dir.iterdir():
        m = CKPT_DIR_RE.fullmatch(p.name)
        if m and (p.is_dir() or p.is_symlink()):
            pairs.append((int(m.group(1)), p))
    pairs.sort(key=lambda item: item[0])
    return [p for _, p in pairs]


def resolve_trainer_resume_path(
    out_dir: Path,
    expected_identity: dict[str, Any],
    *,
    explicit_ckpt: Path | None = None,
    require_resume: bool = False,
) -> Path | None:
    """Resolve and strictly validate a single concrete checkpoint directory against expected_identity.

    - expected_identity must always be a non-empty dict; never bypasses identity validation.
    - If explicit_ckpt is given: validate THAT path strictly; never glob or fall back.
    - If out_dir contains checkpoint-* dirs: require valid complete checkpoints (fail fast if any target is corrupt
      or if no valid checkpoint exists when resume is requested).
    - If require_resume is True and no checkpoint exists: fail instead of silently starting fresh.
    """
    if not isinstance(expected_identity, dict) or not expected_identity:
        raise ValueError(f"expected_identity must be a non-empty dict (got {type(expected_identity).__name__})")

    if explicit_ckpt is not None:
        validate_checkpoint_dir(explicit_ckpt, expected_identity)
        return explicit_ckpt

    ckpts = list_checkpoint_dirs(out_dir)
    if not ckpts:
        if require_resume:
            raise FileNotFoundError(f"Resume requested, but no checkpoints exist in {out_dir}")
        if out_dir.exists() and any(p.name != "lifemate_data_sha256.json" for p in out_dir.iterdir()):
            raise RuntimeError(f"Non-empty output dir {out_dir} without checkpoints; refusing to overwrite silently.")
        return None

    # Validate from highest step down; if highest has completion marker -> must validate cleanly (fail on corruption).
    # Only skip the newest checkpoint if it lacks completion marker (crash mid-save) AND an older verified one exists.
    validated: list[Path] = []
    errors: list[str] = []
    for p in reversed(ckpts):
        has_marker = (p / CHECKPOINT_COMPLETE_MARKER).is_file()
        try:
            validate_checkpoint_dir(p, expected_identity)
            validated.append(p)
            break
        except Exception as exc:
            errors.append(f"{p.name}: {exc}")
            if has_marker or len(ckpts) == 1:
                raise RuntimeError(f"Checkpoint validation failed for {p}: {exc}") from exc

    if not validated:
        raise RuntimeError(f"No valid resumable checkpoint in {out_dir}: {'; '.join(errors)}")
    return validated[0]


def publish_training_complete(
    out_dir: Path,
    *,
    adapter_dir: Path,
    global_step: int,
    max_steps: int,
    epoch: float | None,
    identity: dict[str, Any],
) -> Path:
    """Publish verified completion marker after training finishes its full target schedule."""
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Missing final adapter dir: {adapter_dir}")
    _validate_safetensors_header(safe_join_under(adapter_dir, "adapter_model.safetensors"))
    _validate_adapter_config(safe_join_under(adapter_dir, "adapter_config.json"), identity["hyperparams"])
    if max_steps <= 0 or global_step < max_steps:
        raise ValueError(f"Cannot mark training complete at global_step={global_step} < max_steps={max_steps}")

    adapter_files: dict[str, dict[str, Any]] = {}
    for p in sorted(adapter_dir.iterdir()):
        if p.is_symlink():
            raise ValueError(f"Symlink not allowed in adapter dir: {p}")
        if p.is_file():
            adapter_files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    payload = {
        "schema_version": 1,
        "status": "completed",
        "global_step": int(global_step),
        "max_steps": int(max_steps),
        "epoch": float(epoch) if epoch is not None else None,
        "identity": identity,
        "adapter_files": adapter_files,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    marker_path = out_dir / TRAINING_COMPLETE_MARKER
    atomic_write_json(marker_path, payload)
    return marker_path


def validate_completed_training(
    out_dir: Path,
    expected_identity: dict[str, Any],
    *,
    target_steps: int | None = None,
    target_epochs: float | None = None,
) -> dict[str, Any] | None:
    """Return completion payload if out_dir holds a proven complete final adapter; None if clean start.

    Raises RuntimeError if partial/unproven adapter files exist (never skips on bare adapter_model.safetensors).
    """
    if not isinstance(expected_identity, dict) or not expected_identity:
        raise ValueError(f"expected_identity must be a non-empty dict (got {type(expected_identity).__name__})")
    adapter_dir = out_dir / "adapter"
    marker_path = out_dir / TRAINING_COMPLETE_MARKER
    adapter_exists = adapter_dir.exists() and any(adapter_dir.iterdir()) if adapter_dir.is_dir() else adapter_dir.exists()

    if not marker_path.exists():
        if adapter_exists:
            raise RuntimeError(
                f"Existing adapter output at {adapter_dir} lacks {TRAINING_COMPLETE_MARKER}; "
                "refusing to skip training or overwrite unproven artifacts."
            )
        return None

    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Corrupt {TRAINING_COMPLETE_MARKER} in {out_dir}: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("status") != "completed":
        raise RuntimeError(f"Training completion marker status invalid in {out_dir}: {payload.get('status')!r}")

    _check_identity_match(payload.get("identity"), expected_identity, context="completed training identity")

    gstep = payload.get("global_step")
    msteps = payload.get("max_steps")
    if not isinstance(gstep, int) or not isinstance(msteps, int) or msteps <= 0 or gstep < msteps:
        raise RuntimeError(f"Incomplete training schedule in {marker_path}: global_step={gstep}, max_steps={msteps}")
    if target_steps is not None and target_steps > 0 and gstep < target_steps:
        raise RuntimeError(f"Completed global_step={gstep} < expected target_steps={target_steps}")
    if target_epochs is not None and target_epochs > 0 and (target_steps is None or target_steps <= 0):
        ep = payload.get("epoch")
        if ep is None or float(ep) + 1e-4 < float(target_epochs):
            raise RuntimeError(f"Completed epoch={ep} < expected target_epochs={target_epochs}")

    afiles = payload.get("adapter_files")
    if not isinstance(afiles, dict) or "adapter_model.safetensors" not in afiles or "adapter_config.json" not in afiles:
        raise RuntimeError(f"Missing required adapter_files entries in {marker_path}")
    for fname, meta in afiles.items():
        fp = safe_join_under(adapter_dir, fname)
        if not fp.is_file():
            raise RuntimeError(f"Missing completed adapter artifact: {fp}")
        if fp.stat().st_size != meta.get("bytes") or sha256_file(fp) != meta.get("sha256"):
            raise RuntimeError(f"Checksum/size mismatch for completed adapter artifact: {fp}")

    _validate_safetensors_header(safe_join_under(adapter_dir, "adapter_model.safetensors"))
    _validate_adapter_config(safe_join_under(adapter_dir, "adapter_config.json"), expected_identity["hyperparams"])
    return payload


def inspect_safetensors_param_count(path: Path) -> int:
    """Count exact parameter elements from a .safetensors header without loading tensor weights into RAM."""
    with path.open("rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (hdr_len,) = struct.unpack("<Q", head)
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length ({hdr_len}) in {path}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    total = 0
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        shape = meta.get("shape")
        if not isinstance(shape, list):
            raise ValueError(f"Missing shape for tensor {name!r} in {path}")
        prod = 1
        for dim in shape:
            prod *= int(dim)
        total += prod
    return total


ABNORMAL_TERMINATION_STATUSES = frozenset({
    "step_limit",
    "timeout",
    "deadline",
    "model_error",
    "invalid_response",
    "duplicate_loop",
    "call_error",
    "error",
})


def verify_final_model_limits(
    *,
    base_model_dir: Path,
    adapter_dir: Path,
    asr_dir: Path,
    vllm_max_model_len: int = 16384,
    asr_expected_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify serving limits (<5B LLM+LoRA counted, <6B total w/ declared/nominal ASR, <=16384 context) & ASR provenance."""
    cfg = json.loads((base_model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    max_pos = int(text_cfg.get("max_position_embeddings") or 0)
    if max_pos < vllm_max_model_len:
        raise ValueError(f"Base config max_position_embeddings={max_pos} < configured vllm_max_model_len={vllm_max_model_len}")
    if vllm_max_model_len > 16384:
        raise ValueError(f"Configured vLLM max_model_len={vllm_max_model_len} exceeds 16384 limit")

    base_files = sorted(base_model_dir.glob("*.safetensors"))
    if not base_files:
        raise FileNotFoundError(f"No .safetensors base model files in {base_model_dir}")
    base_params = sum(inspect_safetensors_param_count(p) for p in base_files)
    lora_params = inspect_safetensors_param_count(adapter_dir / "adapter_model.safetensors")
    llm_plus_lora = base_params + lora_params
    if llm_plus_lora >= 5_000_000_000:
        raise ValueError(f"LLM+LoRA parameter count {llm_plus_lora:,} >= 5B limit")

    asr_manifest_path = asr_dir / "lifemate_manifest.json"
    if not asr_manifest_path.is_file():
        raise FileNotFoundError(f"Missing ASR provenance manifest: {asr_manifest_path}")
    asr_manifest = json.loads(asr_manifest_path.read_text(encoding="utf-8"))
    declared_model = str(asr_manifest.get("model") or "")
    manifest_onnx = asr_manifest.get("onnx_sha256")
    if not isinstance(manifest_onnx, dict) or not {"encoder", "decoder", "joiner"} <= set(manifest_onnx):
        raise ValueError(f"ASR manifest missing onnx_sha256 entries in {asr_manifest_path}")

    actual_onnx_hashes: dict[str, str] = {}
    for stem in ("encoder", "decoder", "joiner"):
        onnx_path = asr_dir / f"{stem}.onnx"
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ASR ONNX artifact: {onnx_path}")
        act = sha256_file(onnx_path)
        exp = manifest_onnx.get(stem)
        if act != exp:
            raise ValueError(f"ASR ONNX SHA-256 mismatch vs lifemate_manifest.json for {stem}.onnx: {act} != {exp}")
        actual_onnx_hashes[f"{stem}.onnx"] = act

    if asr_expected_sha256:
        for fname, exp in sorted(asr_expected_sha256.items()):
            fpath = asr_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing expected ASR file: {fpath}")
            act = sha256_file(fpath)
            if act != exp:
                raise ValueError(f"ASR expected SHA-256 mismatch for {fname}: {act} != {exp}")

    asr_artifact_bytes = sum(p.stat().st_size for p in asr_dir.iterdir() if p.is_file())
    if "params" in asr_manifest and asr_manifest["params"] is not None:
        asr_nominal_params = int(asr_manifest["params"])
        asr_params_source = "manifest_params"
    elif "gipformer 1.5" in declared_model.casefold():
        asr_nominal_params = 68_000_000
        asr_params_source = "nominal_68M_from_declared_gipformer1.5_family"
    else:
        raise ValueError(f"Unable to determine declared ASR parameter count from {asr_manifest_path}: {declared_model!r}")

    total_declared_plus_counted = llm_plus_lora + asr_nominal_params
    if total_declared_plus_counted >= 6_000_000_000:
        raise ValueError(f"Total pipeline parameter estimate {total_declared_plus_counted:,} >= 6B limit")

    return {
        "llm_counted_safetensors_params": base_params,
        "lora_counted_safetensors_params": lora_params,
        "llm_plus_lora_counted_params": llm_plus_lora,
        "asr_declared_model": declared_model,
        "asr_source_sha256": asr_manifest.get("source_sha256"),
        "asr_adapted_sha256": asr_manifest.get("adapted_sha256"),
        "asr_onnx_hashes_verified": True,
        "asr_onnx_sha256": actual_onnx_hashes,
        "asr_artifact_total_bytes": asr_artifact_bytes,
        "asr_onnx_counted_params": None,
        "asr_nominal_params": asr_nominal_params,
        "asr_params_source": asr_params_source,
        "total_pipeline_counted_plus_nominal_asr": total_declared_plus_counted,
        "base_max_position_embeddings": max_pos,
        "served_max_model_len": vllm_max_model_len,
        "within_5b_llm_limit": llm_plus_lora < 5_000_000_000,
        "within_6b_total_nominal_limit": total_declared_plus_counted < 6_000_000_000,
        "within_16384_context_limit": vllm_max_model_len <= 16384,
    }


def validate_public_submission(
    submission_path: Path,
    *,
    data_root: Path,
    split: str = "public_test",
    status_jsonl_path: Path | None = None,
    trace_jsonl_path: Path | None = None,
    require_execution_status: bool = False,
) -> dict[str, Any]:
    """Validate public submission structurally (NO ToolEnv replay) plus execution status & >30s operational checks."""
    from lifemate.data import items

    expected_ids = [it["id"] for it in items(data_root, split)]
    rows = [json.loads(ln) for ln in submission_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    actual_ids = [r.get("id") for r in rows]
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError("Submission contains duplicate sample IDs")
    if actual_ids != expected_ids:
        raise ValueError(f"Submission IDs/order mismatch: got {len(actual_ids)} vs expected {len(expected_ids)}")

    times_ms: list[int] = []
    calls_total = 0
    over_27s_ids: list[str] = []
    over_30s_ids: list[str] = []
    for row in rows:
        keys = set(row.keys())
        if keys != {"id", "tool_calls", "state_hash", "time"}:
            raise ValueError(f"Invalid row keys for {row.get('id')}: {sorted(keys)}")
        if not isinstance(row["tool_calls"], list):
            raise ValueError(f"tool_calls must be a list for {row['id']}")
        if not isinstance(row["state_hash"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["state_hash"]):
            raise ValueError(f"Invalid state_hash for {row['id']}: {row['state_hash']!r}")
        t_ms = row["time"]
        if not isinstance(t_ms, int) or isinstance(t_ms, bool) or t_ms < 0:
            raise ValueError(f"Invalid time (ms) for {row['id']}: {t_ms!r}")
        times_ms.append(t_ms)
        if t_ms > 27_000:
            over_27s_ids.append(row["id"])
        if t_ms > 30_000:
            over_30s_ids.append(row["id"])

        for call in row["tool_calls"]:
            if not isinstance(call, dict) or set(call.keys()) != {"name", "arguments"}:
                raise ValueError(f"Invalid call object in {row['id']}: {call!r}")
            if not isinstance(call["name"], str) or not call["name"].strip():
                raise ValueError(f"Invalid call name in {row['id']}: {call['name']!r}")
            if not isinstance(call["arguments"], dict):
                raise ValueError(f"Call arguments must be a dict in {row['id']}: {call['arguments']!r}")
            calls_total += 1

    caught_error_ids: list[str] = []
    caught_errors_detail: dict[str, str] = {}
    abnormal_terminations: dict[str, str] = {}
    termination_counts: dict[str, int] = {}
    status_seen_ids: list[str] = []
    has_status_file = bool(status_jsonl_path is not None and status_jsonl_path.is_file())
    has_trace_file = bool(trace_jsonl_path is not None and trace_jsonl_path.is_file())

    if has_status_file and status_jsonl_path is not None:
        for ln in status_jsonl_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            sid = rec.get("id")
            if not isinstance(sid, str):
                raise ValueError(f"Invalid sample_status record without id: {rec!r}")
            status_seen_ids.append(sid)
            tstat = str(rec.get("termination_status") or rec.get("runtime_status") or "unknown")
            termination_counts[tstat] = termination_counts.get(tstat, 0) + 1
            if rec.get("runtime_status") == "error" or rec.get("error"):
                if sid not in caught_error_ids:
                    caught_error_ids.append(sid)
                caught_errors_detail[sid] = str(rec.get("error") or tstat)
            if rec.get("runtime_status") != "completed" or tstat in ABNORMAL_TERMINATION_STATUSES:
                abnormal_terminations[sid] = tstat

    if has_trace_file and trace_jsonl_path is not None:
        for ln in trace_jsonl_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            kind = rec.get("kind")
            sid = rec.get("sample_id") or rec.get("id")
            if not isinstance(sid, str):
                continue
            if kind == "error":
                if sid not in caught_error_ids:
                    caught_error_ids.append(sid)
                caught_errors_detail.setdefault(sid, str(rec.get("error") or "error"))
                abnormal_terminations.setdefault(sid, str(rec.get("termination_status") or "error"))
            elif kind == "terminations":
                tstat = str(rec.get("status") or "unknown")
                if not has_status_file:
                    termination_counts[tstat] = termination_counts.get(tstat, 0) + 1
                if tstat in ABNORMAL_TERMINATION_STATUSES:
                    abnormal_terminations[sid] = tstat
            elif kind == "sample_status" and not has_status_file:
                status_seen_ids.append(sid)
                tstat = str(rec.get("termination_status") or rec.get("runtime_status") or "unknown")
                if rec.get("runtime_status") == "error" or rec.get("error"):
                    if sid not in caught_error_ids:
                        caught_error_ids.append(sid)
                    caught_errors_detail.setdefault(sid, str(rec.get("error") or tstat))
                if rec.get("runtime_status") != "completed" or tstat in ABNORMAL_TERMINATION_STATUSES:
                    abnormal_terminations[sid] = tstat

    missing_status_ids = [sid for sid in expected_ids if sid not in set(status_seen_ids)] if has_status_file else []
    abnormal_termination_ids = [sid for sid in expected_ids if sid in abnormal_terminations]
    execution_status_checked = has_status_file or has_trace_file

    readiness_failures: list[str] = []
    if require_execution_status and not execution_status_checked:
        readiness_failures.append("missing_execution_status_logs")
    if missing_status_ids:
        readiness_failures.append(f"missing_sample_status:{len(missing_status_ids)}")
    if caught_error_ids:
        readiness_failures.append(f"caught_errors:{len(caught_error_ids)}")
    if abnormal_termination_ids:
        readiness_failures.append(f"abnormal_terminations:{len(abnormal_termination_ids)}")
    if over_30s_ids:
        readiness_failures.append(f"over_30s:{len(over_30s_ids)}")

    clean_ready = (len(readiness_failures) == 0) and (execution_status_checked or not require_execution_status)
    ordered = sorted(times_ms)
    n = len(ordered)
    return {
        "split": split,
        "structural_validation_only": True,
        "samples": n,
        "calls": calls_total,
        "time_mean_ms": round(sum(ordered) / n, 1) if n else 0.0,
        "time_p50_ms": ordered[(50 * n + 99) // 100 - 1] if n else 0,
        "time_p95_ms": ordered[(95 * n + 99) // 100 - 1] if n else 0,
        "time_max_ms": ordered[-1] if n else 0,
        "over_27s_count": len(over_27s_ids),
        "over_27s_ids": over_27s_ids,
        "over_30s_count": len(over_30s_ids),
        "over_30s_ids": over_30s_ids,
        "execution_status_checked": execution_status_checked,
        "missing_status_ids": missing_status_ids,
        "caught_error_count": len(caught_error_ids),
        "caught_error_ids": caught_error_ids,
        "caught_errors_detail": caught_errors_detail,
        "abnormal_termination_count": len(abnormal_termination_ids),
        "abnormal_termination_ids": abnormal_termination_ids,
        "abnormal_terminations": abnormal_terminations,
        "termination_counts": termination_counts,
        "readiness_failures": readiness_failures,
        "clean_ready": clean_ready,
    }
