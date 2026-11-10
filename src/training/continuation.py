"""Single-device SFT with checkpointing at completed accumulation boundaries."""

from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import shutil
import tempfile
import time

import numpy as np
import torch


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def records_hash(records):
    digest = hashlib.sha256()
    for record in records:
        digest.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    if len(state["cuda"]) != (torch.cuda.device_count() if torch.cuda.is_available() else 0):
        raise ValueError("Checkpoint CUDA device count differs; exact RNG resume is unavailable")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def preserved_probe_state(model):
    """Roll back probe parameters, buffers, gradients, submodule modes and RNG."""
    saved_rng = rng_state()
    weights = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    gradients = {name: None if p.grad is None else p.grad.detach().cpu().clone()
                 for name, p in model.named_parameters() if p.requires_grad}
    buffers = {name: b.detach().cpu().clone() for name, b in model.named_buffers()}
    modes = {name: module.training for name, module in model.named_modules()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in weights:
                    p.copy_(weights[name].to(device=p.device, dtype=p.dtype))
                    grad = gradients[name]
                    p.grad = None if grad is None else grad.to(device=p.device, dtype=p.dtype)
            for name, b in model.named_buffers():
                b.copy_(buffers[name].to(device=b.device, dtype=b.dtype))
        for name, module in model.named_modules():
            module.training = modes[name]
        restore_rng(saved_rng)


class ContinuationTrainer:
    def __init__(self, model, records, collate_fn, output_dir, *, epochs=1,
                 batch_size=1, grad_accum=4, learning_rate=5e-5, seed=42,
                 checkpoint_every=50, provenance=None, device="cuda",
                 amp_dtype=None, scaler=None, keep_checkpoints=None):
        if not records or any(int(v) != v or v < 1 for v in [epochs, batch_size, grad_accum]):
            raise ValueError("Nonempty data and positive integer epochs/batch/accumulation required")
        if learning_rate <= 0 or checkpoint_every < 0:
            raise ValueError("Invalid learning rate/checkpoint interval")
        if keep_checkpoints is not None and (int(keep_checkpoints) != keep_checkpoints or keep_checkpoints < 1):
            raise ValueError("keep_checkpoints must be a positive integer or None")
        self.model, self.records, self.collate_fn = model, records, collate_fn
        self.output_dir = Path(output_dir)
        self.epochs, self.batch_size, self.grad_accum = int(epochs), int(batch_size), int(grad_accum)
        self.seed, self.checkpoint_every = seed, checkpoint_every
        self.keep_checkpoints = keep_checkpoints
        self.device, self.amp_dtype = torch.device(device), amp_dtype
        self.parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.buffers = dict(model.named_buffers())
        if not self.parameters:
            raise ValueError("Model has no trainable adapter parameters")
        self.num_batches = math.ceil(len(records) / self.batch_size)
        self.updates_per_epoch = math.ceil(self.num_batches / self.grad_accum)
        self.total_updates = self.updates_per_epoch * self.epochs
        self.optimizer = torch.optim.AdamW(list(self.parameters.values()), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.total_updates, eta_min=1e-6)
        self.scaler = scaler if scaler is not None else torch.amp.GradScaler(
            self.device.type, enabled=self.device.type == "cuda" and amp_dtype == torch.float16)
        self.cursor = {"epoch": 0, "next_batch": 0, "global_step": 0, "update_attempts": 0}
        self.last_checkpoint = None
        self.last_checkpoint_cursor = None
        self.contract = {
            "format": 1, "records_sha256": records_hash(records),
            "implementation_sha256": file_hash(__file__),
            "epochs": self.epochs, "batch_size": self.batch_size, "grad_accum": self.grad_accum,
            "learning_rate": learning_rate, "seed": seed, "amp_dtype": str(amp_dtype),
            "provenance": provenance or {},
            "parameters": {n: {"shape": list(p.shape), "dtype": str(p.dtype)} for n, p in self.parameters.items()},
            "buffers": {n: {"shape": list(b.shape), "dtype": str(b.dtype)} for n, b in self.buffers.items()},
            "runtime": {"torch": str(torch.__version__), "numpy": np.__version__,
                        "python": platform.python_version(), "device": self.device.type,
                        "cuda": torch.version.cuda,
                        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                        if torch.cuda.is_available() else [],
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "float32_matmul_precision": torch.get_float32_matmul_precision(),
                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "cudnn_deterministic": torch.backends.cudnn.deterministic},
            "scaler_enabled": self.scaler.is_enabled(),
        }

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=self.amp_dtype) if self.amp_dtype else nullcontext()

    def save_checkpoint(self):
        """Atomic complete checkpoint. Never overwrite a prior checkpoint."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / f"checkpoint-{self.cursor['update_attempts']}"
        if target.exists():
            raise FileExistsError(f"Checkpoint exists; choose a fresh output directory: {target}")
        temporary = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=self.output_dir))
        saved_rng = rng_state()
        try:
            if hasattr(self.model, "save_pretrained"):
                self.model.save_pretrained(temporary)
            payload = {"parameters": {n: p.detach().cpu().clone() for n, p in self.parameters.items()},
                       "buffers": {n: b.detach().cpu().clone() for n, b in self.buffers.items()},
                       "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                       "scaler": self.scaler.state_dict(), "rng": saved_rng, "cursor": dict(self.cursor)}
            torch.save(payload, temporary / "training_state.pt")
            metadata = {"contract": self.contract, "cursor": self.cursor,
                        "files": {p.name: file_hash(p) for p in temporary.iterdir() if p.is_file()}}
            (temporary / "checkpoint.json").write_text(json.dumps(metadata, indent=2) + "\n")
            (temporary / "COMPLETE").write_text("checkpoint-v1\n")
            temporary.rename(target)
            self.last_checkpoint = target
            self.last_checkpoint_cursor = dict(self.cursor)
            if self.keep_checkpoints is not None:
                complete = [p for p in self.output_dir.glob("checkpoint-*")
                            if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()
                            and (p / "COMPLETE").is_file()]
                complete.sort(key=lambda p: int(p.name.removeprefix("checkpoint-")))
                for old in complete[:-self.keep_checkpoints]:
                    shutil.rmtree(old)
            return target
        finally:
            restore_rng(saved_rng)
            if temporary.exists():
                shutil.rmtree(temporary)

    def load_checkpoint(self, checkpoint):
        """Load only checkpoints created by this runner from trusted local inputs."""
        checkpoint = Path(checkpoint)
        if not (checkpoint / "COMPLETE").is_file():
            raise ValueError("Incomplete or legacy checkpoint; COMPLETE marker is missing")
        metadata = json.loads((checkpoint / "checkpoint.json").read_text())
        if metadata["contract"] != self.contract:
            differing = [k for k in self.contract if metadata["contract"].get(k) != self.contract[k]]
            raise ValueError(f"Resume contract mismatch: {differing}")
        if "training_state.pt" not in metadata["files"]:
            raise ValueError("Checkpoint lacks hashed training state")
        for name, digest in metadata["files"].items():
            if Path(name).name != name or not (checkpoint / name).is_file() or file_hash(checkpoint / name) != digest:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
        state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=False)
        cursor = state["cursor"]
        epoch, batch = cursor["epoch"], cursor["next_batch"]
        if (cursor != metadata["cursor"] or not 0 <= epoch <= self.epochs
                or not 0 <= batch < self.num_batches or batch % self.grad_accum
                or (epoch == self.epochs and batch != 0)
                or cursor["update_attempts"] != epoch * self.updates_per_epoch + batch // self.grad_accum
                or not 0 <= cursor["global_step"] <= cursor["update_attempts"]):
            raise ValueError("Invalid checkpoint cursor or accumulation boundary")
        if set(state["parameters"]) != set(self.parameters):
            raise ValueError("Checkpoint trainable parameter names differ")
        for name, value in state["parameters"].items():
            if value.shape != self.parameters[name].shape or value.dtype != self.parameters[name].dtype:
                raise ValueError(f"Checkpoint parameter signature differs: {name}")
        if set(state["buffers"]) != set(self.buffers) or any(
            b.shape != self.buffers[n].shape or b.dtype != self.buffers[n].dtype
            for n, b in state["buffers"].items()
        ):
            raise ValueError("Checkpoint buffer signatures differ")
        with torch.no_grad():
            for name, p in self.parameters.items():
                p.copy_(state["parameters"][name].to(p.device))
            for name, b in self.buffers.items():
                b.copy_(state["buffers"][name].to(b.device))
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.optimizer.zero_grad(set_to_none=True)
        self.cursor = dict(cursor)
        self.last_checkpoint = checkpoint
        self.last_checkpoint_cursor = dict(cursor)
        restore_rng(state["rng"])  # Last: model setup/checkpoint loading may consume RNG.

    def run(self, *, stop_after_updates=None, deadline=None,
            estimated_update_seconds=None, checkpoint_reserve_seconds=120):
        """Optional absolute update-attempt limit enables controlled interruption tests."""
        if stop_after_updates is not None and (int(stop_after_updates) != stop_after_updates or stop_after_updates < 1):
            raise ValueError("stop_after_updates must be a positive integer or None")
        if deadline is not None and (
            not math.isfinite(deadline) or estimated_update_seconds is None
            or not math.isfinite(estimated_update_seconds) or estimated_update_seconds <= 0
            or not math.isfinite(checkpoint_reserve_seconds) or checkpoint_reserve_seconds < 0
        ):
            raise ValueError("Deadline requires a measured positive update estimate and nonnegative checkpoint reserve")
        started = time.monotonic()
        longest_update = estimated_update_seconds or 0
        stop_reason = "complete"
        events = []
        self.model.train()
        while self.cursor["epoch"] < self.epochs:
            if stop_after_updates is not None and self.cursor["update_attempts"] >= stop_after_updates:
                stop_reason = "update_limit"
                break
            if deadline is not None and time.monotonic() + 1.25 * longest_update + checkpoint_reserve_seconds >= deadline:
                stop_reason = "wall_deadline"
                # Reuse an already complete checkpoint at this cursor, including
                # an input checkpoint when no new update fits in this session.
                if self.last_checkpoint is None or self.last_checkpoint_cursor != self.cursor:
                    self.save_checkpoint()
                break
            update_started = time.monotonic()
            epoch, start = self.cursor["epoch"], self.cursor["next_batch"]
            generator = torch.Generator().manual_seed(self.seed + epoch)
            order = torch.randperm(len(self.records), generator=generator).tolist()
            end = min(start + self.grad_accum, self.num_batches)
            group_size = end - start
            self.optimizer.zero_grad(set_to_none=True)
            losses, consumed = [], []
            for batch_index in range(start, end):
                indices = order[batch_index * self.batch_size:(batch_index + 1) * self.batch_size]
                batch = self.collate_fn([self.records[i] for i in indices])
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with self._autocast():
                    loss = self.model(**batch).loss
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Non-finite training loss")
                losses.append(loss.detach().float().item())
                self.scaler.scale(loss / group_size).backward()
                consumed.extend(indices)
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(list(self.parameters.values()), 1.0)
            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            stepped = self.scaler.get_scale() >= scale_before
            if stepped:
                self.scheduler.step()
                self.cursor["global_step"] += 1
            self.optimizer.zero_grad(set_to_none=True)
            self.cursor["update_attempts"] += 1
            self.cursor["epoch"] = epoch + 1 if end == self.num_batches else epoch
            self.cursor["next_batch"] = 0 if end == self.num_batches else end
            event = {**self.cursor, "sample_indices": consumed, "loss": sum(losses) / group_size,
                     "learning_rate": self.scheduler.get_last_lr()[0], "optimizer_stepped": stepped}
            events.append(event)
            longest_update = max(longest_update, time.monotonic() - update_started)
            print(f"update={self.cursor['update_attempts']}/{self.total_updates} "
                  f"epoch={self.cursor['epoch']} next_batch={self.cursor['next_batch']} "
                  f"loss={event['loss']:.5f} lr={event['learning_rate']:.3g}", flush=True)
            stop = stop_after_updates is not None and self.cursor["update_attempts"] >= stop_after_updates
            if ((self.checkpoint_every and self.cursor["update_attempts"] % self.checkpoint_every == 0)
                    or self.cursor["epoch"] == self.epochs or stop):
                self.save_checkpoint()
            if stop:
                stop_reason = "update_limit"
                break
        self.last_run_summary = {
            "stop_reason": "complete" if self.cursor["epoch"] == self.epochs else stop_reason,
            "elapsed_seconds": time.monotonic() - started,
            "longest_update_seconds": longest_update,
            "updates_this_run": len(events),
            "cursor": dict(self.cursor),
            "checkpoint": str(self.last_checkpoint) if self.last_checkpoint is not None else None,
        }
        return events
