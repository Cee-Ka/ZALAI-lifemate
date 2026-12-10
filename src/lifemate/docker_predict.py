"""Private-test inference inside the Docker image (organizers' guide, sections 5 and 10).

    python3 -m lifemate.docker_predict --data /data --out /result [--llm-url http://127.0.0.1:8000/v1/chat/completions --model lifemate]

Settings come from the LIFEMATE_* variables exported by docker/flags.sh (served model, ASR folder, deadline, orchestration,
retry cap, max turns, optional step-level vote and AMD memory); defaults below are the release values.

- The split is the folder of /data that holds <split>_tools_catalog.json; zaic_tools is imported from /data/<split>, never from a
  copy in the image, and the agent reads app data only through ToolEnv (one per sample, created once).
- Samples run one at a time, in file order: ASR of the current and history audio (Gipformer on CPU, same text as on GPU), then the
  agent loop against the local vLLM server that predict.sh started. Each line carries `time` in ms, measured from before the audio
  is read, as the guide's sample predict.py does. The file is flushed after every line, so a stop keeps every finished sample.
- A sample that fails still gets its line (the calls already made on its ToolEnv and that state's hash)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

from .agent import execute
from .asr import GipformerASR
from .context import normalize_asr
from .data import audio_path, catalog, installed_tools, items
from .llm import LocalChat
from .memory import load_memory_bank
from .toolenv import new_env


def find_split(root: Path) -> str:
    found = sorted(p.name for p in root.iterdir() if (p / f"{p.name}_tools_catalog.json").is_file())
    if len(found) != 1:
        raise SystemExit(f"expected one split folder with a tools catalog under {root}, found {found}")
    return found[0]


class Predictor:
    """Loaded resources plus one-sample prediction; used by main() and by predict_notebook.ipynb."""

    def __init__(self, data: Path, llm_url: str, model: str, asr_dir: Path, deadline: float, max_turns: int | None = None) -> None:
        self.root = data.resolve()
        self.split = find_split(self.root)
        self.specs = catalog(self.root, self.split)
        memory_setting = os.environ.get("LIFEMATE_AGENT_MEMORY", "0")
        if memory_setting not in {"0", "1"}:
            raise ValueError("LIFEMATE_AGENT_MEMORY must be 0 or 1")
        self.agent_memory = memory_setting == "1"
        self.memory_bank = None
        self.memory_bank_sha256 = None
        if self.agent_memory:
            memory_path = os.environ.get("LIFEMATE_MEMORY_BANK")
            self.memory_bank_sha256 = os.environ.get("LIFEMATE_MEMORY_BANK_SHA256")
            if not memory_path or not self.memory_bank_sha256:
                raise ValueError("AMD memory requires LIFEMATE_MEMORY_BANK and LIFEMATE_MEMORY_BANK_SHA256")
            bank_path = Path(memory_path)
            self.memory_bank = load_memory_bank(bank_path, self.memory_bank_sha256)
            self.memory_bank_sha256 = hashlib.sha256(bank_path.read_bytes()).hexdigest()
        ensemble = os.environ.get("LIFEMATE_ENSEMBLE", "").strip()
        if ensemble:
            from .ensemble import adaptive4_from_env, require_vote_mode_dependencies, vote_mode_from_env
            require_vote_mode_dependencies(vote_mode_from_env())
            if adaptive4_from_env() and len(ensemble.split(",")) != 4:
                raise ValueError(f"LIFEMATE_ENSEMBLE_ADAPTIVE4=1 requires exactly 4 ensemble members; got {len(ensemble.split(','))}")
        elif os.environ.get("LIFEMATE_ENSEMBLE_ADAPTIVE4", "").strip():
            from .ensemble import adaptive4_from_env
            if adaptive4_from_env():
                raise ValueError("LIFEMATE_ENSEMBLE_ADAPTIVE4=1 requires a 4-member LIFEMATE_ENSEMBLE")
        self.asr = GipformerASR(asr_dir, device="cpu")
        self.orchestration = os.environ.get("LIFEMATE_ORCHESTRATION", "E1P")
        self.branch_a = os.environ.get("LIFEMATE_BRANCH_A", "0") == "1"
        self.retry_cap = int(os.environ.get("LIFEMATE_RETRY_CAP", "2"))
        max_turns = max_turns or int(os.environ.get("LIFEMATE_MAX_TURNS", "10"))
        if ensemble:   # step-level vote of several served LoRAs on the one ToolEnv (lifemate.ensemble); first member breaks ties
            from .ensemble import EnsembleChat
            self.llm = EnsembleChat(llm_url, [tuple(m.split(":", 1)) for m in ensemble.split(",")], timeout=deadline)
        else:
            self.llm = LocalChat(llm_url, model, timeout=deadline)
        self.deadline, self.max_turns = deadline, max_turns
        self.failed: list[str] = []                       # ids whose agent loop raised; their lines keep the calls made
        self.last_sample_status: dict | None = None
        self.sample_statuses: list[dict] = []

    def samples(self) -> list[dict]:
        return list(items(self.root, self.split))

    def predict(self, item: dict, log=lambda kind, record: None) -> dict:
        """One sample: ASR, agent loop on its single ToolEnv; returns the submission line (with time in ms)."""
        t1 = time.perf_counter()                            # before the audio is read
        env = new_env(self.root, self.split, item["id"])    # exactly one ToolEnv for this sample
        cache: dict[str, str] = {}
        term_record: dict = {}

        def _capture_log(kind: str, record: dict) -> None:
            if kind == "terminations" and isinstance(record, dict):
                term_record.update(record)
            log(kind, record)

        def transcribe(relative: str) -> str:
            if relative not in cache:
                cache[relative] = normalize_asr(self.asr.transcribe(audio_path(self.root, self.split, relative)))
            return cache[relative]

        runtime_status = "completed"
        caught_error: str | None = None
        try:
            transcript = transcribe(item["audio"])
            view = {key: item[key] for key in ("id", "audio", "context", "history")}
            if hasattr(self.llm, "bind"):
                self.llm.bind(view, transcript, installed_tools(view, self.specs))
                self.llm.last_votes = []
            execute(view, transcript, installed_tools(view, self.specs), env, self.llm, transcribe, _capture_log, max_turns=self.max_turns,
                    deadline_seconds=self.deadline - (time.perf_counter() - t1), orchestration=self.orchestration, dedup_calls=True,
                    retry_cap=self.retry_cap, branch_a=self.branch_a, agent_memory=self.agent_memory,
                    memory_bank=self.memory_bank)
        except Exception as exc:  # the line is still written from the ToolEnv
            runtime_status = "error"
            caught_error = f"{type(exc).__name__}: {exc}"
            self.failed.append(item["id"])
            log("error", {"sample_id": item["id"], "error": caught_error, "termination_status": term_record.get("status")})
        finally:
            if getattr(self.llm, "last_votes", None):
                log("ensemble_votes", {"sample_id": item["id"], "votes": self.llm.last_votes})
        elapsed_ms = int((time.perf_counter() - t1) * 1000)
        calls = env.get_tool_calls()
        termination_status = term_record.get("status") or ("timeout" if runtime_status == "error" and "Timeout" in (caught_error or "") else runtime_status)
        status_entry = {
            "id": item["id"],
            "runtime_status": runtime_status,
            "termination_status": termination_status,
            "turns": term_record.get("turns"),
            "error": caught_error,
            "calls": len(calls),
            "time_ms": elapsed_ms,
            "over_27s": elapsed_ms > 27_000,
            "over_30s": elapsed_ms > 30_000,
        }
        self.last_sample_status = status_entry
        self.sample_statuses.append(status_entry)
        log("sample_status", status_entry)
        return {"id": item["id"], "tool_calls": calls, "state_hash": env.get_state_hash(), "time": elapsed_ms}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/data"))
    ap.add_argument("--out", type=Path, default=Path("/result"))
    ap.add_argument("--llm-url", default=os.environ.get("LIFEMATE_LLM_URL", "http://127.0.0.1:8000/v1/chat/completions"))
    ap.add_argument("--model", default=os.environ.get("LIFEMATE_SERVED_MODEL", "lifemate"))
    ap.add_argument("--asr-dir", type=Path, default=Path(os.environ.get("LIFEMATE_ASR_DIR", "/code/models/gipformer")))
    ap.add_argument("--deadline", type=float, default=float(os.environ.get("LIFEMATE_DEADLINE", "27")), help="seconds per sample, ASR included")
    ap.add_argument("--max-turns", type=int, default=int(os.environ.get("LIFEMATE_MAX_TURNS", "10")))
    ap.add_argument("--limit", type=int, help="first N samples only (smoke test)")
    a = ap.parse_args()
    random.seed(42)
    t_load = time.perf_counter()
    pred = Predictor(a.data, a.llm_url, a.model, a.asr_dir, a.deadline, a.max_turns)
    llm = (
        f"vote {os.environ['LIFEMATE_ENSEMBLE']} (mode={pred.llm.vote_mode}{', adaptive4=1' if pred.llm.adaptive4 else ''})"
        if os.environ.get("LIFEMATE_ENSEMBLE")
        else f"LLM {a.model}"
    )
    memory_status = (f"AMD memory {len(pred.memory_bank['memories'])} cards sha256={pred.memory_bank_sha256}"
                     if pred.agent_memory else "AMD memory off")
    print(f"lifemate: split {pred.split}, ASR loaded in {time.perf_counter() - t_load:.1f}s, {llm} at {a.llm_url}, "
          f"orchestration {pred.orchestration}, retry cap {pred.retry_cap}, Branch A {pred.branch_a}, {memory_status}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "logs").mkdir(exist_ok=True)
    selected = pred.samples()[: a.limit] if a.limit else pred.samples()
    times = []
    abnormal_statuses = {"step_limit", "timeout", "deadline", "model_error", "invalid_response", "duplicate_loop", "call_error", "error"}
    with (
        (a.out / "submission.jsonl").open("w", encoding="utf-8") as fout,
        (a.out / "logs/trace.jsonl").open("w", encoding="utf-8") as trace,
        (a.out / "logs/sample_status.jsonl").open("w", encoding="utf-8") as sstatus,
    ):
        def log(kind: str, record: dict) -> None:
            trace.write(json.dumps({"kind": kind, **record}, ensure_ascii=False, default=str) + "\n")
        for k, item in enumerate(selected, 1):
            row = pred.predict(item, log)
            times.append(row["time"])
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            if pred.last_sample_status is not None:
                sstatus.write(json.dumps(pred.last_sample_status, ensure_ascii=False) + "\n")
                sstatus.flush()
            if k % 50 == 0 or k == len(selected):
                print(f"lifemate: {k}/{len(selected)} samples, mean {sum(times) / len(times):.0f} ms, max {max(times)} ms", flush=True)
    abnormal_ids = [
        st["id"] for st in pred.sample_statuses
        if st["runtime_status"] != "completed" or st["termination_status"] in abnormal_statuses
    ]
    over_27s_ids = [st["id"] for st in pred.sample_statuses if st["over_27s"]]
    over_30s_ids = [st["id"] for st in pred.sample_statuses if st["over_30s"]]
    exec_summary = {
        "split": pred.split,
        "samples": len(selected),
        "caught_error_count": len(pred.failed),
        "failed_sample_ids": list(pred.failed),
        "abnormal_termination_count": len(abnormal_ids),
        "abnormal_termination_ids": abnormal_ids,
        "over_27s_count": len(over_27s_ids),
        "over_27s_ids": over_27s_ids,
        "over_30s_count": len(over_30s_ids),
        "over_30s_ids": over_30s_ids,
        "clean_ready": len(pred.failed) == 0 and len(abnormal_ids) == 0 and len(over_30s_ids) == 0,
    }
    (a.out / "logs/execution_summary.json").write_text(json.dumps(exec_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"lifemate: wrote {a.out / 'submission.jsonl'} ({len(selected)} lines, {len(pred.failed)} failed samples"
          f"{': ' + ' '.join(pred.failed) if pred.failed else ''}; details in logs/trace.jsonl and logs/sample_status.jsonl)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
