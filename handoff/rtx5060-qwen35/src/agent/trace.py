"""Structured execution tracing for LifeMate agent."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


STOP_REASONS = {
    "model_finish",
    "parse_error",
    "unknown_tool",
    "schema_reject",
    "guard_ask",
    "model_ask",
    "max_turns",
    "timeout",
    "generation_limit",
    "exception",
    "fatal_cuda_error",
    "completed",
}


@dataclass
class TurnTrace:
    turn_index: int
    raw_model_output: str | None = None
    parsed_action: dict[str, Any] | None = None
    repaired: bool = False
    repair_rule: str | None = None
    normalized_arguments: dict[str, Any] | None = None
    schema_validation: dict[str, Any] = field(default_factory=lambda: {"valid": True, "error": None})
    guard_decision: dict[str, Any] = field(default_factory=lambda: {"action": "allow", "reason": "", "evidence_used": []})
    clarification_origin: str | None = None  # "model" | "guard" | None
    executed_call: dict[str, Any] | None = None
    tool_observation: Any = None
    stop_reason: str | None = None
    model_ms: float = 0.0
    generation: dict[str, Any] = field(default_factory=dict)
    guard_ms: float = 0.0
    tool_ms: float = 0.0


@dataclass
class SampleTrace:
    run_id: str
    sample_id: str
    transcript_source: str  # "asr" | "cache" | "gold_diagnostic"
    history_source: str     # "audio" | "cache" | "gold_diagnostic"
    cache_hit: bool
    schema_config: dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    turns: list[dict[str, Any]] = field(default_factory=list)
    final_stop_reason: str = "completed"
    final_clarification_origin: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    state_hash: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TraceLogger:
    """Thread-safe / process-local JSONL tracer for agent runs."""

    def __init__(self, trace_file: str | Path | None):
        self.trace_file = Path(trace_file) if trace_file else None
        if self.trace_file:
            self.trace_file.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self.trace_file.open("a", encoding="utf-8")
        else:
            self._stream = None

    def log_sample(self, sample_trace: SampleTrace) -> None:
        if self._stream is None:
            return
        line = json.dumps(sample_trace.to_dict(), ensure_ascii=False)
        self._stream.write(line + "\n")
        self._stream.flush()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
