# LifeMate — Zalo AI Challenge 2026 Workspace Rules

> **Version Note**: These rules were originally authored for the `baseline-0` workspace. For the final `v4_sg1` submission on `main`:
> - The per-sample deadline in `docker/flags.sh` is `LIFEMATE_DEADLINE=27` seconds (under the 30s competition cutoff), rather than `24-25s`.
> - Python dependencies are managed via `pyproject.toml` and `docker/requirements.txt` (rather than `uv run` / `uv.lock`), and specifications are documented in `README.md`, `pipeline.md`, and `manifests/` (the `openspec/` directory is preserved on `baseline-0`).

## 1. System & Hardware Constraints
- **Model Parameter Limit**: Total pipeline $< 6.0\text{B}$ parameters. LLM / SLM component $< 5.0\text{B}$ parameters. Context window budget $\le 16,384$ tokens.
- **Target Hardware**: Single NVIDIA A30 GPU (24GB VRAM), 16 vCPU, 64GB RAM.
- **Offline Execution**: Final pipeline must operate strictly offline (`HF_HUB_OFFLINE=1`) with all model weights packaged locally.

## 2. Environment & Tool Calling Constraints
- **Single ToolEnv Instance**: For every evaluation/inference sample, instantiate `ToolEnv(split, item["id"], root=ROOT)` exactly once. Never create temporary/secondary environments or probe files directly in `*_environment/`.
- **State Mutation Awareness**:
  - Read-only tools (`kind: read`) fetch context; do not call unnecessarily.
  - State-mutating tools (`kind: write`) alter the environment; a single wrong or extra call zeroes out the sample score (`state_hash` mismatch).
- **Fallback & Edge Handling**:
  - Missing mandatory parameters: Call `sys.ask_missing_info` with `{"tool_name": "...", "params": [...]}`.
  - Out of scope / unsupported requests: Emit empty tool calls `[]`.
- **Timeout Guard**: Every sample inference loop must enforce a hard 24-25s timeout safeguard (competition cutoff: 30s).

## 3. Data & Text Normalization Invariants
- **Unicode NFC**: Normalize all Vietnamese strings in transcripts, prompts, and tool arguments with `unicodedata.normalize('NFC', ...)`.
- **Inverse Text Normalization (ITN)**: Convert spoken numbers, currencies, dates, and times into standardized formats before tool argument construction.
- **Deterministic Inference**: Always set `temperature = 0.0` and fix seeds across torch, numpy, and random.

## 4. Spec-Driven Collaboration (OpenSpec)
- Check specifications in `openspec/specs/` before implementing capabilities.
- Propose new features or breaking architectural changes through `openspec/changes/<change-name>/`.
- Run commands using `uv run` for consistent environment execution.
