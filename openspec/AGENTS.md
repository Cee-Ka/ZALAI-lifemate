# OpenSpec Agent Collaboration Guidelines

This repository follows **Spec-Driven Development (SDD)** with OpenSpec.
All AI assistants (Antigravity, Cursor, Claude Code, Cline, Copilot) and human contributors must follow these procedures.

## 1. Golden Rules
1. **Never "vibe code"**: Before implementing a feature or refactoring, check the relevant specification under `openspec/specs/`.
2. **Propose changes before executing**:
   - For new features or breaking modifications, create a proposal under `openspec/changes/<change-name>/`.
   - Each proposal requires:
     - `proposal.md`: Summary of problem, proposed solution, and trade-offs.
     - `specs/`: Delta specifications detailing exact behavioral requirements.
     - `tasks.md`: Clear step-by-step checklist.
3. **Respect Competition Invariants**:
   - Total model parameters must never exceed 6.0B (LLM < 5.0B).
   - Only 1 `ToolEnv` instance per sample. No trial-and-error environment calls.
   - Always normalize text to Vietnamese Unicode NFC (`unicodedata.normalize('NFC', text)`).
   - Enforce hard 24-second timeout per sample.

## 2. Directory Structure
```text
openspec/
├── project.md          # Global architecture, tech stack & constraints
├── config.yaml         # OpenSpec configuration
├── AGENTS.md           # This file
├── specs/              # Active specifications (single source of truth)
│   ├── pipeline/       # 5-layer pipeline architecture
│   ├── guard/          # Schema guard, type coercion, timeout
│   └── eval/           # F1 score & state_hash evaluation
└── changes/            # Feature proposals undergoing review
```

## 3. Toolchain & Commands
- **Environment runner**: Always run commands via `uv run` (e.g., `uv run pytest`).
- **Data directory**: Datasets live under `data/` (`data/train`, `data/public_test`).
