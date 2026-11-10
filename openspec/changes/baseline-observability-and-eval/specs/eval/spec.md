# Evaluation Specification Delta: Metrics Export and Error Taxonomy

## 1. Metrics Export
- `scripts/evaluate.py` must support `--output <path>` to export a standard JSON object containing:
  - `total_samples`: int
  - `state_acc`: float
  - `tool_acc`: float
  - `tool_f1`: float
  - `mean_score`: float
- Optional `--per-sample-csv <path>` to output per-sample metrics (`id`, `state_match`, `tool_match`, `tool_f1`, `final_score`, `stop_reason`, `clarification_origin`, `pred_call_count`, `gold_call_count`, `timings`).

## 2. Distinction between Local Scorer and Official Competition Scorer
- Local scorer implements maximum bipartite matching between predicted and gold tool calls, applying schema-based fuzzy match rules for free-text strings and temporal ISO timestamps.
- Local scorer matching is permutation-invariant; full tool match indicates unordered call multiset equivalence with state hash match, not exact ordered trajectory equality.
- Official competition scoring strictly gates final score with `state_hash == gold_state_hash`.

## 3. Strict Primary Error Attribution
- When analyzing imperfect samples:
  - Overlapping symptom groups (e.g., fewer calls, more calls, ends with ask, wrong tool, wrong args) must be reported separately from root-cause attribution.
  - Primary root cause must only be assigned based on verified execution traces (stop reasons, schema rejection, guard decision, ASR discrepancy). Speculative root-cause assignment without traces is forbidden.
