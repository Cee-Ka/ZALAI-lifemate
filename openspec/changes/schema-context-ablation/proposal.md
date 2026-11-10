# Proposal: Schema Context Ablation (S0 vs S1)

## Summary
Investigate whether expanding schema prompt representation from the top-20 keyword-ranked tools (S0) to all permitted tools in compact representation (S1) improves tool calling recall and downstream task score.

## Motivation
Currently, S0 ranks allowed tools by word overlap with the user transcript, selecting at most 20 tools plus `sys.ask_missing_info` for full schema definition, while remaining allowed tools are relegated to a brief `Other tools: name(param1,...)` list without parameter type/enum/format definitions.
On `train_1545`, 373 of 3,541 gold tool calls (10.53%) across 283 samples (18.32%) fall outside the top-20 detailed tools.
On `dev200`, 57 of 455 gold tool calls (12.53%) across 44 samples (22.00%) fall outside the top-20 detailed tools.
On public test, 553 of 634 samples (87.22%) have more than 20 allowed tools.

## Proposed Change
Introduce an isolated schema ablation:
- **S0 (Control):** Current baseline top-20 ranked tools with compact schema + `sys.ask_missing_info` + `Other tools` required-param signatures.
- **S1 (Candidate):** All permitted tools provided in compact schema using the exact same schema compactor, with empty `Other tools`.
Controlled variable: only tool schema coverage is varied. The serializer, compactor, runtime, prompt template, decoder, and agent weights remain strictly identical.

## Token Budget Feasibility
Token measurement on Dev 200 with local Qwen2.5-3B-Instruct tokenizer shows:
- S0: p50 = 2,499.5 tokens, p95 = 3,560.8 tokens, max = 4,183 tokens.
- S1: p50 = 3,693.0 tokens, p95 = 5,763.0 tokens, max = 6,568 tokens.
- Cap: 8,192 tokens. Zero overflows (>8192) across all 200 samples. Minimum headroom is 1,624 tokens for multi-turn generation and tool observations.
