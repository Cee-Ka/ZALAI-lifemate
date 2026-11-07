# Specification: Evaluation & Submission Verification

## Capability: `eval`
Local scoring metrics, offline validation harness, and submission file validation implementing the repository scoring logic (independent equivalence to BTC's official leaderboard scorer has not been established).

### 1. State Hash Match (Necessary Condition)
- **Requirement 1.1**: Compare `predicted_state_hash == ground_truth_state_hash`.
- **Requirement 1.2**: If state hashes do not match, the sample receives an effective score of 0.

### 2. Tool-Call F1 Score (Sufficient Condition)
- **Requirement 2.1**: Tool name must match exactly.
- **Requirement 2.2**: Non-fuzzy arguments (IDs, integers, booleans, enums) must match exactly.
- **Requirement 2.3**: Free-text fuzzy arguments (`x-match: fuzzy`) are evaluated with character/token-level F1 after lowercase and Unicode NFC normalization, requiring $\text{Token-F1} \ge 0.6$.

### 3. Submission Verification
- **Requirement 3.1**: File must be valid UTF-8 JSON Lines.
- **Requirement 3.2**: For `public_test`, the file must contain exactly 634 lines corresponding to the 634 input IDs.
- **Requirement 3.3**: Must pass `zaic_tools --validate submission.jsonl` with 0 schema errors.
