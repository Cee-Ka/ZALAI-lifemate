# Scorer Audit vs Track 1 Guide (Slides 17–19)

**Audit Date:** 2026-11-10  
**Source Document:** `docs/Zalo_AI_Track1_2026_agent_readable.md`, Slides 17–19  
**Target Code:** `src/eval/scorer.py` (SHA256: `1d186ce8dafb64a0fd18a5de1dbebeba26c57f94af983dfb8fc6d9f1f666b191`)  
**Test Suite:** `tests/test_scorer.py` (13 tests, 7 subtests — 100% PASSED)

---

## 1. Compliance Checklist

| Rule / Requirement | Slide Specification (Slides 17–19) | Implementation in `src/eval/scorer.py` | Status |
|---|---|---|---|
| **Empty Gold Handling** | Score = 1 only if submitted list is also empty; otherwise 0. | `tool_f1 = 1.0 if not pred_calls and not gt_calls else ...` (line 132); if `gt_calls` is empty and `pred_calls` is non-empty, `matched = 0 -> tool_f1 = 0.0`. Gated by `state_match`. | **VERIFIED** |
| **State Hash Gate** | Final state hash mismatch scores 0 immediately, regardless of call matches. | `final_score = tool_f1 if state_match else 0.0` (line 138). | **VERIFIED** |
| **One-to-One Call Matching** | Each gold call matches at most one predicted call (M). Bipartite matching. | `_max_matches()` implements bipartite maximum matching via augmenting paths (lines 95–113). Prevents duplicate spamming. | **VERIFIED** |
| **Tool Name Agreement** | Exact same tool name required. | `predicted.get("name") == expected.get("name")` (line 86). | **VERIFIED** |
| **Exact Parameters** | IDs, amounts, timestamps, boolean, numerical types must match exactly. | `_strict_equal()` enforces strict type and value identity (lines 44–56). | **VERIFIED** |
| **Free-Text Matching** | Free-text arguments need only be sufficiently close / fuzzy text match. | `spec.get("x-match") == "fuzzy"` evaluates token F1 with NFC + lowercase (`compute_token_f1(pred, gt) >= 0.6`). | **MATCHED (WITH ASSUMPTION)** |
| **Order Sensitivity** | Order is NOT directly checked for call matching, but execution order affects state. | `_max_matches` is order-invariant for bipartite matching; execution order alters `ToolEnv.get_state_hash()`, which is strictly checked by the state hash gate. | **VERIFIED** |
| **Rejected / Extra Calls** | Rejected and extra calls still count in denominator as unmatched submitted calls ($U$). | Every predicted call passed in `pred_calls` increments `len(pred_calls)`, exactly matching $P = M / (M + U)$ and $F_1 = 2 \cdot M / (len(P) + len(G))$. | **VERIFIED** |
| **Clarification Calls** | `sys.ask_missing_info` is treated as a regular tool call with structured arguments. | Evaluated through standard schema matching in `_call_matches()`. | **VERIFIED** |

---

## 2. Mathematical Parity Verification

Slide 17 defines:
$$P = \frac{M}{M + U}, \quad R = \frac{M}{G}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

Where:
- $M$ = number of matched calls (one-to-one)
- $U$ = unmatched submitted calls (so $M + U = |\text{pred\_calls}|$)
- $G$ = total number of gold calls ($|\text{gt\_calls}|$)

Substituting:
$$F_1 = \frac{2 \cdot \frac{M}{M+U} \cdot \frac{M}{G}}{\frac{M}{M+U} + \frac{M}{G}} = \frac{2 \cdot \frac{M^2}{(M+U)G}}{\frac{M(G + M + U)}{(M+U)G}} = \frac{2 \cdot M}{|\text{pred\_calls}| + |\text{gt\_calls}|}$$

This matches line 132 in `src/eval/scorer.py` bit-for-bit:
```python
tool_f1 = 1.0 if not pred_calls and not gt_calls else 2 * matched / (len(pred_calls) + len(gt_calls))
```

---

## 3. Audit of Slide 19 Example Variants (`train_0030`)

Gold: `get_balance`, `list_beneficiaries`, `transfer(acc_01, ben_01, 1200000)` ($G = 3$).

| Variant | Description | Hash Match | $M$ | $U$ | Expected Score | `scorer.py` Score |
|---|---|---|---|---|---|---|
| A | All 3 gold calls | Yes | 3 | 0 | 1.00 | **1.00** |
| B | Skip `get_balance` | Yes | 2 | 0 | 0.80 | **0.80** |
| C | A + unnecessary `contacts.search` | Yes | 3 | 1 | 0.857 (0.86) | **0.857** |
| D | A + 1 rejected `transfer` | Yes | 3 | 1 | 0.857 (0.86) | **0.857** |
| E | Transfer wrong amount (`1000000`) | No | 2 | 1 | 0.00 | **0.00** |
| F | Empty call list | No | 0 | 0 | 0.00 | **0.00** |

All variants yield exact parity with the slide.

---

## 4. Known Discrepancies & Non-Standard Assumptions

1. **Fuzzy Match Threshold ($\tau = 0.6$):**
   - Slide 18 states "Close / fuzzy text match" but does **not** specify the numeric threshold.
   - The repo uses $\text{Token } F_1 \ge 0.6$ on whitespace-split tokens after Unicode NFC and lowercase normalization.
   - *Risk:* If BTC uses a different threshold (e.g., 0.5 or 0.7) or Levenshtein/character-based metric, scores near the boundary may differ. The $\tau = 0.6$ assumption is retained as canonical repo policy unless BTC clarifies.
2. **Catalog Scope:**
   - Free-text matching applies strictly to schema fields tagged with `"x-match": "fuzzy"`. Fields not tagged must match strictly.
