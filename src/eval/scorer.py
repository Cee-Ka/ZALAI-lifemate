"""Local Tool-Call F1 scoring with the official state-hash gate."""

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import unicodedata
from typing import Any, Dict, List


@lru_cache(maxsize=1)
def _default_catalog() -> dict:
    path = Path(__file__).resolve().parents[2] / "data/train/train_tools_catalog.json"
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _catalog_tools(catalog: Any) -> dict:
    if catalog is None:
        catalog = _default_catalog()
    if isinstance(catalog, list):
        tools = catalog
    elif "apps" in catalog:
        tools = [tool for app in catalog["apps"] for tool in app.get("tools", [])]
    elif "tools" in catalog:
        tools = catalog["tools"]
    else:
        return catalog
    return {tool["name"]: tool for tool in tools}


def compute_token_f1(pred_str: str, gt_str: str) -> float:
    """Multiset token F1 after Unicode NFC normalization and lowercasing."""
    if not isinstance(pred_str, str) or not isinstance(gt_str, str):
        return 0.0
    predicted = unicodedata.normalize("NFC", pred_str).lower().split()
    expected = unicodedata.normalize("NFC", gt_str).lower().split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * overlap / (len(predicted) + len(expected))


def _strict_equal(predicted: Any, expected: Any) -> bool:
    """Compare JSON values without treating bool as int or int as float."""
    if type(predicted) is not type(expected):
        return False
    if isinstance(expected, dict):
        return predicted.keys() == expected.keys() and all(
            _strict_equal(predicted[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(predicted) == len(expected) and all(
            _strict_equal(p, g) for p, g in zip(predicted, expected)
        )
    return predicted == expected


def _argument_matches(predicted: Any, expected: Any, spec: dict) -> bool:
    if spec.get("x-match") == "fuzzy":
        return (
            isinstance(predicted, str)
            and isinstance(expected, str)
            and compute_token_f1(predicted, expected) >= 0.6
        )
    if type(predicted) is not type(expected):
        return False
    if isinstance(expected, dict):
        properties = spec.get("properties", {})
        return predicted.keys() == expected.keys() and all(
            _argument_matches(predicted[key], value, properties.get(key, {}))
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        item_spec = spec.get("items", {})
        return len(predicted) == len(expected) and all(
            _argument_matches(p, g, item_spec) for p, g in zip(predicted, expected)
        )
    return _strict_equal(predicted, expected)


def _call_matches(predicted: dict, expected: dict, tools: dict) -> bool:
    if not isinstance(predicted, dict) or not isinstance(expected, dict):
        return False
    name = expected.get("name")
    if predicted.get("name") != name or not isinstance(name, str):
        return False
    p_args, g_args = predicted.get("arguments"), expected.get("arguments")
    if not isinstance(p_args, dict) or not isinstance(g_args, dict):
        return False
    spec = tools.get(name, {}).get("parameters", {})
    return _argument_matches(p_args, g_args, spec)


def _max_matches(pred_calls: list, gt_calls: list, tools: dict) -> int:
    """Maximum one-to-one matching prevents duplicate calls inflating recall."""
    edges = [
        [j for j, gt in enumerate(gt_calls) if _call_matches(pred, gt, tools)]
        for pred in pred_calls
    ]
    owner = [-1] * len(gt_calls)

    def augment(i: int, seen: set) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if owner[j] == -1 or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(augment(i, set()) for i in range(len(pred_calls)))


def evaluate_sample(
    pred_calls: List[Dict[str, Any]],
    pred_state_hash: str,
    gt_calls: List[Dict[str, Any]],
    gt_state_hash: str,
    catalog: Any = None,
) -> Dict[str, Any]:
    """Return call F1 and its effective score, gated by final state hash."""
    if not isinstance(pred_calls, list) or not isinstance(gt_calls, list):
        raise ValueError("tool_calls must be lists")
    if not isinstance(pred_state_hash, str) or not pred_state_hash:
        raise ValueError("prediction is missing state_hash")
    if not isinstance(gt_state_hash, str) or not gt_state_hash:
        raise ValueError("ground truth is missing state_hash")
    tools = _catalog_tools(catalog)
    matched = _max_matches(pred_calls, gt_calls, tools)
    tool_f1 = 1.0 if not pred_calls and not gt_calls else 2 * matched / (len(pred_calls) + len(gt_calls))
    state_match = pred_state_hash == gt_state_hash
    return {
        "state_match": state_match,
        "tool_match": matched == len(pred_calls) == len(gt_calls),
        "tool_f1": tool_f1,
        "final_score": tool_f1 if state_match else 0.0,
    }


def _index_by_id(records: list, source: str) -> dict:
    indexed = {}
    for position, record in enumerate(records, 1):
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"]:
            raise ValueError(f"{source} record {position} has a missing or invalid id")
        qid = record["id"]
        if qid in indexed:
            raise ValueError(f"{source} contains duplicate id {qid!r}")
        indexed[qid] = record
    return indexed


def evaluate_split(predictions: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]], catalog: Any = None) -> Dict[str, float]:
    """Score a complete split, rejecting missing, duplicate, or unknown IDs."""
    pred_map = _index_by_id(predictions, "predictions")
    gt_map = _index_by_id(ground_truth, "ground truth")
    missing = gt_map.keys() - pred_map.keys()
    extra = pred_map.keys() - gt_map.keys()
    if missing or extra:
        raise ValueError(f"ID mismatch: missing={sorted(missing)}, unknown={sorted(extra)}")
    total = len(gt_map)
    if not total:
        return {"total_samples": 0, "state_acc": 0.0, "tool_acc": 0.0, "tool_f1": 0.0, "mean_score": 0.0}

    results = []
    tools = _catalog_tools(catalog)
    for qid, gt in gt_map.items():
        pred = pred_map[qid]
        label = gt.get("label")
        if not isinstance(label, dict) or not isinstance(label.get("tool_calls"), list):
            raise ValueError(f"ground truth {qid!r} is missing label.tool_calls")
        if "tool_calls" not in pred:
            raise ValueError(f"prediction {qid!r} is missing tool_calls")
        results.append(evaluate_sample(
            pred["tool_calls"], pred.get("state_hash"),
            label["tool_calls"], label.get("state_hash"), tools,
        ))
    return {
        "total_samples": total,
        "state_acc": sum(r["state_match"] for r in results) / total,
        "tool_acc": sum(r["tool_match"] for r in results) / total,
        "tool_f1": sum(r["tool_f1"] for r in results) / total,
        "mean_score": sum(r["final_score"] for r in results) / total,
    }
