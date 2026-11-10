"""Create a deterministic, conversation/scenario-grouped local train/dev split.

Only labeled JSONL is inspected for grouping. ToolEnv is instantiated once per
selected dev sample to replay its gold calls and capture the final state hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
sys.path.insert(0, str(TRAIN_DIR))
from zaic_tools import ToolEnv  # noqa: E402


def _text(value: str) -> str:
    value = unicodedata.normalize("NFC", value).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", value)).strip()


def _conversation(item: dict) -> tuple[str, ...]:
    return tuple(_text(turn.get("audio_text", "")) for turn in item.get("history", [])
                 if turn.get("role") == "user" and turn.get("audio_text"))


def categorize_sample(item: dict) -> str:
    calls = item.get("label", {}).get("tool_calls", [])
    if not calls:
        return "empty"
    first = calls[0]["name"]
    if first == "sys.ask_missing_info":
        return "missing_info"
    return "multi_step" if len(calls) > 1 else f"single_{first.split('.')[0]}"


def group_samples(samples: list[dict], similarity: float = 0.82) -> list[list[int]]:
    """Connect shared conversation prefixes and near-identical request templates.

    Character n-gram TF-IDF catches paraphrased/slot-changed scenarios without
    relying on IDs, label state, or any environment files. Connected components
    keep the entire transitive family in one split.
    """
    if not 0 < similarity <= 1:
        raise ValueError("similarity must be in (0, 1]")
    n = len(samples)
    if not n:
        return []
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    histories = [_conversation(item) for item in samples]
    by_prefix: dict[tuple[str, ...], int] = {}
    for i, history in enumerate(histories):
        for length in range(1, len(history) + 1):
            prefix = history[:length]
            if prefix in by_prefix:
                join(i, by_prefix[prefix])
            else:
                by_prefix[prefix] = i

    requests = [_text(item.get("audio_text", "")) for item in samples]
    if any(requests):
        grams = [set(s[k:k + width] for width in (2, 3, 4)
                     for k in range(max(0, len(s) - width + 1))) for s in requests]
        postings: dict[str, list[int]] = defaultdict(list)
        for i, features in enumerate(grams):
            for feature in features:
                postings[feature].append(i)
        weights = {feature: math.log((n + 1) / (len(rows) + 1)) + 1
                   for feature, rows in postings.items()}
        norms = [math.sqrt(sum(weights[f] ** 2 for f in features))
                 for features in grams]
        exact: dict[str, int] = {}
        for i in range(n):
            if requests[i] in exact and requests[i]:
                join(i, exact[requests[i]])
            else:
                exact[requests[i]] = i
            candidates = set()
            rare = sorted((f for f in grams[i] if 1 < len(postings[f]) <= max(20, n // 16)
                           and len(f) == 4), key=lambda f: (len(postings[f]), f))[:20]
            for feature in rare:
                candidates.update(j for j in postings[feature] if j > i)
            for j in candidates:
                if not norms[i] or not norms[j]:
                    continue
                if min(len(requests[i]), len(requests[j])) / max(len(requests[i]), len(requests[j])) < 0.55:
                    continue
                overlap = grams[i] & grams[j]
                score = sum(weights[f] ** 2 for f in overlap) / (norms[i] * norms[j])
                if score >= similarity:
                    join(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)
    return sorted(groups.values(), key=lambda group: group[0])


def split_samples(samples: list[dict], target_dev: int = 200, seed: int = 42,
                  similarity: float = 0.82) -> tuple[list[dict], list[dict]]:
    if not 0 <= target_dev <= len(samples):
        raise ValueError("target_dev must be between zero and sample count")
    ids = [item["id"] for item in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sample IDs")
    groups = group_samples(samples, similarity)
    ratio = target_dev / len(samples) if samples else 0
    categories = [categorize_sample(item) for item in samples]
    totals: dict[str, int] = defaultdict(int)
    for category in categories:
        totals[category] += 1
    desired = {category: count * ratio for category, count in totals.items()}
    selected: set[int] = set()
    category_counts: dict[str, int] = defaultdict(int)
    dev_count = 0

    def group_key(group: list[int]) -> str:
        members = "|".join(sorted(ids[i] for i in group))
        return hashlib.sha256(f"{seed}|{members}".encode()).hexdigest()

    # One pass of deterministic group-level selection; prefer category balance,
    # then proximity to the requested overall size. Never split a component.
    for group in sorted(groups, key=group_key):
        counts: dict[str, int] = defaultdict(int)
        for i in group:
            counts[categories[i]] += 1
        before = sum(abs(category_counts[c] - desired[c]) for c in totals)
        after = sum(abs(category_counts[c] + counts[c] - desired[c]) for c in totals)
        if (after - before, abs(dev_count + len(group) - target_dev)) < (
            0, abs(dev_count - target_dev)
        ):
            selected.update(group)
            dev_count += len(group)
            for category, count in counts.items():
                category_counts[category] += count

    # Refine the size with whole components. Singletons usually permit an exact
    # target; when they do not, retain the closest reachable size.
    while dev_count != target_dev:
        removing = dev_count > target_dev
        options = [g for g in groups if (g[0] in selected) == removing]

        def adjustment_key(group: list[int]) -> tuple:
            delta = -len(group) if removing else len(group)
            counts: dict[str, int] = defaultdict(int)
            for i in group:
                counts[categories[i]] += 1
            imbalance = sum(abs(category_counts[c] + (-counts[c] if removing else counts[c])
                                - desired[c]) for c in totals)
            return (abs(dev_count + delta - target_dev), imbalance, group_key(group))

        if not options:
            break
        best = min(options, key=adjustment_key)
        delta = -len(best) if removing else len(best)
        if abs(dev_count + delta - target_dev) >= abs(dev_count - target_dev):
            break
        for i in best:
            if removing:
                selected.remove(i)
                category_counts[categories[i]] -= 1
            else:
                selected.add(i)
                category_counts[categories[i]] += 1
        dev_count += delta

    train = [item for i, item in enumerate(samples) if i not in selected]
    dev = [item for i, item in enumerate(samples) if i in selected]
    return train, dev


def add_dev_state_hashes(dev: list[dict], *, root: Path = DATA_DIR) -> list[dict]:
    output = []
    for item in dev:
        env = ToolEnv("train", item["id"], root=root)
        for call in item["label"]["tool_calls"]:
            env.call(call["name"], call.get("arguments", {}))
        copy = {**item, "label": {**item["label"], "state_hash": env.get_state_hash()}}
        output.append(copy)
    return output


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TRAIN_DIR / "train.jsonl")
    parser.add_argument("--train-output", type=Path, default=DATA_DIR / "train_sub.jsonl")
    parser.add_argument("--dev-output", type=Path, default=DATA_DIR / "val.jsonl")
    parser.add_argument("--dev-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--similarity", type=float, default=0.82)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as file:
        samples = [json.loads(line) for line in file if line.strip()]
    train, dev = split_samples(samples, args.dev_size, args.seed, args.similarity)
    dev = add_dev_state_hashes(dev)
    _write_jsonl(args.train_output, train)
    _write_jsonl(args.dev_output, dev)
    print(f"train={len(train)} dev={len(dev)} groups={len(group_samples(samples, args.similarity))}")


if __name__ == "__main__":
    main()
