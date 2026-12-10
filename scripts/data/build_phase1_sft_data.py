"""Build Phase 1 SFT datasets (baseline, A1 counterfactuals, A2 ASR-clean + expanded recovery) with full provenance.

All trajectories are verified end-to-end against official TRAIN ToolEnv (`new_env`).
No teacher model, no external API, no public/private test data, and no direct *_environment/ reads.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))

from lifemate.agent import HISTORY_GUIDANCE as GUIDANCE, _tool_defs, prompt_for, user_message  # noqa: E402
from lifemate.context import normalize_asr  # noqa: E402
from lifemate.data import DATA_ROOT, catalog, installed_tools, items  # noqa: E402
from lifemate.history import structured_history  # noqa: E402
from lifemate.toolenv import new_env  # noqa: E402
from scripts.data.inject_recovery import SEARCH as REC_SEARCH, aligned_span, hits, words as rec_words  # noqa: E402
from scripts.data.lock_phase0_splits import HELD_APPS  # noqa: E402
from scripts.data.prepare_agent_sft import pseudo_asr  # noqa: E402

WORD = re.compile(r"[^\W_]+", re.U)
DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?=T|\D|$)")


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def _behavior_class(calls: list[dict], specs: dict[str, dict]) -> str:
    if not calls:
        return "no_action"
    if any(c["name"] == "sys.ask_missing_info" for c in calls):
        return "ask"
    writes = sum(1 for c in calls if (specs.get(c["name"]) or {}).get("kind") == "write")
    if writes == 0:
        return "read_only"
    return "single_write" if writes == 1 else "multi_write"


def _build_messages(
    item: dict,
    specs: dict[str, dict],
    transcripts: dict[str, str],
    gold_calls: list[dict],
    hidden: frozenset[str],
    orchestration: str = "E1P",
) -> dict:
    available = [s for s in installed_tools(item, specs) if s["name"].split(".")[0] not in hidden]
    names = {t["name"] for t in available}
    structured, _ = structured_history(
        item.get("history", []), lambda a: transcripts[a], {s["name"]: s.get("kind", "unknown") for s in available}
    )
    messages = [
        {"role": "system", "content": prompt_for(orchestration)},
        {"role": "system", "content": GUIDANCE + "\n" + json.dumps(structured, ensure_ascii=False)},
        user_message(item, transcripts[item["audio"]], orchestration, available),
    ]
    env = new_env(DATA_ROOT, "train", item["id"])
    for k, call in enumerate(gold_calls):
        if call["name"] not in names or not env.validate(call["name"], call["arguments"])["ok"]:
            raise ValueError(f"invalid call {k}: {call['name']}")
        observed = env.call(call["name"], call["arguments"])
        alias = call["name"].replace(".", "__")
        messages.append(
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": alias, "arguments": call["arguments"]}}]}
        )
        messages.append({"role": "tool", "name": alias, "content": json.dumps(observed, ensure_ascii=False)})
    if env.get_tool_calls() != gold_calls:
        raise ValueError("ToolEnv replay diverged")
    messages.append({"role": "assistant", "content": " "})
    return {"messages": messages, "tools": _tool_defs(available)}


def _run_inject_recovery(rows: list[dict], gold_texts: dict[str, str]) -> list[dict]:
    """Reuse inject_recovery.py logic in-memory over base rows."""
    out = []
    for row in rows:
        msgs = row["messages"]
        idx = next(
            (
                i
                for i, m in enumerate(msgs)
                if m["role"] == "assistant"
                and m.get("tool_calls")
                and m["tool_calls"][0]["function"]["name"] in REC_SEARCH
                and isinstance(m["tool_calls"][0]["function"]["arguments"].get("query"), str)
            ),
            None,
        )
        if idx is None:
            continue
        fn = msgs[idx]["tool_calls"][0]["function"]["name"]
        q = msgs[idx]["tool_calls"][0]["function"]["arguments"]["query"]
        request = json.loads(msgs[2]["content"])["request"]
        target = set(hits(json.loads(msgs[idx + 1]["content"])))
        kind, wrong, recover = None, None, None
        from scripts.data.inject_recovery import HON, STOP, replay

        if fn == "contacts__search":
            qw = rec_words(q)
            if row["variant"] == "asr" and " ".join(qw) not in " ".join(rec_words(request)):
                span = aligned_span(gold_texts[row["sample_id"]], request, q)
                if span:
                    span = " ".join(span.split()[-max(1, len(qw)):])
                if span and span != " ".join(qw):
                    kind, wrong = "asr_name", span
            elif qw and qw[0] not in HON:
                req = rec_words(request)
                prev = next((req[i - 1] for i in range(1, len(req)) if req[i] == qw[0] and req[i - 1] in HON), None)
                if prev:
                    kind, wrong = "honorific", f"{prev} {q}"
        else:
            req = rec_words(request)
            qw = rec_words(q)
            start = next((i for i in range(len(req) - len(qw) + 1) if req[i : i + len(qw)] == qw), None)
            if qw and start is not None:
                left, right = req[max(0, start - 1) : start], req[start + len(qw) : start + len(qw) + 1]
                for cand in ([*left, q], [q, *right]):
                    if len(cand) > 1 and cand[0] not in STOP and cand[-1] not in STOP:
                        kind, wrong = "long_query", " ".join(cand)
                        break
        if not kind:
            continue
        before = [(m["tool_calls"][0]["function"]["name"], m["tool_calls"][0]["function"]["arguments"]) for m in msgs[:idx] if m["role"] == "assistant" and m.get("tool_calls")]
        res = replay(row["sample_id"], before + [(fn, {"query": wrong})])
        if hits(res[-1]):
            continue
        if kind == "asr_name":
            last = wrong.split()[-1]
            r_last = replay(row["sample_id"], before + [(fn, {"query": last})])[-1]
            recover = {"query": last} if target & set(hits(r_last)) else {}
        else:
            recover = {"query": q}
        after_msgs = msgs[idx + 2 :]
        after = [(m["tool_calls"][0]["function"]["name"], m["tool_calls"][0]["function"]["arguments"]) for m in after_msgs if m["role"] == "assistant" and m.get("tool_calls")]
        res = replay(row["sample_id"], before + [(fn, {"query": wrong}), (fn, recover)] + after)
        if not target & set(hits(res[len(before) + 1])):
            continue
        orig_after = [json.loads(m["content"]) for m in after_msgs if m["role"] == "tool"]
        if res[len(before) + 2 :] != orig_after:
            continue
        new_msgs = (
            msgs[:idx]
            + [
                {"role": "assistant", "content": "", "train": False, "tool_calls": [{"type": "function", "function": {"name": fn, "arguments": {"query": wrong}}}]},
                {"role": "tool", "name": fn, "content": json.dumps(res[len(before)], ensure_ascii=False)},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": fn, "arguments": recover}}]},
                {"role": "tool", "name": fn, "content": json.dumps(res[len(before) + 1], ensure_ascii=False)},
            ]
            + after_msgs
        )
        out.append({**row, "messages": new_msgs, "variant": f"{row['variant']}_rec_{kind}", "recovery": {"kind": kind, "wrong": wrong, "recover": recover}})
    return out


def _shift_iso_dates(obj: object, delta_days: int) -> object:
    if isinstance(obj, str):
        return DATE_RE.sub(lambda m: (dt.date.fromisoformat(m.group(1)) + dt.timedelta(days=delta_days)).isoformat(), obj)
    if isinstance(obj, list):
        return [_shift_iso_dates(x, delta_days) for x in obj]
    if isinstance(obj, dict):
        return {k: _shift_iso_dates(v, delta_days) for k, v in obj.items()}
    return obj


def _generate_counterfactuals(train_items: list[dict], specs: dict[str, dict], hidden: frozenset[str], seed: int = 42) -> list[dict]:
    """Generate ToolEnv-verified counterfactuals (cond_flip, date_shift, missing_slot_ask, retract_noop)."""
    rng = random.Random(seed)
    cf_rows: list[dict] = []

    def _emit_pair(item: dict, new_text: str, new_calls: list[dict], cf_kind: str, new_cur_time: str | None = None) -> None:
        mod = json.loads(json.dumps(item, ensure_ascii=False))
        mod["audio_text"] = new_text
        if new_cur_time is not None:
            mod["context"]["current_time"] = new_cur_time
        for variant, t_fn in (("cf_gold", lambda s: s), ("cf_pseudo", pseudo_asr)):
            tmap = {mod["audio"]: t_fn(new_text)}
            for turn in mod.get("history", []):
                if turn.get("role") == "user" and "audio" in turn:
                    tmap[turn["audio"]] = t_fn(turn["audio_text"])
            built = _build_messages(mod, specs, tmap, new_calls, hidden)
            cf_rows.append(
                {
                    "sample_id": item["id"],
                    "source_sample_id": item["id"],
                    "variant": f"{variant}_{cf_kind}",
                    "cf_kind": cf_kind,
                    "behavior": _behavior_class(new_calls, specs),
                    "renamed": {},
                    **built,
                }
            )

    # 1. Conditional branch flips (TRUE -> FALSE against real ToolEnv observation)
    for item in train_items:
        calls = item["label"]["tool_calls"]
        txt = item["audio_text"]
        if len(calls) < 2 or "nếu " not in txt.lower():
            continue
        first = calls[0]
        if first["name"] == "weather.get_forecast" and re.search(r"mưa", txt, re.I) and re.search(r"(?:không mưa|không)\s+(?:thì thôi|giữ nguyên)", txt, re.I):
            obs = item["label"]["tool_results"][0]
            if any(isinstance(f, dict) and f.get("rain") is True for f in obs.get("forecast", [])) and re.search(r"\b(?:nếu\s+mai|mai\s+nếu|trời\s+mai)\s+mưa\b", txt, re.I):
                new_txt = re.sub(r"\b(nếu\s+mai|mai\s+nếu|trời\s+mai)\s+mưa\b", r"\1 không mưa", txt, count=1, flags=re.I)
                new_txt = re.sub(r"(?:còn\s+)?không mưa\s+(thì thôi|giữ nguyên)", r"có mưa \1", new_txt, count=1, flags=re.I)
                if new_txt == txt:
                    new_txt = re.sub(r"(?:còn\s+)?không\s+(thì thôi|giữ nguyên)", r"có mưa \1", new_txt, count=1, flags=re.I)
                if new_txt != txt:
                    try:
                        _emit_pair(item, new_txt, [first], "cond_flip")
                    except ValueError:
                        pass
        elif first["name"] in ("ewallet.get_balance", "banking.get_accounts", "gold_price.get_price"):
            if re.search(r"còn\s+(?:không|thiếu)\s+thì", txt, re.I) or "ngược lại" in txt.lower():
                continue
            m = re.search(r"\b(trên|hơn|dưới)\s+(\d+(?:[.,]\d+)?)\s*(triệu|nghìn|ngàn|k)\b", txt, re.I)
            if m:
                op = m.group(1).lower()
                flipped = "dưới" if op in ("trên", "hơn") else "trên"
                new_txt = txt[: m.start(1)] + flipped + txt[m.end(1) :]
                read_prefix = [c for c in calls if (specs.get(c["name"]) or {}).get("kind") == "read"]
                if read_prefix and len(read_prefix) < len(calls):
                    try:
                        _emit_pair(item, new_txt, read_prefix, "cond_flip")
                    except ValueError:
                        pass

    # 2. Date / weekday shifts (current_time + explicit ISO dates shifted together)
    date_candidates = []
    for item in train_items:
        calls = item["label"]["tool_calls"]
        if item.get("history") or not calls:
            continue
        txt = item["audio_text"]
        has_rel = bool(re.search(r"\b(ngày mai|mai|ngày kia|hôm nay)\b", txt, re.I))
        has_wd = bool(re.search(r"thứ\s+(?:hai|ba|tư|năm|sáu|bảy)|chủ nhật", txt, re.I))
        if not (has_rel or has_wd):
            continue
        if any(c["name"].startswith("calendar.") and c["name"] != "calendar.create_event" for c in calls):
            continue
        if not DATE_RE.search(json.dumps(calls, ensure_ascii=False)):
            continue
        date_candidates.append((item, has_wd))
    rng.shuffle(date_candidates)
    shifted_ok = 0
    for item, has_wd in date_candidates:
        if shifted_ok >= 100:
            break
        delta = 7 if has_wd else rng.choice([2, 3, 5])
        cur = dt.datetime.fromisoformat(item["context"]["current_time"]) + dt.timedelta(days=delta)
        new_calls = _shift_iso_dates(item["label"]["tool_calls"], delta)
        try:
            _emit_pair(item, item["audio_text"], new_calls, "date_shift", cur.isoformat())
            shifted_ok += 1
        except ValueError:
            continue

    # 3. Missing required slot -> sys.ask_missing_info (strict full-phrase removal, no conditionals)
    vn_num = r"(?:\d+(?:[.,]\d+)?|một|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|mươi|linh|lẻ|nửa|rưỡi)"
    time_phrase = re.compile(
        rf"\b(?:vào\s+lúc|lúc|vào)\s+{vn_num}(?:\s*(?:giờ|h)(?:\s*(?:kém\s+)?{vn_num})?)?(?:\s*(?:sáng|trưa|chiều|tối|đêm))?(?:\s*(?:hôm nay|ngày mai|mai|ngày kia))?",
        re.I,
    )
    amt_phrase = re.compile(rf"\b(?:số tiền\s+)?(?:{vn_num}\s+)*(?:triệu|trăm|nghìn|ngàn|đồng)(?:\s+{vn_num})*\b", re.I)
    ask_candidates = []
    for item in train_items:
        calls = item["label"]["tool_calls"]
        txt = item["audio_text"]
        if item.get("history") or not calls or any(c["name"] == "sys.ask_missing_info" for c in calls):
            continue
        if re.search(r"\b(nếu|giá vàng|chưa tới|chưa vượt|trên|dưới|vượt|tiền\s+(?:điện|nước|mạng|truyền hình))\b", txt, re.I):
            continue
        if any((specs.get(c["name"]) or {}).get("kind") == "write" for c in calls[:-1]):
            continue
        last_c = calls[-1]
        if last_c["name"] in ("reminders.create", "alarm.create") and len(calls) == 1:
            matches = list(time_phrase.finditer(txt))
            if len(matches) == 1 and "time" in (last_c.get("arguments") or {}):
                m = matches[0]
                new_txt = " ".join((txt[: m.start()] + " " + txt[m.end() :]).split())
                if len(new_txt.split()) >= 4 and not re.search(r"\b(?:giờ|rưỡi|kém|phút|sáng|trưa|chiều|tối|mai|hôm nay|\d)\b", new_txt, re.I):
                    ask_candidates.append((item, new_txt, [{"name": "sys.ask_missing_info", "arguments": {"tool_name": last_c["name"], "params": ["time"]}}]))
        elif last_c["name"] in ("ewallet.transfer", "banking.transfer"):
            matches = list(amt_phrase.finditer(txt))
            if len(matches) == 1 and "amount" in (last_c.get("arguments") or {}):
                m = matches[0]
                new_txt = " ".join((txt[: m.start()] + " " + txt[m.end() :]).split())
                if len(new_txt.split()) >= 4 and not re.search(r"\b(?:mươi|trăm|nghìn|ngàn|triệu|đồng|\d)\b", new_txt, re.I):
                    prefix_reads = [c for c in calls[:-1] if (specs.get(c["name"]) or {}).get("kind") == "read"]
                    ask_candidates.append((item, new_txt, prefix_reads + [{"name": "sys.ask_missing_info", "arguments": {"tool_name": last_c["name"], "params": ["amount"]}}]))
    rng.shuffle(ask_candidates)
    for item, new_txt, ask_calls in ask_candidates[:60]:
        try:
            _emit_pair(item, new_txt, ask_calls, "missing_slot_ask")
        except ValueError:
            continue

    # 4. Read-only intent ("chỉ kiểm tra/xem, chưa cần ghi") & Retract to no-action
    ro_candidates = [
        it
        for it in train_items
        if not it.get("history")
        and len(it["label"]["tool_calls"]) >= 2
        and (specs.get(it["label"]["tool_calls"][0]["name"]) or {}).get("kind") == "read"
        and any((specs.get(c["name"]) or {}).get("kind") == "write" for c in it["label"]["tool_calls"])
        and "nếu " not in it["audio_text"].lower()
    ]
    rng.shuffle(ro_candidates)
    for item in ro_candidates[:40]:
        read_prefix = []
        for c in item["label"]["tool_calls"]:
            if (specs.get(c["name"]) or {}).get("kind") == "write" or c["name"] == "sys.ask_missing_info":
                break
            read_prefix.append(c)
        if not read_prefix:
            continue
        new_txt = item["audio_text"].rstrip(".!?") + ", mà khoan hẵng thực hiện thao tác ghi nhé, trước mắt chỉ kiểm tra thông tin giúp mình thôi."
        try:
            _emit_pair(item, new_txt, read_prefix, "read_only_info")
        except ValueError:
            continue

    noop_candidates = [it for it in train_items if not it.get("history") and len(it["label"]["tool_calls"]) >= 1 and it["label"]["tool_calls"][0]["name"] != "sys.ask_missing_info"]
    rng.shuffle(noop_candidates)
    for item in noop_candidates[:40]:
        new_txt = item["audio_text"].rstrip(".!?") + ", à thôi khỏi làm nữa nhé, huỷ yêu cầu vừa nãy giúp mình."
        try:
            _emit_pair(item, new_txt, [], "retract_noop")
        except ValueError:
            continue

    return cf_rows


def _observable_words(item: dict, asr_map: dict[tuple[str, str], str]) -> set[str]:
    parts = [asr_map[(item["id"], item["audio"])]]
    for t in item.get("history", []):
        if t.get("role") == "user" and "audio" in t:
            parts.append(asr_map[(item["id"], t["audio"])])
        for tc in t.get("tool_calls") or []:
            parts.append(json.dumps(tc.get("arguments") or {}, ensure_ascii=False))
        for tr in t.get("tool_results") or []:
            parts.append(json.dumps(tr, ensure_ascii=False))
    parts.append(json.dumps({k: v for k, v in item["context"].items() if k != "installed_apps"}, ensure_ascii=False))
    return _words(" ".join(parts))


def _filter_and_recover_asr(
    base_rows: list[dict],
    items_by_id: dict[str, dict],
    asr_map: dict[tuple[str, str], str],
    specs: dict[str, dict],
) -> tuple[list[dict], dict]:
    """A2: drop contradictory ASR rows where unrecoverable non-fuzzy gold args were destroyed by ASR."""
    kept, dropped = [], []
    for row in base_rows:
        if row["variant"] != "asr":
            kept.append(row)
            continue
        item = items_by_id[row["sample_id"]]
        gold_words = _words(" ".join([item["audio_text"], *(t.get("audio_text", "") for t in item.get("history", []) if t.get("role") == "user")]))
        obs_words = _observable_words(item, asr_map)
        bad_args = []
        for c in item["label"]["tool_calls"]:
            props = (specs.get(c["name"]) or {}).get("parameters", {}).get("properties", {})
            for k, v in (c.get("arguments") or {}).items():
                p = props.get(k, {})
                if isinstance(v, str) and p.get("x-match") != "fuzzy" and not p.get("x-ref") and "enum" not in p and p.get("format") not in ("date", "date-time"):
                    vw = _words(v)
                    if vw and (vw <= gold_words) and not (vw <= obs_words):
                        bad_args.append((c["name"], k, v))
        if bad_args:
            dropped.append({"sample_id": item["id"], "bad_args": bad_args})
            continue
        kept.append(row)
    return kept, {"dropped_contradictory_asr": len(dropped), "examples": dropped[:10]}


def build_fold(fold: str, out_root: Path, asr_cache_path: Path) -> dict:
    assert fold in ("random", "app")
    ids_path = PROJECT / ("configs/splits/random_train_1202.json" if fold == "random" else "configs/splits/app_holdout_train_1174.json")
    train_ids = set(json.loads(ids_path.read_text(encoding="utf-8")))
    hidden = frozenset(HELD_APPS) if fold == "app" else frozenset()

    all_items = {it["id"]: it for it in items(DATA_ROOT, "train")}
    train_items = [all_items[i] for i in sorted(train_ids)]
    gold_texts = {it["id"]: it["audio_text"] for it in train_items}
    specs = catalog(DATA_ROOT, "train")

    asr_map: dict[tuple[str, str], str] = {}
    for line in asr_cache_path.open(encoding="utf-8"):
        r = json.loads(line)
        asr_map[(r["sample_id"], r["audio"])] = normalize_asr(r["raw_transcript"])

    # 1. Base rows (gold + asr) and recovery x2
    base_rows: list[dict] = []
    for item in train_items:
        audios = [item["audio"], *(t["audio"] for t in item.get("history", []) if t.get("role") == "user" and "audio" in t)]
        gmap = {item["audio"]: item["audio_text"], **{t["audio"]: t["audio_text"] for t in item.get("history", []) if t.get("role") == "user" and "audio" in t}}
        amap = {x: asr_map[(item["id"], x)] for x in audios}
        beh = _behavior_class(item["label"]["tool_calls"], specs)
        for variant, tmap in (("gold", gmap), ("asr", amap)):
            built = _build_messages(item, specs, tmap, item["label"]["tool_calls"], hidden)
            base_rows.append({"sample_id": item["id"], "variant": variant, "behavior": beh, "renamed": {}, **built})

    rec_rows = _run_inject_recovery(base_rows, gold_texts)
    baseline_rows = base_rows + rec_rows + rec_rows  # recovery x2 matching p1

    # 2. A1 counterfactuals
    cf_rows = _generate_counterfactuals(train_items, specs, hidden)
    a1_rows = baseline_rows + cf_rows

    # 3. A2 ASR-clean filtering on non-recovery asr rows
    a2_base_kept, filter_stats = _filter_and_recover_asr(base_rows, all_items, asr_map, specs)
    a2_rows = a2_base_kept + rec_rows + rec_rows + cf_rows

    summary = {}
    for name, dataset in (("baseline", baseline_rows), ("a1", a1_rows), ("a2", a2_rows)):
        ddir = out_root / f"{fold}_{name}"
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dataset), encoding="utf-8")
        beh_counts = Counter(r.get("behavior", "unknown") for r in dataset)
        var_counts = Counter(r.get("variant", "unknown") for r in dataset)
        manifest = {
            "fold": fold,
            "name": name,
            "train_ids_file": str(ids_path.relative_to(PROJECT)),
            "train_ids_count": len(train_ids),
            "held_apps": sorted(hidden),
            "total_rows": len(dataset),
            "behavior_counts": dict(beh_counts),
            "variant_counts": dict(var_counts),
            "asr_filter": filter_stats if name == "a2" else None,
            "train_jsonl_sha256": hashlib.sha256((ddir / "train.jsonl").read_bytes()).hexdigest(),
        }
        (ddir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary[name] = {k: manifest[k] for k in ("total_rows", "behavior_counts", "variant_counts", "asr_filter")}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", choices=["random", "app", "both"], default="both")
    ap.add_argument("--out-root", type=Path, default=PROJECT / "outputs/sft/phase1")
    ap.add_argument("--asr-cache", type=Path, default=PROJECT / "outputs/asr/gipformer_holdout_v3_20261112/asr_outputs.jsonl")
    a = ap.parse_args()
    folds = ["random", "app"] if a.fold == "both" else [a.fold]
    out = {f: build_fold(f, a.out_root, a.asr_cache) for f in folds}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
