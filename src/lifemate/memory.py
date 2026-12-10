"""Small offline retrieval for anonymized TRAIN subtask trajectories."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

MEMORY_VERSION = 2
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = {"va", "la", "cua", "cho", "toi", "minh", "ban", "giup", "nhe", "voi", "nay", "do", "kia", "mot", "cac", "nhung", "da", "se", "dang", "duoc", "hay", "de", "tu", "den", "trong", "tren", "duoi", "sang", "chieu", "toi", "hom", "ngay", "co", "can", "gi", "nao", "the", "thoi"}
_DOMAIN_ALIASES = {
    "food_delivery": {"food", "pizza", "restaurant", "meal", "delivery", "do an", "mon an", "quan an", "dat do an", "giao do an"},
    "door_lock": {"door", "lock", "cua", "khoa cua", "khoa", "mo khoa"},
    "maps": {"map", "maps", "ban do", "dia diem", "chi duong", "duong di"},
}
_INTENT_CUES = {
    "conditional": {"neu", "khi", "if", "when"},
    "calculation": {"tong", "cong", "tru", "chia", "nhan", "phan tram", "tinh", "quy doi"},
    "ask": {"thieu", "chua ro", "nao", "bao nhieu", "cho biet"},
    "recovery": {"rong", "khong thay", "khong tim thay", "thu lai"},
}
_CONDITIONAL_CUE = re.compile(r"\b(?:nếu|khi|if|when|neu)\b", re.I)
_CLAUSE_BOUNDARY = re.compile(r"[,;.!?]|\b(?:và|va|rồi|roi|sau đó|sau do|nhưng|nhung|and|then|but)\b", re.I)
_NEGATIVE = {"khong", "chua", "not", "never", "false", "without"}
_TARGET_FIELD_TERMS = {"id", "time", "hour", "date", "day", "amount", "price", "name", "label", "title",
                       "status", "query", "gio", "ngay", "tien", "ten", "nhan", "trang", "thai"}
_CLAUSE_CONTROL_TERMS = {"neu", "khi", "if", "when", "then", "sau", "do", "nhung", "but", "and", "va", "roi"}
_NO_ACTION = {"khong can", "chua can", "khong lam", "khong thuc hien", "khong thay doi",
              "dung lai", "bo qua", "do not act", "don't act", "no action"}
_MULTI_TARGET = {"all", "both", "each", "every", "multiple", "several", "tat", "ca", "tung", "moi"}
_ACTION_CUES = {
    "read": re.compile(r"\b(?:xem|tìm|tim|liệt kê|liet ke|đọc|doc|show|list|search|find|get|check|read|history|status)\b", re.I),
    "create": re.compile(r"\b(?:tạo|đặt|dat|thêm|them|mua|create|add|book|reserve|place|schedule)\b", re.I),
    "update": re.compile(r"\b(?:sửa|sua|chỉnh|chinh|đổi|doi|cập nhật|cap nhat|update|edit|change|modify|rename|reschedule|adjust)\b", re.I),
    "cancel": re.compile(r"\b(?:hủy|huỷ|huy|xóa|xoa|cancel|cancelled|canceled|delete|remove|revoke)\b", re.I),
    "write": re.compile(r"\b(?:thanh toán|thanh toan|pay|transfer|gửi|gui|send)\b", re.I),
}
_TOOL_ACTIONS = {
    "cancel": {"cancel", "delete", "remove", "revoke"},
    "update": {"update", "edit", "modify", "rename", "reschedule", "adjust"},
    "create": {"create", "add", "book", "reserve", "place", "schedule"},
    "read": {"list", "get", "search", "find", "history", "status", "read", "show", "lookup"},
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(char for char in text if not unicodedata.combining(char))


def terms(text: str) -> set[str]:
    return {word for word in _WORD.findall(normalize(text)) if word not in _STOP and len(word) > 1}


def _request_action_occurrences(request: str) -> list[dict]:
    """Bind each action cue to target words in its short clause; keep negation local."""
    occurrences = []
    clauses = [clause for clause in _CLAUSE_BOUNDARY.split(request) if terms(clause)]
    for clause_index, clause in enumerate(clauses):
        conditional_clause = bool(_CONDITIONAL_CUE.search(clause))
        matches = sorted((match.start(), family, match) for family, pattern in _ACTION_CUES.items()
                         for match in pattern.finditer(clause.casefold()))
        action_terms = _request_action_terms(clause)
        tokens = list(_WORD.finditer(clause))
        for _, family, match in matches:
            before = set(_WORD.findall(normalize(clause[:match.start()])))
            action_index = next((index for index, token in enumerate(tokens)
                                 if token.start() <= match.start() < token.end()), 0)
            local_tokens = tokens[max(0, action_index - 4):action_index + 5]
            target_terms = terms(" ".join(token.group(0) for token in local_tokens))
            target_terms -= action_terms | _TARGET_FIELD_TERMS | _CLAUSE_CONTROL_TERMS | _NEGATIVE
            occurrences.append({"action": family, "clause": clause_index, "target_terms": target_terms,
                                "negated": not conditional_clause and bool(before & _NEGATIVE)})
    previous_target = set()
    for row in occurrences:
        if row["target_terms"]:
            previous_target = row["target_terms"]
        elif previous_target:
            row["target_terms"] = previous_target
    return occurrences


def request_actions(request: str) -> list[str]:
    """Return ordered, non-negated action families without collapsing separate targets."""
    return [row["action"] for row in _request_action_occurrences(request) if not row["negated"]]


def _request_action_terms(request: str) -> set[str]:
    return set().union(*(terms(match.group(0)) for pattern in _ACTION_CUES.values()
                         for match in pattern.finditer(request.casefold())))


def _has_negated_action(request: str) -> bool:
    actions = _request_action_occurrences(request)
    return bool(actions and all(row["negated"] for row in actions))


def tool_action(spec: dict | None) -> str | None:
    """Classify a catalog function from its declared operation name and schema kind."""
    if not spec:
        return None
    kind = spec.get("kind")
    if kind == "meta":
        return "meta"
    method = spec.get("name", "").rsplit(".", 1)[-1].casefold().replace("_", " ")
    words = set(_WORD.findall(method))
    for family in ("cancel", "update", "read", "create"):
        if words & _TOOL_ACTIONS[family]:
            return family
    if kind == "read":
        return "read"
    if kind == "write":
        return "write"
    return None


def _explicit_completed_action(request: str, actions: list[dict]) -> bool:
    active = [row for row in actions if not row["negated"]]
    if len(active) != 1 or len(actions) != 1:
        return False
    text = request.casefold()
    if _CONDITIONAL_CUE.search(text):
        return False
    action_matches = [match for pattern in _ACTION_CUES.values() for match in pattern.finditer(text)]
    if len(action_matches) != 1:
        return False
    status = re.search(r"\b(?:cancelled|canceled|completed|resolved|finished|created|updated|deleted|booked|scheduled|paid)\b", text)
    if status:
        before = set(_WORD.findall(normalize(text[:status.start()])))
        return not bool(before & _NEGATIVE)
    return bool(re.search(r"\b(?:đã|already|has|have)\b", text))


def _app_terms(spec: dict) -> set[str]:
    app = spec.get("_app", {})
    app_id = app.get("id", spec.get("name", "").split(".", 1)[0])
    return terms(" ".join((app_id, app.get("name", ""), app.get("name_vi", "")))) | \
        set().union(*(terms(alias) for alias in _DOMAIN_ALIASES.get(app_id, set())))


def _tool_target_terms(spec: dict) -> set[str]:
    parameters = spec.get("parameters", {}).get("properties", {})
    text = " ".join((spec.get("name", "").replace(".", " ").replace("_", " "),
                     spec.get("description", ""), " ".join(parameters)))
    return (terms(text) | _app_terms(spec)) - _request_action_terms(text) - _TARGET_FIELD_TERMS


def _action_target_evidence(memory: dict, available: dict[str, dict], action_groups: list[dict]) -> tuple[list[dict], bool]:
    evidence = []
    tools = [name for name in memory["tool_names"] if name in available and not name.startswith("sys.")]
    single_app = len({name.split(".", 1)[0] for name in memory["tool_names"] if not name.startswith("sys.")}) == 1
    for group in action_groups:
        if group["negated"]:
            continue
        target_domain_tools = []
        matching_action = []
        matching_target = []
        for name in tools:
            spec = available[name]
            action = tool_action(spec)
            target_terms = _tool_target_terms(spec)
            if single_app:
                target_terms |= set(memory["domain_terms"]) | (set(memory["action_terms"]) - _TARGET_FIELD_TERMS)
            if group["target_terms"] & target_terms:
                target_domain_tools.append(name)
            if action == group["action"] or (group["action"] == "write" and spec.get("kind") == "write"):
                matching_action.append(name)
                if group["target_terms"] & target_terms:
                    matching_target.append(name)
        evidence.append({"clause": group["clause"], "requested_action": group["action"],
                         "target_domain_tools": target_domain_tools, "action_tools": matching_action,
                         "target_tools": matching_target,
                         "domain_match": bool(target_domain_tools), "action_match": bool(matching_action),
                         "target_match": bool(matching_target)})
    return evidence, bool(evidence) and all(row["target_match"] for row in evidence)


def schema_fingerprint(spec: dict) -> str:
    payload = {key: spec.get(key) for key in ("name", "kind", "description", "parameters")}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def semantic_key(memory: dict) -> str:
    payload = {key: memory[key] for key in ("behavior", "behavior_tags", "intent", "goal", "apply_when", "steps", "ask_or_stop",
                                              "tool_names", "match_tool", "schemas", "domain_terms", "action_terms", "cue_terms")}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_memory_bank(path, expected_sha256: str | None = None) -> dict:
    payload = Path(path).read_bytes()
    if expected_sha256 is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
            raise ValueError("invalid expected agent memory bank checksum")
        if hashlib.sha256(payload).hexdigest() != expected_sha256.lower():
            raise ValueError("agent memory bank checksum mismatch")
    bank = json.loads(payload)
    if (not isinstance(bank, dict) or set(bank) != {"version", "memories", "manifest"}
            or bank.get("version") != MEMORY_VERSION or not isinstance(bank.get("memories"), list)
            or not isinstance(bank.get("manifest"), dict)):
        raise ValueError("unsupported or malformed agent memory bank")
    required = {"id", "behavior", "behavior_tags", "intent", "goal", "apply_when", "steps", "ask_or_stop", "tool_names",
                "match_tool", "schemas", "domain_terms", "action_terms", "cue_terms", "source_ids"}
    seen = set()
    for memory in bank["memories"]:
        if (not isinstance(memory, dict) or set(memory) != required
                or not isinstance(memory.get("id"), str) or memory["behavior"] not in {
                    "read_write", "conditional", "calculation", "ask", "no_action", "multi_step", "recovery"}
                or not isinstance(memory.get("behavior_tags"), list)
                or any(tag not in {"read_write", "conditional", "calculation", "ask", "no_action", "multi_step", "recovery"}
                       for tag in memory["behavior_tags"])
                or not isinstance(memory.get("intent"), str) or not isinstance(memory.get("goal"), str)
                or not isinstance(memory.get("apply_when"), str) or not isinstance(memory.get("steps"), list)
                or not isinstance(memory.get("ask_or_stop"), dict)
                or not isinstance(memory.get("tool_names"), list)
                or any(not isinstance(name, str) for name in memory["tool_names"])
                or (memory.get("match_tool") is not None and memory.get("match_tool") not in memory["tool_names"])
                or not isinstance(memory.get("schemas"), dict)
                or memory["schemas"].keys() != set(memory["tool_names"])
                or any(not isinstance(value, str) for value in memory["schemas"].values())
                or any(not isinstance(memory.get(key), list) or any(not isinstance(value, str) for value in memory[key])
                       for key in ("domain_terms", "action_terms", "cue_terms", "source_ids"))):
            raise ValueError("malformed agent memory card")
        identity = semantic_key(memory)
        if identity in seen:
            raise ValueError("duplicate semantic memory card")
        seen.add(identity)
        for step in memory["steps"]:
            if (not isinstance(step, dict) or set(step) != {"tool", "kind", "inputs", "observed", "outcomes"}
                    or not isinstance(step["tool"], str) or not isinstance(step["inputs"], dict)
                    or any(not isinstance(value, str) or not value.startswith("[") or not value.endswith("]")
                           for value in step["inputs"].values())
                    or not isinstance(step["observed"], list)
                    or any(not isinstance(value, str) for value in step["observed"])
                    or not isinstance(step["outcomes"], list)
                    or any(not isinstance(value, str) for value in step["outcomes"])):
                raise ValueError("malformed agent memory trajectory")
    return bank


def memory_guidance(memory: dict) -> str:
    """Render historical experience as guidance, never as a proposed call."""
    lines = ["Historical TRAIN subtask pattern. This is guidance, not a current request or tool call.",
             f"Goal: {memory['goal']}", f"Apply only when: {memory['apply_when']}", "Generalized trajectory:"]
    if not memory["steps"]:
        lines.append("- No tool call was made in the source trajectory.")
    for index, step in enumerate(memory["steps"], 1):
        inputs = ", ".join(f"{key}={value}" for key, value in step["inputs"].items()) or "current request or observed values"
        observed = ", ".join(step["observed"]) or "no structured fields"
        outcomes = ", ".join(step["outcomes"]) or "unknown"
        lines.append(f"{index}. {step['tool']} ({step['kind']}): inputs {inputs}; observation fields {observed}; outcomes seen {outcomes}.")
    if "conditional" in memory["behavior_tags"]:
        lines.append("For a condition, read current facts, evaluate the stated branch, and preserve the requested action. Do not infer true or false from words such as if or not.")
    lines.extend((f"Ask: {memory['ask_or_stop'].get('ask', 'ask only when required information is missing and cannot be read.')}",
                  f"Stop: {memory['ask_or_stop'].get('stop', 'stop when the goal is complete or conditions do not permit action.')}",
                  "Use current request and current tool observations only. Never copy placeholder labels or example values into arguments.",
                  "Do not add a goal or tool call. Follow the installed catalog and normal validation."))
    return "\n".join(lines)


def _query_flags(request: str, query: set[str]) -> tuple[str | None, set[str]]:
    text = normalize(request)
    if _CONDITIONAL_CUE.search(request):
        return None, set()
    action_groups = _request_action_occurrences(request)
    actions = [row["action"] for row in action_groups if not row["negated"]]
    if _explicit_completed_action(request, action_groups):
        return "completed_action", set(actions)
    if action_groups and not actions and _has_negated_action(request):
        return "explicit_no_action", set(_WORD.findall(text)) & _NEGATIVE | {"no_action"}
    if not actions and any(phrase in text for phrase in _NO_ACTION):
        return "explicit_no_action", (set(_WORD.findall(text)) & {"khong", "chua", "not", "never"}) | {"no_action"}
    return None, set()


def _workflow_actions(memory: dict, available: dict[str, dict]) -> tuple[list[str], list[str]]:
    steps = memory["steps"] or [{"tool": name} for name in memory["tool_names"]]
    sequence = []
    writes = []
    for step in steps:
        spec = available.get(step["tool"])
        action = tool_action(spec)
        if action and action != "meta":
            sequence.append(action)
            if spec and spec.get("kind") == "write":
                writes.append(action)
    return sequence, writes


def _workflow_domain_match(memory: dict, available: dict[str, dict], query: set[str]) -> bool:
    tools = [name for name in memory["tool_names"] if not name.startswith("sys.")]
    apps = {name.split(".", 1)[0] for name in tools}
    if len(apps) <= 1:
        return True
    target_app = memory["match_tool"].split(".", 1)[0] if memory["match_tool"] else None
    for app_id in apps - {target_app}:
        app_specs = [available[name] for name in tools if name.split(".", 1)[0] == app_id and name in available]
        app_terms = set().union(*(_app_terms(spec) for spec in app_specs)) if app_specs else terms(app_id)
        if not query & app_terms:
            return False
    return True


def _deduplicate(memories: list[dict]) -> list[dict]:
    unique = {}
    for memory in memories:
        goal = normalize(memory["goal"])
        goal = re.sub(r"^resolve required records\s*,?\s*then\s+", "", goal)
        goal = " ".join(_WORD.findall(goal))
        apps = sorted({name.split(".", 1)[0] for name in memory["tool_names"] if not name.startswith("sys.")})
        key = json.dumps([memory["intent"], memory["match_tool"], apps, goal],
                         ensure_ascii=False, separators=(",", ":"))
        if key in unique:
            current = unique[key]
            current["source_ids"] = sorted(set(current["source_ids"]) | set(memory["source_ids"]))
            current["behavior_tags"] = sorted(set(current["behavior_tags"]) | set(memory["behavior_tags"]))
            if "conditional" in current["behavior_tags"] and "Evaluate the condition" not in current["apply_when"]:
                current["apply_when"] += " Evaluate the condition from current observations; preserve both requested branches and do not assume true or false."
            current_has_grounded_read = any(step["kind"] == "read" for step in current["steps"][:-1])
            memory_has_grounded_read = any(step["kind"] == "read" for step in memory["steps"][:-1])
            if (memory_has_grounded_read, -len(memory["steps"]), memory["id"]) > (
                    current_has_grounded_read, -len(current["steps"]), current["id"]):
                replacement = dict(memory)
                replacement["source_ids"] = current["source_ids"]
                replacement["behavior_tags"] = current["behavior_tags"]
                if "conditional" in replacement["behavior_tags"] and "Evaluate the condition" not in replacement["apply_when"]:
                    replacement["apply_when"] += " Evaluate the condition from current observations; preserve both requested branches and do not assume true or false."
                unique[key] = replacement
        else:
            unique[key] = memory
    return list(unique.values())


def retrieve_memory(request: str, specs: list[dict], bank: dict) -> dict:
    """Return one high-confidence functional match, or explain why retrieval abstained."""
    query = terms(request)
    action_groups = _request_action_occurrences(request)
    requested_actions = [row["action"] for row in action_groups if not row["negated"]]
    group_summary = [{"clause": row["clause"], "action": row["action"], "negated": row["negated"],
                      "target_term_count": len(row["target_terms"])} for row in action_groups]
    if not query:
        return {"memory": None, "reason": "request_has_no_retrieval_terms", "score": 0.0, "gap": 0.0,
                "requested_actions": requested_actions, "action_groups": group_summary, "candidates": []}
    available = {spec["name"]: spec for spec in specs}
    intent, intent_hits = _query_flags(request, query)
    raw_query = set(_WORD.findall(normalize(request)))
    domain_query = query - _request_action_terms(request)
    requested_writes = [action for action in requested_actions if action != "read"]
    candidates = []
    diagnostics = []
    schema_compatible = False
    function_match = False
    for memory in _deduplicate(bank["memories"]):
        names = memory["tool_names"]
        missing = [name for name in names if name not in available]
        changed = [name for name in names if name in available and
                   schema_fingerprint(available[name]) != memory["schemas"].get(name)]
        domain_hits = domain_query & set(memory["domain_terms"])
        action_hits = query & set(memory["action_terms"])
        cue_hits = query & set(memory["cue_terms"])
        workflow_actions, workflow_writes = _workflow_actions(memory, available)
        target_action = workflow_writes[-1] if workflow_writes else (workflow_actions[-1] if workflow_actions else None)
        action_target_evidence, action_targets_match = _action_target_evidence(memory, available, action_groups)
        top_reason = "schema_missing" if missing else "schema_changed" if changed else None
        if not top_reason:
            schema_compatible = True
            if intent and memory["behavior"] != "no_action":
                top_reason = "explicit_stop_condition"
            elif memory["behavior"] == "no_action":
                if intent != memory["intent"]:
                    top_reason = "no_matching_stop_condition"
                elif memory["domain_terms"] and not domain_hits:
                    top_reason = "goal_domain_mismatch"
                else:
                    function_match = True
            elif not _workflow_domain_match(memory, available, domain_query):
                top_reason = "workflow_app_domain_mismatch"
            elif not domain_hits:
                top_reason = "goal_domain_mismatch"
            elif _CONDITIONAL_CUE.search(request) and not requested_actions:
                top_reason = "conditional_target_action_unclear"
            elif not requested_actions and memory["behavior"] not in {"ask", "recovery"}:
                top_reason = "requested_action_unclear"
            elif action_groups and any(not row["domain_match"] for row in action_target_evidence):
                top_reason = "action_target_domain_mismatch"
            elif workflow_writes and not requested_writes:
                top_reason = "requested_write_action_unclear"
            elif requested_writes and not workflow_writes:
                top_reason = "requested_write_memory_is_read_only"
            elif action_groups and not action_targets_match:
                top_reason = "action_target_mismatch"
            elif "read" in requested_actions and not requested_writes and workflow_writes:
                top_reason = "requested_read_memory_is_write"
            elif requested_writes and workflow_writes[-1] != requested_writes[-1]:
                top_reason = "target_action_mismatch"
            elif len(requested_writes) > 1 and workflow_writes != requested_writes:
                top_reason = "action_sequence_mismatch"
            elif len(requested_writes) == 1 and workflow_writes and any(
                    action != requested_writes[0] for action in workflow_writes):
                top_reason = "action_sequence_mismatch"
            elif len(requested_writes) == 1 and len(workflow_writes) > 1 and not raw_query & _MULTI_TARGET:
                top_reason = "multiple_target_cue_missing"
            elif "read" in requested_actions and requested_writes and not any(
                    step["kind"] == "read" for step in memory["steps"][:next(
                        (i for i, step in enumerate(memory["steps"]) if step["kind"] == "write"), len(memory["steps"]))]):
                top_reason = "requested_read_missing"
            elif not requested_actions and not action_hits:
                top_reason = "function_mismatch"
            elif memory["behavior"] in _INTENT_CUES and not (query & _INTENT_CUES[memory["behavior"]]):
                top_reason = "behavior_cue_missing"
            elif memory["behavior"] == "ask" and not cue_hits:
                top_reason = "ask_cue_missing"
            elif memory["behavior"] == "recovery" and not (query & _INTENT_CUES["recovery"]):
                top_reason = "recovery_cue_missing"
            else:
                function_match = True
        hits = domain_hits | action_hits | cue_hits | (intent_hits if memory["behavior"] == "no_action" else set())
        action_match = bool(requested_actions and target_action == requested_actions[-1])
        score = min(1.0, len(hits) / max(1, min(4, len(query)))
                    + 0.15 * bool(cue_hits or intent_hits) + 0.15 * action_match)
        candidate = {"memory_id": memory["id"], "goal": memory["goal"], "behavior": memory["behavior"],
                     "match_tool": memory["match_tool"], "tool_names": memory["tool_names"],
                     "requested_actions": requested_actions, "workflow_actions": workflow_actions,
                     "workflow_write_actions": workflow_writes, "target_action": target_action,
                     "action_target_evidence": action_target_evidence,
                     "score": score, "domain_hits": sorted(domain_hits), "action_hits": sorted(action_hits),
                     "cue_hits": sorted(cue_hits | (intent_hits if memory["behavior"] == "no_action" else set())),
                     "reason": top_reason or "eligible"}
        diagnostics.append(candidate)
        if top_reason is None:
            candidates.append((score, memory, candidate))
    diagnostics.sort(key=lambda row: (-row["score"], row["reason"], row["memory_id"]))
    candidates.sort(key=lambda row: (-row[0], row[1]["id"]))
    eligible_details = [candidate for _, _, candidate in candidates[:3]]
    target_reasons = {"action_target_domain_mismatch", "action_target_mismatch", "target_action_mismatch"}
    rejected = [candidate for candidate in diagnostics if candidate["reason"] != "eligible"]
    rejected.sort(key=lambda row: (row["reason"] not in target_reasons, -row["score"], row["memory_id"]))
    rejected_details = rejected[:2]
    details = eligible_details + rejected_details
    if not candidates:
        if not schema_compatible:
            reason = "no_schema_compatible_memory"
        elif not function_match:
            reason = "no_function_and_goal_match"
        else:
            reason = "no_clear_memory_match"
        return {"memory": None, "reason": reason, "score": 0.0, "gap": 0.0,
                "requested_actions": requested_actions, "action_groups": group_summary, "candidates": details}
    score, memory, _ = candidates[0]
    gap = score - candidates[1][0] if len(candidates) > 1 else score
    if score < 0.35:
        return {"memory": None, "reason": "low_similarity", "score": score, "gap": gap,
                "requested_actions": requested_actions, "action_groups": group_summary, "candidates": details}
    if len(candidates) > 1 and gap < 0.10:
        return {"memory": None, "reason": "ambiguous_top_match", "score": score, "gap": gap,
                "requested_actions": requested_actions, "action_groups": group_summary, "candidates": details}
    return {"memory": memory, "reason": "selected", "score": score, "gap": gap,
            "requested_actions": requested_actions, "action_groups": group_summary, "candidates": details}
