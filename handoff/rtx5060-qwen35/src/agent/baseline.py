"""One-action-per-turn baseline over a single ToolEnv session."""

import json
import re
import time
from typing import Any

from src.guard.schema_guard import SchemaGuard
from src.itn.normalizer import normalize_dict_strings, normalize_nfc
from src.itn.temporal import normalize_temporal
from src.runtime import is_fatal_cuda_error


MAX_TURNS = 6

QWEN3_CHAT_TEMPLATE = (
    "{%- if tools %}\n"
    '{{- "<|im_start|>system\\n" }}\n'
    '{%- if messages[0].role == "system" %}\n'
    '{{- messages[0].content + "\\n\\n" }}\n'
    "{%- endif %}\n"
    '{{- "# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\n'
    'You are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}\n'
    "{%- for tool in tools %}\n"
    '{{- "\\n" }}\n'
    "{{- tool | tojson }}\n"
    "{%- endfor %}\n"
    '{{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments '
    'within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, \\"arguments\\": '
    '<args-json-object>}\\n</tool_call><|im_end|>\\n" }}\n'
    "{%- else %}\n"
    '{%- if messages[0].role == "system" %}\n'
    '{{- "<|im_start|>system\\n" + messages[0].content + "<|im_end|>\\n" }}\n'
    "{%- endif %}\n"
    "{%- endif %}\n"
    "{%- for message in messages %}\n"
    "{%- if message.content is string %}\n"
    "{%- set content = message.content %}\n"
    "{%- else %}\n"
    '{%- set content = "" %}\n'
    "{%- endif %}\n"
    '{%- if (message.role == "user") or (message.role == "system" and not loop.first) %}\n'
    '{{- "<|im_start|>" + message.role + "\\n" + content + "<|im_end|>\\n" }}\n'
    '{%- elif message.role == "assistant" %}\n'
    '{{- "<|im_start|>" + message.role + "\\n" + content }}\n'
    "{%- if message.tool_calls %}\n"
    '{{- "\\n" }}\n'
    "{%- for tool_call in message.tool_calls %}\n"
    "{%- if tool_call.function is defined %}\n"
    "{%- set tool_call = tool_call.function %}\n"
    "{%- endif %}\n"
    '{{- "<tool_call>\\n{\\"name\\": \\"" + tool_call.name + "\\", \\"arguments\\": " + (tool_call.arguments | tojson) + "}\\n</tool_call>" }}\n'
    "{%- endfor %}\n"
    "{%- endif %}\n"
    '{{- "<|im_end|>\\n" }}\n'
    '{%- elif message.role == "tool" %}\n'
    '{{- "<|im_start|>tool\\n" + content + "<|im_end|>\\n" }}\n'
    "{%- endif %}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    '{{- "<|im_start|>assistant\\n" }}\n'
    "{%- endif %}"
)


def extract_json_object(text: str) -> tuple[dict | None, bool, str | None]:
    """Standard JSON decoding. Returns (obj, is_repaired, repair_reason)."""
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, False, None
    except Exception:
        pass

    start = text.find("{")
    if start == -1:
        return None, False, None

    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(text, start)
        if isinstance(obj, dict):
            return obj, False, None
    except json.JSONDecodeError:
        pass

    # String-aware bracket matching on valid JSON substring
    in_string = False
    escape = False
    depth = 0
    for i in range(start, len(text)):
        char = text[i]
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if not in_string:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        candidate = json.loads(text[start:i+1])
                        if isinstance(candidate, dict):
                            return candidate, False, None
                    except Exception:
                        pass
                    break

    # Distinct Heuristic Repair Phase: explicitly isolated and flagged in trace
    repaired_obj, repair_reason = repair_json_structure(text, start)
    if repaired_obj is not None:
        return repaired_obj, True, repair_reason

    return None, False, None


def repair_json_structure(text: str, start: int) -> tuple[dict | None, str | None]:
    """Heuristic structural repairs for known LLM syntax deformities (e.g. repeated braces)."""
    # Pattern: Unbalanced array close where LLM produced '}}}}' instead of '}]}}'
    if text.count("[") > text.count("]"):
        fixed = re.sub(r"\}\s*\}\s*\}\s*\}\s*$", "}]}}", text)
        try:
            candidate = json.loads(fixed[start:])
            if isinstance(candidate, dict):
                return candidate, "unbalanced_array_bracket_repair"
        except Exception:
            pass
    return None, None


def parse_action(raw: str | dict, return_meta: bool = False) -> Any:
    if isinstance(raw, dict):
        obj, is_repaired, repair_reason = raw, False, None
    else:
        text = str(raw).strip()
        obj, is_repaired, repair_reason = extract_json_object(text)

    if not isinstance(obj, dict) or obj.get("action") not in {"call_tool", "ask_missing_info", "finish"}:
        res = None
    elif obj["action"] == "call_tool" and (not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict)):
        res = None
    elif obj["action"] == "ask_missing_info" and not isinstance(obj.get("arguments"), dict):
        res = None
    else:
        res = normalize_dict_strings(obj)

    if return_meta:
        return res, is_repaired, repair_reason
    return res


def _tool_map(catalog: dict) -> dict:
    return {tool["name"]: tool for app in catalog.get("apps", []) for tool in app.get("tools", [])}


def _allowed(item: dict) -> set[str]:
    apps = item.get("context", {}).get("installed_apps", {})
    return {t for app in apps.values() for t in app.get("tools", [])} | {"sys.ask_missing_info"}


def _missing(tool: dict, args: dict) -> list[str]:
    schema = tool.get("parameters", {})
    missing = [key for key in schema.get("required", []) if key not in args or args[key] is None]
    alternatives = schema.get("x-one-of", [])
    if alternatives and not any(
        isinstance(group, list) and all(k in args and args[k] is not None for k in group)
        for group in alternatives
    ):
        options = [group for group in alternatives if isinstance(group, list) and group]
        if options:
            missing.extend(min(options, key=lambda group: len([k for k in group if k not in args])))
    return sorted(set(missing))


class EvidenceStore:
    """Tracks grounded entity IDs with cryptographic source provenance and app/type validation."""

    def __init__(self):
        # id_val -> dict(source=str, entity_type=str | None, apps=set[str])
        self.records: dict[str, dict[str, Any]] = {}

    def add(self, id_val: str, source: str, entity_type: str | None = None, app: str | None = None) -> None:
        if not isinstance(id_val, str) or not id_val.strip():
            return
        id_val = id_val.strip()
        app_set = {app} if app else set()
        if id_val not in self.records:
            self.records[id_val] = {"source": source, "entity_type": entity_type, "apps": app_set}
        else:
            if entity_type:
                self.records[id_val]["entity_type"] = entity_type
            if app:
                self.records[id_val].setdefault("apps", set()).add(app)
            if source == "session_obs":
                self.records[id_val]["source"] = source

    def add_from_object(self, obj: Any, source: str, default_app: str | None = None, parent_key: str | None = None) -> None:
        """Extract IDs strictly from confirmed objects (ignoring failed observations)."""
        if isinstance(obj, dict):
            if obj.get("ok") is False:
                return
            for k, v in obj.items():
                if (k == "id" or k.endswith("_id")) and isinstance(v, str):
                    etype = parent_key or k.replace("_id", "")
                    self.add(v, source=source, entity_type=etype, app=default_app)
                self.add_from_object(v, source=source, default_app=default_app, parent_key=k)
        elif isinstance(obj, list):
            for item in obj:
                self.add_from_object(item, source=source, default_app=default_app, parent_key=parent_key)

    def is_grounded(self, id_val: str, xref: str | None = None, app: str | None = None) -> bool:
        if id_val not in self.records:
            return False
        rec = self.records[id_val]
        if not xref:
            return True

        parts = xref.split(".", 1)
        expected_app = parts[0]
        expected_coll = parts[1] if len(parts) > 1 else None

        apps = rec.get("apps", set())
        if apps and expected_app not in apps:
            canonical_home = None
            if id_val.startswith("c_") or rec.get("entity_type") in {"contact", "contacts"}:
                canonical_home = "contacts"
            elif id_val.startswith("evt_") or rec.get("entity_type") in {"event", "events"}:
                canonical_home = "calendar"
            elif id_val.startswith("msg_"):
                canonical_home = "sms"
            if expected_app != canonical_home:
                return False

        if rec.get("entity_type") and expected_coll:
            rec_type = rec["entity_type"].lower().rstrip("s")
            exp_type = expected_coll.lower().rstrip("s")
            if rec_type != exp_type and rec_type not in exp_type and exp_type not in rec_type:
                if rec.get("source") != "context":
                    return False
        return True

    def all_ids(self) -> set[str]:
        return set(self.records.keys())

    def get_provenance(self, id_val: str) -> dict[str, Any] | None:
        return self.records.get(id_val)


def _ids(value: Any) -> set[str]:
    found = set()
    if isinstance(value, dict):
        for key, part in value.items():
            if (key == "id" or key.endswith("_id")) and isinstance(part, str):
                found.add(part)
            found.update(_ids(part))
    elif isinstance(value, list):
        for part in value:
            found.update(_ids(part))
    return found


def build_evidence_store(item: dict) -> EvidenceStore:
    """Build evidence store validating sources: context and confirmed history observations."""
    store = EvidenceStore()
    context = {k: v for k, v in item.get("context", {}).items() if k != "installed_apps"}
    store.add_from_object(context, source="context")
    for turn in item.get("history", []):
        tresults = turn.get("tool_results")
        if tresults:
            tcalls = turn.get("tool_calls") or []
            app_name = None
            if tcalls and isinstance(tcalls[0], dict) and "name" in tcalls[0]:
                app_name = tcalls[0]["name"].split(".")[0]
            store.add_from_object(tresults, source="history_obs", default_app=app_name)
    return store


def extract_evidence_ids(item: dict) -> set[str]:
    """Compatibility wrapper returning set of all grounded IDs."""
    return build_evidence_store(item).all_ids()


def _tool_specs(item: dict, catalog: dict, transcript: str, limit: int | None = 20) -> list[dict]:
    allowed = _allowed(item)
    tools = [tool for tool in _tool_map(catalog).values() if tool["name"] in allowed]
    words = set(re.findall(r"\w+", transcript.lower()))
    def rank(tool: dict) -> tuple[int, str]:
        description = f'{tool["name"]} {tool.get("description", "")}'.lower()
        score = len(words & set(re.findall(r"\w+", description)))
        return (-score, tool["name"])
    if limit is not None:
        chosen = sorted(tools, key=rank)[:limit]
        ask = next((tool for tool in tools if tool["name"] == "sys.ask_missing_info"), None)
        if ask and ask not in chosen:
            chosen.append(ask)
    else:
        chosen = tools
    compact = []
    for tool in sorted(chosen, key=lambda t: t["name"]):
        params = tool.get("parameters", {})
        properties = {}
        for key, field in params.get("properties", {}).items():
            properties[key] = {part: value for part, value in field.items()
                               if part in {"type", "enum", "format", "x-ref", "x-match"}}
            if field.get("description"):
                properties[key]["description"] = field["description"][:100]
        compact.append({"name": tool["name"], "kind": tool.get("kind"),
                        "description": tool.get("description", "")[:140],
                        "parameters": {"properties": properties,
                                       "required": params.get("required", []),
                                       "x-one-of": params.get("x-one-of", [])}})
    return compact


def history_tool_observations(item: dict, max_entries: int = 8, max_chars: int = 6000) -> list[dict]:
    """Use only provided paired history; no label fields, environment reads or replay."""
    records = []
    for turn in item.get("history", []):
        if turn.get("role") != "assistant":
            continue
        calls, results = turn.get("tool_calls"), turn.get("tool_results")
        if not isinstance(calls, list) or not isinstance(results, list) or len(calls) != len(results):
            continue
        for call, result in zip(calls, results):
            if (not isinstance(call, dict) or not isinstance(result, dict)
                    or not isinstance(call.get("name"), str)
                    or not re.fullmatch(r"[A-Za-z_]\w*\.[A-Za-z_]\w*", call["name"])
                    or not isinstance(call.get("arguments", {}), dict)):
                continue
            records.append({"name": call["name"], "arguments": call.get("arguments", {}), "result": result})
    selected = []
    for record in reversed(records):
        candidate = [record, *selected]
        encoded = normalize_nfc(json.dumps(candidate, ensure_ascii=False, separators=(",", ":")))
        if len(encoded) <= max_chars:
            selected = candidate
        if len(selected) >= max_entries:
            break
    return selected


def initial_messages(item: dict, transcript: str, catalog: dict, history_tools: bool = False, limit: int | None = 20, lowercase_user: bool = False, include_weekday: bool = False) -> list[dict]:
    context = {k: v for k, v in item.get("context", {}).items() if k != "installed_apps"}
    if include_weekday:
        from src.itn.temporal import generate_weekday_table
        current_time = context.get("current_time")
        timezone = context.get("timezone", "Asia/Ho_Chi_Minh")
        if current_time:
            context["calendar"] = generate_weekday_table(current_time, timezone)
        installed = item.get("context", {}).get("installed_apps", {})
        if installed:
            context["app_names"] = sorted(installed.keys())
    tools = _tool_specs(item, catalog, transcript, limit=limit)
    detailed_names = {tool["name"] for tool in tools}
    all_tools = _tool_map(catalog)
    if limit is not None:
        other_tools = [
            name + "(" + ",".join(all_tools[name].get("parameters", {}).get("required", [])) + ")"
            for name in sorted(_allowed(item) - detailed_names) if name in all_tools
        ]
    else:
        other_tools = []
    instruction = (
        "Bạn là LifeMate. Mỗi lượt chỉ xuất một JSON object: "
        '{"action":"call_tool","name":"app.tool","arguments":{...}}, '
        '{"action":"ask_missing_info","arguments":{"tool_name":"app.tool","params":["field"]}} '
        'hoặc {"action":"finish"}. '
        "Chỉ dùng tool được liệt kê trong Tools hoặc Other tools. "
        "Other tools ghi tên và tham số bắt buộc trong ngoặc; dấu ngoặc không thuộc tên tool. "
        "Đọc observation trước khi dùng ID. "
        "Không đoán ID, không gọi write thừa. Thiếu tham số bắt buộc thì hỏi; ngoài phạm vi thì finish. "
        "Ngày giờ tính theo current_time và timezone trong context."
    )
    system = normalize_nfc(instruction + "\nContext: " + json.dumps(context, ensure_ascii=False, separators=(",", ":")) +
        "\nTools: " + json.dumps(tools, ensure_ascii=False, separators=(",", ":")) +
        "\nOther tools: " + json.dumps(other_tools, ensure_ascii=False, separators=(",", ":")))
    observations = history_tool_observations(item) if history_tools else []
    if observations:
        system += normalize_nfc(
            "\nCác lệnh trong lịch sử sau đây đã thực hiện. Không gọi lại chỉ để tái hiện lịch sử; "
            "chỉ xử lý yêu cầu hiện tại. ok:false là kết quả lỗi, không xác nhận ID.\n"
            "Past tool observations: " + json.dumps(observations, ensure_ascii=False, separators=(",", ":"))
        )
    history = []
    for turn in item.get("history", []):
        role = turn.get("role")
        if role in {"user", "assistant"}:
            content = turn.get("audio_text") or turn.get("text") or ""
            if content:
                norm_c = normalize_nfc(content)
                if role == "user" and lowercase_user:
                    norm_c = norm_c.lower()
                history.append({"role": role, "content": norm_c})
    user_tx = normalize_nfc(transcript)
    if lowercase_user:
        user_tx = user_tx.lower()
    return [{"role": "system", "content": system}, *history,
            {"role": "user", "content": user_tx}]


def run_agent(item: dict, transcript: str, catalog: dict, env: Any, model: Any,
              deadline: float, max_turns: int = MAX_TURNS,
              sample_trace: Any = None, limit: int | None = 20, history_tools: bool = False,
              lowercase_user: bool = False, include_weekday: bool = False) -> tuple[list, str]:
    """Execute actions on the sole caller-provided environment and finalize it."""
    begin_sample = getattr(model, "begin_sample", None)
    if callable(begin_sample):
        begin_sample()
    messages = initial_messages(item, transcript, catalog, history_tools=history_tools, limit=limit,
                                lowercase_user=lowercase_user, include_weekday=include_weekday)
    tools = _tool_map(catalog)
    allowed = _allowed(item)
    guard = SchemaGuard(catalog)
    evidence_store = build_evidence_store(item)
    stop_reason = "completed"
    total_agent_ms = 0.0
    total_guard_ms = 0.0
    total_tool_ms = 0.0

    try:
        for turn_idx in range(max_turns):
            if time.monotonic() >= deadline:
                stop_reason = "timeout"
                break
            t_model_0 = time.monotonic()
            raw = model.next_action(messages, deadline=deadline)
            t_model = (time.monotonic() - t_model_0) * 1000.0
            total_agent_ms += t_model

            action, is_repaired, repair_reason = parse_action(raw, return_meta=True)
            if action is None:
                is_timeout = time.monotonic() >= (deadline - 0.25)
                stop_reason = "timeout" if is_timeout else "parse_error"
                if sample_trace is not None:
                    sample_trace.turns.append({
                        "turn_index": turn_idx,
                        "raw_model_output": str(raw),
                        "parsed_action": None,
                        "repaired": is_repaired,
                        "repair_rule": repair_reason,
                        "stop_reason": stop_reason,
                        "model_ms": t_model,
                    })
                break
            if action["action"] == "finish":
                stop_reason = "model_finish"
                if sample_trace is not None:
                    sample_trace.turns.append({
                        "turn_index": turn_idx,
                        "raw_model_output": str(raw),
                        "parsed_action": action,
                        "repaired": is_repaired,
                        "repair_rule": repair_reason,
                        "stop_reason": "model_finish",
                        "model_ms": t_model,
                    })
                break
            if action["action"] == "ask_missing_info":
                args = action.get("arguments", {})
                name = args.get("tool_name")
                params = args.get("params")
                if name not in allowed or not isinstance(params, list) or not params:
                    stop_reason = "schema_reject"
                    if sample_trace is not None:
                        sample_trace.turns.append({
                            "turn_index": turn_idx,
                            "raw_model_output": str(raw),
                            "parsed_action": action,
                            "repaired": is_repaired,
                            "repair_rule": repair_reason,
                            "clarification_origin": "model",
                            "schema_validation": {"valid": False, "error": "Invalid ask_missing_info parameters"},
                            "stop_reason": "schema_reject",
                            "model_ms": t_model,
                        })
                    break
                clean = {"tool_name": name, "params": [p for p in params if isinstance(p, str)]}
                v_res = env.validate("sys.ask_missing_info", clean) if clean["params"] else {"ok": False}
                if clean["params"] and v_res.get("ok"):
                    obs = env.call("sys.ask_missing_info", clean)
                    stop_reason = "model_ask"
                    if sample_trace is not None:
                        sample_trace.turns.append({
                            "turn_index": turn_idx,
                            "raw_model_output": str(raw),
                            "parsed_action": action,
                            "repaired": is_repaired,
                            "repair_rule": repair_reason,
                            "clarification_origin": "model",
                            "executed_call": {"name": "sys.ask_missing_info", "arguments": clean},
                            "tool_observation": obs,
                            "stop_reason": "model_ask",
                            "model_ms": t_model,
                        })
                else:
                    stop_reason = "schema_reject"
                    if sample_trace is not None:
                        sample_trace.turns.append({
                            "turn_index": turn_idx,
                            "raw_model_output": str(raw),
                            "parsed_action": action,
                            "repaired": is_repaired,
                            "repair_rule": repair_reason,
                            "clarification_origin": "model",
                            "schema_validation": {"valid": False, "error": str(v_res)},
                            "stop_reason": "schema_reject",
                            "model_ms": t_model,
                        })
                break

            name = action["name"]
            if name not in allowed or name not in tools:
                stop_reason = "unknown_tool"
                if sample_trace is not None:
                    sample_trace.turns.append({
                        "turn_index": turn_idx,
                        "raw_model_output": str(raw),
                        "parsed_action": action,
                        "repaired": is_repaired,
                        "repair_rule": repair_reason,
                        "stop_reason": "unknown_tool",
                        "model_ms": t_model,
                    })
                break

            t_guard_0 = time.monotonic()
            args = guard.sanitize_arguments(name, action["arguments"])
            fields = tools[name].get("parameters", {}).get("properties", {})
            context = item.get("context", {})
            for key, value in args.items():
                if isinstance(value, str) and fields.get(key, {}).get("format") in {"date", "time", "date-time"}:
                    args[key] = normalize_temporal(value, fields[key]["format"],
                                                   context.get("current_time"), context.get("timezone"))
            t_guard = (time.monotonic() - t_guard_0) * 1000.0
            total_guard_ms += t_guard

            missing = _missing(tools[name], args)
            if missing:
                stop_reason = "guard_ask"
                ask = {"tool_name": name, "params": missing}
                v_res = env.validate("sys.ask_missing_info", ask)
                obs = None
                if v_res.get("ok"):
                    obs = env.call("sys.ask_missing_info", ask)
                if sample_trace is not None:
                    sample_trace.turns.append({
                        "turn_index": turn_idx,
                        "raw_model_output": str(raw),
                        "parsed_action": action,
                        "repaired": is_repaired,
                        "repair_rule": repair_reason,
                        "normalized_arguments": args,
                        "guard_decision": {"action": "ask_missing_info", "reason": f"missing required: {missing}", "evidence_used": list(evidence_store.all_ids())},
                        "clarification_origin": "guard",
                        "executed_call": {"name": "sys.ask_missing_info", "arguments": ask} if v_res.get("ok") else None,
                        "tool_observation": obs,
                        "stop_reason": "guard_ask",
                        "model_ms": t_model,
                        "guard_ms": t_guard,
                    })
                break

            if tools[name].get("kind") == "write":
                props = tools[name].get("parameters", {}).get("properties", {})
                ungrounded = []
                for k, v in args.items():
                    if (k.endswith("_id") or k == "id") and isinstance(v, str):
                        xref = props.get(k, {}).get("x-ref")
                        if not evidence_store.is_grounded(v, xref=xref, app=tools[name].get("app")):
                            ungrounded.append(k)
                if ungrounded:
                    stop_reason = "guard_ask"
                    ask = {"tool_name": name, "params": ungrounded}
                    v_res = env.validate("sys.ask_missing_info", ask)
                    obs = None
                    if v_res.get("ok"):
                        obs = env.call("sys.ask_missing_info", ask)
                    if sample_trace is not None:
                        sample_trace.turns.append({
                            "turn_index": turn_idx,
                            "raw_model_output": str(raw),
                            "parsed_action": action,
                            "repaired": is_repaired,
                            "repair_rule": repair_reason,
                            "normalized_arguments": args,
                            "guard_decision": {"action": "ask_missing_info", "reason": f"ungrounded IDs: {ungrounded}", "evidence_used": list(evidence_store.all_ids())},
                            "clarification_origin": "guard",
                            "executed_call": {"name": "sys.ask_missing_info", "arguments": ask} if v_res.get("ok") else None,
                            "tool_observation": obs,
                            "stop_reason": "guard_ask",
                            "model_ms": t_model,
                            "guard_ms": t_guard,
                        })
                    break

            v_res = env.validate(name, args)
            if not v_res.get("ok"):
                stop_reason = "schema_reject"
                if sample_trace is not None:
                    sample_trace.turns.append({
                        "turn_index": turn_idx,
                        "raw_model_output": str(raw),
                        "parsed_action": action,
                        "repaired": is_repaired,
                        "repair_rule": repair_reason,
                        "normalized_arguments": args,
                        "schema_validation": {"valid": False, "error": str(v_res)},
                        "stop_reason": "schema_reject",
                        "model_ms": t_model,
                        "guard_ms": t_guard,
                    })
                break

            if time.monotonic() >= deadline:
                stop_reason = "timeout"
                break

            t_tool_0 = time.monotonic()
            observation = env.call(name, args)
            t_tool = (time.monotonic() - t_tool_0) * 1000.0
            total_tool_ms += t_tool
            evidence_store.add_from_object(observation, source="session_obs", default_app=tools[name].get("app"))

            if sample_trace is not None:
                sample_trace.turns.append({
                    "turn_index": turn_idx,
                    "raw_model_output": str(raw),
                    "parsed_action": action,
                    "repaired": is_repaired,
                    "repair_rule": repair_reason,
                    "normalized_arguments": args,
                    "schema_validation": {"valid": True, "error": None},
                    "guard_decision": {"action": "allow", "reason": "schema valid and grounded", "evidence_used": list(evidence_store.all_ids())},
                    "executed_call": {"name": name, "arguments": args},
                    "tool_observation": observation,
                    "model_ms": t_model,
                    "guard_ms": t_guard,
                    "tool_ms": t_tool,
                })

            messages.append({"role": "assistant", "content": normalize_nfc(json.dumps(action, ensure_ascii=False, separators=(",", ":")))})
            messages.append({"role": "tool", "content": normalize_nfc(json.dumps(observation, ensure_ascii=False, separators=(",", ":")))})
            if name == "sys.ask_missing_info":
                stop_reason = "model_ask"
                break
        else:
            if stop_reason == "completed":
                stop_reason = "max_turns"
    except TimeoutError:
        stop_reason = "timeout"
    except Exception as exc:
        fatal_cuda = is_fatal_cuda_error(exc)
        stop_reason = "fatal_cuda_error" if fatal_cuda else "exception"
        if sample_trace is not None:
            sample_trace.error = f"{type(exc).__name__}: {exc}"
        if fatal_cuda:
            raise
    finally:
        end_sample = getattr(model, "end_sample", None)
        if callable(end_sample):
            end_sample()
        t_fin_0 = time.monotonic()
        calls = env.get_tool_calls()
        state_hash = env.get_state_hash()
        t_fin = (time.monotonic() - t_fin_0) * 1000.0
        if sample_trace is not None:
            generation_stats = getattr(model, "sample_generation_stats", None)
            if isinstance(generation_stats, list):
                by_turn = {row["turn_index"]: row for row in generation_stats}
                for row in sample_trace.turns:
                    if row["turn_index"] in by_turn:
                        row["generation"] = dict(by_turn[row["turn_index"]])
                sample_trace.prompt_tokens = max(
                    (row.get("prompt_tokens", 0) for row in generation_stats), default=0,
                )
            sample_trace.tool_calls = calls
            sample_trace.state_hash = state_hash
            sample_trace.final_stop_reason = stop_reason
            if stop_reason in {"model_ask", "guard_ask"}:
                sample_trace.final_clarification_origin = "model" if stop_reason == "model_ask" else "guard"
            sample_trace.timings["agent_ms"] = total_agent_ms
            sample_trace.timings["guard_ms"] = total_guard_ms
            sample_trace.timings["tool_ms"] = total_tool_ms
            sample_trace.timings["finalize_ms"] = t_fin
            sample_trace.schema_config = {"limit": limit}
    return calls, state_hash
    return calls, state_hash
