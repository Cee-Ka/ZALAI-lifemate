"""Conservative, schema-grounded corrections before ToolEnv validation."""
from __future__ import annotations

import re

# shortcut: explicit duration-action phrases and common Vietnamese number forms only; extend from held-out transcripts.
_UNIT = r"(?:không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín)"
_NUMBER_WORD = rf"(?:mười(?:\s+{_UNIT})?|(?:hai|ba|bốn|năm)\s+mươi(?:\s+{_UNIT})?|{_UNIT})"
_CLOCK_CORE = rf"(?:\d{{1,2}}(?::\d{{1,2}}|h\d{{0,2}}|\s*giờ(?:\s*\d{{1,2}})?)|{_NUMBER_WORD}\s+giờ(?:\s+{_NUMBER_WORD})?(?:\s+phút)?)"
_CLOCK = rf"(?<!\w){_CLOCK_CORE}(?:\s+(?:sáng|trưa|chiều|tối|đêm))?(?!\w)"
_CLOCK_RE = re.compile(_CLOCK, re.IGNORECASE)
_INTERVAL_RE = re.compile(rf"(?P<start>{_CLOCK})\s*(?:đến|tới|[-–—])\s*(?P<end>{_CLOCK})", re.IGNORECASE)
_WORD_TIME_RE = re.compile(rf"({_NUMBER_WORD})\s+giờ(?:\s+({_NUMBER_WORD}))?(?:\s+phút)?", re.IGNORECASE)
_ACTION_GROUPS = {
    "create_schedule": re.compile(r"\b(?:lên lịch|đặt|tạo|thêm|hẹn|create|add|schedule|book)\b", re.IGNORECASE),
    "set": re.compile(r"\bset\b", re.IGNORECASE),
    "update": re.compile(r"\b(?:cập nhật|điều chỉnh|thay đổi|sửa|dời|update|edit|change|move)\b", re.IGNORECASE),
    "delete": re.compile(r"\b(?:xóa|hủy|delete|cancel|remove)\b", re.IGNORECASE),
    "send": re.compile(r"\b(?:gửi|nhắn|send|message)\b", re.IGNORECASE),
    "transfer": re.compile(r"\b(?:chuyển|transfer)\b", re.IGNORECASE),
    "pay": re.compile(r"\b(?:thanh toán|trả|pay)\b", re.IGNORECASE),
    "record": re.compile(r"\b(?:ghi|lưu|record|save|log)\b", re.IGNORECASE),
    "remind": re.compile(r"\b(?:nhắc|remind)\b", re.IGNORECASE),
    "other": re.compile(r"\b(?:mở|đóng|bật|tắt|tìm|xem|lấy|kiểm tra|open|close|turn|find|search|get|list|view)\b", re.IGNORECASE),
}
_TOOL_ACTIONS = {name: group for group, names in {
    "create_schedule": ("create", "add", "schedule", "book"), "set": ("set",), "update": ("update", "edit", "change", "move"),
    "delete": ("delete", "cancel", "remove"), "send": ("send", "message"), "transfer": ("transfer",),
    "pay": ("pay",), "record": ("record", "save", "log"), "remind": ("remind",),
    "other": ("open", "close", "turn", "find", "search", "get", "list", "view"),
}.items() for name in names}
_MULTI_ACTION_CUE_RE = re.compile(r"[,;.!?]|\b(?:và|rồi|sau đó|tiếp theo|đồng thời|and|then|also)\b", re.IGNORECASE)
_NEGATION_RE = re.compile(r"\b(?:không|chưa|chẳng|chả|đừng|khỏi|not|never|no|don't|dont|cannot|can't)\b", re.IGNORECASE)
_DURATION_LINK_RE = re.compile(r"(?:thời lượng|kéo dài|duration|lasts)\s*(?:là\s*)?(?::\s*)?(?:từ|from)\s*$", re.IGNORECASE)
_DURATION_LIMIT_RE = re.compile(r"\b(?:min|max|minimum|maximum|limit|limitation|cap|ceiling|floor|lower|upper|bound|bounds|at least|at most|no more than|not more than|không quá|tối đa|ít nhất|giới hạn)\b", re.IGNORECASE)
_DURATION_QUANTITY_RE = re.compile(rf"(?<!\w)(?:\d+(?:[.,]\d+)?|{_NUMBER_WORD}|nửa|half)\s*(?:phút|minutes?|mins?|p|giờ|tiếng|hours?)\b", re.IGNORECASE)
_BREAK_RE = re.compile(r"\b(?:nghỉ|giải lao|ngắt quãng|break|pause|rest)\b", re.IGNORECASE)
_NEXT_DAY_RE = re.compile(r"^\s*(?:(?:sáng|sang)\s+)?(?:ngày\s+hôm\s+sau|hôm\s+sau|ngày\s+kế\s+tiếp|qua\s+đêm)\b", re.IGNORECASE)
_QUALIFIER_RE = re.compile(r"\s+(sáng|trưa|chiều|tối|đêm)\s*$", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"[,.!?;]|\b(?:rồi|sau đó|tiếp theo|và)\b", re.IGNORECASE)


def _number_word_value(value: str) -> int | None:
    units = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4,
             "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
    words = value.casefold().split()
    if words == ["mười"]:
        return 10
    if len(words) == 1:
        return units.get(words[0])
    if words[0] == "mười" and len(words) == 2:
        unit = units.get(words[1])
        return 10 + unit if unit is not None and unit > 0 else None
    tens = {"hai": 2, "ba": 3, "bốn": 4, "năm": 5}
    if len(words) == 2 and words[0] in tens and words[1] == "mươi":
        return tens[words[0]] * 10
    if len(words) == 3 and words[0] in tens and words[1] == "mươi":
        unit = units.get(words[2])
        return tens[words[0]] * 10 + unit if unit is not None and unit > 0 else None
    return None


def _clock_minutes(value: str) -> tuple[int, bool] | None:
    qualifier = None
    suffix = _QUALIFIER_RE.search(value)
    if suffix:
        qualifier = suffix.group(1).casefold()
        value = value[:suffix.start()].strip()
    numeric = re.fullmatch(r"\s*(\d{1,2})(?::(\d{1,2})|h(\d{0,2})|\s*giờ(?:\s*(\d{1,2}))?)\s*", value, re.IGNORECASE)
    if numeric:
        hour = int(numeric.group(1))
        minute = int(next((part for part in numeric.groups()[1:] if part is not None), "0") or "0")
    else:
        words = _WORD_TIME_RE.fullmatch(value.strip())
        if not words:
            return None
        hour = _number_word_value(words.group(1))
        minute = _number_word_value(words.group(2)) if words.group(2) else 0
        if hour is None or minute is None:
            return None
    if hour > 23 or minute > 59:
        return None
    period_known = qualifier is not None or hour == 0 or hour > 12
    if qualifier:
        if (hour > 12 or (qualifier == "sáng" and hour == 12) or
                (qualifier == "trưa" and hour not in {11, 12}) or (qualifier in {"tối", "đêm"} and hour == 12)):
            return None
        if qualifier in {"chiều", "tối", "đêm"} and 1 <= hour < 12:
            hour += 12
    return hour * 60 + minute, period_known


def _duration_minute_fields(spec: dict) -> list[str]:
    properties = (spec.get("parameters") or {}).get("properties") or {}
    minute_fields = []
    duration_fields = []
    for name, prop in properties.items():
        if not isinstance(prop, dict) or prop.get("type") not in {"integer", "number"}:
            continue
        meaning = re.sub(r"[_-]+", " ", f"{name} {prop.get('description', '')}").casefold()
        if "minute" not in meaning and "phút" not in meaning:
            continue
        minute_fields.append(name)
        if not _DURATION_LIMIT_RE.search(meaning) and any(word in meaning for word in ("duration", "thời lượng", "khoảng thời gian")):
            duration_fields.append(name)
    return duration_fields if len(minute_fields) == len(duration_fields) == 1 else []


def _tool_action_group(spec: dict) -> str | None:
    for word in re.split(r"[._-]", str(spec.get("name", "")).casefold()):
        if word in _TOOL_ACTIONS:
            return _TOOL_ACTIONS[word]
    return None


def correct_duration_minutes(transcript: str, spec: dict, arguments: dict) -> tuple[dict, dict | None]:
    """Correct an explicit duration only when one write action and one argument determine its target."""
    fields = _duration_minute_fields(spec)
    if spec.get("kind") != "write" or len(fields) != 1 or _NEGATION_RE.search(transcript):
        return arguments, None
    field = fields[0]
    proposed = arguments.get(field)
    if field not in arguments or isinstance(proposed, bool) or not isinstance(proposed, int):
        return arguments, None

    clocks = list(_CLOCK_RE.finditer(transcript))
    intervals = list(_INTERVAL_RE.finditer(transcript))
    if len(clocks) != 2 or len(intervals) != 1:
        return arguments, None
    interval = intervals[0]
    outside_interval = transcript[:interval.start()] + " " + transcript[interval.end():]
    if _DURATION_QUANTITY_RE.search(outside_interval) or _BREAK_RE.search(transcript):
        return arguments, None
    prefix = transcript[:interval.start()]
    clause = _CLAUSE_SPLIT_RE.split(prefix)[-1]
    actions = [(match, group) for group, pattern in _ACTION_GROUPS.items() for match in pattern.finditer(transcript)]
    if len(actions) != 1 or actions[0][1] != _tool_action_group(spec):
        return arguments, None
    if _MULTI_ACTION_CUE_RE.search(transcript):
        return arguments, None
    has_interval_link = bool(re.search(r"(?:từ|from)\s*$", prefix, re.IGNORECASE))
    if actions[0][0].end() > interval.start() or actions[0][0].group().casefold() not in clause.casefold():
        return arguments, None
    if not (has_interval_link or _DURATION_LINK_RE.search(prefix[-96:])):
        return arguments, None

    start_time = _clock_minutes(interval.group("start"))
    end_time = _clock_minutes(interval.group("end"))
    if start_time is None or end_time is None or not start_time[1] or not end_time[1]:
        return arguments, None
    start, end = start_time[0], end_time[0]
    next_day = bool(_NEXT_DAY_RE.match(transcript[clocks[-1].end():]))
    if next_day:
        end += 24 * 60
    elif end <= start:
        return arguments, None

    target = end - start
    if proposed == target:
        return arguments, None
    corrected = dict(arguments)
    corrected[field] = target
    return corrected, {"field": field, "proposed": proposed, "corrected": target}
