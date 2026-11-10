"""Conservative argument-level Vietnamese relative date/time grounding."""

import re
import unicodedata
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


_HOURS = {"không": 0, "một": 1, "hai": 2, "ba": 3, "bốn": 4,
          "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9,
          "mười": 10, "mười một": 11, "mười hai": 12}


def normalize_temporal(value: str, fmt: str, current_time: str, timezone: str) -> str:
    """Normalize unambiguous relative expressions; leave uncertain values intact."""
    if fmt not in {"date", "time", "date-time"} or not isinstance(value, str):
        return value
    raw = unicodedata.normalize("NFC", value).strip()
    lower = raw.casefold()
    try:
        zone = ZoneInfo(timezone)
        now = datetime.fromisoformat(current_time)
        now = now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone)
    except (ValueError, TypeError, KeyError):
        return raw

    day_offset = None
    if re.search(r"\b(ngày kia|mốt)\b", lower):
        day_offset = 2
    elif re.search(r"\b(ngày mai|mai)\b", lower):
        day_offset = 1
    elif re.search(r"\b(hôm nay|nay)\b", lower):
        day_offset = 0

    if fmt == "date" and day_offset is not None:
        return (now + timedelta(days=day_offset)).date().isoformat()

    time_match = re.search(r"\b(\d{1,2})(?::(\d{1,2})|\s*giờ(?:\s+(\d{1,2})(?:\s*phút?)?)?)\b", lower)
    if not time_match:
        for word in sorted(_HOURS, key=len, reverse=True):
            time_match = re.search(r"\b" + re.escape(word) + r"\s*giờ(?:\s+(\d{1,2})(?:\s*phút?)?)?\b", lower)
            if time_match:
                hour, minute = _HOURS[word], int(time_match.group(1) or 0)
                break
        else:
            return raw
    else:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or time_match.group(3) or 0)
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return raw
    if "chiều" in lower or "tối" in lower:
        if hour < 12:
            hour += 12
    elif "đêm" in lower and hour == 12:
        hour = 0
    if fmt == "time":
        return f"{hour:02d}:{minute:02d}"
    if fmt == "date-time" and day_offset is not None:
        day = (now + timedelta(days=day_offset)).date()
        return datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone).isoformat(timespec="seconds")
    return raw


def generate_weekday_table(current_time: str, timezone: str = "Asia/Ho_Chi_Minh") -> dict:
    """Generate calendar grounding table for current week and next week (Slide 27).

    Maps relative day references (hôm nay, ngày mai, ngày kia, thứ X tuần này,
    thứ X tuần sau) to unambiguous ISO-8601 dates matching TRAIN conventions.
    """
    try:
        zone = ZoneInfo(timezone)
        now = datetime.fromisoformat(current_time)
        now = now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone)
    except Exception:
        return {}

    today = now.date()
    # ISO weekday: Monday is 0, Sunday is 6
    monday_this = today - timedelta(days=today.weekday())
    monday_next = monday_this + timedelta(days=7)

    day_names = ["thứ_hai", "thứ_ba", "thứ_tư", "thứ_năm", "thứ_sáu", "thứ_bảy", "chủ_nhật"]

    return {
        "hôm_nay": f"{today.isoformat()} ({day_names[today.weekday()]})",
        "ngày_mai": (today + timedelta(days=1)).isoformat(),
        "ngày_kia": (today + timedelta(days=2)).isoformat(),
        "tuần_này": {name: (monday_this + timedelta(days=i)).isoformat() for i, name in enumerate(day_names)},
        "tuần_sau": {name: (monday_next + timedelta(days=i)).isoformat() for i, name in enumerate(day_names)},
    }

