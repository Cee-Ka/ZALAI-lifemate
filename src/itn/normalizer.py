"""Vietnamese Inverse Text Normalization (ITN) & Unicode NFC normalizer."""

import re
import unicodedata
from typing import Any, Dict


def normalize_nfc(text: str) -> str:
    """Normalize text into Unicode NFC form.
    
    Ensures composite diacritics are canonicalized for consistent matching
    with ZAC 2026 scoring rules.
    """
    if not isinstance(text, str):
        return text
    return unicodedata.normalize("NFC", text)


def normalize_dict_strings(data: Any) -> Any:
    """Recursively normalize all string values in a dict/list to Unicode NFC."""
    if isinstance(data, str):
        return normalize_nfc(data)
    elif isinstance(data, dict):
        return {k: normalize_dict_strings(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [normalize_dict_strings(item) for item in data]
    return data


# Spoken digits and multipliers
_DIGITS = {
    "không": 0, "một": 1, "hai": 2, "ba": 3, "bốn": 4,
    "năm": 5, "sáu": 6, "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9,
    "mốt": 1, "lăm": 5, "nhăm": 5, "tư": 4, "mười": 10
}


def normalize_vietnamese_numbers(text: str) -> str:
    """Convert common Vietnamese spoken numbers into standard arabic numerals.
    
    Handles simple integers like 'hai mươi sáu' -> '26', 'mười lăm' -> '15'.
    """
    if not text:
        return text
    normalized = normalize_nfc(text)
    
    # Simple patterns: e.g., 'hai mươi sáu' -> 26
    tens_pattern = r"\b(hai|ba|bốn|năm|sáu|bảy|bẩy|tám|chín)\s+mươi\s+(một|mốt|hai|ba|bốn|tư|năm|lăm|nhăm|sáu|bảy|bẩy|tám|chín)\b"
    def _replace_tens_units(match):
        tens = _DIGITS[match.group(1).lower()]
        units = _DIGITS[match.group(2).lower()]
        return str(tens * 10 + units)
    
    normalized = re.sub(tens_pattern, _replace_tens_units, normalized, flags=re.IGNORECASE)
    
    # 'mười một' -> 11, 'mười năm' -> 15
    teens_pattern = r"\bmười\s+(một|mốt|hai|ba|bốn|tư|lăm|nhăm|sáu|bảy|bẩy|tám|chín)\b"
    def _replace_teens(match):
        units = _DIGITS[match.group(1).lower()]
        return str(10 + units)
    
    normalized = re.sub(teens_pattern, _replace_teens, normalized, flags=re.IGNORECASE)
    
    # 'hai mươi', 'ba mươi'
    tens_exact_pattern = r"\b(hai|ba|bốn|năm|sáu|bảy|bẩy|tám|chín)\s+mươi\b"
    def _replace_tens_exact(match):
        return str(_DIGITS[match.group(1).lower()] * 10)
        
    normalized = re.sub(tens_exact_pattern, _replace_tens_exact, normalized, flags=re.IGNORECASE)

    # Hundreds + thousands: 'năm trăm nghìn' -> 500000
    hundreds_thousands_pattern = r"\b(một|hai|ba|bốn|năm|sáu|bảy|bẩy|tám|chín)\s+trăm\s+nghìn\b"
    def _replace_hundreds_thousands(match):
        h = _DIGITS[match.group(1).lower()]
        return str(h * 100000)
    normalized = re.sub(hundreds_thousands_pattern, _replace_hundreds_thousands, normalized, flags=re.IGNORECASE)

    # Hundreds: 'năm trăm' -> 500
    hundreds_pattern = r"\b(một|hai|ba|bốn|năm|sáu|bảy|bẩy|tám|chín)\s+trăm\b"
    def _replace_hundreds(match):
        h = _DIGITS[match.group(1).lower()]
        return str(h * 100)
    normalized = re.sub(hundreds_pattern, _replace_hundreds, normalized, flags=re.IGNORECASE)

    # 'trăm nghìn' -> 00000, 'nghìn' -> 000
    normalized = re.sub(r"\b(\d+)\s*nghìn\b", r"\g<1>000", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\b(\d+)\s*triệu\b", r"\g<1>000000", normalized, flags=re.IGNORECASE)
    
    return normalized
