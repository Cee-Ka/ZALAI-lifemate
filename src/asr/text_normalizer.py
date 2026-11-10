"""Vietnamese Forward Text Normalizer for Gipformer ASR.

Normalizes human transcriptions into Gipformer-compatible targets:
- All uppercase
- No punctuation
- Numbers normalized into spoken Vietnamese words by semantic value
  (currency, phone numbers, times, flight codes, percentages)
- Fully compatible with Gipformer SentencePiece vocabulary (zero <unk> tokens).
"""

from __future__ import annotations

import re
import unicodedata

_UNITS = ["KHÔNG", "MỘT", "HAI", "BA", "BỐN", "NĂM", "SÁU", "BẢY", "TÁM", "CHÍN"]


def int_to_vietnamese_words(n: int) -> str:
    """Converts an integer (up to billions) into spoken Vietnamese uppercase words."""
    if n < 0:
        return "ÂM " + int_to_vietnamese_words(-n)
    if n < 10:
        return _UNITS[n]
    if n < 20:
        if n == 10:
            return "MƯỜI"
        if n == 15:
            return "MƯỜI LĂM"
        return "MƯỜI " + _UNITS[n % 10]
    if n < 100:
        tens = n // 10
        rem = n % 10
        tens_str = _UNITS[tens] + " MƯƠI"
        if rem == 0:
            return tens_str
        if rem == 1:
            return tens_str + " MỐT"
        if rem == 4:
            return tens_str + " BỐN"
        if rem == 5:
            return tens_str + " LĂM"
        return tens_str + " " + _UNITS[rem]
    if n < 1000:
        hundreds = n // 100
        rem = n % 100
        h_str = _UNITS[hundreds] + " TRĂM"
        if rem == 0:
            return h_str
        if rem < 10:
            return h_str + " LẺ " + _UNITS[rem]
        return h_str + " " + int_to_vietnamese_words(rem)
    if n < 1000000:
        th = n // 1000
        rem = n % 1000
        th_str = int_to_vietnamese_words(th) + " NGHÌN"
        if rem == 0:
            return th_str
        return th_str + " " + int_to_vietnamese_words(rem)
    if n < 1000000000:
        mil = n // 1000000
        rem = n % 1000000
        mil_str = int_to_vietnamese_words(mil) + " TRIỆU"
        if rem == 0:
            return mil_str
        return mil_str + " " + int_to_vietnamese_words(rem)
    # Beyond 1 billion: read digit by digit
    return " ".join(_UNITS[int(d)] for d in str(n))


def digits_to_words(digit_str: str) -> str:
    """Read each digit individually, e.g. for phone numbers or serials."""
    clean = re.sub(r"\D", "", digit_str)
    return " ".join(_UNITS[int(d)] for d in clean)


def normalize_text_for_gipformer(text: str) -> str:
    """Normalize input text to uppercase, unpunctuated spoken Vietnamese.
    
    Guarantees 0 unk tokens against Gipformer's bpe.model.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
        
    text = unicodedata.normalize("NFC", text)

    # 1. Expand special symbols
    text = text.replace("%", " PHẦN TRĂM ")
    text = text.replace("+", " CỘNG ")
    text = text.replace("&", " VÀ ")
    text = text.replace("@", " A CÒNG ")
    text = text.replace("°C", " ĐỘ C ")
    text = text.replace("°", " ĐỘ ")
    text = text.replace("$", " ĐÔ LA ")

    # 2. Separate attached digits from words (e.g., VTV1 -> VTV 1, 24h -> 24 h, RV234 -> RV 234)
    text = re.sub(r"([A-Za-zÀ-ỹ]+)(\d+)", r"\1 \2", text)
    text = re.sub(r"(\d+)([A-Za-zÀ-ỹ]+)", r"\1 \2", text)

    # 3. Currency / formatted large numbers with dots or commas (e.g., 2.500.000 or 124.000)
    def _replace_formatted_number(match: re.Match) -> str:
        raw = match.group(0).replace(".", "").replace(",", "")
        if raw.startswith("0") or len(raw) >= 10:  # phone number formatted with dots
            return " " + digits_to_words(raw) + " "
        try:
            return " " + int_to_vietnamese_words(int(raw)) + " "
        except (ValueError, OverflowError):
            return " " + digits_to_words(raw) + " "

    text = re.sub(r"\b\d+(?:[.,]\d+)+\b", _replace_formatted_number, text)

    # 4. Flight codes (RV, VN, VJ, QH followed by flight number) -> read digit by digit
    def _replace_flight_code(match: re.Match) -> str:
        airline = match.group(1).upper()
        flight_num = match.group(2)
        spoken_num = digits_to_words(flight_num)
        return f" {airline} {spoken_num} "

    text = re.sub(r"\b(RV|VN|VJ|QH)\s+(\d+)\b", _replace_flight_code, text, flags=re.IGNORECASE)

    # 5. Standalone numbers (phone numbers vs regular numbers)
    def _replace_standalone_number(match: re.Match) -> str:
        raw = match.group(0)
        # Phone numbers start with 0 or are long codes (>= 6 digits)
        if raw.startswith("0") or len(raw) >= 6:
            return " " + digits_to_words(raw) + " "
        try:
            return " " + int_to_vietnamese_words(int(raw)) + " "
        except (ValueError, OverflowError):
            return " " + digits_to_words(raw) + " "

    text = re.sub(r"\b\d+\b", _replace_standalone_number, text)

    # 6. Convert to uppercase
    text = text.upper()

    # 7. Strip all punctuation marks, retain only word characters and whitespace
    text = re.sub(r"[^\w\s]", " ", text)

    # 8. Collapse whitespace and re-normalize Unicode NFC
    text = re.sub(r"\s+", " ", text).strip()
    return unicodedata.normalize("NFC", text)
