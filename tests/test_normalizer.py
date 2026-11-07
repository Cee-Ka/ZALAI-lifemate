"""Unit tests for Vietnamese ITN & NFC normalizer."""

import unittest
import unicodedata
from src.itn.normalizer import normalize_nfc, normalize_vietnamese_numbers, normalize_dict_strings


class TestNormalizer(unittest.TestCase):

    def test_normalize_nfc(self):
        # NFD string (decomposed)
        nfd_text = unicodedata.normalize("NFD", "Tiếng Việt chuẩn hóa")
        self.assertNotEqual(nfd_text, "Tiếng Việt chuẩn hóa")
        # NFC normalized
        nfc_text = normalize_nfc(nfd_text)
        self.assertEqual(nfc_text, "Tiếng Việt chuẩn hóa")

    def test_vietnamese_numbers(self):
        self.assertEqual(normalize_vietnamese_numbers("hai mươi sáu độ"), "26 độ")
        self.assertEqual(normalize_vietnamese_numbers("mười lăm phút"), "15 phút")
        self.assertEqual(normalize_vietnamese_numbers("ba mươi"), "30")
        self.assertEqual(normalize_vietnamese_numbers("năm trăm nghìn"), "500000")

    def test_normalize_dict_strings(self):
        raw = {
            "query": unicodedata.normalize("NFD", "Hà Nội"),
            "count": 5,
            "items": [unicodedata.normalize("NFD", "Đà Nẵng")],
        }
        res = normalize_dict_strings(raw)
        self.assertEqual(res["query"], "Hà Nội")
        self.assertEqual(res["items"][0], "Đà Nẵng")
        self.assertEqual(res["count"], 5)


if __name__ == "__main__":
    unittest.main()
