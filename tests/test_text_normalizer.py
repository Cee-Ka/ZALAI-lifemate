"""Unit tests for Vietnamese Forward Text Normalizer for Gipformer."""

import sentencepiece as spm
import pytest
from pathlib import Path
from src.asr.text_normalizer import normalize_text_for_gipformer, int_to_vietnamese_words, digits_to_words

BPE_MODEL_PATH = Path("models/gipformer1.5-68M-rnnt/bpe.model")


@pytest.fixture(scope="module")
def sp_processor():
    if not BPE_MODEL_PATH.exists():
        pytest.skip(f"bpe.model not found at {BPE_MODEL_PATH}")
    return spm.SentencePieceProcessor(model_file=str(BPE_MODEL_PATH))


def test_int_to_vietnamese_words():
    assert int_to_vietnamese_words(0) == "KHÔNG"
    assert int_to_vietnamese_words(5) == "NĂM"
    assert int_to_vietnamese_words(10) == "MƯỜI"
    assert int_to_vietnamese_words(15) == "MƯỜI LĂM"
    assert int_to_vietnamese_words(21) == "HAI MƯƠI MỐT"
    assert int_to_vietnamese_words(24) == "HAI MƯƠI BỐN"
    assert int_to_vietnamese_words(25) == "HAI MƯƠI LĂM"
    assert int_to_vietnamese_words(124) == "MỘT TRĂM HAI MƯƠI BỐN"
    assert int_to_vietnamese_words(500) == "NĂM TRĂM"
    assert int_to_vietnamese_words(2500000) == "HAI TRIỆU NĂM TRĂM NGHÌN"


def test_digits_to_words():
    assert digits_to_words("09020000652") == "KHÔNG CHÍN KHÔNG HAI KHÔNG KHÔNG KHÔNG KHÔNG SÁU NĂM HAI"
    assert digits_to_words("412750") == "BỐN MỘT HAI BẢY NĂM KHÔNG"


def test_normalize_text_for_gipformer(sp_processor):
    cases = [
        (
            "Nếu mai mưa thì dời chạy bộ muộn 1 tiếng, nhắn Sếp Dũng giờ mới; không mưa thì thôi.",
            "NẾU MAI MƯA THÌ DỜI CHẠY BỘ MUỘN MỘT TIẾNG NHẮN SẾP DŨNG GIỜ MỚI KHÔNG MƯA THÌ THÔI"
        ),
        (
            "Ơi, nạp giúp mình 50 nghìn điện thoại cho bác Ba với chuyển ví cho cô Mai số tiền điện tháng này nhé.",
            "ƠI NẠP GIÚP MÌNH NĂM MƯƠI NGHÌN ĐIỆN THOẠI CHO BÁC BA VỚI CHUYỂN VÍ CHO CÔ MAI SỐ TIỀN ĐIỆN THÁNG NÀY NHÉ"
        ),
        (
            "Đặt báo thức 5 giờ nhé, à không, 5 rưỡi sáng mai đó",
            "ĐẶT BÁO THỨC NĂM GIỜ NHÉ À KHÔNG NĂM RƯỠI SÁNG MAI ĐÓ"
        ),
        (
            "Nếu giá vàng SJC mua vào dưới 124 triệu thì nhắc mình 9 giờ sáng mai đi mua nha.",
            "NẾU GIÁ VÀNG SJC MUA VÀO DƯỚI MỘT TRĂM HAI MƯƠI BỐN TRIỆU THÌ NHẮC MÌNH CHÍN GIỜ SÁNG MAI ĐI MUA NHA"
        ),
        (
            "Xăng RON95 giờ bao nhiêu một lít rồi?",
            "XĂNG RON CHÍN MƯƠI LĂM GIỜ BAO NHIÊU MỘT LÍT RỒI"
        ),
        (
            "Chuyển tivi sang S+ Sport cho anh.",
            "CHUYỂN TIVI SANG S CỘNG SPORT CHO ANH"
        ),
        (
            "Mở tivi kênh HTV7 đi.",
            "MỞ TIVI KÊNH HTV BẢY ĐI"
        ),
        (
            "Đặt chuyến bay RV234 đi Đà Nẵng.",
            "ĐẶT CHUYẾN BAY RV HAI BA BỐN ĐI ĐÀ NẴNG"
        )
    ]
    for inp, expected in cases:
        normalized = normalize_text_for_gipformer(inp)
        assert normalized == expected, f"Failed on {inp}: got {normalized} != {expected}"
        ids = sp_processor.encode(normalized, out_type=int)
        assert 2 not in ids, f"Found <unk> token in normalized output for {inp}: {normalized}"
