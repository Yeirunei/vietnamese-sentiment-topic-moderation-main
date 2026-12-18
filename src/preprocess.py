import json
import re
import unicodedata
from pathlib import Path

from underthesea import word_tokenize

# Chuyển emoji cảm xúc phổ biến thành từ trước khi loại ký tự đặc biệt
EMOJI_MAP = {
    "❤": " yêu thích ",
    "♥": " yêu thích ",
    "😍": " rất thích ",
    "🥰": " dễ thương ",
    "😊": " vui vẻ ",
    "😄": " vui vẻ ",
    "👍": " tốt ",
    "👏": " tuyệt vời ",
    "🔥": " xuất sắc ",
    "😡": " tức giận ",
    "🤬": " chửi bới tức giận ",
    "😠": " tức giận ",
    "👎": " tệ ",
    "💩": " tệ hại ",
    "😭": " buồn ",
    "😢": " buồn "
}

# Từ điển chuẩn hóa viết tắt / teencode đa lĩnh vực (học tập, mua sắm, MXH),
# nạp từ data/teencode_dict.json. Đã rà soát theo hướng dẫn: bỏ "ok"->"tốt"
# (dễ đẩy câu trung tính sang Tích cực) và "v"->"vậy" (quá mơ hồ); "oke"/"okela"
# vẫn giữ vì là biến thể mang nghĩa khen rõ ràng hơn.
_TEENCODE_PATH = Path(__file__).resolve().parent.parent / "data" / "teencode_dict.json"


def _load_teencode_dict() -> dict:
    try:
        return json.loads(_TEENCODE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


TEENCODE_DICT = _load_teencode_dict()


def clean_and_segment(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Chuẩn hóa Unicode NFC và chuyển chữ thường
    text = unicodedata.normalize("NFC", text).lower().strip()

    # 2. Thay thế emoji cảm xúc thành văn bản
    for emoji, meaning in EMOJI_MAP.items():
        if emoji in text:
            text = text.replace(emoji, meaning)

    # 3. Xóa đường dẫn web và ký tự đặc biệt thừa
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^\w\s.,!?]", " ", text)

    # 4. Rút gọn chữ cái lặp quá 2 lần (vd: "đẹpppp" -> "đẹp", giữ nguyên số "1000")
    text = re.sub(r"([^\W\d_])\1{2,}", r"\1", text)

    # 5. Tách dấu câu để tra teencode chính xác (vd: "ok!" -> "ok !")
    text = re.sub(r"([.,!?])", r" \1 ", text)
    words = [TEENCODE_DICT.get(w, w) for w in text.split()]
    text = re.sub(r"\s+", " ", " ".join(words)).strip()

    if not text:
        return ""

    # 6. Tách từ tiếng Việt bằng underthesea
    return word_tokenize(text, format="text")


def clean_for_visobert(text: str) -> str:
    """Chuẩn hóa nhẹ cho nhánh ViSoBERT/ViHSD.

    Chỉ chuẩn hóa Unicode NFC, bỏ link và rút gọn khoảng trắng.
    Giữ nguyên emoji, teencode, tiếng lóng; không tách từ ghép và không xóa
    ký tự mạng xã hội.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = unicodedata.normalize("NFC", text).strip()
    text = re.sub(r"http\S+|www\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()