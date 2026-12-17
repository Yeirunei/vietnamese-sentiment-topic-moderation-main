import re
import unicodedata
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

# Từ điển chuẩn hóa viết tắt / teencode đa lĩnh vực (học tập, mua sắm, MXH)
TEENCODE_DICT = {
    "ko": "không", "k": "không", "kh": "không", "hok": "không", "hong": "không",
    "dc": "được", "đc": "được", "dx": "được",
    "gv": "giảng viên", "sv": "sinh viên", "đh": "đại học",
    "bt": "bình thường", "bth": "bình thường",
    "ntn": "như thế nào", "vs": "với", "v": "vậy",
    "r": "rồi", "mk": "mình", "mik": "mình",
    "mn": "mọi người", "mng": "mọi người",
    "nma": "nhưng mà", "cx": "cũng", "kbt": "không biết",
    "j": "gì", "ng": "người", "nx": "nữa", "ktra": "kiểm tra",
    "tks": "cảm ơn", "thank": "cảm ơn", "thanks": "cảm ơn", "iu": "yêu",
    "okela": "tốt", "oke": "tốt", "ok": "tốt",
    "sp": "sản phẩm", "nv": "nhân viên",
    "ship": "giao hàng", "rep": "trả lời", "ib": "nhắn tin",
    "sz": "kích cỡ", "đc": "được", "fb": "phản hồi",
    "xịn": "tốt", "đỉnh": "tuyệt vời"
}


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