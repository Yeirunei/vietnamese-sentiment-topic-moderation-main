
import re
import unicodedata
from underthesea import word_tokenize

# Từ điển chuẩn hóa từ viết tắt / teencode phổ biến trong phản hồi sinh viên & MXH
TEENCODE_DICT = {
    "ko": "không", "k": "không", "kh": "không", "hok": "không",
    "dc": "được", "đc": "được",
    "gv": "giảng viên", "sv": "sinh viên",
    "bt": "bình thường", "bth": "bình thường",
    "ntn": "như thế nào", "vs": "với", "v": "vậy",
    "r": "rồi", "mk": "mình", "mik": "mình",
    "tks": "cảm ơn", "thank": "cảm ơn", "thanks": "cảm ơn",
    "okela": "tốt", "oke": "tốt", "ok": "tốt",
    "sp": "sản phẩm", "nv": "nhân viên", "đh": "đại học"
}

def clean_and_segment(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    # 1. Chuẩn hóa Unicode NFC và chuyển về chữ thường
    text = unicodedata.normalize("NFC", text).lower().strip()
    
    # 2. Xóa ký tự đặc biệt thừa, giữ lại chữ cái tiếng Việt, số và dấu câu cơ bản
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^\w\s.,!?]", " ", text)
    
    # 3. Chuẩn hóa teencode theo từng từ
    words = text.split()
    words = [TEENCODE_DICT.get(w, w) for w in words]
    text = " ".join(words)
    text = re.sub(r"\s+", " ", text).strip()
    
    # 4. Tách từ tiếng Việt với dấu gạch dưới (bắt buộc cho PhoBERT)
    segmented_text = word_tokenize(text, format="text")
    return segmented_text
