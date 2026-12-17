from pathlib import Path
import sys
import joblib
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import clean_and_segment

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

SENTIMENT_LABELS = {
    0: "Tiêu cực",
    1: "Trung tính",
    2: "Tích cực"
}

TOPIC_LABELS = {
    0: "Giảng viên",
    1: "Chương trình",
    2: "Cơ sở vật chất",
    3: "Khác"
}



MODERATION_DISPLAY = {
    "CLEAN": ("An toàn", "Cho phép hiển thị"),
    "OFFENSIVE": ("Xúc phạm", "Cảnh báo / Cần duyệt"),
    "HATE": ("Thù ghét", "Chặn tự động")
}


class VietnameseAnalyzer:
    def __init__(self):
        self.sentiment_model = joblib.load(MODELS_DIR / "sentiment_model.pkl")
        self.topic_model = joblib.load(MODELS_DIR / "topic_model.pkl")

        mod_artifact = joblib.load(MODELS_DIR / "moderation_model.pkl")
        if isinstance(mod_artifact, dict):
            self.moderation_model = mod_artifact["model"]
            self.mod_label_names = mod_artifact["label_names"]
        else:
            self.moderation_model = mod_artifact
            self.mod_label_names = ["CLEAN", "OFFENSIVE", "HATE"]

    def _predict_single(self, model, cleaned_text: str):
        pred = model.predict([cleaned_text])[0]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([cleaned_text])[0]
            confidence = float(np.max(probs))
        else:
            confidence = 1.0
        return pred, round(confidence, 4)

    def analyze(self, raw_text: str) -> dict:
        cleaned = clean_and_segment(raw_text)
        if not cleaned:
            return {"error": "Văn bản rỗng hoặc không hợp lệ sau khi làm sạch."}

        # 1. Sentiment
        sent_raw, sent_conf = self._predict_single(self.sentiment_model, cleaned)
        sent_id = int(sent_raw) if isinstance(sent_raw, (int, np.integer)) else 1

        # 2. Topic
        topic_raw, topic_conf = self._predict_single(self.topic_model, cleaned)
        topic_label = (
            TOPIC_LABELS.get(int(topic_raw), str(topic_raw))
            if isinstance(topic_raw, (int, np.integer))
            else str(topic_raw)
        )

        # Dán vào đây (thẳng hàng với topic_label)
        if topic_conf < 0.45:
            topic_label = "Khác (Ngoài học tập)"

        # 3. Moderation
        mod_raw, mod_conf = self._predict_single(self.moderation_model, cleaned)
        mod_code = (
            self.mod_label_names[int(mod_raw)]
            if isinstance(mod_raw, (int, np.integer)) and int(mod_raw) < len(self.mod_label_names)
            else str(mod_raw).upper()
        )
        mod_label, mod_action = MODERATION_DISPLAY.get(
            mod_code.upper(), (mod_code, "Cần kiểm tra")
        )

        # Đồng bộ logic: Nếu vi phạm kiểm duyệt (xúc phạm/thù ghét) -> Cảm xúc là Tiêu cực
        if mod_code.upper() in {"OFFENSIVE", "HATE"} and sent_id != 0:
            sent_id = 0
            sent_conf = max(sent_conf, mod_conf)

        sent_label = SENTIMENT_LABELS.get(sent_id, str(sent_id))

        return {
            "raw_text": raw_text,
            "cleaned_text": cleaned,
            "sentiment": sent_label,
            "sentiment_confidence": sent_conf,
            "topic": topic_label,
            "topic_confidence": topic_conf,
            "moderation_code": mod_code.upper(),
            "moderation": mod_label,
            "moderation_action": mod_action,
            "moderation_confidence": mod_conf
        }