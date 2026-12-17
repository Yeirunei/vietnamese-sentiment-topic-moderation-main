from pathlib import Path
from datetime import datetime
import json
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FEEDBACK_DIR = DATA_DIR / "feedback"
EXTERNAL_DIR = DATA_DIR / "external"
MODELS_DIR = ROOT_DIR / "models"

FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

UNCERTAIN_QUEUE_FILE = FEEDBACK_DIR / "uncertain_queue.csv"
VERIFIED_FILE = EXTERNAL_DIR / "verified_feedback.csv"
HISTORY_FILE = MODELS_DIR / "model_history.json"

QUEUE_COLUMNS = [
    "timestamp", "text", "pred_sentiment", "sentiment_conf",
    "pred_moderation", "moderation_conf", "status"
]
VERIFIED_COLUMNS = [
    "text", "sentiment", "moderation", "domain", "timestamp", "source"
]

SENTIMENT_OPTIONS = ["Tiêu cực", "Trung tính", "Tích cực"]
SENTIMENT_TO_ID = {"Tiêu cực": 0, "Trung tính": 1, "Tích cực": 2}

MODERATION_OPTIONS = ["An toàn", "Xúc phạm", "Thù ghét"]
MODERATION_TO_CODE = {"An toàn": "CLEAN", "Xúc phạm": "OFFENSIVE", "Thù ghét": "HATE"}


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _read_csv_safe(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"text": str})
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        return df[columns]
    except Exception:
        return pd.DataFrame(columns=columns)


def log_uncertain_sample(result: dict, threshold: float = 0.65) -> bool:
    """Tự động đưa câu có độ tin cậy thấp vào hàng đợi Active Learning."""
    raw_text = str(result.get("raw_text", "")).strip()
    if not raw_text:
        return False

    min_conf = min(
        float(result.get("sentiment_confidence", 1.0)),
        float(result.get("moderation_confidence", 1.0))
    )
    if min_conf >= threshold:
        return False

    key = raw_text.lower()

    verified_df = _read_csv_safe(VERIFIED_FILE, VERIFIED_COLUMNS)
    if not verified_df.empty and key in set(verified_df["text"].astype(str).str.strip().str.lower()):
        return False

    queue_df = _read_csv_safe(UNCERTAIN_QUEUE_FILE, QUEUE_COLUMNS)
    if not queue_df.empty and key in set(queue_df["text"].astype(str).str.strip().str.lower()):
        return False

    new_row = pd.DataFrame([{
        "timestamp": _now_str(),
        "text": raw_text,
        "pred_sentiment": result.get("sentiment", ""),
        "sentiment_conf": round(float(result.get("sentiment_confidence", 0.0)), 4),
        "pred_moderation": result.get("moderation", ""),
        "moderation_conf": round(float(result.get("moderation_confidence", 0.0)), 4),
        "status": "pending"
    }])
    queue_df = pd.concat([queue_df, new_row], ignore_index=True)
    queue_df.to_csv(UNCERTAIN_QUEUE_FILE, index=False, encoding="utf-8-sig")
    return True


def load_pending_queue() -> pd.DataFrame:
    df = _read_csv_safe(UNCERTAIN_QUEUE_FILE, QUEUE_COLUMNS)
    if df.empty:
        return df
    return df[df["status"].astype(str).str.lower() == "pending"].reset_index(drop=True)


def _mark_queue_reviewed(text: str) -> None:
    if not UNCERTAIN_QUEUE_FILE.exists():
        return
    queue_df = _read_csv_safe(UNCERTAIN_QUEUE_FILE, QUEUE_COLUMNS)
    if queue_df.empty:
        return
    mask = queue_df["text"].astype(str).str.strip().str.lower() == text.strip().lower()
    if mask.any():
        queue_df.loc[mask, "status"] = "reviewed"
        queue_df.to_csv(UNCERTAIN_QUEUE_FILE, index=False, encoding="utf-8-sig")


def save_verified_feedback(
    text: str,
    sentiment_label: str,
    moderation_label: str,
    domain: str = "feedback_nguoi_dung",
    source: str = "user_correction"
) -> None:
    """Lưu mẫu đã được xác nhận đúng (cập nhật đè nếu trùng câu)."""
    cleaned_input = text.strip()
    if not cleaned_input:
        raise ValueError("Nội dung bình luận không được để trống.")

    sentiment_id = SENTIMENT_TO_ID[sentiment_label]
    moderation_code = MODERATION_TO_CODE[moderation_label]

    df = _read_csv_safe(VERIFIED_FILE, VERIFIED_COLUMNS)
    if not df.empty:
        df = df[df["text"].astype(str).str.strip().str.lower() != cleaned_input.lower()].copy()

    new_row = pd.DataFrame([{
        "text": cleaned_input,
        "sentiment": int(sentiment_id),
        "moderation": moderation_code,
        "domain": domain.strip() or "feedback_nguoi_dung",
        "timestamp": _now_str(),
        "source": source
    }])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(VERIFIED_FILE, index=False, encoding="utf-8-sig")
    _mark_queue_reviewed(cleaned_input)


def load_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def get_feedback_stats() -> dict:
    verified_df = _read_csv_safe(VERIFIED_FILE, VERIFIED_COLUMNS)
    pending_df = load_pending_queue()
    history = load_history()
    latest_version = history[-1]["version"] if history else 0
    return {
        "verified_total": len(verified_df),
        "pending_uncertain": len(pending_df),
        "latest_version": latest_version,
        "history_count": len(history)
    }