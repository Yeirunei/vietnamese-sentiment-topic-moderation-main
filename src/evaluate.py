
from pathlib import Path

import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. KHAI BÁO ĐƯỜNG DẪN
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"


# ==========================================
# 2. ĐỌC DỮ LIỆU TEST
# ==========================================

test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

required_columns = ["cleaned_text", "sentiment", "topic"]

for col in required_columns:
    if col not in test_df.columns:
        raise ValueError(f"Thiếu cột dữ liệu: {col}")

test_df = test_df.dropna(subset=required_columns)

X_test = test_df["cleaned_text"].astype(str)

print("Đã tải dữ liệu test!")
print("Số lượng mẫu:", len(test_df))


# ==========================================
# 3. HÀM ĐÁNH GIÁ MÔ HÌNH
# ==========================================

def evaluate_model(model, X, y, model_name):

    print(f"\n========== {model_name} ==========")

    y_pred = model.predict(X)

    accuracy = accuracy_score(y, y_pred)

    print("Accuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(
        y,
        y_pred,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y, y_pred))


# ==========================================
# 4. ĐÁNH GIÁ SENTIMENT MODEL
# ==========================================

sentiment_path = MODELS_DIR / "sentiment_model.pkl"

if not sentiment_path.exists():
    raise FileNotFoundError(
        "Chưa tìm thấy sentiment_model.pkl. "
        "Hãy chạy train_baseline.py trước."
    )

sentiment_model = joblib.load(sentiment_path)

evaluate_model(
    sentiment_model,
    X_test,
    test_df["sentiment"],
    "SENTIMENT ANALYSIS"
)


# ==========================================
# 5. ĐÁNH GIÁ TOPIC MODEL
# ==========================================

topic_path = MODELS_DIR / "topic_model.pkl"

if not topic_path.exists():
    raise FileNotFoundError(
        "Chưa tìm thấy topic_model.pkl. "
        "Hãy chạy train_baseline.py trước."
    )

topic_model = joblib.load(topic_path)

evaluate_model(
    topic_model,
    X_test,
    test_df["topic"],
    "TOPIC CLASSIFICATION"
)


# ==========================================
# 6. KẾT THÚC
# ==========================================

print("\nHOAN THANH DANH GIA MO HINH!")

