from pathlib import Path
import sys
import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import clean_and_segment

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=60000,
                min_df=1,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])


def load_toxic_samples() -> pd.DataFrame:
    """Lấy các mẫu xúc phạm / chửi bới từ VN-HSD làm nhãn Tiêu cực (0)."""
    dataset = load_dataset("visolex/VN-HSD")
    df = dataset["train"].to_pandas()

    text_col = next(c for c in ["free_text", "text", "sentence", "comment"] if c in df.columns)
    label_col = next(c for c in ["label", "label_id"] if c in df.columns)

    # Giữ lại các câu vi phạm (label != 0: OFFENSIVE và HATE)
    toxic_df = df[df[label_col] != 0].dropna(subset=[text_col]).copy()
    toxic_df["cleaned_text"] = toxic_df[text_col].astype(str).apply(clean_and_segment)
    toxic_df = toxic_df[toxic_df["cleaned_text"].str.strip() != ""]
    toxic_df["custom_sentiment"] = 0  # 0 = Tiêu cực (xúc phạm, chửi bới)
    return toxic_df[["cleaned_text", "custom_sentiment"]]


# 1. Đọc dữ liệu UIT-VSFC đã xử lý
train_df = pd.read_csv(PROCESSED_DIR / "train.csv").dropna(subset=["cleaned_text", "sentiment", "topic"])
val_df = pd.read_csv(PROCESSED_DIR / "validation.csv").dropna(subset=["cleaned_text", "sentiment", "topic"])

# 2. Ánh xạ lại nhãn Sentiment cho UIT-VSFC:
# - Nhãn 0 (góp ý/chê bình thường) & Nhãn 1 (bình thường) -> 1 (Trung tính)
# - Nhãn 2 (khen ngợi) -> 2 (Tích cực)
def remap_vsfc_sentiment(val):
    return 2 if int(val) == 2 else 1

vsfc_sent_train = train_df[["cleaned_text"]].copy()
vsfc_sent_train["custom_sentiment"] = train_df["sentiment"].apply(remap_vsfc_sentiment)

vsfc_sent_val = val_df[["cleaned_text"]].copy()
vsfc_sent_val["custom_sentiment"] = val_df["sentiment"].apply(remap_vsfc_sentiment)

# 3. Gộp thêm dữ liệu xúc phạm / chửi bới vào tập huấn luyện Sentiment
print("Đang tải dữ liệu xúc phạm/chửi bới từ VN-HSD...")
toxic_train = load_toxic_samples()
combined_sent_train = pd.concat([vsfc_sent_train, toxic_train], ignore_index=True)

print("\nPhân bố nhãn Sentiment mới (0: Tiêu cực/Xúc phạm, 1: Trung tính/Nhận xét, 2: Tích cực):")
print(combined_sent_train["custom_sentiment"].value_counts())

# 4. Huấn luyện Sentiment Model mới
print("\n========== HUẤN LUYỆN SENTIMENT MODEL MỚI ==========")
sentiment_model = build_model()
sentiment_model.fit(combined_sent_train["cleaned_text"].astype(str), combined_sent_train["custom_sentiment"])

val_pred = sentiment_model.predict(vsfc_sent_val["cleaned_text"].astype(str))
print("Validation Accuracy (trên tập nhận xét):", accuracy_score(vsfc_sent_val["custom_sentiment"], val_pred))
print(classification_report(vsfc_sent_val["custom_sentiment"], val_pred, zero_division=0))

joblib.dump(sentiment_model, MODELS_DIR / "sentiment_model.pkl")
print("Đã lưu sentiment_model.pkl mới!")

# 5. Huấn luyện lại Topic Model (giữ nguyên)
print("\n========== HUẤN LUYỆN TOPIC MODEL ==========")
topic_model = build_model()
topic_model.fit(train_df["cleaned_text"].astype(str), train_df["topic"])
joblib.dump(topic_model, MODELS_DIR / "topic_model.pkl")
print("Đã lưu topic_model.pkl!")