from pathlib import Path
import sys
import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import clean_and_segment

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
EXTERNAL_DIR = ROOT_DIR / "data" / "external"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)


def build_model():
    """Kết hợp TF-IDF theo từ và theo cụm ký tự để xử lý tốt lỗi chính tả/teencode."""
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=60000,
                min_df=1,
                sublinear_tf=True
            )
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=60000,
                min_df=3,
                sublinear_tf=True
            )
        )
    ])
    return Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])


def load_vsfc_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv").dropna(subset=["cleaned_text", "sentiment", "topic"])
    val_df = pd.read_csv(PROCESSED_DIR / "validation.csv").dropna(subset=["cleaned_text", "sentiment", "topic"])

    sent_df = pd.DataFrame({
        "cleaned_text": train_df["cleaned_text"].astype(str),
        # Giữ nguyên nhãn gốc 0=Tiêu cực, 1=Trung tính, 2=Tích cực (không gộp lớp)
        "sentiment": train_df["sentiment"].astype(int),
        "domain": "hoc_tap_vsfc"
    })
    return sent_df, train_df


def load_vnhsd_data(max_clean_samples: int = 8000) -> pd.DataFrame:
    print("Đang tải dữ liệu mạng xã hội visolex/VN-HSD...")
    dataset = load_dataset("visolex/VN-HSD")
    df = dataset["train"].to_pandas()

    text_col = next(c for c in ["free_text", "text", "sentence", "comment"] if c in df.columns)
    label_col = next(c for c in ["label", "label_id"] if c in df.columns)
    df = df.dropna(subset=[text_col, label_col]).copy()

    clean_pool = df[df[label_col] == 0]
    clean_df = clean_pool.sample(n=min(max_clean_samples, len(clean_pool)), random_state=42).copy()
    toxic_df = df[df[label_col] != 0].copy()

    clean_df["sentiment"] = 1  # Trung tính
    toxic_df["sentiment"] = 0  # Tiêu cực (xúc phạm/chửi bới)

    merged = pd.concat([clean_df, toxic_df], ignore_index=True)
    merged["cleaned_text"] = merged[text_col].astype(str).apply(clean_and_segment)
    merged = merged[merged["cleaned_text"].str.strip() != ""]
    merged["domain"] = "mxh_vnhsd"
    return merged[["cleaned_text", "sentiment", "domain"]]


def load_external_csvs() -> pd.DataFrame:
    """Tự động nạp tất cả file CSV trong data/external/ có cột text và sentiment."""
    frames = []
    for csv_path in sorted(EXTERNAL_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
        except Exception as exc:
            print(f"Bỏ qua {csv_path.name} (lỗi đọc file: {exc})")
            continue

        if not {"text", "sentiment"}.issubset(df.columns):
            print(f"Bỏ qua {csv_path.name}: cần có cột 'text' và 'sentiment'.")
            continue

        df = df.dropna(subset=["text", "sentiment"]).copy()
        df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce")
        df = df[df["sentiment"].isin([0, 1, 2])].copy()
        df["sentiment"] = df["sentiment"].astype(int)
        df["cleaned_text"] = df["text"].astype(str).apply(clean_and_segment)
        df = df[df["cleaned_text"].str.strip() != ""]
        df["domain"] = df["domain"].fillna(csv_path.stem) if "domain" in df.columns else csv_path.stem

        print(f"Đã nạp {len(df)} dòng từ {csv_path.name}")
        frames.append(df[["cleaned_text", "sentiment", "domain"]])

    if not frames:
        return pd.DataFrame(columns=["cleaned_text", "sentiment", "domain"])
    return pd.concat(frames, ignore_index=True)


def main():
    vsfc_sent, vsfc_full = load_vsfc_data()
    vnhsd_sent = load_vnhsd_data()
    external_sent = load_external_csvs()

    all_sent = pd.concat([vsfc_sent, vnhsd_sent, external_sent], ignore_index=True)
    all_sent = all_sent.drop_duplicates(subset=["cleaned_text", "sentiment"]).reset_index(drop=True)

    print("\n===== THỐNG KÊ DỮ LIỆU ĐA MIỀN =====")
    print("Số mẫu theo nguồn/mảng:")
    print(all_sent["domain"].value_counts())
    print("\nSố mẫu theo nhãn (0: Tiêu cực/Xúc phạm, 1: Trung tính, 2: Tích cực):")
    print(all_sent["sentiment"].value_counts())

    # Chia tập train/val có phân tầng để đánh giá công bằng cả 3 nhãn
    X_train, X_val, y_train, y_val = train_test_split(
        all_sent["cleaned_text"].astype(str),
        all_sent["sentiment"],
        test_size=0.15,
        random_state=42,
        stratify=all_sent["sentiment"]
    )

    print("\n========== HUẤN LUYỆN SENTIMENT MODEL ĐA MIỀN ==========")
    sentiment_model = build_model()
    sentiment_model.fit(X_train, y_train)

    y_pred = sentiment_model.predict(X_val)
    print("Multi-domain Validation Accuracy:", round(accuracy_score(y_val, y_pred), 4))
    print(classification_report(
        y_val, y_pred,
        target_names=["Tiêu cực (0)", "Trung tính (1)", "Tích cực (2)"],
        zero_division=0
    ))

    joblib.dump(sentiment_model, MODELS_DIR / "sentiment_model.pkl")
    print("Đã lưu models/sentiment_model.pkl")

    # Huấn luyện lại Topic Model (giữ nguyên dữ liệu UIT-VSFC cho tới khi bổ sung topic đa mảng)
    print("\n========== HUẤN LUYỆN TOPIC MODEL ==========")
    topic_model = build_model()
    topic_model.fit(vsfc_full["cleaned_text"].astype(str), vsfc_full["topic"])
    joblib.dump(topic_model, MODELS_DIR / "topic_model.pkl")
    print("Đã lưu models/topic_model.pkl")


if __name__ == "__main__":
    main()