from pathlib import Path
import sys
import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import clean_and_segment

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def detect_columns(df: pd.DataFrame):
    text_candidates = ["free_text", "text", "sentence", "comment"]
    label_candidates = ["label", "label_id"]

    text_col = next((c for c in text_candidates if c in df.columns), None)
    label_col = next((c for c in label_candidates if c in df.columns), None)

    if not text_col or not label_col:
        raise ValueError(f"Không xác định được cột văn bản/nhãn từ: {df.columns.tolist()}")
    return text_col, label_col


def main():
    print("Đang tải bộ dữ liệu kiểm duyệt visolex/VN-HSD...")
    dataset = load_dataset("visolex/VN-HSD")

    train_df = dataset["train"].to_pandas()
    text_col, label_col = detect_columns(train_df)

    label_names = ["CLEAN", "OFFENSIVE", "HATE"]
    if hasattr(dataset["train"].features.get(label_col), "names"):
        label_names = dataset["train"].features[label_col].names

    if "test" in dataset:
        test_df = dataset["test"].to_pandas()
    else:
        train_df, test_df = train_test_split(
            train_df, test_size=0.2, random_state=42, stratify=train_df[label_col]
        )

    print("Đang tiền xử lý và tách từ văn bản...")
    train_df = train_df.dropna(subset=[text_col, label_col]).copy()
    test_df = test_df.dropna(subset=[text_col, label_col]).copy()

    train_df["cleaned_text"] = train_df[text_col].astype(str).apply(clean_and_segment)
    test_df["cleaned_text"] = test_df[text_col].astype(str).apply(clean_and_segment)

    train_df = train_df[train_df["cleaned_text"].str.strip() != ""]
    test_df = test_df[test_df["cleaned_text"].str.strip() != ""]

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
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

    print("Đang huấn luyện Moderation Model...")
    model.fit(train_df["cleaned_text"], train_df[label_col])

    y_pred = model.predict(test_df["cleaned_text"])
    print("\n========== MODERATION MODEL ==========")
    print("Accuracy:", accuracy_score(test_df[label_col], y_pred))
    print(classification_report(test_df[label_col], y_pred, target_names=label_names, zero_division=0))

    artifact = {
        "model": model,
        "label_names": label_names
    }
    output_path = MODELS_DIR / "moderation_model.pkl"
    joblib.dump(artifact, output_path)
    print(f"Đã lưu mô hình kiểm duyệt tại: {output_path}")


if __name__ == "__main__":
    main()