
import pandas as pd
from pathlib import Path
import sys

# Cho phép import preprocess.py trong thư mục src
sys.path.append(str(Path(__file__).resolve().parent))

from preprocess import clean_and_segment

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "train": "uit_vsfc_train.csv",
    "validation": "uit_vsfc_validation.csv",
    "test": "uit_vsfc_test.csv"
}

for split, filename in files.items():
    print(f"\nDang xu ly {split}...")

    df = pd.read_csv(RAW_DIR / filename)

    # Kiểm tra các cột cần thiết
    required_columns = ["sentence", "sentiment", "topic"]

    if not all(col in df.columns for col in required_columns):
        raise ValueError(f"Thieu cot trong file {filename}: {df.columns.tolist()}")

    # Loại bỏ dòng thiếu nội dung hoặc nhãn
    df = df.dropna(subset=required_columns).copy()

    # Tiền xử lý văn bản
    df["cleaned_text"] = df["sentence"].astype(str).apply(clean_and_segment)

    # Giữ lại nội dung gốc và nhãn
    result = df[["sentence", "cleaned_text", "sentiment", "topic"]]

    output_path = PROCESSED_DIR / f"{split}.csv"
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Da luu: {output_path}")
    print(f"So dong: {len(result)}")

print("\nHOAN THANH TIEN XU LY DU LIEU!")
