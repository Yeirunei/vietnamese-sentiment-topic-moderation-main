
import pandas as pd
import sys
from pathlib import Path

# Đưa thư mục src vào đường dẫn import
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess import clean_and_segment

# Xác định thư mục gốc dự án
ROOT_DIR = Path(__file__).resolve().parent.parent

# Đường dẫn dữ liệu
INPUT_FILE = ROOT_DIR / "data" / "raw" / "sample_comments.csv"
OUTPUT_FILE = ROOT_DIR / "data" / "processed" / "sample_cleaned.csv"

def process_dataset():

    print("DANG DOC DU LIEU...")

    # Đọc dữ liệu CSV
    df = pd.read_csv(INPUT_FILE, encoding="utf-8")

    print("So dong ban dau:", len(df))

    # Kiểm tra cột comment
    if "comment" not in df.columns:
        raise ValueError("Khong tim thay cot comment!")

    # Loại bỏ bình luận trống
    df = df.dropna(subset=["comment"]).copy()

    # Làm sạch và tách từ
    df["cleaned_text"] = df["comment"].apply(
        clean_and_segment
    )

    # Loại bỏ kết quả rỗng
    df = df[df["cleaned_text"].str.strip() != ""]

    # Tạo thư mục nếu chưa có
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Xuất dữ liệu
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("HOAN THANH XU LY!")
    print("So dong sau xu ly:", len(df))
    print("File da luu tai:", OUTPUT_FILE)

    print("\nKET QUA MAU:")
    print(df[["comment", "cleaned_text"]].head())

if __name__ == "__main__":
    process_dataset()
