
from datasets import load_dataset
from pathlib import Path

# Xac dinh thu muc goc du an
ROOT_DIR = Path(__file__).resolve().parent.parent

# Thu muc luu du lieu goc
RAW_DIR = ROOT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

print("DANG TAI BO DU LIEU UIT-VSFC...")

# Tai bo du lieu tu Hugging Face
dataset = load_dataset(
    "uitnlp/vietnamese_students_feedback",
    revision="refs/convert/parquet"
)

# Luu tung tapZ du lieu thanh CSV
for split_name in ["train", "validation", "test"]:

    df = dataset[split_name].to_pandas()

    output_file = RAW_DIR / f"uit_vsfc_{split_name}.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nTap:", split_name)
    print("So luong:", len(df))
    print("Cac cot:", list(df.columns))
    print("Da luu:", output_file)

print("\n================================")
print("DA TAI THANH CONG UIT-VSFC!")
print("================================")
