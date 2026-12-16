
import pandas as pd
from pathlib import Path

# Xac dinh thu muc du an
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"

FILES = {
    "Train": RAW_DIR / "uit_vsfc_train.csv",
    "Validation": RAW_DIR / "uit_vsfc_validation.csv",
    "Test": RAW_DIR / "uit_vsfc_test.csv"
}

def inspect_dataset():

    print("=" * 60)
    print("BAO CAO KIEM TRA DU LIEU UIT-VSFC")
    print("=" * 60)

    total_rows = 0

    for split_name, file_path in FILES.items():

        print(f"\n{'=' * 20} {split_name} {'=' * 20}")

        if not file_path.exists():
            print("KHONG TIM THAY FILE:", file_path)
            continue

        df = pd.read_csv(file_path)

        total_rows += len(df)

        print("\n1. Kich thuoc du lieu:")
        print("So dong:", len(df))
        print("So cot:", len(df.columns))

        print("\n2. Ten cac cot:")
        print(df.columns.tolist())

        print("\n3. Kieu du lieu:")
        print(df.dtypes)

        print("\n4. Du lieu thieu:")
        print(df.isnull().sum())

        print("\n5. So dong trung lap:")
        print(df.duplicated().sum())

        print("\n6. Ba dong du lieu dau tien:")
        print(df.head(3).to_string(index=False))

        print("\n7. Thong ke cac cot co it nhan:")
        for column in df.columns:
            if df[column].nunique() <= 20:
                print(f"\nCot: {column}")
                print(df[column].value_counts(dropna=False))

    print("\n" + "=" * 60)
    print("TONG SO DONG CUA CAC TAP:", total_rows)
    print("HOAN THANH KIEM TRA DU LIEU")
    print("=" * 60)


if __name__ == "__main__":
    inspect_dataset()
