
from datasets import load_dataset

print("Dang tai bo du lieu Moderation...")

dataset = load_dataset("visolex/VN-HSD")

print("\n===== THONG TIN DATASET =====")
print(dataset)

for split_name, data in dataset.items():

    print("\n===== ", split_name, " =====")

    print("So luong:", len(data))
    print("Cac cot:", data.column_names)

    print("\nMau du lieu:")
    print(data[0])

    if "label" in data.column_names:
        print("\nPhan bo nhan:")
        print(data.to_pandas()["label"].value_counts())

print("\nDA KIEM TRA XONG DATASET!")

print("\n===== THONG TIN CAC NHAN =====")

features = dataset["train"].features

print(features)
print("\nMapping nhan:")
print(features["label"].names)