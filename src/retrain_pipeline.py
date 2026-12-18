from pathlib import Path
from datetime import datetime
import argparse
import json
import shutil
import sys

import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.append(str(Path(__file__).resolve().parent))
from preprocess import clean_and_segment

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
EXTERNAL_DIR = ROOT_DIR / "data" / "external"
EVAL_DIR = ROOT_DIR / "data" / "eval"
MODELS_DIR = ROOT_DIR / "models"
ARCHIVE_DIR = MODELS_DIR / "archive"

for folder in (PROCESSED_DIR, EXTERNAL_DIR, EVAL_DIR, MODELS_DIR, ARCHIVE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

VNHSD_CACHE = PROCESSED_DIR / "vnhsd_cache.csv"
VNHSD_META = PROCESSED_DIR / "vnhsd_meta.json"
SENTIMENT_BENCHMARK = EVAL_DIR / "sentiment_benchmark.csv"
VERIFIED_FILE = EXTERNAL_DIR / "verified_feedback.csv"
SENTIMENT_PATH = MODELS_DIR / "sentiment_model.pkl"
MODERATION_PATH = MODELS_DIR / "moderation_model.pkl"
HISTORY_FILE = MODELS_DIR / "model_history.json"


def build_model() -> Pipeline:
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


def load_or_cache_vnhsd() -> tuple[pd.DataFrame, list[str]]:
    """Tải và cache VN-HSD sau khi tiền xử lý để các lần tự học sau chạy nhanh."""
    if VNHSD_CACHE.exists() and VNHSD_META.exists():
        df = pd.read_csv(VNHSD_CACHE, encoding="utf-8-sig")
        df = df.dropna(subset=["cleaned_text", "label", "split"]).copy()
        df["cleaned_text"] = df["cleaned_text"].astype(str)
        df["label"] = df["label"].astype(int)
        with open(VNHSD_META, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return df, meta["label_names"]

    print("Lần đầu chạy: đang tải và tiền xử lý visolex/VN-HSD để tạo cache...")
    dataset = load_dataset("visolex/VN-HSD")
    train_raw = dataset["train"].to_pandas()
    text_col = next(c for c in ["free_text", "text", "sentence", "comment"] if c in train_raw.columns)
    label_col = next(c for c in ["label", "label_id"] if c in train_raw.columns)

    label_names = ["CLEAN", "OFFENSIVE", "HATE"]
    if hasattr(dataset["train"].features.get(label_col), "names"):
        label_names = list(dataset["train"].features[label_col].names)

    if "test" in dataset:
        test_raw = dataset["test"].to_pandas()
    else:
        train_raw, test_raw = train_test_split(
            train_raw, test_size=0.2, random_state=42, stratify=train_raw[label_col]
        )

    parts = []
    for split_name, part in (("train", train_raw), ("test", test_raw)):
        sub = part.dropna(subset=[text_col, label_col]).copy()
        sub["cleaned_text"] = sub[text_col].astype(str).apply(clean_and_segment)
        sub = sub[sub["cleaned_text"].str.strip() != ""]
        sub["label"] = sub[label_col].astype(int)
        sub["split"] = split_name
        parts.append(sub[["cleaned_text", "label", "split"]])

    cached = pd.concat(parts, ignore_index=True)
    cached.to_csv(VNHSD_CACHE, index=False, encoding="utf-8-sig")
    with open(VNHSD_META, "w", encoding="utf-8") as f:
        json.dump({"label_names": label_names}, f, ensure_ascii=False, indent=2)
    return cached, label_names


def load_vsfc_sentiment() -> pd.DataFrame:
    train_path = PROCESSED_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {train_path}. Hãy chạy prepare_dataset.py trước.")
    df = pd.read_csv(train_path, encoding="utf-8-sig").dropna(subset=["cleaned_text", "sentiment"])
    return pd.DataFrame({
        "cleaned_text": df["cleaned_text"].astype(str),
        # Giữ nguyên nhãn gốc 0=Tiêu cực, 1=Trung tính, 2=Tích cực (không gộp lớp)
        "sentiment": df["sentiment"].astype(int),
        "domain": "hoc_tap_vsfc"
    })


def load_other_external_sentiment() -> pd.DataFrame:
    """Đọc các CSV đa mảng khác trong data/external/ (trừ verified_feedback.csv)."""
    frames = []
    for path in sorted(EXTERNAL_DIR.glob("*.csv")):
        if path.name == VERIFIED_FILE.name:
            continue
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            continue
        if not {"text", "sentiment"}.issubset(df.columns):
            continue
        df = df.dropna(subset=["text", "sentiment"]).copy()
        df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce")
        df = df[df["sentiment"].isin([0, 1, 2])].copy()
        df["sentiment"] = df["sentiment"].astype(int)
        df["cleaned_text"] = df["text"].astype(str).apply(clean_and_segment)
        df = df[df["cleaned_text"].str.strip() != ""]
        df["domain"] = path.stem
        frames.append(df[["cleaned_text", "sentiment", "domain"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["cleaned_text", "sentiment", "domain"])


def load_verified_feedback() -> pd.DataFrame:
    if not VERIFIED_FILE.exists():
        return pd.DataFrame(columns=["cleaned_text", "sentiment", "moderation"])
    df = pd.read_csv(VERIFIED_FILE, encoding="utf-8-sig")
    if df.empty or "text" not in df.columns:
        return pd.DataFrame(columns=["cleaned_text", "sentiment", "moderation"])
    df = df.dropna(subset=["text"]).copy()
    df["cleaned_text"] = df["text"].astype(str).apply(clean_and_segment)
    df = df[df["cleaned_text"].str.strip() != ""]
    df["sentiment"] = pd.to_numeric(df.get("sentiment"), errors="coerce")
    df["moderation"] = df.get("moderation", "").astype(str).str.strip().str.upper()
    return df[["cleaned_text", "sentiment", "moderation"]]


def get_or_create_sentiment_benchmark(base_pool: pd.DataFrame) -> pd.DataFrame:
    """Tạo tập kiểm thử cố định một lần duy nhất để so sánh công bằng qua các đời model."""
    if SENTIMENT_BENCHMARK.exists():
        bench = pd.read_csv(SENTIMENT_BENCHMARK, encoding="utf-8-sig").dropna(subset=["cleaned_text", "sentiment"])
        bench["cleaned_text"] = bench["cleaned_text"].astype(str)
        bench["sentiment"] = bench["sentiment"].astype(int)
        return bench

    _, bench = train_test_split(
        base_pool, test_size=0.15, random_state=42, stratify=base_pool["sentiment"]
    )
    bench = bench.reset_index(drop=True)
    bench.to_csv(SENTIMENT_BENCHMARK, index=False, encoding="utf-8-sig")
    print(f"Đã tạo tập benchmark cố định ({len(bench)} mẫu): {SENTIMENT_BENCHMARK}")
    return bench


def load_history() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def backup_file(path: Path, prefix: str, version_num: int) -> None:
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = ARCHIVE_DIR / f"{prefix}_v{version_num}_{stamp}.pkl"
        shutil.copy2(path, dest)
        print(f"Đã sao lưu bản cũ -> {dest.name}")


def evaluate_metrics(model, X: pd.Series, y: pd.Series) -> tuple[float, float]:
    preds = model.predict(X)
    acc = float(accuracy_score(y, preds))
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    return round(acc, 4), round(macro_f1, 4)


def main():
    parser = argparse.ArgumentParser(description="Vòng lặp tự học & kiểm duyệt Champion/Challenger")
    parser.add_argument("--weight", type=int, default=3, help="Hệ số nhân trọng lượng mẫu phản hồi đã xác nhận")
    parser.add_argument("--force", action="store_true", help="Bắt buộc cập nhật kể cả khi điểm F1 giảm nhẹ")
    args = parser.parse_args()

    weight = max(1, min(10, args.weight))
    history = load_history()
    next_version = (history[-1]["version"] + 1) if history else 1
    prev_version = next_version - 1

    vnhsd_df, label_names = load_or_cache_vnhsd()
    vnhsd_train = vnhsd_df[vnhsd_df["split"] == "train"].copy()
    vnhsd_test = vnhsd_df[vnhsd_df["split"] == "test"].copy()
    feedback_df = load_verified_feedback()

    print(f"=== BẮT ĐẦU CHU KỲ TỰ HỌC v{next_version} ===")
    print(f"Số mẫu phản hồi đã xác nhận (verified_feedback.csv): {len(feedback_df)} (weight={weight})")

    # -------------------------------------------------
    # 1. CẬP NHẬT SENTIMENT MODEL (Champion/Challenger)
    # -------------------------------------------------
    vsfc_sent = load_vsfc_sentiment()
    other_ext = load_other_external_sentiment()

    clean_pool = vnhsd_train[vnhsd_train["label"] == 0]
    clean_sample = clean_pool.sample(n=min(8000, len(clean_pool)), random_state=42).copy()
    toxic_sample = vnhsd_train[vnhsd_train["label"] != 0].copy()
    clean_sample["sentiment"] = 1
    toxic_sample["sentiment"] = 0

    base_sent = pd.concat([
        vsfc_sent[["cleaned_text", "sentiment", "domain"]],
        clean_sample[["cleaned_text", "sentiment"]].assign(domain="mxh_vnhsd"),
        toxic_sample[["cleaned_text", "sentiment"]].assign(domain="mxh_vnhsd"),
    ], ignore_index=True).drop_duplicates(subset=["cleaned_text", "sentiment"]).reset_index(drop=True)

    bench_sent = get_or_create_sentiment_benchmark(base_sent)
    bench_texts = set(bench_sent["cleaned_text"].astype(str).str.strip())

    # Loại bỏ tuyệt đối các câu nằm trong benchmark khỏi tập huấn luyện
    train_sent = base_sent[~base_sent["cleaned_text"].astype(str).str.strip().isin(bench_texts)][["cleaned_text", "sentiment"]].copy()

    if not other_ext.empty:
        ext_filtered = other_ext[~other_ext["cleaned_text"].astype(str).str.strip().isin(bench_texts)]
        train_sent = pd.concat([train_sent, ext_filtered[["cleaned_text", "sentiment"]]], ignore_index=True)

    fb_sent = feedback_df[feedback_df["sentiment"].isin([0, 1, 2])].copy()
    fb_sent["sentiment"] = fb_sent["sentiment"].astype(int)
    fb_sent_filtered = fb_sent[~fb_sent["cleaned_text"].astype(str).str.strip().isin(bench_texts)]
    if not fb_sent_filtered.empty:
        repeated_fb = pd.concat([fb_sent_filtered[["cleaned_text", "sentiment"]]] * weight, ignore_index=True)
        train_sent = pd.concat([train_sent, repeated_fb], ignore_index=True)

    champ_sent_acc, champ_sent_f1 = 0.0, -1.0
    if SENTIMENT_PATH.exists():
        try:
            champ_sent = joblib.load(SENTIMENT_PATH)
            champ_sent_acc, champ_sent_f1 = evaluate_metrics(champ_sent, bench_sent["cleaned_text"], bench_sent["sentiment"])
        except Exception as exc:
            print(f"Không đánh giá được Champion Sentiment cũ: {exc}")

    print("\nĐang huấn luyện Challenger Sentiment...")
    chall_sent = build_model()
    chall_sent.fit(train_sent["cleaned_text"].astype(str), train_sent["sentiment"])
    chall_sent_acc, chall_sent_f1 = evaluate_metrics(chall_sent, bench_sent["cleaned_text"], bench_sent["sentiment"])

    sent_promote = bool(args.force or (chall_sent_f1 >= champ_sent_f1))
    print(f"Sentiment | Champion F1: {champ_sent_f1} -> Challenger F1: {chall_sent_f1} (Acc: {chall_sent_acc})")
    if sent_promote:
        backup_file(SENTIMENT_PATH, "sentiment", prev_version)
        joblib.dump(chall_sent, SENTIMENT_PATH)
        print("-> ĐÃ NÂNG CẤP models/sentiment_model.pkl!")
    else:
        print("-> GIỮ NGUYÊN Sentiment cũ (Challenger chưa vượt Champion).")

    # --------------------------------------------------
    # 2. CẬP NHẬT MODERATION MODEL (Champion/Challenger)
    # --------------------------------------------------
    name_to_id = {str(name).upper(): idx for idx, name in enumerate(label_names)}
    train_mod = vnhsd_train[["cleaned_text", "label"]].copy()

    if not feedback_df.empty:
        fb_mod_rows = []
        for _, row in feedback_df.iterrows():
            code = str(row["moderation"]).strip().upper()
            if code in name_to_id:
                fb_mod_rows.append({"cleaned_text": row["cleaned_text"], "label": int(name_to_id[code])})
            elif code:
                print(f"Bỏ qua nhãn moderation không khớp VN-HSD: {code}")
        if fb_mod_rows:
            fb_mod_df = pd.DataFrame(fb_mod_rows)
            train_mod = pd.concat([train_mod] + [fb_mod_df] * weight, ignore_index=True)

    champ_mod_acc, champ_mod_f1 = 0.0, -1.0
    if MODERATION_PATH.exists():
        try:
            art = joblib.load(MODERATION_PATH)
            champ_mod = art["model"] if isinstance(art, dict) else art
            champ_mod_acc, champ_mod_f1 = evaluate_metrics(champ_mod, vnhsd_test["cleaned_text"], vnhsd_test["label"])
        except Exception as exc:
            print(f"Không đánh giá được Champion Moderation cũ: {exc}")

    print("\nĐang huấn luyện Challenger Moderation...")
    chall_mod = build_model()
    chall_mod.fit(train_mod["cleaned_text"].astype(str), train_mod["label"])
    chall_mod_acc, chall_mod_f1 = evaluate_metrics(chall_mod, vnhsd_test["cleaned_text"], vnhsd_test["label"])

    mod_promote = bool(args.force or (chall_mod_f1 >= champ_mod_f1))
    print(f"Moderation | Champion F1: {champ_mod_f1} -> Challenger F1: {chall_mod_f1} (Acc: {chall_mod_acc})")
    if mod_promote:
        backup_file(MODERATION_PATH, "moderation", prev_version)
        joblib.dump({"model": chall_mod, "label_names": label_names}, MODERATION_PATH)
        print("-> ĐÃ NÂNG CẤP models/moderation_model.pkl!")
    else:
        print("-> GIỮ NGUYÊN Moderation cũ (Challenger chưa vượt Champion).")

    # --------------------------------------------------
    # 3. GHI LỊCH SỬ TỰ HỌC
    # --------------------------------------------------
    record = {
        "version": int(next_version),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feedback_rows": int(len(feedback_df)),
        "feedback_weight": int(weight),
        "forced": bool(args.force),
        "sentiment": {
            "champion_f1": float(champ_sent_f1),
            "challenger_f1": float(chall_sent_f1),
            "challenger_acc": float(chall_sent_acc),
            "promoted": bool(sent_promote)
        },
        "moderation": {
            "champion_f1": float(champ_mod_f1),
            "challenger_f1": float(chall_mod_f1),
            "challenger_acc": float(chall_mod_acc),
            "promoted": bool(mod_promote)
        }
    }
    history.append(record)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"\nHOÀN TẤT CHU KỲ TỰ HỌC v{next_version}! Lịch sử đã lưu tại {HISTORY_FILE}")


if __name__ == "__main__":
    main()