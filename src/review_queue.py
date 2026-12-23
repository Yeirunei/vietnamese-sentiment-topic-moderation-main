import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from self_learning import (
    load_pending_queue,
    save_verified_feedback,
    get_feedback_stats,
    SENTIMENT_OPTIONS,
    MODERATION_OPTIONS,
)


def choose_option(prompt: str, options: list[str], default_label: str) -> Optional[str]:
    default_idx = options.index(default_label) if default_label in options else None
    print(prompt)
    for i, opt in enumerate(options):
        mark = " (mặc định - máy đoán)" if i == default_idx else ""
        print(f"  {i}: {opt}{mark}")

    while True:
        raw = input("Chọn số (Enter = giữ mặc định, s = bỏ qua, q = thoát): ").strip().lower()
        if raw == "q":
            return "QUIT"
        if raw == "s":
            return None
        if raw == "" and default_idx is not None:
            return options[default_idx]
        if raw.isdigit() and 0 <= int(raw) < len(options):
            return options[int(raw)]
        print("Lựa chọn không hợp lệ, hãy nhập 0, 1, 2 (hoặc Enter/s/q).")


def main() -> None:
    pending = load_pending_queue()
    if pending.empty:
        print("Hàng đợi đang trống (không có câu nào status='pending').")
        return

    print(f"Có {len(pending)} câu đang chờ duyệt trong data/feedback/uncertain_queue.csv\n")

    for i, row in pending.iterrows():
        text = str(row["text"])
        pred_s = str(row["pred_sentiment"])
        pred_m = str(row["pred_moderation"])

        print("=" * 60)
        print(f"[{i + 1}/{len(pending)}] {text}")
        print(
            f"Máy đoán -> Cảm xúc: {pred_s} ({row['sentiment_conf']}) | "
            f"Kiểm duyệt: {pred_m} ({row['moderation_conf']})"
        )

        sent_label = choose_option("\n1. Nhãn CẢM XÚC đúng là:", SENTIMENT_OPTIONS, pred_s)
        if sent_label == "QUIT":
            break
        if sent_label is None:
            print("-> Đã bỏ qua câu này (giữ nguyên pending).")
            continue

        mod_label = choose_option("\n2. Nhãn KIỂM DUYỆT đúng là:", MODERATION_OPTIONS, pred_m)
        if mod_label == "QUIT":
            break
        if mod_label is None:
            print("-> Đã bỏ qua câu này (giữ nguyên pending).")
            continue

        save_verified_feedback(
            text=text,
            sentiment_label=sent_label,
            moderation_label=mod_label,
            domain="feedback_nguoi_dung",
            source="queue_review",
        )
        print(f"-> Đã lưu [{sent_label} | {mod_label}] và chuyển status sang 'reviewed'!")

    stats = get_feedback_stats()
    print("\n" + "=" * 60)
    print(f"Thống kê: Đã xác nhận={stats['verified_total']} | Còn chờ duyệt={stats['pending_uncertain']}")


if __name__ == "__main__":
    main()