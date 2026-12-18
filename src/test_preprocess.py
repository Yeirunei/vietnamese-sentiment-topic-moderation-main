"""Test tối thiểu cho preprocess 2 nhánh (contract Ngày 1 trong PDF).

Chạy: python src/test_preprocess.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess import clean_and_segment, clean_for_visobert


def main() -> None:
    # 1. Câu rỗng trả chuỗi rỗng ở cả hai nhánh
    assert clean_and_segment("") == ""
    assert clean_and_segment("   ") == ""
    assert clean_for_visobert("") == ""

    # 2. Teencode được thay đúng từ điển ở nhánh PhoBERT
    assert "không" in clean_and_segment("Món này ko ngon")

    # 3. Đầu ra nhánh PhoBERT có từ ghép nối bằng dấu gạch dưới
    assert "giảng_viên" in clean_and_segment("Giảng viên dạy rất hay")

    # 4. Emoji còn nguyên ở đầu ra nhánh ViSoBERT, không bị tách từ
    out_b = clean_for_visobert("Hay quá 😍😍 giảng viên dạy hay")
    assert "😍" in out_b
    assert "giảng_viên" not in out_b

    # Mẫu in thử (giữ lại từ script cũ để xem trực quan)
    for comment in [
        "Sản phẩm này RẤT TỐT!!!",
        "Món này ko ngon",
        "Giảng viên dạy rất hay",
        "SP ok, giao hàng nhanh",
    ]:
        print("Gốc:", comment)
        print("Sau xử lý:", clean_and_segment(comment))
        print("-" * 40)

    print("PASS: 4/4 test preprocess theo contract Ngày 1")


if __name__ == "__main__":
    main()
