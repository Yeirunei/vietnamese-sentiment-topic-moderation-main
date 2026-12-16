
import sys
sys.path.append("src")

from preprocess import clean_and_segment

comments = [
    "Sản phẩm này RẤT TỐT!!!",
    "Món này ko ngon",
    "Giảng viên dạy rất hay",
    "SP ok, giao hàng nhanh"
]

for comment in comments:
    result = clean_and_segment(comment)

    print("Gốc:", comment)
    print("Sau xử lý:", result)
    print("-" * 40)
