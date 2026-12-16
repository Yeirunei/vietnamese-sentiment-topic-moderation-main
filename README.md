\# System for Sentiment Analysis, Topic Analysis, and Comment Moderation for the Vietnamese Language



Hệ thống xử lý ngôn ngữ tự nhiên tiếng Việt thực hiện đồng thời 3 tác vụ trên bình luận đầu vào:

1\. \*\*Phân tích cảm xúc (Sentiment Analysis):\*\* Tiêu cực, Trung tính, Tích cực (huấn luyện trên bộ dữ liệu UIT-VSFC).

2\. \*\*Phân loại chủ đề (Topic Classification):\*\* Giảng viên, Chương trình đào tạo, Cơ sở vật chất, Khác (huấn luyện trên UIT-VSFC).

3\. \*\*Kiểm duyệt nội dung (Comment Moderation):\*\* An toàn (Clean), Xúc phạm (Offensive), Ngôn từ thù ghét (Hate Speech) (huấn luyện trên VN-HSD).



\## Cấu trúc thư mục

\- `data/raw/` \& `data/processed/`: Dữ liệu gốc và dữ liệu đã làm sạch, tách từ.

\- `models/`: Lưu trữ các mô hình đã huấn luyện (`sentiment\_model.pkl`, `topic\_model.pkl`, `moderation\_model.pkl`).

\- `notebooks/`: Phân tích khám phá dữ liệu (EDA) và thử nghiệm huấn luyện PhoBERT.

\- `src/`: Mã nguồn tải dữ liệu, tiền xử lý (`preprocess.py`), huấn luyện (`train\_baseline.py`, `train\_moderation.py`), đánh giá (`evaluate.py`) và suy luận (`predict.py`).

\- `app.py`: Giao diện web tương tác xây dựng bằng Streamlit.



\## Hướng dẫn chạy dự án

```bash

\# 1. Kích hoạt môi trường ảo (Windows)

.\\venv\\Scripts\\activate



\# 2. Huấn luyện mô hình Baseline (Sentiment \& Topic) và Moderation

python src/train\_baseline.py

python src/train\_moderation.py



\# 3. Đánh giá mô hình trên tập test

python src/evaluate.py



\# 4. Khởi chạy giao diện Web Demo

streamlit run app.py

