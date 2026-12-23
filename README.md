# Vietnamese Sentiment, Topic & Comment Moderation (Multi-Domain & Self-Learning)

Hệ thống phân tích cảm xúc, phân loại chủ đề và kiểm duyệt bình luận tiếng Việt xây dựng bằng **Python**, **scikit-learn**, **underthesea** và **Streamlit**. Dự án kết hợp dữ liệu học thuật (`UIT-VSFC`), dữ liệu mạng xã hội (`visolex/VN-HSD`), nguồn CSV đa lĩnh vực (`data/external/`) và vòng lặp **tự học có kiểm chứng** (Active Learning + Human-in-the-Loop + Champion/Challenger).

---

## Tính năng chính

- **Phân tích 3 tác vụ đồng thời:** Dự đoán **Cảm xúc (Sentiment)**, **Chủ đề (Topic)** và **Mức độ kiểm duyệt (Moderation)** kèm độ tin cậy và hành động đề xuất.
- **Đồng bộ 2 chiều giữa Kiểm duyệt & Cảm xúc:** Tránh mâu thuẫn kết quả (ví dụ: câu chửi bới nhưng báo tích cực, hoặc câu giao tiếp an toàn nhưng bị gán nhầm tiêu cực).
- **Xử lý tiếng Việt đa mảng:** Tiền xử lý hỗ trợ chuẩn hóa Unicode, chuyển đổi emoji cảm xúc thành từ, rút gọn chữ kéo dài (`"đẹpppp"` → `"đẹp"`), chuẩn hóa teencode/từ viết tắt mua sắm & mạng xã hội, tách từ bằng `underthesea`.
- **Đặc trưng kép (`FeatureUnion`):** Kết hợp `word n-gram (1, 2)` và `char_wb n-gram (3, 5)` với `LogisticRegression` giúp nhận diện tốt hơn lỗi chính tả, thiếu dấu và biến thể từ lóng.
- **Mở rộng dữ liệu linh hoạt:** Tự động đọc mọi file `.csv` hợp lệ đặt trong `data/external/` khi huấn luyện.
- **Vòng lặp tự học có kiểm duyệt:** Tự thu thập câu AI đang phân vân (`confidence < 65%`), cho phép sửa nhãn trực tiếp trên web, so sánh **Macro F1** giữa mô hình cũ (*Champion*) và mô hình mới (*Challenger*) trên tập kiểm thử cố định trước khi nâng cấp.
- **Giao diện Web Streamlit 3 tab:** Phân tích đơn lẻ (kèm form sửa nhãn), phân tích hàng loạt (xuất CSV) và tab quản trị tự học AI.

---

## Quy tắc gán nhãn & Đồng bộ 2 chiều

### 1. Bảng nhãn

| Tác vụ | Mã nhãn | Hiển thị | Ý nghĩa / Hành động đề xuất |
| :--- | :---: | :--- | :--- |
| **Sentiment** | `0` | Tiêu cực | Xúc phạm, chửi bới, công kích |
| **Sentiment** | `1` | Trung tính | Giao tiếp bình thường, nhận xét/góp ý lịch sự |
| **Sentiment** | `2` | Tích cực | Khen ngợi, cảm xúc tích cực |
| **Topic** | `0` | Giảng viên | Chủ đề học thuật (`UIT-VSFC`) |
| **Topic** | `1` | Chương trình | Chủ đề học thuật (`UIT-VSFC`) |
| **Topic** | `2` | Cơ sở vật chất | Chủ đề học thuật (`UIT-VSFC`) |
| **Topic** | `3` | Khác | Khác / chuyển thành `Khác (Ngoài học tập)` nếu độ tin cậy `< 0.45` |
| **Moderation** | `CLEAN` | An toàn | `Cho phép hiển thị` |
| **Moderation** | `OFFENSIVE` | Xúc phạm | `Cảnh báo / Cần duyệt` |
| **Moderation** | `HATE` | Thù ghét | `Chặn tự động` |

### 2. Ràng buộc logic trong `src/predict.py`

- Nếu **Kiểm duyệt** là `OFFENSIVE` hoặc `HATE` → **Cảm xúc** bắt buộc là **`Tiêu cực` (`0`)**.
- Nếu **Kiểm duyệt** là `CLEAN` → loại bỏ nhãn `Tiêu cực`, chỉ chọn giữa **`Trung tính` (`1`)** và **`Tích cực` (`2`)** theo xác suất cao hơn.

> **Lưu ý khi sửa nhãn để dạy lại AI:** Nếu một câu tích cực bị dự đoán thành *Tiêu cực* do kiểm duyệt nhận nhầm từ lóng/từ nhấn mạnh, cần sửa **cả hai** nhãn (*Cảm xúc = `Tích cực`* và *Kiểm duyệt = `An toàn`*) trước khi lưu.

---

## Kiến trúc & Cơ chế tự học (Continuous Learning)

Hệ thống không tự học mù từ dự đoán chưa kiểm chứng để tránh khuếch đại lỗi (*model collapse*), mà vận hành theo 4 bước:

1. **Active Learning (`log_uncertain_sample`):** Khi `min(sentiment_confidence, moderation_confidence) < 0.65`, câu bình luận tự động được ghi vào `data/feedback/uncertain_queue.csv`.
2. **Human-in-the-Loop (`save_verified_feedback`):** Người dùng sửa nhãn ngay dưới kết quả phân tích hoặc duyệt câu trong hàng đợi → dữ liệu chuẩn được lưu vào `data/external/verified_feedback.csv` và đánh dấu `reviewed` trong hàng đợi.
3. **Champion vs. Challenger (`src/retrain_pipeline.py`):**
   - Đọc cache dữ liệu `visolex/VN-HSD` (`data/processed/vnhsd_cache.csv`), `UIT-VSFC` (`data/processed/train.csv`), các CSV đa mảng trong `data/external/` và `verified_feedback.csv`.
   - Nhân trọng số các mẫu người dùng đã sửa theo tham số `--weight` (mặc định `3`; thanh trượt trên web `1–5`).
   - Đánh giá độc lập trên tập benchmark cố định (`data/eval/sentiment_benchmark.csv` cho Sentiment và split `test` trong `vnhsd_cache.csv` cho Moderation), đảm bảo loại trừ dữ liệu benchmark khỏi tập train.
4. **Nâng cấp an toàn & Lưu lịch sử:** Chỉ cập nhật `models/*.pkl` khi điểm **Macro F1** của *Challenger* `>=` *Champion* (hoặc khi bật `--force`). Bản cũ được sao lưu tự động vào `models/archive/`, lịch sử ghi vào `models/model_history.json` và giao diện web tự gọi `st.cache_resource.clear()` để nạp mô hình mới.

---

## Cấu trúc thư mục

```text
vietnamese-sentiment-topic-moderation-main/
├── app.py                          # Giao diện web Streamlit (3 tab)
├── README.md                       # Tài liệu dự án
├── .gitignore
├── data/
│   ├── raw/                        # Dữ liệu UIT-VSFC gốc (train/validation/test)
│   ├── processed/                  # Dữ liệu đã tiền xử lý & cache VN-HSD
│   │   ├── train.csv
│   │   ├── validation.csv
│   │   ├── test.csv
│   │   ├── vnhsd_cache.csv         # Tự tạo khi chạy retrain_pipeline.py lần đầu
│   │   └── vnhsd_meta.json
│   ├── external/                   # Kho CSV đa mảng & phản hồi sửa lỗi
│   │   ├── custom_comments.csv     # Mẫu đa lĩnh vực (đời sống, mua sắm, ẩm thực...)
│   │   └── verified_feedback.csv   # Tự tạo khi lưu phản hồi trên web
│   ├── eval/
│   │   └── sentiment_benchmark.csv # Tập benchmark cố định để so sánh Champion/Challenger
│   └── feedback/
│       └── uncertain_queue.csv     # Tự tạo khi có câu độ tin cậy < 65%
├── models/
│   ├── sentiment_model.pkl         # Mô hình cảm xúc (Word + Char TF-IDF + LogisticRegression)
│   ├── topic_model.pkl             # Mô hình chủ đề (4 nhãn UIT-VSFC)
│   ├── moderation_model.pkl        # Mô hình kiểm duyệt (dict gồm model + label_names)
│   ├── model_history.json          # Lịch sử các chu kỳ tự học (phiên bản, F1, trạng thái nâng cấp)
│   └── archive/                    # Sao lưu tự động các bản model cũ
├── notebooks/                      # Notebook thử nghiệm (vd: nâng cấp PhoBERT)
└── src/
    ├── download_dataset.py         # Tải dữ liệu UIT-VSFC về data/raw/
    ├── prepare_dataset.py          # Tiền xử lý UIT-VSFC lưu vào data/processed/
    ├── preprocess.py               # Làm sạch, emoji, teencode, tách từ tiếng Việt
    ├── train_baseline.py           # Huấn luyện Sentiment đa miền & Topic baseline
    ├── train_moderation.py         # (Tùy chọn) Huấn luyện riêng Moderation
    ├── evaluate.py                 # Đánh giá mô hình
    ├── predict.py                  # Class VietnameseAnalyzer & đồng bộ 2 chiều
    ├── self_learning.py            # Quản lý uncertain_queue, verified_feedback & lịch sử
    └── retrain_pipeline.py         # Chu kỳ tái huấn luyện Champion vs. Challenger
```

---

## Cài đặt môi trường

Yêu cầu: **Python 3.10+** (đã thử nghiệm trên Python 3.13).

### 1. Mở đúng thư mục dự án
 
```powershell
cd "duong-dan-toi\vietnamese-sentiment-topic-moderation-main"
```

### 2. Tạo và kích hoạt môi trường ảo (`venv`)

Trên **Windows PowerShell**, nếu gặp lỗi chặn chạy script (`PSSecurityException`), cấp quyền tạm thời cho phiên Terminal hiện tại trước khi kích hoạt:

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Khi kích hoạt thành công, đầu dòng nhắc lệnh sẽ hiển thị **`(venv)`**.

### 3. Cài đặt thư viện

```powershell
pip install joblib scikit-learn pandas datasets underthesea streamlit
```

---

## Hướng dẫn chạy dự án

Đảm bảo đang đứng ở thư mục gốc của dự án (nơi chứa `app.py`) và đã bật **`(venv)`**.

### 1. Khởi tạo dữ liệu & mô hình lần đầu

Chạy tuần tự nếu thư mục `data/processed/` hoặc `models/` chưa có sẵn:

```powershell
python src/download_dataset.py
python src/prepare_dataset.py
python src/train_baseline.py
python src/retrain_pipeline.py
```

* `train_baseline.py`: tạo `models/sentiment_model.pkl` và `models/topic_model.pkl`.
* `retrain_pipeline.py`: lần đầu sẽ tải và cache `visolex/VN-HSD` vào `data/processed/vnhsd_cache.csv`, tạo `data/eval/sentiment_benchmark.csv`, cập nhật `sentiment_model.pkl` / `moderation_model.pkl` và ghi phiên bản `v1` vào `models/model_history.json`. Các lần chạy sau chỉ mất vài giây nhờ cache.

### 2. Khởi chạy giao diện Web

```powershell
streamlit run app.py
```

*(Nếu hệ thống không nhận lệnh `streamlit`, dùng: `python -m streamlit run app.py`.)*

Truy cập **`http://localhost:8501`** trên trình duyệt.

> **Lưu ý:** Không chạy `app.py` bằng nút **Play (▶)** của VS Code (`python app.py`) vì Streamlit sẽ chạy ở chế độ nền và báo cảnh báo `missing ScriptRunContext!`.

### 3. Chạy chu kỳ tự học bằng dòng lệnh (tùy chọn)

```powershell
# Mặc định (trọng số mẫu sửa lỗi = 3, chỉ nâng cấp khi Macro F1 >= bản cũ)
python src/retrain_pipeline.py

# Tăng trọng số ưu tiên mẫu mới sửa lỗi (1–10)
python src/retrain_pipeline.py --weight 5

# Bỏ qua kiểm tra F1 và cưỡng chế cập nhật model mới
python src/retrain_pipeline.py --weight 3 --force
```

Có thể đặt lịch chạy tự động định kỳ trên Windows bằng **Task Scheduler**:
- **Program/script:** `...\venv\Scripts\python.exe`
- **Add arguments:** `src\retrain_pipeline.py`
- **Start in:** đường dẫn tới thư mục chứa `app.py`.

---

## Bổ sung dữ liệu đa lĩnh vực

Để tăng độ chính xác cho bình luận ngoài học tập (mua sắm, ẩm thực, giải trí, công nghệ, đời sống...), thêm file `.csv` (mã hóa `UTF-8` / `UTF-8-SIG`) vào thư mục **`data/external/`** với cấu trúc cột:

| Cột | Bắt buộc | Giá trị hợp lệ |
| :--- | :---: | :--- |
| `text` | Có | Nội dung bình luận tiếng Việt gốc |
| `sentiment` | Có | `0` (Tiêu cực/xúc phạm), `1` (Trung tính), `2` (Tích cực) |
| `domain` | Không | Tên lĩnh vực (ví dụ: `mua_sam`, `am_thuc`, `doi_song`, `cong_nghe`) |

Ví dụ:

```csv
text,sentiment,domain
"Shop giao hàng nhanh, đóng gói cẩn thận, rất đáng tiền.",2,mua_sam
"Món ăn hơi mặn, mong quán điều chỉnh lại gia vị.",1,am_thuc
"Đồ ngu dốt, làm ăn kiểu gì vậy cút đi.",0,mxh
```

Sau khi thêm file, chạy lại `python src/retrain_pipeline.py` (hoặc bấm nút cập nhật trong tab **Tự học & Quản trị AI** trên web) để mô hình học dữ liệu mới.

---

## Hướng dẫn sử dụng 3 tab trên Web

1. **🔍 Phân tích đơn lẻ:** Nhập một bình luận để xem nhãn Sentiment, Topic, Moderation, độ tin cậy, đề xuất xử lý và văn bản sau tách từ. Nếu AI đoán sai, mở mục **Sửa nhãn đúng để dạy lại AI**, chỉnh đúng cả *Cảm xúc* lẫn *Kiểm duyệt* rồi bấm **Lưu phản hồi chuẩn cho AI**.
2. **📊 Phân tích hàng loạt:** Nhập nhiều bình luận (mỗi dòng một câu), xem bảng tổng hợp và tải file `vietnamese_nlp_moderation_results.csv`. Các câu có độ tin cậy `< 65%` cũng tự động được đưa vào hàng đợi duyệt.
3. **🧠 Tự học & Quản trị AI:** Theo dõi số mẫu phản hồi đã xác nhận, duyệt các câu AI đang phân vân, điều chỉnh trọng số ưu tiên, bấm **Chạy chu kỳ tự học & kiểm định ngay** và xem lịch sử cải thiện Macro F1 theo từng phiên bản (`v1`, `v2`, ...).

---

## Xử lý sự cố thường gặp

- **`PSSecurityException: running scripts is disabled on this system`:** Chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` rồi kích hoạt lại `.\venv\Scripts\Activate.ps1`.
- **`ModuleNotFoundError: No module named 'joblib'` (hoặc thiếu thư viện khác):** Do chạy lệnh ngoài môi trường `(venv)` hoặc thiếu gói. Kiểm tra chữ `(venv)` ở đầu dòng Terminal và chạy `pip install joblib scikit-learn pandas datasets underthesea streamlit`.
- **`WARNING ... missing ScriptRunContext!`:** Khởi chạy web bằng `streamlit run app.py` thay vì `python app.py`.
- **`FileNotFoundError` thiếu `data/processed/train.csv` hoặc `models/*.pkl`:** Chạy lại chuỗi `download_dataset.py` → `prepare_dataset.py` → `train_baseline.py` → `retrain_pipeline.py`.
- **Đã sửa nhãn và chạy tự học nhưng dự đoán vẫn chưa đổi:**
  1. Kiểm tra cột trạng thái trong bảng lịch sử tab **Tự học & Quản trị AI**: nếu hiển thị **`Giữ cũ`**, mô hình mới có Macro F1 thấp hơn bản cũ trên tập kiểm thử nên bị giữ lại (có thể gom thêm mẫu sửa lỗi hoặc tick *Cưỡng chế cập nhật*).
  2. Nếu từ vựng đó xuất hiện quá nhiều ở nhãn khác trong `VN-HSD`, thêm 3–5 biến thể câu đúng ngữ cảnh hoặc tăng `weight` lên `5`.
  3. Đảm bảo đã sửa đồng thời cả **Cảm xúc** và **Kiểm duyệt**.

---

## Nguồn dữ liệu & Thư viện sử dụng

- **UIT-VSFC:** Bộ dữ liệu phản hồi sinh viên tiếng Việt phục vụ phân loại cảm xúc và chủ đề học thuật.
- **visolex/VN-HSD:** Bộ dữ liệu phát hiện ngôn từ xúc phạm / thù ghét trên mạng xã hội tiếng Việt (tải qua Hugging Face `datasets`).
- **Thư viện chính:** `scikit-learn`, `underthesea`, `pandas`, `joblib`, `datasets`, `streamlit`.

---

## Hạn chế hiện tại & Hướng phát triển

- **Mô hình Chủ đề (`Topic`)** hiện vẫn huấn luyện chủ yếu trên 4 nhãn đại học của `UIT-VSFC`; các câu ngoài học tập chỉ được tách tạm bằng ngưỡng tin cậy `< 0.45`. Cần bổ sung bộ dữ liệu phân loại chủ đề đa mảng (*Mua sắm, Ẩm thực, Giải trí, Công nghệ, Đời sống*) và tích hợp huấn luyện `topic_model.pkl` vào `retrain_pipeline.py`.
- **Câu mỉa mai / ngữ cảnh phức tạp:** Mô hình `TF-IDF + LogisticRegression` có tốc độ nhanh và nhẹ nhưng hiểu ngữ nghĩa sâu còn hạn chế; hướng nâng cấp tiếp theo là fine-tune **PhoBERT** trong `notebooks/`.
- **Quản trị phiên bản:** Bổ sung nút khôi phục (*rollback*) trực tiếp từ `models/archive/` ngay trên giao diện Streamlit.