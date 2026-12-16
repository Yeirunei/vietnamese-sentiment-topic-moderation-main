import streamlit as st
import pandas as pd
from src.predict import VietnameseAnalyzer

# ==========================================
# 1. CẤU HÌNH ỨNG DỤNG
# ==========================================

st.set_page_config(
    page_title="Vietnamese NLP Analysis & Moderation",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# 2. TẢI MÔ HÌNH
# ==========================================

@st.cache_resource
def load_analyzer():
    return VietnameseAnalyzer()


try:
    analyzer = load_analyzer()
except FileNotFoundError as e:
    st.error(f"Thiếu file mô hình trong thư mục models/: {e}")
    st.stop()
except Exception as e:
    st.error(f"Không thể khởi tạo hệ thống phân tích: {e}")
    st.stop()


# ==========================================
# 3. TIÊU ĐỀ
# ==========================================

st.title("🤖 Vietnamese Sentiment, Topic & Moderation Analysis")
st.markdown(
    """
    Hệ thống phân tích **Cảm xúc**, phân loại **Chủ đề** và **Kiểm duyệt nội dung** bình luận tiếng Việt.
    """
)
st.divider()


# ==========================================
# 4. PHÂN TÍCH ĐƠN LẺ
# ==========================================

st.subheader("📝 Phân tích bình luận đơn lẻ")

user_text = st.text_area(
    "Nội dung bình luận:",
    placeholder="Ví dụ: Thầy giảng bài rất dễ hiểu và nhiệt tình hỗ trợ sinh viên!",
    height=130
)

if st.button("🔍 Phân tích bình luận", type="primary"):
    if not user_text.strip():
        st.warning("Vui lòng nhập nội dung bình luận!")
    else:
        with st.spinner("Đang tiền xử lý và phân tích..."):
            result = analyzer.analyze(user_text)

        if "error" in result:
            st.error(result["error"])
        else:
            st.success("Phân tích hoàn tất!")
            st.divider()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("😊 Cảm xúc (Sentiment)")
                st.metric(label="Kết quả", value=result["sentiment"])
                st.progress(float(result["sentiment_confidence"]))
                st.write(f"Độ tin cậy: **{result['sentiment_confidence']:.2%}**")

            with col2:
                st.subheader("📚 Chủ đề (Topic)")
                st.metric(label="Kết quả", value=result["topic"])
                st.progress(float(result["topic_confidence"]))
                st.write(f"Độ tin cậy: **{result['topic_confidence']:.2%}**")

            with col3:
                st.subheader("🛡️ Kiểm duyệt (Moderation)")
                st.metric(label="Trạng thái", value=result["moderation"])
                st.progress(float(result["moderation_confidence"]))
                st.write(f"Độ tin cậy: **{result['moderation_confidence']:.2%}**")

            # Cảnh báo hành động kiểm duyệt
            if result["moderation_code"] == "CLEAN":
                st.info(f"Đề xuất xử lý: **{result['moderation_action']}**")
            elif result["moderation_code"] == "OFFENSIVE":
                st.warning(f"Đề xuất xử lý: **{result['moderation_action']}**")
            else:
                st.error(f"Đề xuất xử lý: **{result['moderation_action']}**")

            with st.expander("Xem văn bản sau tiền xử lý & tách từ"):
                st.code(result["cleaned_text"], language="text")


# ==========================================
# 5. PHÂN TÍCH HÀNG LOẠT & XUẤT CSV
# ==========================================

st.divider()
st.subheader("📊 Phân tích nhiều bình luận")

multiple_text = st.text_area(
    "Nhập mỗi bình luận trên một dòng:",
    placeholder="Thầy giảng bài rất hay\nPhòng học nóng và máy chiếu mờ\nĐồ ngu ngốc cút đi",
    height=150
)

if st.button("Phân tích hàng loạt"):
    comments = [line.strip() for line in multiple_text.splitlines() if line.strip()]

    if not comments:
        st.warning("Vui lòng nhập ít nhất một bình luận!")
    else:
        results = []
        with st.spinner("Đang phân tích dữ liệu..."):
            for comment in comments:
                pred = analyzer.analyze(comment)
                if "error" not in pred:
                    results.append({
                        "Bình luận gốc": comment,
                        "Sau tách từ": pred["cleaned_text"],
                        "Sentiment": pred["sentiment"],
                        "Sentiment Conf": pred["sentiment_confidence"],
                        "Topic": pred["topic"],
                        "Topic Conf": pred["topic_confidence"],
                        "Moderation": pred["moderation"],
                        "Hành động": pred["moderation_action"],
                        "Moderation Conf": pred["moderation_confidence"]
                    })

        result_df = pd.DataFrame(results)
        st.success(f"Đã phân tích {len(result_df)} bình luận!")
        st.dataframe(result_df, use_container_width=True)

        csv = result_df.to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            label="📥 Tải kết quả CSV",
            data=csv,
            file_name="vietnamese_nlp_moderation_results.csv",
            mime="text/csv"
        )


# ==========================================
# 6. THÔNG TIN HỆ THỐNG
# ==========================================

st.divider()
st.caption(
    "Vietnamese Sentiment, Topic & Moderation Analysis | "
    "Pipeline: Underthesea Word Segmentation + TF-IDF + Logistic Regression"
)