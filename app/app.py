"""Giao diện demo Streamlit cho bài toán nhận dạng tiền tệ Việt Nam (H06)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import PREPROCESSING_VARIANTS, preprocess

try:
    from src.inference import predict as model_predict  # Quân bàn giao ở Q06
    HAS_INFERENCE = True
except ImportError:
    model_predict = None
    HAS_INFERENCE = False


def _decode_uploaded_image(uploaded_bytes: bytes) -> np.ndarray:
    """Giải mã byte ảnh tải lên thành mảng RGB uint8, báo lỗi rõ nếu ảnh hỏng."""
    try:
        with Image.open(io.BytesIO(uploaded_bytes)) as img:
            rgb = img.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("File ảnh không hợp lệ hoặc bị hỏng. Vui lòng chọn ảnh JPG/PNG khác.") from exc


def main() -> None:
    st.set_page_config(page_title="Nhận dạng tiền tệ Việt Nam", layout="wide")
    st.title("Ứng dụng nhận dạng tiền tệ Việt Nam qua ảnh")
    st.caption("Đồ án Xử lý ảnh số – HCMUTE | Nhóm Huy – Quân")

    with st.sidebar:
        st.header("Cấu hình tiền xử lý (H02)")
        variant = st.selectbox("Biến thể tiền xử lý", options=PREPROCESSING_VARIANTS, index=0)
        if HAS_INFERENCE:
            st.success("Đã kết nối module inference (Q06).")
        else:
            st.info("Chế độ xem trước tiền xử lý: đang chờ `src/inference.py` và checkpoint từ Q06.")

    uploaded_file = st.file_uploader("Tải lên ảnh tờ tiền (JPG, PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file is None:
        st.write("Hãy tải lên một ảnh tờ tiền Việt Nam để xem các bước xử lý và kết quả dự đoán.")
        return

    try:
        image_rgb = _decode_uploaded_image(uploaded_file.getvalue())
    except ValueError as err:
        st.error(str(err))
        return

    processed_rgb, intermediates = preprocess(image_rgb, variant=variant)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Ảnh gốc")
        st.image(image_rgb, use_container_width=True)

    with col_right:
        st.subheader("Kết quả nhận dạng")
        if HAS_INFERENCE and model_predict is not None:
            try:
                result = model_predict(image_rgb)
                if isinstance(result, dict):
                    label = result.get("label", "Không xác định")
                    score = float(result.get("score", 0.0))
                    infer_intermediates = result.get("intermediates") or {}
                else:
                    label, score, infer_intermediates = result
                if infer_intermediates:
                    intermediates.update(infer_intermediates)

                st.metric(label="Mệnh giá dự đoán", value=f"{label} VNĐ")
                st.metric(label="Độ tin cậy (score)", value=f"{score * 100:.2f}%")
            except Exception as exc:
                st.error(f"Lỗi khi chạy inference: {exc}")
        else:
            st.warning("Chưa có module `src/inference.py` hoặc checkpoint thật (Q06). Đang hiển thị ảnh tiền xử lý.")
            st.image(processed_rgb, caption=f"Ảnh sau tiền xử lý ({variant})", use_container_width=True)

    st.divider()
    st.subheader("Các bước xử lý trung gian")
    items = list(intermediates.items())
    cols = st.columns(min(4, max(1, len(items))))
    for idx, (step_name, step_img) in enumerate(items):
        with cols[idx % len(cols)]:
            st.image(step_img, caption=step_name, use_container_width=True)


if __name__ == "__main__":
    main()
