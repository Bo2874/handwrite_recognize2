import streamlit as st
import cv2
import numpy as np
import torch
from streamlit_drawable_canvas import st_canvas
import os

# Import logic từ utils.py
from utils import ModernCNN, preprocess_image_from_array, predict_top3

# --- CẤU HÌNH HỆ THỐNG ---
MODEL_PATH = "models/model_cnn.pth"
NUM_CLASSES = 13
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Bảng map nhãn (0-9, 10:Tròn, 11:HCN, 12:Tam giác)
CLASS_NAMES = {
    **{i: str(i) for i in range(10)}, 
    10: "Hình Tròn", 
    11: "Hình Chữ Nhật", 
    12: "Hình Tam Giác"
}

st.set_page_config(page_title="Demo Nhận Diện 13 Lớp", layout="wide")
st.title("👁️ Demo Nhận Diện Chữ Viết & Hình Học")
st.write("Model: CNN | Input: 28x28 | Output: 13 Nhãn")

# --- HÀM LOAD MODEL ---
@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Không thấy file: {MODEL_PATH}. Vui lòng kiểm tra thư mục models/")
        return None
    try:
        model = ModernCNN(num_classes=NUM_CLASSES).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        return model
    except Exception as e:
        st.error(f"Lỗi load model: {e}")
        return None

model = get_model()

# --- CỘT GIAO DIỆN CHÍNH ---
col_input, col_process = st.columns([1, 2])

image_to_process = None

with col_input:
    st.subheader("1. Đầu vào")
    tab_draw, tab_upload = st.tabs(["🎨 Vẽ (Canvas)", "📂 Tải ảnh"])

    # --- TAB VẼ TAY ---
    with tab_draw:
        st.info("Vẽ nét TRẮNG trên nền ĐEN (Chuẩn MNIST)")
        # Cấu hình Canvas giống bảng đen
        canvas_result = st_canvas(
            fill_color="rgba(255, 165, 0, 0.3)",
            stroke_width=15,
            stroke_color="#FFFFFF",    # Vẽ màu trắng
            background_color="#000000", # Nền đen
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas_draw"
        )
        if st.button("🚀 Nhận diện hình vẽ", type="primary"):
            if canvas_result.image_data is not None:
                # Canvas trả về RGBA -> Lấy RGB
                raw_img = canvas_result.image_data.astype('uint8')
                image_to_process = cv2.cvtColor(raw_img, cv2.COLOR_RGBA2RGB)

    # --- TAB UPLOAD ---
    with tab_upload:
        uploaded_file = st.file_uploader("Chọn ảnh (JPG, PNG)", type=['png', 'jpg', 'jpeg'])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            decoded_img = cv2.imdecode(file_bytes, 1)
            # Hiển thị ảnh vừa chọn
            st.image(decoded_img, channels="BGR", caption="Ảnh gốc đã tải lên", width=200)
            
            if st.button("🚀 Nhận diện ảnh upload", type="primary"):
                # Chuyển sang RGB để xử lý thống nhất
                image_to_process = cv2.cvtColor(decoded_img, cv2.COLOR_BGR2RGB)

# --- PHẦN HIỂN THỊ KẾT QUẢ ---
with col_process:
    if image_to_process is not None and model is not None:
        
        # 1. CHẠY TIỀN XỬ LÝ
        final_pil, steps = preprocess_image_from_array(image_to_process)
        
        if final_pil is None:
            st.warning("⚠️ Không tìm thấy đối tượng nào trong ảnh (Contour not found).")
        else:
            st.subheader("2. Quy trình Xử lý ảnh (8 Bước)")
            
            # Hiển thị 8 bước dạng lưới
            step_items = list(steps.items())
            
            # Hàng 1: 4 bước đầu
            c1, c2, c3, c4 = st.columns(4)
            c1.image(step_items[0][1], caption="1. Gốc", use_container_width=True)
            c2.image(step_items[1][1], caption="2. Xám (Gray)", use_container_width=True)
            c3.image(step_items[2][1], caption="3. Làm mờ (Blur)", use_container_width=True)
            c4.image(step_items[3][1], caption="4. Threshold", use_container_width=True) # Quan trọng nhất
            
            # Hàng 2: 4 bước sau
            c5, c6, c7, c8 = st.columns(4)
            c5.image(step_items[4][1], caption="5. Contour Box", use_container_width=True)
            c6.image(step_items[5][1], caption="6. Cắt (Crop)", use_container_width=True)
            c7.image(step_items[6][1], caption="7. Resize 20px", use_container_width=True)
            c8.image(step_items[7][1], caption="8. Final (28x28)", use_container_width=True)
            
            st.divider()
            
            # 2. DỰ ĐOÁN
            st.subheader("3. Kết quả & Top 3")
            res_col1, res_col2 = st.columns([1, 3])
            
            with res_col1:
                st.write("**Input Model:**")
                st.image(final_pil, width=100, clamp=True)
            
            with res_col2:
                top3 = predict_top3(final_pil, model, DEVICE, CLASS_NAMES)
                best = top3[0]
                
                # Kết quả chính
                st.success(f"🏆 KẾT QUẢ: **{best['label']}** (Tin cậy: {best['conf']:.2f}%)")
                
                # Chi tiết Top 3
                for item in top3:
                    st.write(f"- {item['label']}: {item['conf']:.2f}%")
                    st.progress(int(item['conf']))

    elif image_to_process is None and model is not None:
        st.info("👈 Hãy vẽ hoặc tải ảnh ở cột bên trái để bắt đầu.")