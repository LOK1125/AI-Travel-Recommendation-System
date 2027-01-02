# 🗺️ AI Travel Recommendation System

## 🌐 Link chạy thử trực tiếp (Live Demo)
👉 [Mở ứng dụng Du lịch Việt Nam AI](https://ai-travel-recommendation-system-mvzx4ubkqx2trhhnzqguzc.streamlit.app)

Hệ thống gợi ý địa điểm du lịch Việt Nam thông minh sử dụng **Semantic Search**, **Sentiment Analysis** và **Trợ lý AI (Chatbot)**, hỗ trợ **34 tỉnh/thành hiện tại** cùng **27 tỉnh cũ trước sáp nhập** với dữ liệu **178 địa điểm** kèm ảnh thực tế và tọa độ Google Maps.

## 📌 Thông tin sinh viên thực hiện
- **Họ và tên:** Phạm Thành Lộc
- **MSSV:** 238023

## ✨ Tính năng nổi bật
- **Tìm kiếm ngữ nghĩa & Lọc thông minh (Tab Khám phá):** Kết hợp tìm kiếm vector (`SentenceTransformer`) với điểm uy tín cảm xúc (`LogisticRegression`), tự động nhận diện tên tỉnh/thành hiện tại lẫn **27 tỉnh cũ** (hiển thị dạng `<Tỉnh cũ> – <Tỉnh/Thành hiện tại>`, ví dụ: `Sóc Trăng – TP. Cần Thơ`).
- **Trợ lý AI Gợi ý Điểm đến (Chatbot):**
  - Hiểu ngữ cảnh, xử lý câu hỏi đơn/đa tỉnh theo đúng thứ tự người dùng nhắc tới.
  - Không tự ý gán ghép đối tượng đồng hành hay chi phí nếu người dùng không đề cập.
  - Hỗ trợ **Offline AI Engine** tích hợp sẵn (không cần API Key) và tùy chọn **Gemini API Key** Online (tự động fallback về Offline nếu key lỗi).
- **Trực quan hóa & Hình ảnh 1-1:** Tích hợp bản đồ tương tác **Folium (Google Maps tiles)**, nút mở trực tiếp đúng ghim tọa độ trên Google Maps, và bộ ảnh thực tế lưu cục bộ tại `data/images/<id>/`.

## 🛠️ Công nghệ & Thuật toán
- **Ngôn ngữ & Giao diện:** Python, Streamlit
- **AI / Machine Learning:**
  - `Sentence-Transformers` (`paraphrase-multilingual-MiniLM-L12-v2`) cho Semantic Search
  - `TF-IDF` + `Logistic Regression` cho phân tích cảm xúc đánh giá du khách
  - Hybrid Retrieval kết hợp vector ngữ nghĩa và từ khóa TF-IDF cho kho tri thức (`models/knowledge_base.json`)
- **Bản đồ:** Folium, `streamlit-folium`

## 📂 Cấu trúc thư mục chính
```text
AI-Travel-Recommendation-System/
├── data/
│   ├── images/          # Ảnh thực tế theo từng ID địa điểm (1..178)
│   └── places.csv       # 178 địa điểm (gồm cột city & old_province)
├── models/              # Các model & embeddings đã huấn luyện sẵn
├── app.py               # Giao diện chính (Tab Khám phá & Tab Chatbot)
├── chatbot_service.py   # Xử lý hội thoại, nhận diện tỉnh cũ/mới & RAG
├── recommender.py       # Semantic Search, Sentiment Analysis & Hybrid Ranking
├── media_service.py     # Xử lý và tải hình ảnh địa điểm
├── Chay_Web.bat         # File chạy nhanh trên Windows
└── requirements.txt     # Danh sách thư viện cần thiết
```

## 🚀 Hướng dẫn cài đặt & chạy

### Yêu cầu hệ thống
- Đã cài đặt **Python 3.10 trở lên** (khuyên dùng môi trường ảo `.venv` để tránh xung đột thư viện).

### Các bước thực hiện
1. **Tải mã nguồn về máy:**
   - Bấm nút xanh **`<> Code`** trên GitHub → chọn **Download ZIP** và giải nén, hoặc chạy lệnh:
     ```bash
     git clone https://github.com/LOK1125/AI-Travel-Recommendation-System.git
     cd AI-Travel-Recommendation-System
     ```

2. **(Khuyên dùng) Tạo và kích hoạt môi trường ảo:**
   - Trên Windows:
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - Trên macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Cài đặt thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Khởi chạy ứng dụng:**
   ```bash
   streamlit run app.py
   ```
   *(Trên Windows, sau khi đã cài đủ thư viện có thể nhấp đúp file `Chay_Web.bat` để mở nhanh.)*

### Lưu ý khi sử dụng
- **Không cần API Key vẫn chạy được:** Repo đã kèm sẵn dữ liệu (`data/`) và mô hình huấn luyện (`models/`), hệ thống mặc định dùng **Offline AI Engine**.
- **Tùy chọn Online:** Có thể nhập **Gemini API Key** ở thanh bên (Sidebar) để câu trả lời tự nhiên hơn; nếu key lỗi hoặc hết hạn, ứng dụng sẽ tự động quay về chế độ Offline.
