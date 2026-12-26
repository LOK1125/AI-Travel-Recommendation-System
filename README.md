[# 🗺️ AI Travel Recommendation System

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

]()