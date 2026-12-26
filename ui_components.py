import streamlit as st
import streamlit.components.v1 as components
import folium
from streamlit_folium import st_folium


def scroll_to_top():
    """Tự động cuộn trang mượt mà lên trên cùng khi người dùng chọn địa điểm mới"""
    components.html(
        """
        <script>
            window.parent.document.querySelector('section.main').scrollTo({top: 0, behavior: 'smooth'});
        </script>
        """,
        height=0,
    )


def render_map(active_place, all_results):
    """Hiển thị bản đồ tương tác Folium đánh dấu vị trí địa điểm đang chọn và các gợi ý lân cận"""
    m = folium.Map(location=[active_place["lat"], active_place["lon"]], zoom_start=12)

    # Đánh dấu các địa điểm khác trong danh sách gợi ý (màu xanh dương)
    for _, row in all_results.iterrows():
        if row["id"] != active_place["id"]:
            folium.Marker(
                location=[row["lat"], row["lon"]],
                popup=folium.Popup(f"<b>{row['name']}</b><br>{row['city']}", max_width=220),
                tooltip=f"{row['name']} ({row['city']})",
                icon=folium.Icon(color="blue", icon="info-sign"),
            ).add_to(m)

    # Đánh dấu nổi bật địa điểm đang được chọn (màu đỏ)
    folium.Marker(
        location=[active_place["lat"], active_place["lon"]],
        popup=folium.Popup(
            f"<b>{active_place['name']}</b><br><i>{active_place['category']}</i><br>Hài lòng: {active_place['sentiment_score']}%",
            max_width=250,
        ),
        tooltip=f"📍 Đang xem: {active_place['name']}",
        icon=folium.Icon(color="red", icon="star"),
    ).add_to(m)

    st_folium(m, width="100%", height=360, returned_objects=[])


def render_hover_carousel(images):
    """Trình chiếu hình ảnh địa điểm mượt mà khi di chuột qua"""
    if not images:
        st.info("Chưa có hình ảnh thực tế cho địa điểm này.")
        return

    slides_html = ""
    dots_html = ""
    for i, img_url in enumerate(images):
        active_cls = "active" if i == 0 else ""
        slides_html += f'<img src="{img_url}" class="carousel-slide {active_cls}" alt="Travel photo {i+1}">'
        dots_html += f'<span class="carousel-dot {active_cls}" onmouseover="showSlide({i})"></span>'

    html_code = f"""
    <style>
        .carousel-container {{
            position: relative;
            width: 100%;
            height: 290px;
            overflow: hidden;
            border-radius: 14px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.12);
            background: #111;
        }}
        .carousel-slide {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: cover;
            opacity: 0;
            transition: opacity 0.45s ease-in-out, transform 0.6s ease;
        }}
        .carousel-slide.active {{
            opacity: 1;
            transform: scale(1.02);
        }}
        .carousel-dots {{
            position: absolute;
            bottom: 12px;
            left: 50%;
            transform: translateX(-50%);
            display: flex;
            gap: 8px;
            background: rgba(0, 0, 0, 0.45);
            padding: 6px 12px;
            border-radius: 20px;
            z-index: 10;
        }}
        .carousel-dot {{
            width: 11px;
            height: 11px;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.5);
            cursor: pointer;
            transition: all 0.25s ease;
        }}
        .carousel-dot.active, .carousel-dot:hover {{
            background: #ffffff;
            transform: scale(1.25);
        }}
    </style>

    <div class="carousel-container" id="carouselBox">
        {slides_html}
        <div class="carousel-dots">
            {dots_html}
        </div>
    </div>

    <script>
        let currentIdx = 0;
        const slides = document.querySelectorAll('.carousel-slide');
        const dots = document.querySelectorAll('.carousel-dot');

        function showSlide(index) {{
            if (slides.length === 0) return;
            slides.forEach(s => s.classList.remove('active'));
            dots.forEach(d => d.classList.remove('active'));
            currentIdx = index % slides.length;
            slides[currentIdx].classList.add('active');
            dots[currentIdx].classList.add('active');
        }}

        const box = document.getElementById('carouselBox');
        if (box && slides.length > 1) {{
            box.addEventListener('mouseenter', () => {{
                showSlide(currentIdx + 1);
            }});
        }}
    </script>
    """
    components.html(html_code, height=305)


def inject_chat_styles():
    """CSS chia khung chat 2 bên rõ rệt: Bot từ trái -> giữa, User từ phải -> giữa"""
    st.markdown("""
    <style>
    /* Căn chỉnh chung cho mỗi dòng tin nhắn */
    [data-testid="stChatMessage"] {
        border-radius: 18px;
        padding: 14px 18px;
        margin-bottom: 14px;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.12);
        transition: all 0.2s ease;
    }

    /* 1. KHUNG CỦA CHATBOT (AI): Bắt đầu từ bên TRÁI kéo tới quá GIỮA một chút (58%) */
    [data-testid="stChatMessage"]:has(.bot-marker) {
        width: 58% !important;
        max-width: 58% !important;
        margin-left: 0 !important;
        margin-right: auto !important;
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-bottom-left-radius: 4px;
    }

    /* 2. KHUNG CỦA NGƯỜI DÙNG (USER): Bắt đầu từ bên PHẢI kéo vào tới GIỮA (50%) */
    [data-testid="stChatMessage"]:has(.user-marker) {
        width: 50% !important;
        max-width: 50% !important;
        margin-left: auto !important;
        margin-right: 0 !important;
        flex-direction: row-reverse !important;
        background: linear-gradient(135deg, #1976d2 0%, #0d47a1 100%) !important;
        border: none !important;
        border-bottom-right-radius: 4px;
    }

    /* Chữ bên trong khung người dùng màu trắng sáng, căn lề gọn */
    [data-testid="stChatMessage"]:has(.user-marker) p,
    [data-testid="stChatMessage"]:has(.user-marker) span,
    [data-testid="stChatMessage"]:has(.user-marker) div {
        color: #ffffff !important;
    }

    /* Ảnh địa điểm trong khung của Bot đồng đều kích thước */
    [data-testid="stChatMessage"]:has(.bot-marker) img {
        border-radius: 10px;
        object-fit: cover;
        height: 125px;
        width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)