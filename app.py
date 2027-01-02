import os
import urllib.parse
import folium
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

from recommender import TravelRecommender
from chatbot_service import TravelChatbot

# ==========================================
# 1. CẤU HÌNH TRANG & CSS GIAO DIỆN
# ==========================================
st.set_page_config(
    page_title="Hệ thống Gợi ý Du lịch Việt Nam AI",
    page_icon="🇻🇳",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Thanh điều hướng 2 chế độ dạng Tab hiện đại */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        gap: 24px;
        border-bottom: 1px solid #2a3245;
        padding-bottom: 0px;
        margin-bottom: 16px;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        padding: 8px 4px 10px 4px !important;
        margin: 0 !important;
        cursor: pointer;
        transition: all 0.2s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        border-bottom: 2px solid #ff4b4b !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
        color: #ff4b4b !important;
        font-weight: 700 !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label p {
        font-size: 15px !important;
        color: #d1d5db !important;
    }

    /* Giao diện thẻ địa điểm ở Tab Khám phá */
    .place-card {
        background-color: #161b26;
        border: 1px solid #2a3245;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 6px;
        transition: border-color 0.2s ease, background-color 0.2s ease;
    }
    .place-card-selected {
        background-color: #1c2230;
        border: 2px solid #ff4b4b;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 6px;
    }
    .score-badge {
        font-size: 22px;
        font-weight: 800;
        color: #ffffff;
        text-align: right;
    }
    .score-label {
        font-size: 12px;
        color: #9ba3b4;
        text-align: right;
    }
    .meta-tag {
        font-size: 13px;
        color: #8ab4f8;
        margin-bottom: 8px;
    }
    .desc-text {
        font-size: 14px;
        color: #d1d5db;
        line-height: 1.5;
    }

    /* Click trực tiếp vào khung thẻ địa điểm ở Tab Khám phá */
    div[data-testid="stVerticalBlock"]:has(> div > div > div > span.card-click-anchor) {
        position: relative !important;
        gap: 0 !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div > div > div > span.card-click-anchor) > div:has(> div > div > span.card-click-anchor) {
        height: 0 !important;
        min-height: 0 !important;
        overflow: hidden !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div > div > div > span.card-click-anchor):hover .place-card {
        border-color: #ff4b4b !important;
        background-color: #1a202e !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div > div > div > span.card-click-anchor) > div:has(button) {
        position: absolute !important;
        inset: 0 0 6px 0 !important;
        z-index: 10 !important;
    }
    div[data-testid="stVerticalBlock"]:has(> div > div > div > span.card-click-anchor) button {
        width: 100% !important;
        height: 100% !important;
        opacity: 0 !important;
        cursor: pointer !important;
    }

    /* Làm đẹp ô nhập Chat ở đáy màn hình */
    div[data-testid="stChatInput"] {
        max-width: 920px;
        margin: 0 auto;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. KHỞI TẠO ENGINE & CACHE TÀI NGUYÊN
# ==========================================
@st.cache_resource
def load_engines(_version="v9"):
    recommender = TravelRecommender(csv_path=os.path.join("data", "places.csv"))
    chatbot = TravelChatbot(recommender)
    return recommender, chatbot


engine, chatbot = load_engines()


# ==========================================
# 3. HÀM HỖ TRỢ: ẢNH 1-1, BẢN ĐỒ, AUTO-SCROLL
# ==========================================
def get_exact_place_images(place_id: int, place_name: str, limit: int = 3):
    """Đọc trực tiếp ảnh chuẩn 1-1 từ thư mục data/images/<place_id>/"""
    folder_path = os.path.join("data", "images", str(place_id))
    if not os.path.isdir(folder_path):
        return []

    imgs = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ])
    return [
        (os.path.join(folder_path, fname), place_name)
        for fname in imgs[:limit]
    ]


def format_display_city(row) -> str:
    """Hiển thị dạng 'Tỉnh cũ – Tỉnh mới' nếu có cột old_province"""
    old_p = str(row.get("old_province", "")).strip()
    if old_p.lower() == "nan":
        old_p = ""
    return f"{old_p} – {row['city']}" if old_p else row["city"]


def build_google_map(lat: float, lon: float, place_name: str, zoom: int = 13):
    """Khởi tạo bản đồ Folium sử dụng lớp nền Google Maps ổn định"""
    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom,
        tiles="https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
        attr="Google Maps"
    )
    folium.Marker(
        location=[lat, lon],
        popup=place_name,
        tooltip=place_name,
        icon=folium.Icon(color="red", icon="info-sign")
    ).add_to(m)
    return m


def inject_chat_autoscroll_and_button(trigger_scroll: bool = False):
    """
    1. Tạo nút tròn nổi ↓ (cuộn xuống cuối) giống giao diện Gemini.
    2. Tự động cuộn mượt xuống đáy & focus ô nhập chat sau khi gửi/nhận tin nhắn.
    """
    scroll_flag = "true" if trigger_scroll else "false"
    components.html(f"""
    <script>
    (function() {{
        const doc = window.parent.document;

        function getScrollContainer() {{
            return doc.querySelector('section.main') || doc.documentElement;
        }}

        function scrollToBottom(smooth = true) {{
            const container = getScrollContainer();
            if (container) {{
                container.scrollTo({{
                    top: container.scrollHeight + 3000,
                    behavior: smooth ? 'smooth' : 'auto'
                }});
            }}
            window.parent.scrollTo({{
                top: doc.body.scrollHeight + 3000,
                behavior: smooth ? 'smooth' : 'auto'
            }});
            const textarea = doc.querySelector('textarea[data-testid="stChatInputTextArea"]');
            if (textarea) {{
                textarea.focus({{ preventScroll: true }});
            }}
        }}

        let btn = doc.getElementById('gemini-scroll-down-btn');
        if (!btn) {{
            btn = doc.createElement('button');
            btn.id = 'gemini-scroll-down-btn';
            btn.innerHTML = '↓';
            btn.title = 'Cuộn xuống tin nhắn mới nhất';
            Object.assign(btn.style, {{
                position: 'fixed',
                bottom: '92px',
                left: '50%',
                transform: 'translateX(-50%)',
                width: '38px',
                height: '38px',
                borderRadius: '50%',
                backgroundColor: '#262b36',
                color: '#ffffff',
                border: '1px solid #3c4456',
                boxShadow: '0 4px 12px rgba(0, 0, 0, 0.45)',
                fontSize: '18px',
                fontWeight: 'bold',
                cursor: 'pointer',
                zIndex: '99999',
                display: 'none',
                alignItems: 'center',
                justifyContent: 'center',
                transition: 'opacity 0.2s ease, transform 0.2s ease'
            }});
            btn.onmouseenter = () => {{ btn.style.backgroundColor = '#343b4a'; }};
            btn.onmouseleave = () => {{ btn.style.backgroundColor = '#262b36'; }};
            btn.onclick = () => scrollToBottom(true);
            doc.body.appendChild(btn);

            const updateBtnVisibility = () => {{
                const container = getScrollContainer();
                if (!container) return;
                const distFromBottom = container.scrollHeight - container.scrollTop - container.clientHeight;
                btn.style.display = distFromBottom > 180 ? 'flex' : 'none';
            }};

            const container = getScrollContainer();
            if (container) {{
                container.addEventListener('scroll', updateBtnVisibility, {{ passive: true }});
            }}
            window.parent.addEventListener('scroll', updateBtnVisibility, {{ passive: true }});
        }}

        if ({scroll_flag}) {{
            setTimeout(() => scrollToBottom(true), 120);
            setTimeout(() => scrollToBottom(true), 500);
            setTimeout(() => scrollToBottom(true), 1100);
        }}
    }})();
    </script>
    """, height=0)


def render_chat_suggested_places(places_cards: list):
    """
    Hiển thị gợi ý từng địa điểm (3 địa điểm cho mỗi khu vực theo thứ tự câu từ):
    - Gom trọn nội dung gợi ý + Thời gian lý tưởng + Ảnh thực tế + Nút Google Maps vào chung 1 khung.
    """
    if not places_cards:
        return

    distinct_cities = []
    for p in places_cards:
        c = p.get("city", "")
        if c and c not in distinct_cities:
            distinct_cities.append(c)

    multi_city = len(distinct_cities) > 1
    current_city = None
    city_local_idx = 0

    for global_idx, p in enumerate(places_cards, start=1):
        city = p.get("city", "")
        if city != current_city:
            current_city = city
            city_local_idx = 1
            if multi_city:
                st.markdown(f"### 📍 Gợi ý điểm đến tại {city}")
        else:
            city_local_idx += 1

        display_idx = city_local_idx if multi_city else global_idx

        pid = int(p.get("id", -1))
        lat = p.get("lat")
        lon = p.get("lon")

        if (lat is None or lon is None) and pid in engine.df["id"].values:
            matched = engine.df[engine.df["id"] == pid].iloc[0]
            lat = float(matched["lat"])
            lon = float(matched["lon"])

        if lat is not None and lon is not None:
            gmaps_url = f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"
        else:
            q_str = urllib.parse.quote(f"{p['name']} {city}")
            gmaps_url = f"https://www.google.com/maps/search/?api=1&query={q_str}"

        with st.container(border=True):
            col_img, col_info = st.columns([1.15, 1.85], gap="medium")

            with col_img:
                local_imgs = get_exact_place_images(pid, p["name"], limit=1)
                if local_imgs:
                    st.image(local_imgs[0][0], use_container_width=True)
                elif p.get("image_url"):
                    st.image(p["image_url"], use_container_width=True)

            with col_info:
                st.markdown(f"#### ✨ Gợi ý {display_idx}: {p['name']} ({city})")
                st.caption(f"🏷️ Phân loại: `{p.get('category', 'Du lịch')}`")

                if p.get("description"):
                    st.write(p["description"])

                if p.get("ideal_time"):
                    st.markdown(f"⏰ **Thời gian lý tưởng:** {p['ideal_time']}")

                review_part = f' | *"{p["top_review"]}"*' if p.get("top_review") else ""
                st.markdown(f"📊 **Độ hài lòng:** **{p['sentiment_score']}%**{review_part}")

                st.link_button(
                    f"📍 Xem vị trí {p['name']} (Google Maps)",
                    url=gmaps_url,
                    type="primary",
                    use_container_width=True
                )


# ==========================================
# 4. CỬA SỔ CHI TIẾT & ĐỊNH VỊ BẢN ĐỒ
# ==========================================
@st.dialog("🗺️ Vị trí & Chỉ đường chi tiết", width="large")
def show_place_map_dialog(place_info: dict):
    display_city = format_display_city(place_info)
    st.subheader(f"{place_info['name']} ({display_city})")
    st.caption(
        f"🏷️ Phân loại: {place_info['category']} | "
        f"😊 Độ hài lòng du khách: {place_info['sentiment_score']}%"
    )
    st.write(place_info["description"])

    imgs = get_exact_place_images(int(place_info["id"]), place_info["name"], limit=3)
    if imgs:
        cols = st.columns(len(imgs))
        for col, (img_path, caption) in zip(cols, imgs):
            with col:
                st.image(img_path, caption=caption, use_container_width=True)

    lat = float(place_info["lat"])
    lon = float(place_info["lon"])
    m = build_google_map(lat, lon, place_info["name"], zoom=13)
    st_folium(m, use_container_width=True, height=360, returned_objects=[])

    gmaps_url = f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"
    st.link_button(
        "📍 Mở vị trí trực tiếp trên Google Maps",
        gmaps_url,
        use_container_width=True
    )


# ==========================================
# 5. THANH BÊN (SIDEBAR)
# ==========================================
with st.sidebar:
    st.title("Du lịch Việt Nam AI")
    st.caption("Hệ thống gợi ý điểm đến thông minh trên 34 Tỉnh/Thành.")
    st.divider()

    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Địa điểm", f"{len(engine.df)}")
    col_m2.metric("Tỉnh/Thành", f"{engine.df['city'].nunique()}")
    st.divider()

    st.subheader("💡 Gợi ý từ khóa tìm kiếm")
    st.markdown("""
- *Biển đảo hoang sơ, nước trong xanh*
- *Săn mây núi rừng, khí hậu mát lạnh*
- *Di tích lịch sử, văn hóa tâm linh*
- *Du lịch miệt vườn sông nước, ẩm thực*
    """)
    st.divider()

    # Thu gọn API Key để không làm rối người dùng phổ thông
    with st.expander("⚙️ Cài đặt nâng cao (Tùy chọn)"):
        gemini_api_key = st.text_input(
            "🔑 Gemini API Key",
            type="password",
            placeholder="Nhập key để dùng AI Online...",
            help="Mặc định hệ thống chạy bằng Offline AI Engine tích hợp sẵn."
        )
# ==========================================
# 6. GIAO DIỆN CHÍNH & ĐIỀU HƯỚNG TAB
# ==========================================
st.title("🧭 Khám phá & Gợi ý Du lịch Việt Nam")

active_tab = st.radio(
    "Chọn chức năng",
    ["🔍 Tìm kiếm & Khám phá địa điểm", "🤖 Trợ lý AI Gợi ý Điểm đến"],
    horizontal=True,
    label_visibility="collapsed"
)

# ------------------------------------------
# CHẾ ĐỘ 1: TÌM KIẾM & KHÁM PHÁ ĐỊA ĐIỂM
# ------------------------------------------
if active_tab == "🔍 Tìm kiếm & Khám phá địa điểm":
    components.html("""
    <script>
        const btn = window.parent.document.getElementById('gemini-scroll-down-btn');
        if (btn) btn.style.display = 'none';
    </script>
    """, height=0)

    col_q, col_city = st.columns([2.2, 1])
    with col_q:
        user_query = st.text_input(
            "Bạn đang muốn tìm địa điểm du lịch như thế nào?",
            placeholder="Ví dụ: Biển đẹp hoang sơ, núi non săn mây, Cần Thơ, Sóc Trăng..."
        )
    with col_city:
        all_cities = ["Tất cả 34 Tỉnh/Thành"] + sorted(engine.df["city"].unique().tolist())
        selected_city = st.selectbox("Khu vực (34 Tỉnh/Thành)", all_cities)

    city_filter = "Tất cả" if selected_city == "Tất cả 34 Tỉnh/Thành" else selected_city
    q_clean = user_query.strip()

    # Dùng chung logic nhận diện tỉnh mới & tỉnh cũ (từ cột old_province) với Chatbot
    matched_city = None
    matched_old_province = None
    remaining_query = q_clean
    if city_filter == "Tất cả" and q_clean:
        detected = chatbot._detect_ordered_locations(q_clean)
        if detected:
            matched_loc = detected[0]
            matched_city = matched_loc["province"]
            matched_old_province = matched_loc.get("old_province")
            q_low = q_clean.lower()
            kw = matched_loc.get("matched_keyword", "")
            remaining_query = q_low.replace(matched_city.lower(), "").replace(kw, "").strip()
            if matched_old_province:
                st.caption(f"ℹ️ Đang hiển thị địa điểm thuộc **{matched_old_province}** (nay thuộc **{matched_city}**).")
            elif matched_loc["label"] != matched_city:
                st.caption(f"ℹ️ Đã tự động quy chiếu sang khu vực **{matched_loc['label']}**.")

    effective_city = matched_city if matched_city else city_filter

    if matched_old_province and "old_province" in engine.df.columns:
        results_df = engine.df[
            engine.df["old_province"].fillna("").astype(str).str.strip().str.lower()
            == matched_old_province.lower()
        ].sort_values(by="sentiment_score", ascending=False).head(10)
    elif effective_city != "Tất cả":
        if remaining_query:
            results_df = engine.search_by_query(query=remaining_query, city_filter=effective_city, top_k=10)
        else:
            results_df = engine.df[engine.df["city"] == effective_city].sort_values(
                by="sentiment_score", ascending=False
            ).head(10)
    elif q_clean:
        results_df = engine.search_by_query(query=q_clean, city_filter="Tất cả", top_k=10)
    else:
        results_df = engine.df.sort_values(by="sentiment_score", ascending=False).head(10)

    if results_df.empty:
        st.warning("Không tìm thấy địa điểm phù hợp. Hãy thử từ khóa khác nhé!")
    else:
        valid_ids = results_df["id"].tolist()
        if "selected_place_id" not in st.session_state or st.session_state["selected_place_id"] not in valid_ids:
            st.session_state["selected_place_id"] = valid_ids[0]

        left_col, right_col = st.columns([1.05, 1.15], gap="large")

        with left_col:
            st.subheader(f"📍 Danh sách địa điểm đề xuất ({len(results_df)} kết quả)")

            for _, row in results_df.iterrows():
                pid = int(row["id"])
                display_city = format_display_city(row)
                is_selected = (pid == st.session_state["selected_place_id"])
                card_class = "place-card-selected" if is_selected else "place-card"
                prefix_icon = "✅ " if is_selected else ""

                with st.container():
                    st.markdown('<span class="card-click-anchor"></span>', unsafe_allow_html=True)
                    st.markdown(f"""
                    <div class="{card_class}">
                        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                            <div>
                                <div style="font-size:19px; font-weight:700; color:#ffffff;">
                                    {prefix_icon}{row['name']} ({display_city})
                                </div>
                                <div class="meta-tag">🏷️ Phân loại: {row['category']}</div>
                            </div>
                            <div>
                                <div class="score-label">Độ hài lòng</div>
                                <div class="score-badge">{row['sentiment_score']}%</div>
                            </div>
                        </div>
                        <div class="desc-text">{row['description']}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    if st.button("Chọn địa điểm", key=f"sel_{pid}", use_container_width=True):
                        st.session_state["selected_place_id"] = pid
                        st.rerun()

                if st.button("🗺️ Xem chi tiết & Định vị bản đồ", key=f"map_{pid}", use_container_width=True):
                    show_place_map_dialog(row.to_dict())

                st.markdown("<div style='margin-bottom: 10px;'></div>", unsafe_allow_html=True)

        with right_col:
            active_row = results_df[results_df["id"] == st.session_state["selected_place_id"]].iloc[0]
            active_id = int(active_row["id"])
            active_name = active_row["name"]
            active_display_city = format_display_city(active_row)

            st.subheader(f"🧭 Khám phá: {active_name} ({active_display_city})")

            m_right = build_google_map(
                float(active_row["lat"]),
                float(active_row["lon"]),
                active_name,
                zoom=13
            )
            st_folium(
                m_right,
                key=f"main_map_{active_id}",
                use_container_width=True,
                height=340,
                returned_objects=[]
            )

            st.subheader("📸 Hình ảnh tư liệu thực tế")
            place_images = get_exact_place_images(active_id, active_name, limit=3)

            if place_images:
                img_cols = st.columns(len(place_images))
                for col, (img_path, caption) in zip(img_cols, place_images):
                    with col:
                        st.image(img_path, caption=caption, use_container_width=True)
            else:
                st.info(f"Chưa có ảnh trong thư mục data/images/{active_id}/. Hãy chạy download_images.py.")

# ------------------------------------------
# CHẾ ĐỘ 2: CHATBOT AI GỢI Ý ĐIỂM ĐẾN
# ------------------------------------------
else:
    col_chat_head, col_clear_btn = st.columns([4, 1])
    with col_chat_head:
        st.subheader("🤖 Trợ lý AI Gợi ý Điểm đến Du lịch Việt Nam")
        st.caption("Hỏi về các tỉnh/thành muốn đi, đặc trưng trải nghiệm, thời gian lý tưởng để ghé thăm...")
    with col_clear_btn:
        st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Làm mới chat", use_container_width=True):
            st.session_state["chat_history"] = [
                {
                    "role": "assistant",
                    "content": "Xin chào! Mình là trợ lý du lịch Việt Nam AI. Bạn đang muốn đi tỉnh/thành nào hoặc thích trải nghiệm kiểu nào (biển đảo, núi rừng, văn hóa, ẩm thực) để mình gợi ý các điểm đến nổi bật kèm thời gian lý tưởng nhé?",
                    "places": []
                }
            ]
            st.rerun()

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": "Xin chào! Mình là trợ lý du lịch Việt Nam AI. Bạn đang muốn đi tỉnh/thành nào hoặc thích trải nghiệm kiểu nào (biển đảo, núi rừng, văn hóa, ẩm thực) để mình gợi ý các điểm đến nổi bật kèm thời gian lý tưởng nhé?",
                "places": []
            }
        ]

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_chat_suggested_places(msg.get("places", []))

    prompt = st.chat_input(
        "Nhập câu hỏi (VD: Du lịch ở Cần Thơ 2 đến 3 ngày sau đó đi An Giang cỡ 2 ngày)..."
    )

    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt, "places": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Đang phân tích nhu cầu và tìm kiếm địa điểm phù hợp..."):
                reply, suggested_places = chatbot.ask(prompt, api_key=gemini_api_key)
                st.markdown(reply)
                render_chat_suggested_places(suggested_places)

        st.session_state["chat_history"].append({
            "role": "assistant",
            "content": reply,
            "places": suggested_places
        })
        inject_chat_autoscroll_and_button(trigger_scroll=True)
    else:
        inject_chat_autoscroll_and_button(trigger_scroll=False)