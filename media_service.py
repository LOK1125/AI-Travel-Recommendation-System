import os
import json
import base64
import streamlit as st
import pandas as pd
import requests


def _image_to_base64_uri(img_path: str):
    """Chuyển file ảnh cục bộ thành chuỗi Data URI Base64"""
    try:
        ext = os.path.splitext(img_path)[1].lower().replace(".", "")
        if ext == "jpg":
            ext = "jpeg"
        with open(img_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/{ext};base64,{b64}"
    except Exception:
        return None


def _url_to_base64_uri(img_url: str, headers: dict):
    """Tải ảnh từ Internet qua Python (vượt chặn hotlink trình duyệt) và chuyển sang Base64"""
    try:
        r = requests.get(img_url, headers=headers, timeout=5)
        if r.status_code == 200 and r.content:
            ctype = r.headers.get("Content-Type", "image/jpeg")
            if "image" not in ctype:
                return None
            b64 = base64.b64encode(r.content).decode("utf-8")
            return f"data:{ctype};base64,{b64}"
    except Exception:
        pass
    return None


@st.cache_resource
def _load_local_image_index():
    """Lập chỉ mục ảnh cục bộ từ data/metadata.jsonl và thư mục data/dataset"""
    index = []
    if not os.path.exists("data/metadata.jsonl"):
        return index

    seen_imgs = set()
    with open("data/metadata.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            img_name = item.get("image_filename", "")
            if not img_name or img_name in seen_imgs:
                continue
            img_path = os.path.join("data", "dataset", img_name)
            if not os.path.exists(img_path):
                alt_path = os.path.join("data", "dataset", os.path.basename(img_name))
                img_path = alt_path if os.path.exists(alt_path) else ""
            if img_path:
                seen_imgs.add(img_name)
                searchable = f"{item.get('question', '')} {item.get('answer', '')}".lower()
                index.append((searchable, img_path))
    return index


def find_local_dataset_images(place_name, wiki_query, limit=4):
    """Tìm ảnh thực tế trong bộ dataset cục bộ khớp với tên địa danh và trả về Base64 URI"""
    index = _load_local_image_index()
    if not index:
        return []

    raw_keys = [place_name, wiki_query]
    if "-" in str(place_name):
        raw_keys.extend([part.strip() for part in str(place_name).split("-")])

    keywords = list(dict.fromkeys([k.strip().lower() for k in raw_keys if k and len(k.strip()) > 2]))
    matched = []
    for searchable, img_path in index:
        if any(kw in searchable for kw in keywords):
            uri = _image_to_base64_uri(img_path)
            if uri:
                matched.append((uri, f"Ảnh tư liệu thực tế: {place_name}"))
                if len(matched) >= limit:
                    break
    return matched


@st.cache_data(ttl=86400)
def fetch_real_place_images_v2(wiki_query, place_name, city_name, custom_images_str=None):
    """Lấy ảnh ưu tiên từ dữ liệu tùy chỉnh -> kho ảnh dataset cục bộ -> Wikipedia (đã chuyển Base64)"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AITravelProject/1.0"}

    if custom_images_str and pd.notna(custom_images_str) and str(custom_images_str).startswith("http"):
        urls = [u.strip() for u in str(custom_images_str).split("|") if u.strip()]
        res_custom = []
        for i, u in enumerate(urls):
            b64 = _url_to_base64_uri(u, headers)
            res_custom.append((b64 or u, f"Hình ảnh thực tế {i + 1} — {place_name}"))
        if res_custom:
            return res_custom

    images = find_local_dataset_images(place_name, wiki_query, limit=4)
    if len(images) >= 2:
        return images

    try:
        url_main = "https://vi.wikipedia.org/w/api.php"
        params_main = {
            "action": "query",
            "titles": wiki_query,
            "prop": "pageimages|images",
            "pithumbsize": 800,
            "imlimit": 8,
            "format": "json"
        }
        res = requests.get(url_main, params=params_main, headers=headers, timeout=5).json()
        pages = res.get("query", {}).get("pages", {})

        for _, page_data in pages.items():
            if "thumbnail" in page_data:
                thumb_url = page_data["thumbnail"]["source"]
                b64_thumb = _url_to_base64_uri(thumb_url, headers)
                if b64_thumb:
                    images.append((b64_thumb, f"Toàn cảnh thực tế: {place_name}"))

            for img_info in page_data.get("images", []):
                img_title = img_info["title"]
                if any(ext in img_title.lower() for ext in [".jpg", ".jpeg", ".png"]) and not any(
                        skip in img_title.lower() for skip in ["map", "location", "flag", "icon", "logo", "locator", "coat_of_arms"]):
                    params_img = {
                        "action": "query",
                        "titles": img_title,
                        "prop": "imageinfo",
                        "iiprop": "url",
                        "iiurlwidth": 800,
                        "format": "json"
                    }
                    res_img = requests.get(url_main, params=params_img, headers=headers, timeout=4).json()
                    for _, p_img in res_img.get("query", {}).get("pages", {}).items():
                        if "imageinfo" in p_img:
                            img_url = p_img["imageinfo"][0].get("thumburl") or p_img["imageinfo"][0].get("url")
                            if img_url:
                                b64_img = _url_to_base64_uri(img_url, headers)
                                if b64_img and b64_img not in [x[0] for x in images]:
                                    images.append((b64_img, f"Góc nhìn thực tế tại {place_name} ({city_name})"))
                            if len(images) >= 4:
                                break
                if len(images) >= 4:
                    break
    except Exception:
        pass

    # Fallback cuối cùng: lấy 1 ảnh bất kỳ từ kho dataset cục bộ nếu mạng/Wiki chặn
    if not images:
        index = _load_local_image_index()
        if index:
            uri = _image_to_base64_uri(index[0][1])
            if uri:
                images = [(uri, f"Cảnh đẹp Việt Nam - {place_name}")]

    return images


def fetch_real_place_images(wiki_query, place_name, city_name, custom_images_str=None):
    return fetch_real_place_images_v2(wiki_query, place_name, city_name, custom_images_str)


def get_travel_tips(category):
    cat = str(category).lower()
    if "biển" in cat:
        return {"time": "05:30 - 09:00 hoặc 15:30 - 18:00", "cost": "Miễn phí - 200.000đ (dịch vụ bãi biển)",
                "best_season": "Tháng 3 - Tháng 8 (nắng đẹp, biển êm)"}
    elif "cà phê" in cat:
        return {"time": "07:00 - 22:00", "cost": "45.000đ - 95.000đ / món",
                "best_season": "Buổi sáng sớm hoặc lúc hoàng hôn (16:30 - 18:00)"}
    elif "di tích" in cat or "lịch sử" in cat or "tâm linh" in cat or "văn hóa" in cat:
        return {"time": "07:30 - 17:30", "cost": "30.000đ - 150.000đ / vé tham quan",
                "best_season": "Quanh năm (nên mặc trang phục lịch sự)"}
    elif "thiên nhiên" in cat or "khám phá" in cat:
        return {"time": "05:00 - 17:00", "cost": "50.000đ - 750.000đ (tùy vé cáp treo/thuyền)",
                "best_season": "Sáng sớm để săn mây và tránh nắng gắt"}
    return {"time": "08:00 - 22:00", "cost": "100.000đ - 500.000đ",
            "best_season": "Cuối tuần hoặc các dịp lễ hội địa phương"}

def get_local_image_paths(place_name: str, wiki_query: str = "", limit: int = 3):
    """Lấy trực tiếp đường dẫn file ảnh có sẵn trong thư mục data/dataset"""
    index = _load_local_image_index()
    if not index:
        return []

    raw_keys = [place_name, wiki_query]
    if "-" in str(place_name):
        raw_keys.extend([p.strip() for p in str(place_name).split("-")])

    keywords = [k.strip().lower() for k in raw_keys if k and len(k.strip()) > 2]
    paths = []
    for searchable, img_path in index:
        if any(kw in searchable for kw in keywords) and os.path.exists(img_path):
            paths.append((img_path, f"Ảnh tư liệu: {place_name}"))
            if len(paths) >= limit:
                break

    # Nếu địa điểm chưa có ảnh trùng tên trong dataset, lấy ảnh đại diện từ dataset
    if not paths and index:
        for _, img_path in index[:limit]:
            if os.path.exists(img_path):
                paths.append((img_path, f"Hình ảnh du lịch Việt Nam"))
    return paths