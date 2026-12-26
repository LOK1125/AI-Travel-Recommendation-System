import os
import re
import json
import joblib
import numpy as np
import pandas as pd
import requests
from media_service import fetch_real_place_images, _image_to_base64_uri


class TravelChatbot:
    def __init__(self, recommender_engine):
        self.engine = recommender_engine
        self.encoder = getattr(
            recommender_engine,
            "embed_model",
            getattr(recommender_engine, "embedder", getattr(recommender_engine, "model", None))
        )
        self.cities = self.engine.df['city'].unique().tolist()

        if "old_province" in self.engine.df.columns:
            self.old_provinces = (
                self.engine.df["old_province"]
                .fillna("")
                .astype(str)
                .str.strip()
                .loc[lambda s: s != ""]
                .unique()
                .tolist()
            )
        else:
            self.old_provinces = []

        self.kb_records = []
        self.kb_embeddings = None
        self.kb_tfidf = None
        if os.path.exists("models/knowledge_base.json") and os.path.exists("models/knowledge_embeddings.npy"):
            try:
                with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
                    self.kb_records = json.load(f)
                self.kb_embeddings = np.load("models/knowledge_embeddings.npy")
                if os.path.exists("models/knowledge_tfidf.pkl"):
                    self.kb_tfidf = joblib.load("models/knowledge_tfidf.pkl")
            except Exception:
                self.kb_records = []
                self.kb_embeddings = None
                self.kb_tfidf = None

    def _clean_truncated_text(self, text: str) -> str:
        """Cắt gọn về dấu kết thúc câu gần nhất nếu đoạn tư liệu bị cụt giữa chừng chữ"""
        t = (text or "").strip()
        if not t:
            return ""
        if t.endswith((".", "!", "?", "”", '"', ")")):
            return t
        last_end = max(t.rfind("."), t.rfind("!"), t.rfind("?"))
        if last_end > len(t) * 0.4:
            return t[:last_end + 1].strip()
        return t

    def _is_knowledge_qa_intent(self, prompt: str) -> bool:
        """Phân biệt câu hỏi tra cứu kiến thức/văn hóa với câu hỏi gợi ý điểm đến"""
        p = prompt.lower()
        qa_triggers = [
            "giới thiệu", "kể cho", "là gì", "ở đâu", "kiến trúc", "lịch sử", "ý nghĩa",
            "thời điểm", "mùa nào", "tháng mấy", "đặc sản", "món ăn", "ẩm thực", "văn hóa",
            "lễ hội", "tìm hiểu", "thông tin về", "thánh địa"
        ]
        trip_triggers = [
            "ngày", "đêm", "triệu", "ngân sách", "chi phí", "lịch trình",
            "đi đâu", "tư vấn", "gia đình", "người yêu", "nhóm bạn", "du lịch", "gợi ý"
        ]
        has_qa = any(w in p for w in qa_triggers)
        has_trip = any(w in p for w in trip_triggers)
        return has_qa and not has_trip

    def _ensure_kb_loaded(self):
        if not self.kb_records and os.path.exists("models/knowledge_base.json") and os.path.exists(
                "models/knowledge_embeddings.npy"):
            try:
                with open("models/knowledge_base.json", "r", encoding="utf-8") as f:
                    self.kb_records = json.load(f)
                self.kb_embeddings = np.load("models/knowledge_embeddings.npy")
                if os.path.exists("models/knowledge_tfidf.pkl"):
                    self.kb_tfidf = joblib.load("models/knowledge_tfidf.pkl")
            except Exception:
                pass

    def retrieve_knowledge_chunks(self, user_query: str, top_k: int = 3):
        """Truy xuất lai (Hybrid Search: 55% Vector ngữ nghĩa + 45% Từ khóa TF-IDF)"""
        self._ensure_kb_loaded()
        if not self.kb_records or self.kb_embeddings is None or self.encoder is None:
            return []

        q_vec = self.encoder.encode([user_query], show_progress_bar=False, normalize_embeddings=True)[0]
        dense_scores = np.matmul(self.kb_embeddings, q_vec)

        if self.kb_tfidf is not None:
            q_sparse = self.kb_tfidf["vectorizer"].transform([user_query])
            sparse_scores = (q_sparse @ self.kb_tfidf["matrix"].T).toarray()[0]
            final_scores = 0.55 * dense_scores + 0.45 * sparse_scores
        else:
            final_scores = dense_scores

        top_indices = np.argsort(final_scores)[::-1][:top_k * 3]
        results = []
        seen_texts = set()
        for idx in top_indices:
            score = float(final_scores[idx])
            if score >= 0.22:
                rec = dict(self.kb_records[idx])
                sig = rec["text"][:80]
                if sig in seen_texts:
                    continue
                seen_texts.add(sig)
                rec["relevance_score"] = min(99.9, round(score * 120, 1))
                results.append(rec)
                if len(results) >= top_k:
                    break
        return results

    def _detect_ordered_locations(self, prompt: str):
        """
        Trích xuất TẤT CẢ tỉnh cũ (từ cột old_province), địa danh nổi tiếng và 34 tỉnh/thành mới,
        sắp xếp chính xác theo thứ tự xuất hiện trong câu hỏi của người dùng.
        """
        prompt_lower = prompt.lower()
        sub_region_map = {
            "đà lạt": ("Lâm Đồng", "Đà Lạt", "Lâm Đồng"),
            "mũi né": ("Lâm Đồng", "Mũi Né", "Lâm Đồng"),
            "phan thiết": ("Lâm Đồng", "Mũi Né", "Lâm Đồng"),
            "tà đùng": ("Lâm Đồng", "Tà Đùng", "Lâm Đồng"),
            "phú quốc": ("An Giang", "Phú Quốc", "An Giang"),
            "hội an": ("TP. Đà Nẵng", "Hội An", "TP. Đà Nẵng"),
            "bà nà": ("TP. Đà Nẵng", "Bà Nà", "TP. Đà Nẵng"),
            "quy nhơn": ("Gia Lai", "Quy Nhơn", "Gia Lai"),
            "pleiku": ("Gia Lai", "Pleiku", "Gia Lai"),
            "nha trang": ("Khánh Hoà", "Nha Trang", "Khánh Hoà"),
            "vĩnh hy": ("Khánh Hoà", "Vịnh Vĩnh Hy", "Khánh Hoà"),
            "sa pa": ("Lào Cai", "Sa Pa", "Lào Cai"),
            "sapa": ("Lào Cai", "Sa Pa", "Lào Cai"),
            "mù cang chải": ("Lào Cai", "Mù Cang Chải", "Lào Cai"),
            "hà giang": ("Tuyên Quang", "Hà Giang", "Tuyên Quang"),
            "vũng tàu": ("TP. Hồ Chí Minh", "Vũng Tàu", "TP. Hồ Chí Minh"),
            "sài gòn": ("TP. Hồ Chí Minh", None, "TP. Hồ Chí Minh"),
            "cái răng": ("TP. Cần Thơ", "Cái Răng", "TP. Cần Thơ"),
            "ninh kiều": ("TP. Cần Thơ", "Ninh Kiều", "TP. Cần Thơ"),
            "mỹ sơn": ("TP. Đà Nẵng", "Mỹ Sơn", "TP. Đà Nẵng"),
        }

        matches = []

        # 1. Quét trực tiếp các tỉnh cũ từ cột old_province trong CSV
        for old_p in self.old_provinces:
            old_low = old_p.lower()
            pos = prompt_lower.find(old_low)
            if pos != -1:
                parent_city = (
                    self.engine.df.loc[
                        self.engine.df["old_province"].fillna("").astype(str).str.strip().str.lower() == old_low,
                        "city"
                    ].iloc[0]
                )
                matches.append((pos, parent_city, None, f"{old_p} – {parent_city}", old_low, old_p))

        # 2. Quét địa danh nổi tiếng
        for keyword, (province, sub_kw, label) in sub_region_map.items():
            pos = prompt_lower.find(keyword)
            if pos != -1:
                matches.append((pos, province, sub_kw, label, keyword, None))

        # 3. Quét 34 tỉnh/thành mới
        for city in self.cities:
            clean_name = city.replace("TP. ", "").lower()
            pos = prompt_lower.find(clean_name)
            if pos != -1:
                matches.append((pos, city, None, city, clean_name, None))

        matches.sort(key=lambda x: x[0])

        ordered_locs = []
        seen_keys = set()
        for _, province, sub_kw, label, matched_kw, old_prov in matches:
            dedup_key = f"old:{old_prov}" if old_prov else f"city:{province}"
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                ordered_locs.append({
                    "province": province,
                    "old_province": old_prov,
                    "sub_keyword": sub_kw,
                    "label": label,
                    "matched_keyword": matched_kw,
                })

        return ordered_locs

    def _extract_explicit_user_preferences(self, prompt: str):
        """
        CHỈ trích xuất những thông tin người dùng thực sự nhập vào.
        Tuyệt đối không tự ý gán ghép (gia đình / cặp đôi / ngân sách) nếu người dùng không nêu.
        """
        prompt_lower = prompt.lower()

        companion = None
        if any(w in prompt_lower for w in ["gia đình", "ba mẹ", "bố mẹ", "con nhỏ", "trẻ em", "người lớn tuổi", "ông bà"]):
            companion = "gia đình"
        elif any(w in prompt_lower for w in ["người yêu", "cặp đôi", "vợ chồng", "hẹn hò", "trăng mật", "2 người"]):
            companion = "cặp đôi"
        elif any(w in prompt_lower for w in ["một mình", "độc hành", "solo", "tự túc 1 mình"]):
            companion = "đi một mình"
        elif any(w in prompt_lower for w in ["nhóm bạn", "bạn bè", "hội bạn", "đồng nghiệp", "team"]):
            companion = "nhóm bạn"

        style = None
        if any(w in prompt_lower for w in ["nghỉ dưỡng", "thư giãn", "yên tĩnh", "resort", "chữa lành"]):
            style = "nghỉ dưỡng, thư giãn"
        elif any(w in prompt_lower for w in ["ẩm thực", "ăn uống", "đặc sản", "món ngon", "chợ nổi"]):
            style = "thưởng thức ẩm thực địa phương"
        elif any(w in prompt_lower for w in ["văn hóa", "lịch sử", "di tích", "chùa", "tâm linh", "bảo tàng"]):
            style = "tham quan văn hóa, di tích"
        elif any(w in prompt_lower for w in ["check-in", "chụp ảnh", "sống ảo", "ngắm cảnh"]):
            style = "ngắm cảnh đẹp, chụp ảnh"
        elif any(w in prompt_lower for w in ["khám phá", "trải nghiệm", "săn mây", "biển", "núi", "thiên nhiên"]):
            style = "khám phá thiên nhiên"

        exact_budget = None
        m_budget = re.search(r'(\d+(?:[.,]\d+)?)\s*(?:triệu|tr\b)', prompt_lower)
        if m_budget:
            exact_budget = float(m_budget.group(1).replace(',', '.'))

        return {
            "companion": companion,
            "style": style,
            "exact_budget": exact_budget,
        }

    def _infer_ideal_time(self, name: str, category: str, description: str) -> str:
        """Gợi ý thời gian lý tưởng để ghé thăm từng địa điểm dựa trên đặc trưng tự nhiên"""
        text = f"{name} {category} {description}".lower()

        if "chợ nổi" in text:
            return "Sáng sớm (05:30 – 07:30) khi ghe xuồng họp chợ nhộn nhịp nhất"
        if any(w in text for w in ["tràm", "rừng ngập mặn", "búng bình thiên", "nổi"]):
            return "Mùa nước nổi (tháng 8 – tháng 11) hoặc sáng sớm (06:30 – 09:30) mát mẻ, nhiều chim cò"
        if any(w in text for w in ["săn mây", "đỉnh", "fansipan", "đèo", "tà xùa"]):
            return "Sáng sớm (05:30 – 08:30) để săn mây, hoặc từ tháng 10 – tháng 4 năm sau trời trong"
        if any(w in text for w in ["bến ninh kiều", "cầu", "phố cổ", "phố đi bộ", "chợ đêm", "hồ xuân hương", "hồ hoàn kiếm"]):
            return "Chiều muộn đến tối (16:30 – 21:30) không khí mát mẻ, lên đèn lung linh"
        if any(w in text for w in ["biển", "đảo", "vịnh", "bãi", "san hô", "nam du", "phú quốc", "côn đảo"]):
            return "Mùa khô nắng đẹp (tháng 11 – tháng 4), đẹp nhất vào sáng sớm hoặc chiều hoàng hôn"
        if any(w in text for w in ["chùa", "thiền viện", "miếu", "nhà thờ", "tâm linh", "di tích", "dinh", "hoàng thành", "bảo tàng"]):
            return "Buổi sáng (07:30 – 10:30) hoặc chiều mát (14:30 – 17:00), không gian thanh tịnh"
        if any(w in text for w in ["vườn", "cù lao", "sinh thái", "miệt vườn", "trái cây"]):
            return "Mùa trái cây chín rộ (tháng 5 – tháng 8) hoặc buổi sáng (08:00 – 11:00) nắng dịu"
        return "Buổi sáng (07:30 – 10:30) hoặc chiều mát (15:00 – 17:30) thời tiết dễ chịu"

    def _filter_candidates_by_theme(self, df, q_low: str):
        """Lọc ưu tiên theo từ khóa môi trường nếu người dùng nêu rõ"""
        if df.empty:
            return df
        if any(w in q_low for w in ["biển", "đảo", "vịnh", "tắm biển"]):
            sea_df = df[
                df['category'].str.contains("Biển|Đảo", case=False, na=False) |
                df['description'].str.contains("biển|đảo|vịnh|cát trắng", case=False, na=False)
            ]
            if not sea_df.empty:
                return sea_df
        elif any(w in q_low for w in ["núi", "săn mây", "đỉnh", "thác", "rừng"]):
            mnt_df = df[
                df['category'].str.contains("Thiên nhiên|Khám phá", case=False, na=False) |
                df['description'].str.contains("núi|mây|đèo|thác|rừng", case=False, na=False)
            ]
            if not mnt_df.empty:
                return mnt_df
        return df

    def retrieve_context(self, user_query: str, per_city_k: int = 3):
        """
        Truy xuất địa điểm:
        - Nếu không nhắc tỉnh/thành: lấy 3 địa điểm phù hợp nhất toàn quốc.
        - Nếu nhắc tỉnh cũ: lọc trực tiếp từ cột old_province.
        - Nếu nhắc 1 hoặc nhiều tỉnh/thành: gợi ý ĐỦ 3 địa điểm cho MỖI khu vực,
          giữ nguyên thứ tự người dùng nhắc tới.
        """
        ordered_locs = self._detect_ordered_locations(user_query)
        q_low = user_query.lower()

        if not ordered_locs:
            results = self.engine.search_by_query(user_query, city_filter="Tất cả", top_k=20)
            results = self._filter_candidates_by_theme(results, q_low)
            return results.head(per_city_k), []

        target_locs = ordered_locs
        selected_rows = []
        used_ids = set()

        for loc in target_locs:
            old_p = loc.get("old_province")
            if old_p and "old_province" in self.engine.df.columns:
                sub_df = self.engine.df[
                    self.engine.df["old_province"].fillna("").astype(str).str.strip().str.lower()
                    == old_p.lower()
                ].copy()
                if "sentiment_score" in sub_df.columns:
                    sub_df = sub_df.sort_values(by="sentiment_score", ascending=False)
                sub_df = self._filter_candidates_by_theme(sub_df, q_low)
            else:
                sub_df = self.engine.search_by_query(user_query, city_filter=loc["province"], top_k=15)
                sub_df = self._filter_candidates_by_theme(sub_df, q_low)

                if loc["sub_keyword"] and not sub_df.empty:
                    exact_sub = sub_df[
                        sub_df['name'].str.contains(loc["sub_keyword"], case=False, na=False) |
                        sub_df['description'].str.contains(loc["sub_keyword"], case=False, na=False)
                    ]
                    if len(exact_sub) >= per_city_k:
                        sub_df = exact_sub

            count = 0
            for _, r in sub_df.iterrows():
                if r["id"] not in used_ids:
                    selected_rows.append(r)
                    used_ids.add(r["id"])
                    count += 1
                    if count >= per_city_k:
                        break

        if not selected_rows:
            fallback_df = self.engine.search_by_query(user_query, city_filter="Tất cả", top_k=per_city_k)
            return fallback_df, ordered_locs

        final_df = pd.DataFrame(selected_rows).reset_index(drop=True)
        return final_df, target_locs

    def _attach_real_images(self, results_df):
        places_with_imgs = []
        for _, row in results_df.iterrows():
            wiki_q = row.get('wiki_query', row['name'])
            custom_imgs = row.get('custom_images', None)
            imgs = fetch_real_place_images(wiki_q, row['name'], row['city'], custom_imgs)

            valid_img = None
            if imgs:
                for item in imgs:
                    candidate = item[0] if isinstance(item, (list, tuple)) else (item.get("url") if isinstance(item, dict) else item)
                    if isinstance(candidate, str) and (candidate.startswith("http") or candidate.startswith("data:image")):
                        valid_img = candidate
                        break

            ideal_time = self._infer_ideal_time(
                str(row["name"]),
                str(row["category"]),
                str(row["description"])
            )

            old_p = str(row.get("old_province", "")).strip()
            if old_p.lower() == "nan":
                old_p = ""
            display_city = f"{old_p} – {row['city']}" if old_p else row["city"]

            places_with_imgs.append({
                "id": int(row["id"]),
                "name": row["name"],
                "city": display_city,
                "category": row["category"],
                "description": row["description"],
                "ideal_time": ideal_time,
                "sentiment_score": row["sentiment_score"],
                "top_review": str(row["reviews"]).split("|")[0].strip(),
                "image_url": valid_img,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
            })
        return places_with_imgs

    def generate_offline_response(self, user_query: str, places_list: list, kb_chunks: list, ordered_locs: list, prefs: dict) -> str:
        # Chế độ 1: Hỏi kiến thức văn hóa / di tích
        if self._is_knowledge_qa_intent(user_query) and kb_chunks:
            lines = ["Dưới đây là thông tin chi tiết mình tổng hợp được cho bạn:\n"]
            for idx, chunk in enumerate(kb_chunks, 1):
                raw_content = chunk.get("full_context") or chunk["text"]
                content = self._clean_truncated_text(raw_content)
                lines.append(f"**{idx}. {chunk['title']}**\n{content}\n")
            return "\n".join(lines)

        # Chế độ 2: Gợi ý điểm đến tự nhiên (KHÔNG tự ý gán ghép đối tượng / chi phí nếu người dùng không nhập)
        if not places_list and not kb_chunks:
            return "Mình chưa tìm thấy điểm đến nào thật sự khớp với mô tả. Bạn thử nói rõ hơn tỉnh/thành muốn đi hoặc sở thích (biển, núi, ẩm thực, tham quan) nhé!"

        extra_notes = []
        if prefs["companion"]:
            extra_notes.append(f"phù hợp đi cùng **{prefs['companion']}**")
        if prefs["style"]:
            extra_notes.append(f"ưu tiên trải nghiệm **{prefs['style']}**")
        if prefs["exact_budget"] is not None:
            extra_notes.append(f"mức chi phí khoảng **{prefs['exact_budget']:g} triệu đồng**")

        extra_clause = f" ({', '.join(extra_notes)})" if extra_notes else ""

        if ordered_locs:
            loc_names = " → ".join([loc["label"] for loc in ordered_locs])
            if len(ordered_locs) == 1:
                intro = (
                    f"Dưới đây là **3 địa điểm** nổi bật gợi ý cho chuyến đi **{loc_names}**{extra_clause}, "
                    f"kèm thời gian lý tưởng để bạn tham khảo:"
                )
            else:
                intro = (
                    f"Theo đúng thứ tự tuyến điểm **{loc_names}** bạn nhắc tới{extra_clause}, "
                    f"mình gợi ý **3 địa điểm nổi bật tại mỗi khu vực** kèm thời gian lý tưởng để ghé thăm:"
                )
        else:
            intro = (
                f"Dưới đây là **3 địa điểm** gợi ý phù hợp nhất dành cho bạn{extra_clause}, "
                f"kèm thời gian lý tưởng để trải nghiệm:"
            )

        if kb_chunks:
            clean_tip = self._clean_truncated_text(kb_chunks[0]['text'])
            if clean_tip:
                intro += f"\n\n💡 **Gợi ý thêm:** {clean_tip}"

        return intro

    def ask(self, user_query: str, api_key: str = ""):
        is_qa = self._is_knowledge_qa_intent(user_query)
        results_df, ordered_locs = self.retrieve_context(user_query, per_city_k=2 if is_qa else 3)
        kb_chunks = self.retrieve_knowledge_chunks(user_query, top_k=3 if is_qa else 1)
        prefs = self._extract_explicit_user_preferences(user_query)
        places_with_imgs = self._attach_real_images(results_df)

        for chunk in kb_chunks:
            img_p = chunk.get("image_path", "")
            if img_p and os.path.exists(img_p):
                b64_uri = _image_to_base64_uri(img_p)
                if b64_uri:
                    places_with_imgs.insert(0, {
                        "id": 9999,
                        "name": chunk["title"][:55],
                        "city": "Tư liệu Văn hóa",
                        "category": "Di tích & Kiến trúc",
                        "description": self._clean_truncated_text(chunk["text"]),
                        "ideal_time": "Quanh năm, thuận tiện nhất vào ban ngày",
                        "sentiment_score": chunk["relevance_score"],
                        "top_review": "Tư liệu thực tế Việt Nam",
                        "image_url": b64_uri,
                        "lat": None,
                        "lon": None,
                    })

        if api_key and api_key.strip():
            try:
                place_blocks = [
                    f"- {p['name']} ({p['city']}): {p['description']} | Thời gian lý tưởng: {p['ideal_time']}"
                    for p in places_with_imgs
                ]
                system_prompt = (
                    "Bạn là trợ lý gợi ý du lịch Việt Nam thân thiện, nói chuyện tự nhiên, dễ hiểu. "
                    "TUYỆT ĐỐI KHÔNG tự suy đoán khách đi cùng ai (không tự ý nói cặp đôi/gia đình nếu khách không nhắc). "
                    "Đây là gợi ý điểm đến kèm thời gian lý tưởng, KHÔNG phải lập lịch trình theo buổi. "
                    "Chỉ viết đoạn mở đầu ngắn gọn 2-3 câu tự nhiên (không lặp lại danh sách vì bên dưới đã có thẻ từng điểm):\n"
                    + "\n".join(place_blocks)
                )
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key.strip()}"
                payload = {
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_query}]}],
                    "generationConfig": {"temperature": 0.6}
                }
                res = requests.post(url, json=payload, timeout=15)
                res.raise_for_status()
                return res.json()["candidates"][0]["content"]["parts"][0]["text"], places_with_imgs
            except Exception:
                fallback = self.generate_offline_response(user_query, places_with_imgs, kb_chunks, ordered_locs, prefs)
                return fallback, places_with_imgs

        return self.generate_offline_response(user_query, places_with_imgs, kb_chunks, ordered_locs, prefs), places_with_imgs