import os
import re
import json
import time
import random
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

os.makedirs("models", exist_ok=True)
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


def split_into_smart_chunks(text: str, max_chars: int = 380):
    """Chia đoạn văn dài thành các mẩu nhỏ 2-3 câu để mô hình nhúng nắm bắt trọn vẹn 100% thông tin"""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]
    if not sentences:
        return [text.strip()]

    chunks = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def augment_sentences(samples):
    """Tăng cường dữ liệu ngữ nghĩa có kiểm soát giúp chống học vẹt"""
    prefixes = ["Mình muốn ", "Tư vấn giúp mình ", "Đang tìm ", "Cho hỏi ", "Gợi ý ", ""]
    suffixes = [" thì nên đi đâu?", " hợp lý nhất.", " giúp mình nhé.", " ở Việt Nam", ""]
    augmented = list(samples)
    for text, label in samples:
        for _ in range(2):
            p = random.choice(prefixes)
            s = random.choice(suffixes)
            new_t = f"{p}{text[0].lower() + text[1:]}{s}".strip()
            if new_t != text:
                augmented.append((new_t, label))
    return list(set(augmented))


def load_external_knowledge_and_nlu():
    """Đọc, chia nhỏ thông minh và hợp nhất dữ liệu từ train/valid_vietnam_tourism.json và metadata.jsonl"""
    kb_records = []
    mined_style_samples = []

    # 1. Nạp dữ liệu SQuAD từ train_vietnam_tourism.json & valid_vietnam_tourism.json
    for split_file in ["data/train_vietnam_tourism.json", "data/valid_vietnam_tourism.json"]:
        if os.path.exists(split_file):
            with open(split_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            is_valid = "valid" in split_file
            for article in raw.get("data", []):
                title = article.get("title", "").strip()
                for para in article.get("paragraphs", []):
                    context = para.get("context", "").strip()
                    qas = para.get("qas", [])

                    if context:
                        chunks = split_into_smart_chunks(context, max_chars=380)
                        for chunk in chunks:
                            # Tìm câu hỏi mẫu khớp nhất với mẩu chunk này
                            matched_q = ""
                            matched_a = ""
                            for qa in qas:
                                ans_list = qa.get("answers", [])
                                if ans_list and ans_list[0].get("text", "") in chunk:
                                    matched_q = qa.get("question", "")
                                    matched_a = ans_list[0].get("text", "")
                                    break
                            if not matched_q and qas:
                                matched_q = qas[0].get("question", "")

                            kb_records.append({
                                "source": "tourism_guide",
                                "split": "valid" if is_valid else "train",
                                "title": title,
                                "text": chunk,
                                "full_context": context[:600],
                                "sample_q": matched_q,
                                "sample_a": matched_a,
                                "image_path": ""
                            })

                    if not is_valid:
                        for qa in qas:
                            q_text = qa.get("question", "").strip()
                            q_low = q_text.lower()
                            if any(w in q_low for w in ["ẩm thực", "món ăn", "đặc sản", "phở", "bánh", "hải sản", "nấu ăn"]):
                                mined_style_samples.append((q_text, "food"))
                            elif any(w in q_low for w in ["di tích", "lịch sử", "văn hóa", "lễ hội", "chùa", "triều đại", "làng nghề", "truyền thống"]):
                                mined_style_samples.append((q_text, "culture"))
                            elif any(w in q_low for w in ["trekking", "hang động", "núi", "phiêu lưu", "khám phá", "thác"]):
                                mined_style_samples.append((q_text, "explore"))
                            elif any(w in q_low for w in ["biển", "nghỉ dưỡng", "thư giãn", "bãi biển", "yên bình"]):
                                mined_style_samples.append((q_text, "relax"))

    # 2. Nạp dữ liệu VQA & Ảnh thực tế từ metadata.jsonl
    if os.path.exists("data/metadata.jsonl"):
        image_groups = {}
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
                img_path = os.path.join("data", "dataset", img_name) if img_name else ""
                if img_path and not os.path.exists(img_path):
                    alt_path = os.path.join("data", "dataset", os.path.basename(img_name))
                    img_path = alt_path if os.path.exists(alt_path) else ""

                q = item.get("question", "").strip()
                a = item.get("answer", "").strip()
                raw_diff = item.get("difficulty", 1)
                try:
                    diff = int(raw_diff)
                except (ValueError, TypeError):
                    diff = 3 if str(raw_diff).lower() in ["hard", "medium", "khó", "trung bình"] else 1

                if a and len(a) > 20:
                    key = img_name if img_name else a[:40]
                    if key not in image_groups:
                        image_groups[key] = {
                            "source": "vqa_heritage",
                            "split": item.get("split", "train"),
                            "title": q,
                            "texts": [],
                            "sample_q": q,
                            "sample_a": a,
                            "image_path": img_path
                        }
                    if a not in image_groups[key]["texts"]:
                        image_groups[key]["texts"].append(a)
                    if diff >= 3:
                        image_groups[key]["title"] = q
                        image_groups[key]["sample_a"] = a

        for grp in image_groups.values():
            combined_text = " ".join(grp["texts"][:2])
            kb_records.append({
                "source": grp["source"],
                "split": grp["split"],
                "title": grp["title"],
                "text": combined_text,
                "full_context": combined_text,
                "sample_q": grp["sample_q"],
                "sample_a": grp["sample_a"],
                "image_path": grp["image_path"]
            })

    return kb_records, mined_style_samples


def build_sentiment_dataset():
    """Tập dữ liệu đánh giá du lịch tiếng Việt cân bằng 50-50"""
    base_data = [
        ("Cảnh đẹp tuyệt vời không khí trong lành rất đáng đi", 1),
        ("Dịch vụ tốt nhân viên nhiệt tình đồ ăn ngon giá hợp lý", 1),
        ("Không gian yên tĩnh nhiều cây xanh thích hợp nghỉ dưỡng", 1),
        ("Săn mây buổi sáng đẹp xuất sắc chụp ảnh góc nào cũng chill", 1),
        ("Biển xanh cát trắng nước trong vắt hải sản tươi ngon", 1),
        ("Kiến trúc cổ kính trang nghiêm mang đậm bản sắc lịch sử", 1),
        ("Trải nghiệm đi thuyền ngắm cảnh cực kỳ thư giãn và thú vị", 1),
        ("Khí hậu mát mẻ quanh năm cảnh núi non hùng vĩ choáng ngợp", 1),
        ("Quán cà phê view thung lũng siêu đẹp đồ uống đậm đà", 1),
        ("Người dân thân thiện mến khách không gian thanh bình", 1),
        ("Đường đi thuận tiện bãi đậu xe rộng rãi sạch sẽ", 1),
        ("Hoàng hôn trên biển đẹp ngỡ ngàng lãng mạn vô cùng", 1),
        ("Món ăn địa phương đậm đà hương vị giá cả phải chăng", 1),
        ("Khuôn viên được bảo tồn rất tốt nhiều góc chụp ảnh nghệ thuật", 1),
        ("Đi cáp treo ngắm toàn cảnh rừng núi từ trên cao rất thích", 1),
        ("Không quá đông đúc yên bình thích hợp để chữa lành cuối tuần", 1),
        ("Nước suối mát lạnh rừng nguyên sinh hoang sơ kỳ thú", 1),
        ("Hướng dẫn viên am hiểu kiến thức kể chuyện rất cuốn hút", 1),
        ("Phòng nghỉ sạch sẽ thoáng mát nhìn thẳng ra đồi thông", 1),
        ("Lễ hội văn hóa đặc sắc rực rỡ sắc màu rất đáng trải nghiệm", 1),
        ("Đường đi quá xấu và xa xôi mệt mỏi không có gì đặc sắc", 0),
        ("Quá đông đúc chen chúc ồn ào mất hết không gian yên tĩnh", 0),
        ("Giá vé và dịch vụ chặt chém đắt đỏ không xứng đáng với chất lượng", 0),
        ("Rác thải nhiều nước đục không sạch sẽ như trên hình quảng cáo", 0),
        ("Nhân viên phục vụ kém thái độ khó chịu chờ đợi quá lâu", 0),
        ("Thời tiết thất thường mưa suốt không ngắm được cảnh gì cả", 0),
        ("Cơ sở vật chất xuống cấp cũ kỹ thiếu chỗ đậu xe", 0),
        ("Đồ ăn nguội lạnh giá cao phục vụ thiếu chuyên nghiệp", 0),
        ("Không gian chật hẹp bí bách không có góc chụp ảnh đẹp", 0),
        ("Thất vọng vì dịch vụ kém xa kỳ vọng ban đầu", 0),
        ("Kẹt xe tắc đường hàng tiếng đồng hồ rất mệt mỏi", 0),
        ("Hàng rong chèo kéo khách liên tục gây cảm giác khó chịu", 0),
        ("Nhà vệ sinh bẩn thiếu nước sinh hoạt cực kỳ bất tiện", 0),
        ("Cảnh quan bị bê tông hóa mất hết vẻ đẹp tự nhiên vốn có", 0),
        ("Quán nước mở nhạc quá to không thể trò chuyện hay thư giãn", 0),
        ("Bãi biển nhiều rác nhựa không có người dọn dẹp", 0),
        ("Đặt phòng trước nhưng tới nơi lại báo hết phòng rất thiếu uy tín", 0),
        ("Thức ăn không tươi hải sản bị ươn ăn vào đau bụng", 0),
        ("Giá gửi xe chặt chém gấp nhiều lần ngày thường", 0),
        ("Đi một lần cho biết chứ chắc chắn không bao giờ quay lại", 0),
    ]
    if os.path.exists("data/places.csv"):
        df_places = pd.read_csv("data/places.csv")
        for revs in df_places["reviews"].dropna():
            for r in str(revs).split("|"):
                if r.strip():
                    base_data.append((r.strip(), 1))

    df = pd.DataFrame(augment_sentences(base_data), columns=["text", "label"]).drop_duplicates("text")
    pos_df, neg_df = df[df["label"] == 1], df[df["label"] == 0]
    n = min(len(pos_df), len(neg_df))
    return pd.concat([pos_df.sample(n, random_state=RANDOM_SEED), neg_df.sample(n, random_state=RANDOM_SEED)]).sample(frac=1.0, random_state=RANDOM_SEED)


def build_multi_dimension_datasets(mined_style_samples):
    """Xây dựng dữ liệu huấn luyện đa chiều kết hợp dữ liệu khai thác từ kho tri thức"""
    base_style = [
        ("nghỉ dưỡng yên tĩnh chữa lành thư giãn cuối tuần", "relax"),
        ("không gian xanh mát mẻ uống cà phê ngắm cảnh chill", "relax"),
        ("resort homestay view đẹp tách biệt ồn ào", "relax"),
        ("biển xanh cát trắng hoàng hôn bình minh tuyệt đẹp", "relax"),
        ("tìm bãi biển đẹp để nghỉ ngơi tắm biển", "relax"),
        ("săn mây leo núi trekking khám phá thiên nhiên hùng vĩ", "explore"),
        ("chinh phục đỉnh núi hang động thác nước hoang sơ", "explore"),
        ("cắm trại chèo thuyền kayak lặn ngắm san hô", "explore"),
        ("du lịch mạo hiểm xuyên rừng nguyên sinh", "explore"),
        ("di tích lịch sử bảo tàng chùa chiền văn hóa cổ kính", "culture"),
        ("làng nghề truyền thống phố cổ kiến trúc xưa", "culture"),
        ("tìm hiểu lịch sử lễ hội truyền thống bản sắc dân tộc", "culture"),
        ("ăn sập đặc sản địa phương chợ đêm hải sản tươi ngon", "food"),
        ("thưởng thức ẩm thực miệt vườn trái cây đặc sản", "food"),
        ("quán ăn ngon món đặc trưng vùng miền", "food"),
        ("chụp ảnh sống ảo check in góc đẹp lung linh", "checkin"),
        ("địa điểm chụp hình đẹp nổi tiếng giới trẻ", "checkin"),
        ("tọa độ ngắm cảnh đẹp lưu giữ kỷ niệm", "checkin"),
    ]
    if mined_style_samples:
        df_mined = pd.DataFrame(mined_style_samples, columns=["text", "label"]).drop_duplicates("text")
        for lbl, grp in df_mined.groupby("label"):
            for txt in grp["text"].head(12):
                base_style.append((txt, lbl))

    style_samples = augment_sentences(base_style)

    budget_samples = augment_sentences([
        ("kinh tế eo hẹp sinh viên đi tiết kiệm giá rẻ", "low"),
        ("ngân sách dưới 2 triệu đồng khoảng 1 triệu rưỡi", "low"),
        ("chi phí thấp miễn phí vé tham quan ăn uống bình dân", "low"),
        ("đi phượt bụi chi phí tối ưu giá sinh viên", "low"),
        ("kinh tế cỡ 3 triệu đến 5 triệu đồng", "medium"),
        ("ngân sách tầm trung khoảng 4 triệu tự túc thoải mái", "medium"),
        ("chi phí vừa phải hợp lý cho chuyến đi ngắn ngày", "medium"),
        ("tầm 3 đến 4 triệu cho chuyến du lịch cuối tuần", "medium"),
        ("tài chính dư dả trên 7 triệu đồng nghỉ dưỡng cao cấp", "high"),
        ("ngân sách 10 triệu sang chảnh resort 5 sao dịch vụ tốt", "high"),
        ("chi phí không giới hạn muốn trải nghiệm hạng sang", "high"),
    ])

    duration_samples = augment_sentences([
        ("đi về trong ngày sáng đi chiều về", "1_day"),
        ("chỉ có 1 ngày rảnh rỗi muốn đi chơi gần", "1_day"),
        ("tour 1 ngày tham quan ngắn gọn", "1_day"),
        ("lịch trình 2 ngày 1 đêm cuối tuần", "2_3_days"),
        ("đi chơi 3 ngày 2 đêm trọn vẹn", "2_3_days"),
        ("nghỉ lễ ngắn ngày khoảng 2 đến 3 hôm", "2_3_days"),
        ("kỳ nghỉ dài ngày 4 ngày 3 đêm hoặc 5 ngày", "long_trip"),
        ("đi xuyên Việt hoặc nghỉ dưỡng cả tuần lễ", "long_trip"),
        ("lịch trình 5 ngày 4 đêm khám phá nhiều nơi", "long_trip"),
    ])

    companion_samples = augment_sentences([
        ("đi du lịch một mình solo chữa lành tự do", "solo"),
        ("độc hành một mình tìm nơi yên bình", "solo"),
        ("đi với người yêu cặp đôi lãng mạn kỷ niệm", "couple"),
        ("tuần trăng mật hẹn hò hai đứa", "couple"),
        ("đi cùng gia đình có trẻ nhỏ và ba mẹ lớn tuổi", "family"),
        ("du lịch đại gia đình nhiều thế hệ nghỉ dưỡng", "family"),
        ("đi theo nhóm bạn thân tụ tập vui chơi chụp ảnh", "friends"),
        ("team building hội bạn thân quẩy hết mình", "friends"),
    ])

    return (
        pd.DataFrame(style_samples, columns=["text", "label"]),
        pd.DataFrame(budget_samples, columns=["text", "label"]),
        pd.DataFrame(duration_samples, columns=["text", "label"]),
        pd.DataFrame(companion_samples, columns=["text", "label"]),
    )


def train_mlp_classifier(embedder, df, name):
    """Huấn luyện mạng Neural MLP có Early Stopping & L2 Regularization chống học vẹt"""
    X = embedder.encode(df["text"].tolist(), show_progress_bar=False)
    y = df["label"].values
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=0.02,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        max_iter=800,
        random_state=RANDOM_SEED,
    )
    mlp.fit(X, y)
    acc = round(accuracy_score(y, mlp.predict(X)) * 100, 2)
    print(f"   - Đã train xong bộ phân loại [{name}]: Độ chính xác = {acc}% | Các nhãn: {mlp.classes_.tolist()}")
    return mlp


def run_full_training():
    start_time = time.time()
    print("=" * 72)
    print("HUẤN LUYỆN HỆ THỐNG AI DU LỊCH HYBRID RAG + VQA + NLU")
    print("=" * 72)

    embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    print("\n[1/4] Chia nhỏ thông minh & hợp nhất kho tri thức từ JSON & JSONL...")
    kb_records, mined_style_samples = load_external_knowledge_and_nlu()
    print(f" -> Đã tạo {len(kb_records)} mẩu tri thức tinh gọn (Smart Chunks).")

    # 2. Train Sentiment Model + 5-Fold Cross-Validation
    print("\n[2/4] Huấn luyện & Kiểm định chéo 5-Fold mô hình Sentiment...")
    df_sent = build_sentiment_dataset()
    X_emb = embedder.encode(df_sent["text"].tolist(), show_progress_bar=False)
    y_sent = df_sent["label"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_train, cv_val = [], []
    for tr_idx, va_idx in skf.split(X_emb, y_sent):
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_SEED)
        clf.fit(X_emb[tr_idx], y_sent[tr_idx])
        cv_train.append(accuracy_score(y_sent[tr_idx], clf.predict(X_emb[tr_idx])))
        cv_val.append(accuracy_score(y_sent[va_idx], clf.predict(X_emb[va_idx])))

    X_tr, X_te, y_tr, y_te = train_test_split(X_emb, y_sent, test_size=0.2, random_state=RANDOM_SEED, stratify=y_sent)
    final_sent = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_SEED)
    final_sent.fit(X_tr, y_tr)
    y_pred = final_sent.predict(X_te)

    test_acc = round(accuracy_score(y_te, y_pred) * 100, 2)
    prec, rec, f1, _ = precision_recall_fscore_support(y_te, y_pred, average="weighted")
    overfit_gap = round(abs(np.mean(cv_train) - np.mean(cv_val)) * 100, 2)
    final_sent.fit(X_emb, y_sent)

    sentiment_artifact = {
        "classifier": final_sent,
        "metrics": {
            "cv_train_accuracy": round(np.mean(cv_train) * 100, 2),
            "cv_val_accuracy": round(np.mean(cv_val) * 100, 2),
            "overfit_gap": overfit_gap,
            "test_accuracy": test_acc,
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "confusion_matrix": confusion_matrix(y_te, y_pred).tolist(),
            "total_samples": len(df_sent),
            "knowledge_base_chunks": len(kb_records)
        }
    }
    joblib.dump(sentiment_artifact, "models/sentiment_model.pkl")
    print(f" -> Sentiment Test Accuracy: {test_acc}% | Overfit Gap: {overfit_gap}%")

    # 3. Train 4 mô hình nhận diện nhu cầu đa chiều cho Chatbot
    print("\n[3/4] Huấn luyện 4 mạng Neural MLP nhận diện Nhu cầu, Ngân sách, Thời gian, Đối tượng...")
    df_style, df_budget, df_duration, df_companion = build_multi_dimension_datasets(mined_style_samples)
    nlu_models = {
        "style": train_mlp_classifier(embedder, df_style, "Nhu cầu trải nghiệm"),
        "budget": train_mlp_classifier(embedder, df_budget, "Mức ngân sách"),
        "duration": train_mlp_classifier(embedder, df_duration, "Thời gian đi"),
        "companion": train_mlp_classifier(embedder, df_companion, "Đối tượng đồng hành"),
    }
    joblib.dump(nlu_models, "models/nlu_models.pkl")

    # 4. Xây dựng chỉ mục kép Hybrid Search (Dense Vector + Sparse TF-IDF)
    print("\n[4/4] Xây dựng chỉ mục kép Hybrid Search (Vector Ngữ nghĩa + TF-IDF Từ khóa)...")
    if os.path.exists("data/places.csv"):
        df_p = pd.read_csv("data/places.csv")
        rich_texts = (
            df_p["name"] + " - " + df_p["city"] + " (" + df_p["category"] + "): " +
            df_p["description"] + ". Đánh giá: " + df_p["reviews"]
        ).tolist()
        np.save("models/place_embeddings.npy", embedder.encode(rich_texts, show_progress_bar=False))

    if kb_records:
        kb_texts = [f"{r['title']}. {r['text']}" for r in kb_records]
        kb_embeddings = embedder.encode(kb_texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        np.save("models/knowledge_embeddings.npy", kb_embeddings)

        # Tạo thêm bộ chỉ mục từ khóa TF-IDF để bắt chuẩn xác 100% tên địa danh, di tích, món ăn
        tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)
        tfidf_matrix = tfidf_vectorizer.fit_transform(kb_texts)
        joblib.dump({"vectorizer": tfidf_vectorizer, "matrix": tfidf_matrix}, "models/knowledge_tfidf.pkl")

        with open("models/knowledge_base.json", "w", encoding="utf-8") as f:
            json.dump(kb_records, f, ensure_ascii=False)

        # Kiểm định chất lượng truy xuất Hybrid (0.65 Vector + 0.35 TF-IDF) trên tập Validation
        valid_indices = [i for i, r in enumerate(kb_records) if r["split"] == "valid" and r["sample_q"]]
        if valid_indices:
            eval_idx = valid_indices[:150]
            q_list = [kb_records[i]["sample_q"] for i in eval_idx]
            q_vecs = embedder.encode(q_list, show_progress_bar=False, normalize_embeddings=True)
            dense_sims = np.matmul(q_vecs, kb_embeddings.T)
            sparse_sims = (tfidf_vectorizer.transform(q_list) @ tfidf_matrix.T).toarray()
            hybrid_sims = 0.65 * dense_sims + 0.35 * sparse_sims

            hits = sum(1 for row_idx, target_idx in enumerate(eval_idx) if target_idx in np.argsort(hybrid_sims[row_idx])[-3:])
            hit_rate = round((hits / len(eval_idx)) * 100, 2)
            sentiment_artifact["metrics"]["rag_hybrid_hit_at_3"] = hit_rate
            print(f" -> Kiểm định Hybrid RAG trên tập Validation (Hit@3): {hit_rate}%")

    with open("models/training_report.json", "w", encoding="utf-8") as f:
        json.dump(sentiment_artifact["metrics"], f, ensure_ascii=False, indent=4)

    print(f"\nHOÀN TẤT TRONG {round(time.time() - start_time, 2)} GIÂY! Đã lưu toàn bộ tại thư mục models/")


if __name__ == "__main__":
    run_full_training()