import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from math import radians, sin, cos, sqrt, atan2

# Cập nhật trong recommender.py
TRAINING_REVIEWS = [
    ("Cảnh đẹp xuất sắc, không khí trong lành mát mẻ rất đáng đi", 1),
    ("Dịch vụ chuyên nghiệp, đồ ăn hải sản tươi ngon giá hợp lý", 1),
    ("Không gian yên tĩnh, view ngắm hoàng hôn cực kỳ lãng mạn", 1),
    ("Kiến trúc cổ kính uy nghiêm, chụp ảnh góc nào cũng đẹp", 1),
    ("Nước biển trong xanh như ngọc bích, bãi cát trắng mịn", 1),
    ("Người dân thân thiện hiếu khách, trải nghiệm rất thú vị", 1),
    ("Săn mây buổi sáng đẹp như chốn bồng lai tiên cảnh", 1),
    ("Khuôn viên xanh mát, sạch sẽ, thích hợp thư giãn cuối tuần", 1),
    ("Đồ uống ngon, quán trang trí mộc mạc ấm cúng", 1),
    ("Đáng đồng tiền bát gạo, nhất định sẽ quay lại lần sau", 1),
    ("Rất hài lòng với chuyến đi, mọi thứ đều tuyệt vời", 1),
    ("Hùng vĩ choáng ngợp, kỳ quan thiên nhiên tuyệt đẹp", 1),
    ("Phố đi bộ đông vui nhộn nhịp, mang đậm nét văn hóa", 1),
    ("Nơi tuyệt vời để tìm hiểu lịch sử và chụp ảnh áo dài", 1),
    ("Cảm giác chạm tay vào cột mốc cực kỳ tự hào", 1),
    ("Bản làng thơ mộng, thuê đồ dân tộc chụp ảnh cực đẹp", 1),
    ("Chèo kayak qua các hang động rất thú vị", 1),
    ("Ngồi thuyền ngắm cảnh núi non sông nước cực kỳ thư giãn", 1),
    ("Cô lái đò thân thiện kể chuyện lịch sử rất hay", 1),
    ("Cảnh đẹp tựa chốn tiên cảnh không góc chết", 1),
    ("View nhìn xuống thung lũng ban đêm siêu đẹp và thơ mộng", 1),
    ("Khí hậu mát mẻ sương mù rất thích, kiến trúc độc đáo", 1),
    ("Buổi tối lên đèn lồng lung linh huyền ảo, ẩm thực rất ngon", 1),
    ("Trải nghiệm ăn sáng uống cà phê trên sông rất đáng thử", 1),
    ("Tượng Phật uy nghiêm, đi cáp treo ngắm cảnh từ trên cao rất đẹp", 1),
    ("Đường đi quá xa và dốc, leo lên rất mệt mỏi", 0),
    ("Đông đúc chen lấn ồn ào, mất hết không gian yên tĩnh", 0),
    ("Giá vé và đồ ăn quá đắt đỏ so với chất lượng dịch vụ", 0),
    ("Trời nắng nóng gay gắt, ít cây xanh che bóng mát", 0),
    ("Rác thải nhiều, nước hơi đục và không sạch như quảng cáo", 0),
    ("Phục vụ chậm chạp, thái độ nhân viên chưa nhiệt tình", 0),
    ("Khu du lịch xuống cấp, không có gì đặc sắc để chơi", 0),
    ("Chờ đợi cáp treo quá lâu, trải nghiệm khá tệ", 0),
    ("Đường xá khó đi, bụi bặm và thiếu biển chỉ dẫn", 0),
    ("Không gian chật hẹp, bí bách và quá ồn ào", 0),
    ("Thất vọng vì cảnh thực tế khác xa hình ảnh trên mạng", 0),
    ("Mưa lạnh sương mù dày đặc không nhìn thấy gì cả", 0),
    ("Quá nhiều hàng rong chèo kéo khách gây khó chịu", 0),
    ("Nhà vệ sinh bẩn, cơ sở vật chất cũ kỹ thiếu bảo trì", 0),
    ("Đồ ăn nguội ngắt, không tươi và phục vụ quá kém", 0),
    ("Bãi giữ xe chặt chém giá cao, thái độ bảo vệ cộc cằn", 0),
    ("Cảnh quan bị bê tông hóa mất hết vẻ đẹp tự nhiên", 0),
    ("Nước biển đục ngầu, nhiều rác dạt vào bờ", 0),
    ("Quán đông ồn ào, chờ nước gần tiếng đồng hồ", 0),
    ("Đi vào ngày lễ tắc đường kẹt cứng không di chuyển nổi", 0)
]


class TravelRecommender:
    def __init__(self, csv_path="data/places.csv"):
        self.df = pd.read_csv(csv_path)

        # 1. Huấn luyện mô hình Machine Learning phân tích cảm xúc
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.sentiment_model = LogisticRegression(C=5.0, max_iter=1000)
        self.sentiment_accuracy = self._train_sentiment_model()

        # 2. Tải mô hình NLP đa ngôn ngữ trích xuất đặc trưng ngữ nghĩa
        self.embed_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

        self.df['combined_text'] = (
                self.df['name'] + " - " +
                self.df['city'] + " - " +
                self.df['category'] + ": " +
                self.df['description']
        )
        self.embeddings = self.embed_model.encode(self.df['combined_text'].tolist())

        # 3. Dự đoán điểm uy tín cho từng địa điểm bằng mô hình vừa train
        self.df['sentiment_score'] = self.df['reviews'].apply(self._predict_place_reputation)

    def _train_sentiment_model(self):
        """Huấn luyện mô hình phân loại cảm xúc tích cực/tiêu cực"""
        texts = [item[0] for item in TRAINING_REVIEWS]
        labels = [item[1] for item in TRAINING_REVIEWS]

        X = self.vectorizer.fit_transform(texts)
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.25, random_state=42)

        self.sentiment_model.fit(X_train, y_train)
        y_pred = self.sentiment_model.predict(X_test)

        # Huấn luyện lại trên toàn bộ tập mẫu để đạt hiệu năng cao nhất khi suy luận
        self.sentiment_model.fit(X, labels)
        return round(accuracy_score(y_test, y_pred) * 100, 1)

    def _predict_place_reputation(self, reviews_str):
        """Tính xác suất tích cực trung bình của các bình luận thuộc địa điểm"""
        if pd.isna(reviews_str) or not str(reviews_str).strip():
            return 80.0

        reviews = [r.strip() for r in str(reviews_str).split('|') if r.strip()]
        X_rev = self.vectorizer.transform(reviews)
        # Lấy xác suất thuộc lớp 1 (Tích cực)
        probs = self.sentiment_model.predict_proba(X_rev)[:, 1]
        return round(float(np.mean(probs)) * 100, 1)

    def _haversine(self, lat1, lon1, lat2, lon2):
        """Tính khoảng cách địa lý (km) giữa 2 tọa độ GPS"""
        R = 6371.0
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
        c = 2 * atan2(sqrt(a), sqrt(1 - a))
        return round(R * c, 1)

    def search_by_query(self, query, city_filter="Tất cả", top_k=5):
        """Tìm kiếm ngữ nghĩa kết hợp trọng số uy tín (Hybrid Ranking)"""
        query_embedding = self.embed_model.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        results = self.df.copy()
        results['similarity'] = similarities
        # Điểm tổng hợp = 75% độ khớp ngữ nghĩa + 25% điểm uy tín cảm xúc
        results['final_score'] = (0.75 * results['similarity']) + (0.25 * (results['sentiment_score'] / 100.0))

        if city_filter != "Tất cả":
            results = results[results['city'] == city_filter]

        results = results.sort_values(by='final_score', ascending=False).head(top_k)
        return results

    def recommend_similar(self, place_id, top_k=4):
        """Gợi ý các địa điểm tương tự hoặc gần kề"""
        idx = self.df[self.df['id'] == place_id].index[0]
        target_place = self.df.iloc[idx]

        sim_scores = cosine_similarity([self.embeddings[idx]], self.embeddings)[0]

        results = self.df.copy()
        results['similarity'] = sim_scores
        results['distance_km'] = results.apply(
            lambda row: self._haversine(target_place['lat'], target_place['lon'], row['lat'], row['lon']),
            axis=1
        )

        results = results[results['id'] != place_id]
        results = results.sort_values(by='similarity', ascending=False).head(top_k)
        return results