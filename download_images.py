import os
import time
import pandas as pd
from icrawler.builtin import BingImageCrawler

CSV_PATH = os.path.join("data", "places.csv")
OUT_ROOT = os.path.join("data", "images")
IMAGES_PER_PLACE = 3  # Số ảnh tải cho mỗi địa điểm


def main():
    if not os.path.exists(CSV_PATH):
        print(f"❌ Không tìm thấy file {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    os.makedirs(OUT_ROOT, exist_ok=True)
    total = len(df)
    print(f"🚀 Bắt đầu tải ảnh cho {total} địa điểm từ {CSV_PATH}...\n")

    for idx, row in df.iterrows():
        place_id = str(row["id"]).strip()
        name = str(row["name"]).strip()
        city = str(row["city"]).strip()

        save_dir = os.path.join(OUT_ROOT, place_id)
        os.makedirs(save_dir, exist_ok=True)

        # Nếu thư mục đã có đủ ảnh thì bỏ qua (giúp chạy lại không mất công)
        existing = [
            f for f in os.listdir(save_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
        if len(existing) >= IMAGES_PER_PLACE:
            print(f"[{idx + 1}/{total}] ⏭️ Đã có ảnh: {name} (id={place_id})")
            continue

        query = f"{name} du lịch Việt Nam"
        print(f"[{idx + 1}/{total}] ⬇️ Đang tải: {query} -> {save_dir}")

        try:
            crawler = BingImageCrawler(
                storage={"root_dir": save_dir},
                downloader_threads=2
            )
            crawler.crawl(
                keyword=query,
                max_num=IMAGES_PER_PLACE,
                min_size=(400, 300),
                file_idx_offset=0
            )
        except Exception as e:
            print(f"   ⚠️ Lỗi khi tải {name}: {e}")

        time.sleep(0.5)

    print("\n✅ Hoàn tất! Toàn bộ ảnh đã được lưu vào thư mục data/images/<id>/")


if __name__ == "__main__":
    main()