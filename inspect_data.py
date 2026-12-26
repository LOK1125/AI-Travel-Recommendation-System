import json

with open('data/train_vietnam_tourism.json', 'r', encoding='utf-8') as f:
    train_data = json.load(f)

print("Các khóa (keys) chính:", list(train_data.keys()))

for k, v in train_data.items():
    if isinstance(v, list):
        print(f"Key '{k}' là một danh sách gồm {len(v)} phần tử. Mẫu đầu tiên:")
        print(json.dumps(v[0], ensure_ascii=False, indent=2))
    else:
        print(f"Key '{k}': {str(v)[:300]}...")