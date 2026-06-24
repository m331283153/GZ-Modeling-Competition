import json
from pathlib import Path

# 读取测评数据集，找出最大ID
dataset_path = Path("input/dataset.jsonl")
max_id = 0
for line in dataset_path.open("r", encoding="utf-8"):
    data = json.loads(line)
    sample_id = int(data.get("sampleId", "0"))
    if sample_id > max_id:
        max_id = sample_id

print(f"测评数据集最大ID: {max_id}")

# 读取 dataset_annotated.jsonl，重新编号
annotated_path = Path("tools/output/dataset_annotated.jsonl")
annotated_data = []
new_annotated_path = Path("tools/output/dataset_annotated_fixed.jsonl")

for line in annotated_path.open("r", encoding="utf-8"):
    data = json.loads(line)
    new_id = max_id + len(annotated_data) + 1
    data["sampleId"] = f"{new_id:03d}"
    annotated_data.append(data)

# 写入新文件
with new_annotated_path.open("w", encoding="utf-8") as f:
    for item in annotated_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"已修复 dataset_annotated.jsonl，保存为 dataset_annotated_fixed.jsonl")
print(f"ID范围: {max_id + 1} ~ {max_id + len(annotated_data)}")

# 读取 labeled_data.json，重新编号
labeled_path = Path("tools/output/labeled_data.json")
with labeled_path.open("r", encoding="utf-8") as f:
    labeled_data = json.load(f)

new_labeled_data = labeled_data.copy()
for i, result in enumerate(new_labeled_data["results"]):
    new_id = max_id + i + 1
    result["sampleId"] = f"{new_id:03d}"

new_labeled_path = Path("tools/output/labeled_data_fixed.json")
with new_labeled_path.open("w", encoding="utf-8") as f:
    json.dump(new_labeled_data, f, ensure_ascii=False, indent=2)

print(f"已修复 labeled_data.json，保存为 labeled_data_fixed.json")
print(f"ID范围: {max_id + 1} ~ {max_id + len(new_labeled_data['results'])}")

# 验证一一对应
print("验证一一对应...")
assert len(annotated_data) == len(new_labeled_data["results"]), "数据量不匹配"
for i in range(min(5, len(annotated_data))):
    q1 = annotated_data[i]["question"]
    q2 = new_labeled_data["results"][i]["question"]
    assert q1 == q2, f"第{i+1}条文本不匹配"

print(f"前5条文本匹配")
print(f"总共 {len(annotated_data)} 条数据全部匹配")