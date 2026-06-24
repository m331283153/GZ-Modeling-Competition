#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import json
import sys
import io
from pathlib import Path

# 设置标准输出编码为UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 类别标签映射
LABEL_MAP = {
    "3社会稳定": 3,
    "5危安": 5,
    "涉警": 1,
    "1涉警": 1,
    "3社会稳定": 3,
    "5危安": 5
}

# 文件映射
FILE_MAP = {
    "3社会稳定(0).xls": 3,
    "5.危安.xlsx": 5,
    "涉警.xlsx": 1
}


def convert_excel_to_json(excel_file: str, output_dir: Path):
    """
    将 Excel 文件转换为 JSON 格式
    """
    file_path = Path(excel_file)

    if not file_path.exists():
        print(f"   [SKIP] 文件不存在: {excel_file}")
        return [], []

    try:
        # 读取 Excel 文件
        if file_path.suffix == '.xls':
            df = pd.read_excel(file_path, engine='xlrd')
        else:
            df = pd.read_excel(file_path, engine='openpyxl')

        # 检查列名
        print(f"   [INFO] {excel_file} - 列数: {len(df.columns)}, 行数: {len(df)}")

        # 标准化列名（处理编码问题）
        columns = [col.strip() for col in df.columns]
        print(f"   列名标准化: {columns}")

        # 查找文本列和标签列
        text_col = None
        label_col = None

        for col in df.columns:
            col_str = str(col).strip()
            col_lower = col_str.lower()
            if 'text' in col_lower or '内容' in col_str or '文本' in col_str or '问题' in col_str:
                text_col = col
            elif '标签' in col_str or 'label' in col_lower or '答案' in col_str or 'answer' in col_lower or '结果' in col_str or 'output' in col_lower:
                label_col = col

        # 默认列名逻辑
        if not text_col:
            text_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
            print(f"   [INFO] 默认文本列: {text_col}")

        if not label_col:
            label_col = df.columns[2] if len(df.columns) > 2 else (df.columns[1] if len(df.columns) > 1 else None)
            print(f"   [INFO] 默认标签列: {label_col}")
            label_col = df.columns[1] if len(df.columns) > 1 else None

        print(f"   文本列: {text_col}, 标签列: {label_col}")

        # 获取文件对应的标签
        file_label = FILE_MAP.get(file_path.name)
        if not file_label:
            print(f"   ⚠️ 未找到文件对应的标签，使用文件名推断")

        # 转换数据
        dataset = []
        labeled_data = []

        for idx, row in df.iterrows():
            sample_id = f"{idx + 1:03d}"

            # 获取文本
            text = str(row[text_col]).strip()

            # 获取标签
            if label_col:
                label_value = row[label_col]
                label = str(label_value).strip()
            else:
                label = str(file_label) if file_label else ""

            # 创建数据集记录（不含答案）
            dataset.append({
                "sampleId": sample_id,
                "question": text
            })

            # 创建标注数据（含答案）
            labeled_data.append({
                "sampleId": sample_id,
                "question": text,
                "answer": label
            })

        print(f"   [OK] 转换完成，共 {len(dataset)} 条数据")
        return dataset, labeled_data

    except Exception as e:
        print(f"   [ERROR] 处理 {excel_file} 时出错: {e}")
        import traceback
        traceback.print_exc()
        return [], []


def main():
    project_root = Path(__file__).parent

    # Excel 文件列表
    excel_files = [
        "3社会稳定(0).xls",
        "5.危安.xlsx",
        "涉警.xlsx"
    ]

    all_dataset = []
    all_labeled = []

    # 处理每个 Excel 文件
    for excel_file in excel_files:
        dataset, labeled = convert_excel_to_json(excel_file, project_root)
        all_dataset.extend(dataset)
        all_labeled.extend(labeled)

    # 保存结果
    output_dir = project_root / "output"
    output_dir.mkdir(exist_ok=True)

    # 保存待评测数据集（不含答案）
    dataset_file = output_dir / "dataset_annotated.jsonl"
    with open(dataset_file, 'w', encoding='utf-8') as f:
        for item in all_dataset:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    # 保存标注数据（含答案）
    labeled_file = output_dir / "labeled_data.json"
    labeled_result = {
        "results": all_labeled
    }
    with open(labeled_file, 'w', encoding='utf-8') as f:
        json.dump(labeled_result, f, ensure_ascii=False, indent=2)

    # 统计信息
    label_count = {}
    for item in all_labeled:
        label = item['answer']
        label_count[label] = label_count.get(label, 0) + 1

    print("\n" + "=" * 60)
    print("转换完成！")
    print(f"  待评测数据集: {dataset_file} (共 {len(all_dataset)} 条)")
    print(f"  标注数据文件: {labeled_file} (共 {len(all_labeled)} 条)")
    print(f"\n  标签分布:")
    for label, count in sorted(label_count.items()):
        print(f"    标签 {label}: {count} 条")
    print("=" * 60)


if __name__ == "__main__":
    main()