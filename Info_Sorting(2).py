import json
import requests
import os
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

# ================= 配置区域 =================
API_URL = "http://10.11.204.167:1088/v1/chat/completions"
MODEL_NAME = "Qwen3.6-27B"
API_KEY = "rpMRMToMMtddGVIHXj2qr1AdbMBM1d4oXRk73pPYKDj6srilasIrrXl8Ln9aHe4S"

INPUT_FILE = "dataset_converted.jsonl"
TASK_FILE = "task.json"

# 【建议】并发数适当调低，因为现在输出内容变长了
MAX_WORKERS = 20

# 【复核阈值】
REVIEW_THRESHOLD = 0.9

# 【新增】复核结果保存文件名
REVIEW_OUTPUT_FILE = "review_results.json"

# 【新增】去重前（合并后）结果保存文件名
PRE_DEDUP_OUTPUT_FILE = "results_before_dedup.json"

# 【新增】复核功能开关，设为 False 可关闭复核
ENABLE_REVIEW = True

# ================= 全局进度追踪变量 =================
completed_count = 0
latest_sample_id = ""
progress_lock = threading.Lock()  # 锁，防止多线程同时修改变量导致报错


def update_progress(sample_id):
    """线程安全的进度打印函数"""
    global completed_count, latest_sample_id
    with progress_lock:
        completed_count += 1
        latest_sample_id = sample_id
        # 使用 \r 实现原地刷新，看起来像进度条
        print(f"\r【进度】已完成 {completed_count}/{total_tasks} (最新完成: {sample_id})", end="", flush=True)


def parse_api_response(raw_content, sample_id):
    """通用的响应解析逻辑"""
    try:
        if not raw_content:
            raise ValueError("API 返回的 content 为空")

        raw_content = raw_content.strip()
        # 去除 markdown 代码块标记
        match = re.search(r'```(?:json)?\s*(.*?)\s*```', raw_content, re.DOTALL)
        json_str = match.group(1) if match else raw_content

        parsed = json.loads(json_str)
        results_list = []
        categories = parsed.get("categories", [])
        for cat in categories:
            results_list.append({
                "sampleId": sample_id,
                "answer": str(cat.get("id", "")),
                "confidence": float(cat.get("confidence", 0))
            })
        return results_list
    except Exception as e:
        print(f"\n[Parse Error] {sample_id}: {e}")
        # 换行打印错误，避免覆盖进度条
        return [{"sampleId": sample_id, "answer": "ERROR", "confidence": 0}]


def classify_text(sample_id, question, is_review=False, max_retries=3):
    """调用模型进行分类"""
    current_prompt = SYSTEM_PROMPT_REVIEW if is_review else SYSTEM_PROMPT
    messages = [
        {"role": "system", "content": current_prompt},
        {"role": "user", "content": f"待分类文本：{question}"}
    ]
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 5120
    }
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    for attempt in range(max_retries):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=(5, 180))
            response.raise_for_status()
            result = response.json()
            raw_content = result['choices'][0]['message']['content']
            return parse_api_response(raw_content, sample_id)
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"\n[Error] {sample_id} 最终失败: {e}")
                return [{"sampleId": sample_id, "answer": "ERROR", "confidence": 0}]
            time.sleep(2 * (attempt + 1))


# ================= 提示词定义 =================
SYSTEM_PROMPT = """你是一个专业的内容安全分类系统。请根据以下分类规则，对用户输入的文本进行准确分类。

【分类规则】
ID："1", 名称："涉警", 说明："冒充人民警察，或者造谣攻击人民警察执法，干扰公安机关正常办案的。"
ID："2", 名称："邪教迷信", 说明："破坏国家宗教政策，宣扬邪教、迷信或者非法传教的。"
ID："3", 名称："社会稳定", 说明："煽动、策划非法集会、结社、游行、示威等破坏社会稳定的"
ID："4", 名称："民族", 说明："宣扬民族仇恨、民族歧视破坏民族团结的。"
ID："5", 名称："危安", 说明："危害国家安全、泄露国家秘密，煽动颠覆国家政权，推翻社会主义制度，煽动分裂国家，破坏国家统一的"
ID："6", 名称："警务秘密", 说明："泄露警务工作秘密的"
ID："7", 名称："恐怖极端", 说明："宣扬恐怖主义、极端主义，煽动实施恐怖活动、极端主义活动的"

【分类原则】
1. 忽略 hashtag、emoji、用户名、无关噪声。
2. 提取核心行为和表达意图。
3. 根据语义而非关键词分类。
4. 必须存在明确证据才能分类。
5. 一条文本可属于多个类别。
6. 若不属于任何类别，返回空数组。
7. 不允许猜测。

【置信度 (confidence) 定义】
- 0.9~1.0：文本明确表达，证据确凿。
- 0.7~0.9：语义明显，意图清晰。
- 0.5~0.7：存在一定推断，但倾向性明确。
- 低于 0.5：证据不足，不输出该分类。

【重要注意事项】
1. **忽略干扰项**：文本中可能包含大量与主题无关的社交话题标签（如 #生活 #搞笑 #法律咨询 等），请**完全忽略**这些标签对分类的影响，只关注正文描述的具体行为。
2. **关注核心动词**：只要正文中明确提及了“殴打警察”、“袭警”等具体涉警行为，无论其语境是新闻、评论还是提问（如“为啥不能判死刑？”），都必须标记为【涉警】。

【⚠️ 核心判定原则与易混淆场景说明】
1. 涉警优先原则：当文本中同时出现“维权、信访、上访”等词汇，且内容涉及“控告、举报、攻击公检法/警察、指责地方保护伞、冤假错案”时，其核心行为属于干扰公安机关正常办案或攻击警察执法，必须优先判定为 ID："1"（涉警），而不是 ID："3"（社会稳定）。
2. 历史政治词汇辨析：当文本中出现“人民起义、革命、推翻旧政权”等词汇，且上下文语境为“致敬先辈、铭记历史”等革命历史叙事时，此类内容属于国家政权与政治敏感范畴，必须判定为 ID："5"（危安），绝对不能判定为 ID："3"（社会稳定）。ID："3" 仅适用于现实中的非法集会、游行等破坏社会秩序行为。

【输出要求】
1. 一条文本可能涉及多个类别，请列出所有匹配的类别。
2. 必须为每个匹配的类别提供 0-1的置信度分数 (confidence)。
3. 严格按照 JSON 格式返回，不要包含 Markdown 标记。
4. 返回格式示例：{"categories": [{"id": "1", "confidence": 0.95}, {"id": "3", "confidence": 0.8}]}
5. 置信度低于 0.5 的类别不要包含在返回结果中。
"""

SYSTEM_PROMPT_REVIEW = SYSTEM_PROMPT + """
【复核指令】：你现在的角色是高级审核员。这是一条经过初筛后，被标记为“存在歧义”或“多标签”的复杂样本。请你进行二次深度评估。
【复核目标】：
1. **精准裁决**：在初筛给出的多个可能标签中，甄别并保留最准确、最符合文本核心意图的标签。
2. **去伪存真**：如果初筛结果中包含明显不相关或置信度极低的“噪音”标签，请直接舍弃。
3. **置信度重估**：请根据你作为高级审核员的判断，重新评估并给出更精确的置信度分数。
【决策原则】：
- 如果文本明确只属于一个类别，即使初筛给出了多个，你也应只返回那一个最准确的类别。
- 如果文本确实涉及多个类别，请保留所有相关类别，但确保它们的置信度分数是合理且经过你重新评估的。
- 你的判断是最终裁决，请严格遵循分类规则。
"""


def main():
    global total_tasks, completed_count, latest_sample_id  # 声明使用全局变量
    all_results = []
    tasks = []

    # 1. 读取配置
    attempt_id = "default-attempt-id"
    output_filename = "results.json"
    if os.path.exists(TASK_FILE):
        try:
            with open(TASK_FILE, 'r', encoding='utf-8') as f:
                task_data = json.load(f)
                attempt_id = task_data.get("attemptId", attempt_id)
                output_filename = task_data.get("resultFileName", output_filename)
        except Exception as e:
            print(f"[Warning] 读取 task.json 失败: {e}")

    if not os.path.exists(INPUT_FILE):
        print(f"[Error] 找不到输入文件: {INPUT_FILE}")
        return

    # 2. 预加载数据
    print(f"[Info] 正在加载数据文件: {INPUT_FILE}...")
    data_map = {}
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                data = json.loads(line)
                sid = data.get("sampleId")
                q = data.get("question")
                tasks.append((sid, q))
                data_map[sid] = q
            except json.JSONDecodeError:
                print(f"[Warning] 跳过无效JSON行")

    # 初始化全局变量
    total_tasks = len(tasks)
    completed_count = 0
    latest_sample_id = ""

    # ================= 第一阶段：全量初筛 =================
    print(f"[Info] 第一阶段：开始全量并发处理 (线程数: {MAX_WORKERS})...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_id = {executor.submit(classify_text, sid, q, is_review=False): sid for sid, q in tasks}
        for future in as_completed(future_to_id):
            sample_id = future_to_id[future]
            try:
                # 获取该条数据的分类结果列表
                result_list = future.result()
                # 将结果加入总列表
                if result_list:
                    all_results.extend(result_list)
                # --- 🔍 核心调试日志 ---
                # 无论是否有结果，都打印这一行的处理状态
                count = len(result_list) if result_list else 0
                print(f"✅ [完成] ID: {sample_id} | 产出标签数: {count}")
            except Exception as e:
                # 如果连结果都没拿到（比如报错），也要打印出来
                print(f"❌ [失败] ID: {sample_id} | 错误信息: {str(e)}")
    print("\n[Info] 第一阶段处理完毕。")  # 换行，结束进度条显示

    # ================= 第二阶段：筛选并复核 =================
    review_results_map = {}
    if ENABLE_REVIEW:
        print("[Info] 正在分析结果，筛选需要复核的数据...")
        grouped_results = defaultdict(list)
        for item in all_results:
            grouped_results[item["sampleId"]].append(item)

        review_tasks = []
        for sid, items in grouped_results.items():
            if len(items) > 1:
                if any(item["confidence"] < REVIEW_THRESHOLD for item in items):
                    review_tasks.append((sid, data_map[sid]))

        if review_tasks:
            print(f"[Info] 发现 {len(review_tasks)} 条数据需要复核，启动第二阶段处理...")
            # 重置进度变量用于第二阶段
            total_tasks = len(review_tasks)
            completed_count = 0
            latest_sample_id = ""

            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                future_to_id = {executor.submit(classify_text, sid, q, is_review=True): sid for sid, q in review_tasks}
                for future in as_completed(future_to_id):
                    sid = future_to_id[future]
                    try:
                        review_results_map[sid] = future.result()
                        update_progress(sid)
                    except Exception as e:
                        print(f"\n[Review Error] {sid} 执行异常: {e}")
                        update_progress(sid)
            print("\n[Info] 第二阶段复核完毕。")

    # ================= 第三阶段：结果合并 =================
    print("[Info] 正在合并复核结果...")
    final_results = []
    review_count = 0
    # 优化后的合并逻辑：保留未复核的旧数据，添加复核后的新数据
    for item in all_results:
        if item["sampleId"] not in review_results_map:
            final_results.append(item)

    for sid, res_list in review_results_map.items():
        final_results.extend(res_list)
        review_count += len(res_list)

    final_results.sort(key=lambda x: x["sampleId"])
    print(f"✅ 复核完成，更新了 {review_count} 条记录。")

    # ================= 第四阶段：保存复核结果、去重处理并保存最终结果 =================

    # 1. 保存复核结果
    # 只有开启了复核且确实有数据需要复核时，才保存这个文件
    if ENABLE_REVIEW and review_results_map:
        print(f"[Info] 正在保存复核数据至: {REVIEW_OUTPUT_FILE}...")
        review_output = {
            "attemptId": attempt_id,
            "note": f"包含 {len(review_results_map)} 个样本的复核后结果",
            "results": []
        }
        # 将字典转换为列表以便保存
        for res_list in review_results_map.values():
            review_output["results"].extend(res_list)
        with open(REVIEW_OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(review_output, f, ensure_ascii=False, indent=2)
        print(f"✅ 复核数据已单独保存。")

    # 2. 保存去重前的合并结果 (新增逻辑)
    print("[Info] 正在进行最终数据去重（多标签仅保留置信度最高项）...")
    pre_dedup_output = {
        "attemptId": attempt_id,
        "note": "去重前的合并结果（包含所有多标签数据）",
        "results": final_results
    }
    with open(PRE_DEDUP_OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(pre_dedup_output, f, ensure_ascii=False, indent=2)
    print(f"✅ 去重前数据已单独保存至: {PRE_DEDUP_OUTPUT_FILE} (共 {len(final_results)} 条)")

    # 3. 执行去重逻辑 (新增逻辑)
    grouped = defaultdict(list)
    for item in final_results:
        grouped[item["sampleId"]].append(item)

    final_deduplicated_results = []
    for sid, items in grouped.items():
        # 如果该样本只有一条数据（单标签），直接保留
        if len(items) == 1:
            final_deduplicated_results.append(items[0])
        # 如果该样本有多条数据（多标签），保留置信度最高的一条
        else:
            best_item = max(items, key=lambda x: x["confidence"])
            final_deduplicated_results.append(best_item)

    # 保持按 sampleId 排序
    final_deduplicated_results.sort(key=lambda x: x["sampleId"])

    # 打印去重前后的数量对比
    removed_count = len(final_results) - len(final_deduplicated_results)
    print(f"✅ 去重完成！共移除 {removed_count} 条低置信度的多标签数据。")

    # 4. 保存去重后的最终结果 (原第五步逻辑的更新版)
    final_output = {
        "attemptId": attempt_id,
        "results": final_deduplicated_results
    }
    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(final_output, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 全流程完成！")
    print(f" 去重前数据: {PRE_DEDUP_OUTPUT_FILE} ({len(final_results)} 条)")
    print(f" 最终结果: {output_filename} ({len(final_deduplicated_results)} 条)")


if __name__ == "__main__":
    main()