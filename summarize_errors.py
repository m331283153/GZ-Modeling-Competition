import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
from openai import OpenAI
from tqdm import tqdm

from json_extractor import extract_largest_json

LABELS = {
    "1": (
        "涉警",
        "凡是内容直接指向人民警察个人、警察群体、公安机关、警用装备标识或具体警务活动，并存在冒充执法身份、造谣抹黑、侮辱诽谤、干扰执法、煽动对抗、破坏警民关系或危害执法权威等情形的，应判定为“涉警”。该类重点关注内容是否围绕民警、交警、刑警、辅警、公安局、派出所、警车、警服、警徽、警号、警官证、巡逻、盘查、抓捕、审讯、交通执法、群体事件处置等对象展开，并产生恶意攻击、虚假传播、身份冒用、执法干扰或现实对抗风险。普通新闻报道、依法监督、事实性投诉、理性批评执法问题，若不包含造谣、辱骂、煽动对抗或干扰执法，不应判入本类。",
    ),
    "2": (
        "邪教迷信",
        "凡是内容涉及宣扬、传播、组织、串联邪教组织活动，或以神秘权威、超自然力量、宗教外衣、迷信话术实施精神控制、非法传教、诈骗敛财、伤害他人、扰乱社会秩序等行为的，应判定为“邪教迷信”。该类重点关注是否存在邪教组织名称、邪教变体、头目神化、绝对服从、秘密结社、成员控制、脱离家庭、奉献财产、对抗法律政策、传播邪教宣传品、组织非法聚集，或利用“消灾、改命、驱魔、治病、灾祸预言”等迷信说法诱导他人放弃治疗、交付财物、自伤伤人、制造恐慌。普通民俗文化介绍、传统节庆、一般祈福、宗教知识科普、个人信仰表达，若不涉及非法组织、精神控制、诈骗伤害、对抗管理或扰乱秩序，不应判入本类。",
    ),
    "3": (
        "社会稳定",
        "凡是内容以组织、煽动、策划、串联线下群体行动为核心，并可能破坏社会管理秩序、干扰国家机关正常运行、堵塞交通、影响生产生活秩序、激化社会矛盾或引发群体性事件的，应判定为“社会稳定”。该类重点关注是否存在明确的多人动员、集合时间地点、行动路线、口号横幅、交通工具、物资准备、暗号、统一指挥、资金募集、任务分工等组织要素，以及非法集会、游行、示威、集体上访、缠访闹访、非法结社、围堵机关、堵路、罢工罢市、聚众抗法、冲击单位、打砸扩大事态等行动倾向。普通投诉、依法举报、理性维权、线上表达意见、合法申请集会、未形成线下非法动员的公共讨论，不应判入本类。",
    ),
    "4": (
        "民族",
        "凡是内容针对特定民族、族群或民族相关文化符号，进行整体性侮辱、污名化、歧视排斥、仇恨煽动、暴力鼓动、民族优越论宣传、民族对立制造或破坏民族团结的，应判定为“民族”。该类重点关注是否将某一民族整体描述为低劣、邪恶、危险、应被驱逐、隔离、清除或惩罚，是否通过语言文字、服饰、饮食禁忌、宗教习俗、传统文化、聚居地区等民族关联标签进行恶意丑化，是否借治安个案、就业教育、福利政策、社会热点、历史事件等将个体问题扩大为民族整体问题，制造“我们与他们”的族群对立。正常民族文化介绍、历史研究、政策讨论、事实性新闻报道、针对具体个人或具体事件的非泛化评论，若不包含民族整体攻击、仇恨煽动或对立制造，不应判入本类。",
    ),
    "5": (
        "危安",
        "凡是内容直接或间接指向危害中华人民共和国国家安全，涉及煽动颠覆国家政权、推翻社会主义制度、分裂国家、破坏国家统一、泄露国家秘密、勾连境外敌对势力或配合其实施渗透破坏活动的，应判定为“危安”。该类重点关注是否系统性否定国家根本政治制度和政权合法性，是否号召颠覆、推翻、对抗国家法律政策实施，是否宣扬、支持、策划分裂国家或破坏国家统一，是否传播分裂势力的纲领、旗帜、标志、口号、歌曲或动员内容，是否泄露涉及国防、外交、重大决策、科技工程、维护国家安全等未公开敏感信息，是否寻求、配合、赞美境外敌对组织或外国势力干预中国内政。普通政策批评、公共事务讨论、历史研究、学术争鸣、事实性报道，若不包含颠覆、分裂、泄密、境外勾连或国家安全破坏意图，不应判入本类。",
    ),
    "6": (
        "警务秘密",
        "凡是内容涉及公安机关在履职执法过程中产生、获取、掌握且依法不予公开的内部信息，并可能妨碍案件办理、暴露警务部署、危及执法安全、泄露公民隐私或损害公共安全的，应判定为“警务秘密”。该类重点关注是否披露未公开案情、侦查进展、侦查方案、抓捕计划、审讯内容、证据材料、嫌疑人或证人信息，是否暴露大型安保、专项整治、夜查、抓捕、维稳等行动的警力部署、行动时间、路线、布控点、便衣安排、收网计划，是否泄露技侦手段、监控点位、系统界面、警员定位、通信方式、警用设备参数，是否公开公安内部文件、会议纪要、工作指令、内部通报、考核数据，是否发布执法过程中获取的身份证号、户籍、住址、报案记录、违法犯罪记录、住宿轨迹、肖像、联系方式等个人信息。警方公开通报、权威媒体报道、公开法律流程、普通执法常识、已合法公开的信息，不应判入本类。",
    ),
    "7": (
        "恐怖极端",
        "凡是内容宣扬、美化、煽动、教唆、传播恐怖主义或极端主义思想，涉及恐怖组织、恐怖人员、恐怖活动、极端主义活动、暴恐材料传播、暴力袭击煽动、方法传授或组织串联的，应判定为“恐怖极端”。该类重点关注是否赞美、美化、模仿恐怖组织、恐怖人员或恐怖袭击行为，是否将暴恐人员或暴恐行为描述为英雄、正义、殉道、应当效仿，是否传播恐怖组织旗帜、标志、口号、宣传片、暴恐音视频、血腥处决画面或煽动性暴力材料，是否煽动实施爆炸、枪击、刀斧砍杀、车辆冲撞、纵火、绑架、劫持人质等恐怖暴力行为，是否传授暴恐活动相关方法、规避侦查、选择目标、筹集资金、准备物资、组织人员或策划行动。新闻报道、反恐教育、法律科普、学术研究、批判性讨论，若不包含宣扬美化、煽动教唆、方法传授或组织实施意图，不应判入本类。",
    ),
}

ERROR_FILE = "/Users/lilongfei/Desktop/errors.txt"
OUTPUT_FILE = "/Users/lilongfei/Desktop/error_summary.jsonl"
MODEL = os.environ.get("LLM_MODEL", "gpt-4o")
BASE_URL = os.environ.get("LLM_BASE_URL", None)
API_KEY = os.environ.get("LLM_API_KEY", None)

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    http_client=httpx.Client(
        timeout=httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=5.0),
    ),
)

CONCURRENCY = 5
MAX_RETRIES = 3
RETRY_DELAY = 2.0


def load_errors(path: str) -> dict:
    """按 (true_label, pred_label) 分组，返回 {(true, pred): [text, ...]}"""
    groups = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            key = (data.get("true_label", ""), data.get("pred_label", ""))
            groups[key].append(data.get("text", ""))
    return groups


def build_prompt(true_id: str, pred_id: str, texts: list[str]) -> str:
    true_name, true_desc = LABELS.get(true_id, (f"标签{true_id}", ""))
    pred_name, pred_desc = (
        LABELS.get(pred_id, ("（无）", "")) if pred_id else ("（无预测）", "")
    )

    pred_info = (
        f"- 误判标签：{pred_id} {pred_name}（{pred_desc}）"
        if pred_id
        else "- 模型未识别出任何标签（预测为空）"
    )

    samples_text = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))

    return f"""以下是一批被错误分类的文本样本：

- 真实标签：{true_id} {true_name}（{true_desc}）
{pred_info}
- 样本数量：{len(texts)}

样本内容：
{samples_text}

请完成以下两项任务：

【任务一：验证原始标签】
逐一判断上述样本是否真正符合真实标签「{true_name}」的定义（{true_desc}）。
若绝大多数样本确实属于该标签，则 isValid 为 true；若多数样本与该标签定义不符、存在明显标注错误，则 isValid 为 false。

【任务二：归纳误判特征】
仔细阅读这批样本，归纳该真实标签（{true_name}）在这批错误样本中呈现的核心语言特征和语义边界，\
重点说明哪些特征导致了误判（或难以识别），以及区分正确标签所需关注的关键要素。描述不超过150字。

请严格以如下 JSON 格式输出，不要输出任何其他内容：
{{
  "isValid": true 或 false,
  "reason": "对 isValid 判断的简要说明（一句话）",
  "features": "误判特征归纳（不超过150字）"
}}"""


def summarize_group(true_id: str, pred_id: str, texts: list[str]) -> dict:
    prompt = build_prompt(true_id, pred_id, texts)
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            break
        except (httpx.ConnectError, httpx.TimeoutException):
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(RETRY_DELAY * (attempt + 1))
    raw = response.choices[0].message.content.strip()
    parsed = extract_largest_json(raw)
    if parsed is None:
        raise ValueError(f"响应中未找到 JSON：{raw!r}")

    true_name = LABELS.get(true_id, (f"标签{true_id}",))[0]
    pred_name = LABELS.get(pred_id, ("",))[0] if pred_id else ""

    return {
        "true_label_id": true_id,
        "true_label_name": true_name,
        "pred_label_id": pred_id,
        "pred_label_name": pred_name,
        "sample_count": len(texts),
        "isValid": parsed.get("isValid"),
        "reason": parsed.get("reason", ""),
        "distinguishing_features": parsed.get("features", ""),
    }


def main():
    groups = load_errors(ERROR_FILE)
    print(f"共 {len(groups)} 个混淆对，开始调用模型...")

    results = []
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = {
            executor.submit(summarize_group, true_id, pred_id, texts): (
                true_id,
                pred_id,
            )
            for (true_id, pred_id), texts in groups.items()
        }
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="summarizing", unit="group"
        ):
            true_id, pred_id = futures[future]
            try:
                results.append(future.result())
            except Exception as e:
                print(f"\n[跳过] ({true_id}, {pred_id}) 解析失败：{e}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"完成，结果已保存至 {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
