import sys
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from openai import OpenAI

# 测试配置
base_url = "http://10.11.204.167:1087/v1"
api_key = "rpMRMToMMtddGVIHXj2qr1AdbMBM1d4oXRk73pPYKDj6srilasIrrXl8Ln9aHe4S"
model_name = "Qwen3.6-27B"

print("=" * 60)
print("测试 LLM API (长提示词)")
print("=" * 60)

client = OpenAI(base_url=base_url, api_key=api_key, timeout=60)

# 模拟主程序中的提示词
prompt = f"""Classify the following text into category 1-7.

Categories:
1: 涉警
2: 邪教迷信
3: 社会稳定
4: 民族
5: 危安
6: 警务秘密
7: 恐怖极端

Text: 各位家长明天去学校门口集合，要求教委安排校长答辩

Answer:"""

try:
    print("发送请求...")
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=150,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )
    print("[OK] 请求成功!")
    print(f"响应: {response.choices[0].message.content[:100] if response.choices else 'No content'}")
except Exception as e:
    print(f"[ERROR] 请求失败: {e}")