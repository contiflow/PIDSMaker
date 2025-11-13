import re
import json
import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

API_URL = "http://192.168.2.6:8000/v1"  # vLLM API 地址
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"  # 使用的模型名称
TEXT_PATH = "darpa-tune-prefix/theiaa.txt"   # 修改成你的 test.txt 路径
MAX_WORKERS = 24          # 并发线程数
RESULTS_DIR = "darpa-tune-results/theiaa8"   # 结果文件保存目录

def read_blocks(path: str) -> list[str]:
    """按空行分段读取文本"""
    text = Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    return [b.strip() for b in re.split(r"(?:\r?\n){2,}", text) if b.strip()]

def call_generate(prompt: str, thread_id: int) -> str:
    """调用 vLLM API"""
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],  # 格式化成vLLM需要的消息格式
        "max_tokens": 32768,
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 20
    }
    headers = {
        "Authorization": "Bearer YOUR_API_KEY"  # 如果需要API key认证，请替换为你的key
    }
    try:
        r = requests.post(f"{API_URL}/chat/completions", json=payload, headers=headers, timeout=600)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        if "choices" not in data:
            raise KeyError(f"返回缺少 'choices': {json.dumps(data)[:300]}")
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"[调用失败] {e}"

def save_result(question_id: int, question: str, answer: str):
    """将问题和答案保存到文件"""
    # 确保结果目录存在
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
    
    # 构建文件名
    filename = os.path.join(RESULTS_DIR, f"result_{question_id}.txt")
    
    # 组织文件内容
    content = f"===== 问题 {question_id} =====\n"
    content += f"{question}\n\n"
    content += "--- 回答 ---\n"
    content += f"{answer}\n"
    
    # 写入文件
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(content)

def main():
    questions = read_blocks(TEXT_PATH)
    print(f"共 {len(questions)} 段，将并发调用 vLLM API：")

    # 确保结果目录存在
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        print(f"已创建结果保存目录: {RESULTS_DIR}")

    results = {}
    durations = []

    start_all = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(call_generate, q, i): (i, q, time.time()) 
                   for i, q in enumerate(questions, 1)}

        # 输出每个线程的进度
        for future in as_completed(futures):
            i, question, t0 = futures[future]
            try:
                ans = future.result()
                t1 = time.time()
                durations.append(t1 - t0)
                results[i] = ans.strip()
                
                # 保存结果到文件
                save_result(i, question, ans.strip())
                
                print(f"线程 {i}/{len(questions)} 完成，结果已保存到 {RESULTS_DIR}/result_{i}.txt")
            except Exception as e:
                t1 = time.time()
                durations.append(t1 - t0)
                error_msg = f"[调用失败] {e}"
                results[i] = error_msg
                
                # 即使出错也保存结果
                save_result(i, question, error_msg)
                
                print(f"线程 {i}/{len(questions)} 调用失败，错误已保存到 {RESULTS_DIR}/result_{i}.txt")

    end_all = time.time()

    # 时间统计
    print("\n===== 时间统计 =====")
    print(f"总耗时: {end_all - start_all:.2f} 秒")
    if durations:
        print(f"平均单次调用耗时: {sum(durations)/len(durations):.2f} 秒")
        print(f"最快: {min(durations):.2f} 秒, 最慢: {max(durations):.2f} 秒")
    print(f"所有结果已保存到 {RESULTS_DIR} 目录")

if __name__ == "__main__":
    main()
