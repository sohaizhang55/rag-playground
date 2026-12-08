"""
第 4 步：Generate（把检索到的块交给 LLM，生成答案）

RAG = Retrieval（检索）+ Augmented（增强）+ Generation（生成）：
  1. 检索：用第 3 步找出和问题最相关的 top_k 块
  2. 增强：把这些块和问题拼成一个 prompt，作为“参考资料”塞给 LLM
  3. 生成：LLM 读完资料，用自己的话回答

LLM 用的是 Google Gemini（有免费额度）：
  - 在 https://aistudio.google.com/apikey 申请 key
  - 复制 .env.example 为 .env，填入 LLM_API_KEY
  - 调用 LLM 只集中在 generate() 这一个函数里，想换 Claude / Groq / Ollama，只改这里

多语言：第 3 步先判断问题的语言，再查那种语言的手册；
系统指令也按提问的语言选（中文 / 英文 / 马来文三个版本，见 config.py），
所以用什么语言问，就用什么语言答。

小实验：加 --no-rag 让 LLM 不看资料直接回答。
  资料是虚构公司的，LLM 不可能知道，对比一下就能看出检索的作用。

用法：
  python step4_ask.py "年假有几天"
  python step4_ask.py "Berapa hari cuti tahunan?"    # 自动判断为马来文
  python step4_ask.py "年假有几天" --show-prompt     # 顺便看看发给 LLM 的完整 prompt
  python step4_ask.py "年假有几天" --no-rag          # 不检索，直接问 LLM
  python step4_ask.py "年假有几天" --search-all      # 三种语言一起检索
  python step4_ask.py                               # 交互模式，可以连续提问
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from config import LANGS
from retriever import Retriever

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错
sys.stderr.reconfigure(encoding="utf-8")  # sys.exit() 的报错信息走 stderr，也要设

load_dotenv()  # 把 .env 里的 LLM_API_KEY、LLM_MODEL 读进环境变量
LLM_MODEL = os.environ.get("LLM_MODEL")


def build_prompt(question: str, results: list[dict], labels: dict) -> str:
    """把检索到的块和问题拼成一个 prompt。labels 是各段的标题，要和系统指令里的说法对上。"""
    parts = [labels["context"]]
    for i, r in enumerate(results, 1):
        parts.append(labels["doc"].format(i=i, source=r["source"]) + "\n" + r["text"])
    parts.append(f"{labels['question']}\n{question}")
    return "\n\n".join(parts)


def generate(client, prompt: str, system: str | None) -> str:
    """调用 LLM。换别家 LLM 时只需要改这个函数。"""
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,  # 越低越稳定、越不爱发挥，适合按资料回答
        ),
    )
    return response.text


def ask(client, retriever: Retriever, question: str, args):
    if args.no_rag:
        # 不检索：直接把问题丢给 LLM，也不给系统指令
        print(f"\n❓ {question}   （不检索，直接问 LLM）")
        answer = generate(client, question, system=None)
    else:
        q_lang, name, results = retriever.retrieve(question, args.top_k, args.lang, args.search_all)
        cfg = LANGS[q_lang]  # 系统指令和标签都按提问的语言选
        print(f"\n❓ {question}   （语言：{cfg['name']} → 索引：{name}）")
        print("🔍 检索到：" + "，".join(f"[{r['id']}] {r['source']} {r['score']:.3f}" for r in results))
        prompt = build_prompt(question, results, cfg["labels"])
        if args.show_prompt:
            print(f"\n──── 发给 LLM 的 prompt ────\n[系统指令]\n{cfg['system_prompt']}\n\n{prompt}\n────────────────────────")
        answer = generate(client, prompt, system=cfg["system_prompt"])
    print(f"\n💬 {answer.strip()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="要问的问题；不填则进入交互模式")
    parser.add_argument("--lang", default="auto", choices=["auto", *LANGS], help="问题的语言（默认自动判断）")
    parser.add_argument("--search-all", action="store_true", help="三种语言一起检索")
    parser.add_argument("--top-k", type=int, default=3, help="检索几块交给 LLM")
    parser.add_argument("--show-prompt", action="store_true", help="打印发给 LLM 的完整 prompt")
    parser.add_argument("--no-rag", action="store_true", help="不检索，直接问 LLM（对照实验）")
    args = parser.parse_args()

    if not os.environ.get("LLM_API_KEY"):
        sys.exit("没有找到 LLM_API_KEY：请复制 .env.example 为 .env，并填入你的 key")
    if not LLM_MODEL:
        sys.exit("没有找到 LLM_MODEL：请在 .env 里设置，例如 LLM_MODEL=gemini-3.5-flash-lite")

    client = genai.Client(api_key=os.environ["LLM_API_KEY"])
    retriever = Retriever()
    print(f"🤖 LLM：{LLM_MODEL}")

    try:
        if args.query:
            ask(client, retriever, args.query, args)
            return
        print("输入问题回车提问，直接回车退出。")
        while question := input("\n问题> ").strip():
            ask(client, retriever, question, args)
    except errors.APIError as e:
        # 常见：400 key 无效 / 429 超出免费额度（每分钟或每天的次数用完了）
        sys.exit(f"\n❌ Gemini API 出错（{e.code}）：{e.message}")


if __name__ == "__main__":
    main()
