"""
第 5 步：Eval（用一组固定的问题给 RAG 打分）

为什么要打分？
  改了切块大小、prompt、模型之后，凭感觉问几个问题，很容易顾此失彼。
  用一组固定的题目跑一遍，看总分，才知道到底是变好了还是变坏了。

题目在 data/eval/questions.json，每题有：
  - q         问题
  - evidence  原文里的一句关键原话：包含它的块 = “正确的块”（用来给检索打分）
  - answer    回答里必须出现的关键词；写成列表 ["2天", "两天"] 表示任意一个都算对
  - answerable: false  手册里没有答案的题，期望 LLM 回答“没有找到”

两层打分：
  1. 检索（默认，免费、几秒钟）：正确的块排第几
       Hit@1 = 正确的块排第 1 的比例
       Hit@k = 正确的块进了前 k 名的比例（只有进了前 k 名，LLM 才看得到它）
       MRR   = 排名倒数的平均值（第 1 名得 1 分，第 2 名 0.5，第 3 名 0.33……）
  2. 回答（加 --llm，会调用 Gemini，消耗免费额度）：
       能答的题：回答里有没有关键词
       不能答的题：有没有老实说“没有找到”

注意：这里每次都在内存里重新切块、算向量，不读也不改 data/index，
      所以可以放心地试各种参数。

用法：
  python eval.py                              # 只评检索，默认参数
  python eval.py --size 100 --overlap 20      # 换个切块参数
  python eval.py --compare                    # 一次比较多组切块参数 × 检索提示开/关
  python eval.py --llm                        # 连回答一起评（约 21 次 API 调用，1~2 分钟）
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from step1_chunk import DOCS_DIR, chunk_text, load_documents
from step2_embed import MODEL_NAME
from step3_search import SentenceTransformer, search

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错
sys.stderr.reconfigure(encoding="utf-8")  # sys.exit() 的报错信息走 stderr，也要设

QUESTIONS = Path("data/eval/questions.json")
REFUSAL = "没有找到"  # 和 step4_ask.py 系统指令里要求的拒答用语一致


def norm(s: str) -> str:
    """去掉所有空白，避免 “7 天” 和 “7天” 对不上。"""
    return re.sub(r"\s+", "", s)


def load_questions(docs: list[dict]) -> list[dict]:
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    # 检查 evidence 是不是真的原文，防止题目写错导致永远判错
    all_text = norm("".join(d["text"] for d in docs))
    for q in qs:
        if q.get("answerable", True) and norm(q["evidence"]) not in all_text:
            sys.exit(f"题目有误：「{q['q']}」的 evidence 在文档里找不到：{q['evidence']}")
    return qs


def build_index(embedder, docs: list[dict], size: int, overlap: int):
    """在内存里切块 + 算向量（相当于第 1、2 步，但不写文件）。"""
    chunks = []
    for doc in docs:
        for piece in chunk_text(doc["text"], size, overlap):
            chunks.append({"id": len(chunks), "source": doc["source"], "text": piece})
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return vectors, chunks


def find_rank(results: list[dict], evidence: str) -> int | None:
    """正确的块排第几（从 1 开始）；找不到返回 None。"""
    for rank, r in enumerate(results, 1):
        if norm(evidence) in norm(r["text"]):
            return rank
    return None


def eval_retrieval(embedder, vectors, chunks, qs, top_k: int, use_prefix: bool, verbose: bool) -> dict:
    ranks = []
    for q in qs:
        if not q.get("answerable", True):
            continue
        results = search(embedder, vectors, chunks, q["q"], len(chunks), use_prefix)  # 全部排序
        rank = find_rank(results, q["evidence"])
        ranks.append(rank)
        if verbose:
            mark = "✅" if rank and rank <= top_k else "❌"
            where = f"第 {rank} 名" if rank else "切块时被切断了，没有一块完整包含它"
            print(f"  {mark} {q['q']:<20}  正确的块排{where}")
    n = len(ranks)
    return {
        "hit1": sum(r == 1 for r in ranks) / n,
        "hitk": sum(r is not None and r <= top_k for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def judge(q: dict, answer: str) -> bool:
    """判断回答对不对。"""
    a = norm(answer)
    if not q.get("answerable", True):
        return REFUSAL in a
    if REFUSAL in a:
        return False
    for group in q["answer"]:  # 每一组都要满足；组内任意一个关键词出现即可
        options = group if isinstance(group, list) else [group]
        if not any(norm(o) in a for o in options):
            return False
    return True


def eval_answers(embedder, vectors, chunks, qs, top_k: int, use_prefix: bool, rpm: int):
    # 用到时才导入：只评检索时不需要 API key
    import os

    from google import genai
    from google.genai import errors

    from step4_ask import LLM_MODEL, SYSTEM_PROMPT, build_prompt, generate

    if not os.environ.get("LLM_API_KEY") or not LLM_MODEL:
        sys.exit("评回答需要在 .env 里设置 LLM_API_KEY 和 LLM_MODEL")
    client = genai.Client(api_key=os.environ["LLM_API_KEY"])
    print(f"\n💬 回答（LLM：{LLM_MODEL}，每分钟最多 {rpm} 次调用）")

    good = {True: 0, False: 0}   # 按“能答 / 不能答”分别统计答对数
    total = {True: 0, False: 0}
    for i, q in enumerate(qs):
        if i:
            time.sleep(60 / rpm)  # 免费额度有每分钟次数限制，主动放慢
        results = search(embedder, vectors, chunks, q["q"], top_k, use_prefix)
        prompt = build_prompt(q["q"], results)
        for attempt in range(3):
            try:
                answer = generate(client, prompt, SYSTEM_PROMPT).strip()
                break
            except errors.APIError as e:
                if e.code != 429 or attempt == 2:
                    sys.exit(f"❌ Gemini API 出错（{e.code}）：{e.message}")
                print("  ⏳ 超出每分钟次数限制，等 60 秒再试……")
                time.sleep(60)

        answerable = q.get("answerable", True)
        ok = judge(q, answer)
        total[answerable] += 1
        good[answerable] += ok
        print(f"  {'✅' if ok else '❌'} {q['q']}")
        if not ok:  # 答错的才把回答打出来，方便分析
            expect = "回答“没有找到”" if not answerable else f"包含 {q['answer']}"
            print(f"       期望：{expect}")
            print(f"       实际：{answer.replace(chr(10), ' ')}")

    n_all = total[True] + total[False]
    print(f"\n  能答的题：  {good[True]}/{total[True]}")
    print(f"  不能答的题：{good[False]}/{total[False]}（应该回答“没有找到”）")
    print(f"  总分：      {good[True] + good[False]}/{n_all} = {(good[True] + good[False]) / n_all:.0%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=200, help="每块的字数")
    parser.add_argument("--overlap", type=int, default=40, help="相邻块重叠的字数")
    parser.add_argument("--top-k", type=int, default=3, help="检索几块（交给 LLM 几块）")
    parser.add_argument("--no-prefix", action="store_true", help="不给问题加 bge 的检索提示")
    parser.add_argument("--compare", action="store_true", help="比较多组切块参数 × 检索提示开/关（只评检索）")
    parser.add_argument("--llm", action="store_true", help="连回答一起评（会调用 Gemini）")
    parser.add_argument("--rpm", type=int, default=10, help="每分钟最多调用 LLM 几次")
    args = parser.parse_args()

    docs = load_documents(DOCS_DIR)
    qs = load_questions(docs)
    embedder = SentenceTransformer(MODEL_NAME)
    n_ans = sum(q.get("answerable", True) for q in qs)
    print(f"📝 题目：{len(qs)} 题（能答 {n_ans}，不能答 {len(qs) - n_ans}）")

    if args.compare:
        print(f"\n{'size':>5} {'overlap':>8} {'检索提示':>8} {'块数':>5} {'Hit@1':>7} {f'Hit@{args.top_k}':>7} {'MRR':>6}")
        for size in (100, 150, 200, 300, 400):
            overlap = size // 5
            vectors, chunks = build_index(embedder, docs, size, overlap)
            for use_prefix in (True, False):
                m = eval_retrieval(embedder, vectors, chunks, qs, args.top_k, use_prefix, verbose=False)
                print(f"{size:>5} {overlap:>8} {'开' if use_prefix else '关':>8} {len(chunks):>5} "
                      f"{m['hit1']:>7.0%} {m['hitk']:>7.0%} {m['mrr']:>6.2f}")
        return

    use_prefix = not args.no_prefix
    vectors, chunks = build_index(embedder, docs, args.size, args.overlap)
    print(f"⚙️  size={args.size} overlap={args.overlap} → {len(chunks)} 块，top_k={args.top_k}，"
          f"检索提示：{'开' if use_prefix else '关'}")

    print("\n🔍 检索")
    m = eval_retrieval(embedder, vectors, chunks, qs, args.top_k, use_prefix, verbose=True)
    print(f"\n  Hit@1 {m['hit1']:.0%}   Hit@{args.top_k} {m['hitk']:.0%}   MRR {m['mrr']:.2f}")

    if args.llm:
        eval_answers(embedder, vectors, chunks, qs, args.top_k, use_prefix, args.rpm)


if __name__ == "__main__":
    main()
