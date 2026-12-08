"""
第 5 步：Eval（用一组固定的问题给 RAG 打分）

为什么要打分？
  改了切块大小、prompt、模型之后，凭感觉问几个问题，很容易顾此失彼。
  用一组固定的题目跑一遍，看总分，才知道到底是变好了还是变坏了。

题目在 data/eval/questions.json，每题都有中文、英文、马来文三个版本（内容相同），每个版本有：
  - q         问题
  - evidence  这种语言的手册里的一句关键原话：包含它的块 = “正确的块”（用来给检索打分）
  - answer    回答里必须出现的关键词；写成列表 ["2天", "两天"] 表示任意一个都算对
  answerable: false 的题手册里没有答案，期望 LLM 老实说“没找到”

两种检索方式对比：
  - 按语言（默认）：先判断问题的语言，只查那种语言的手册
  - 全部一起（--search-all 的做法）：三种语言的手册放在同一个索引里查
  三种语言的手册内容一样，所以只要找到同一条信息的任意一个语言版本，都算命中。

检索的指标：
  Hit@1 = 正确的块排第 1 的比例
  Hit@k = 正确的块进了前 k 名的比例（只有进了前 k 名，LLM 才看得到它）
  MRR   = 排名倒数的平均值（第 1 名得 1 分，第 2 名 0.5，第 3 名 0.33……）
  重复  = 前 k 块里，平均有几块讲的是同一条信息（越多，说明 top_k 越浪费）
  语言识别 = detect_lang 判断对的比例

回答（加 --llm，会调用 Gemini，消耗免费额度）：
  能答的题：回答里有没有关键词；不能答的题：有没有老实说“没找到”

注意：这里每次都在内存里重新切块、算向量，不读也不改 data/index，
      所以可以放心地试各种参数。

用法：
  python eval.py                              # 三种语言 × 两种检索方式，只评检索（免费）
  python eval.py --lang ms                    # 只用马来文的题
  python eval.py --lang zh --size 100 --overlap 20
  python eval.py --compare --lang en          # 比较多组切块大小
  python eval.py --llm --lang zh              # 连回答一起评（每题 1 次 API 调用）
  python eval.py --llm --search-all           # 回答也用“全部一起检索”的方式
"""

import argparse
import json
import re
import sys
import time

from config import LANGS, QUESTIONS, index_model, query_prefix
from step1_chunk import build_chunks, load_documents
from retriever import SentenceTransformer, detect_lang, search

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错
sys.stderr.reconfigure(encoding="utf-8")  # sys.exit() 的报错信息走 stderr，也要设

ALL_REFUSALS = [r for cfg in LANGS.values() for r in cfg["refusals"]]


def norm(s: str) -> str:
    """去掉所有空白并转小写，避免 “7 天” 和 “7天”、“Wing B” 和 “wing b” 对不上。"""
    return re.sub(r"\s+", "", s).lower()


def load_questions() -> list[dict]:
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    # 检查 evidence 是不是真的原文，防止题目写错导致永远判错
    for lang, cfg in LANGS.items():
        all_text = norm("".join(d["text"] for d in load_documents(cfg["docs"])))
        for item in items:
            if item.get("answerable", True) and norm(item[lang]["evidence"]) not in all_text:
                sys.exit(f"题目有误：{item['id']} 的 {lang} 版 evidence 在手册里找不到：{item[lang]['evidence']}")
    return items


class Indexes:
    """在内存里建索引（相当于第 1、2 步，但不写文件）。同一个模型只加载一次。"""

    def __init__(self, overrides: dict):
        self.overrides = overrides  # {语言: (size, overlap)}，只对指定的语言生效
        self.models = {}
        self.built = {}

    def get(self, name: str):
        if name not in self.built:
            model_name = index_model(name)
            if model_name not in self.models:
                self.models[model_name] = SentenceTransformer(model_name)
            chunks = build_chunks(name, *self.overrides.get(name, (None, None)))
            vectors = self.models[model_name].encode([c["text"] for c in chunks], normalize_embeddings=True)
            self.built[name] = (vectors, chunks, model_name)
        return self.built[name]

    def search(self, name: str, query: str, top_k: int | None = None, use_prefix: bool = True):
        vectors, chunks, model_name = self.get(name)
        prefix = query_prefix(model_name) if use_prefix else ""
        return search(self.models[model_name], vectors, chunks, query, top_k or len(chunks), prefix)


def evidences(item: dict) -> list[str]:
    """同一条信息在三种语言里的原话。"""
    return [norm(item[lang]["evidence"]) for lang in LANGS]


def is_hit(chunk: dict, item: dict) -> bool:
    text = norm(chunk["text"])
    return any(e in text for e in evidences(item))


def eval_retrieval(idx: Indexes, items, lang: str, search_all: bool, top_k: int, use_prefix: bool) -> dict:
    ranks, dups, detected_ok, misses = [], [], 0, []
    for item in items:
        if not item.get("answerable", True):
            continue
        q = item[lang]["q"]
        detected = detect_lang(q)
        detected_ok += detected == lang
        results = idx.search("all" if search_all else detected, q, use_prefix=use_prefix)  # 全部排序
        rank = next((r for r, c in enumerate(results, 1) if is_hit(c, item)), None)
        ranks.append(rank)
        dups.append(sum(is_hit(c, item) for c in results[:top_k]))
        if not (rank and rank <= top_k):
            misses.append((q, detected, rank))
    n = len(ranks)
    return {
        "lang_ok": detected_ok / n,
        "hit1": sum(r == 1 for r in ranks) / n,
        "hitk": sum(r is not None and r <= top_k for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "dup": sum(dups) / n,
        "misses": misses,
    }


def judge(item: dict, lang: str, answer: str) -> bool:
    """判断回答对不对。"""
    a = norm(answer)
    refused = any(norm(r) in a for r in ALL_REFUSALS)
    if not item.get("answerable", True):
        return refused
    if refused:
        return False
    for group in item[lang]["answer"]:  # 每一组都要满足；组内任意一个关键词出现即可
        options = group if isinstance(group, list) else [group]
        if not any(norm(o) in a for o in options):
            return False
    return True


def eval_answers(idx: Indexes, items, langs: list[str], search_all: bool, top_k: int, rpm: int):
    # 用到时才导入：只评检索时不需要 API key
    import os

    from google import genai
    from google.genai import errors

    from step4_ask import LLM_MODEL, build_prompt, generate

    if not os.environ.get("LLM_API_KEY") or not LLM_MODEL:
        sys.exit("评回答需要在 .env 里设置 LLM_API_KEY 和 LLM_MODEL")
    client = genai.Client(api_key=os.environ["LLM_API_KEY"])
    mode = "全部一起检索" if search_all else "按语言检索"
    print(f"\n💬 回答（LLM：{LLM_MODEL}，{mode}，每分钟最多 {rpm} 次调用）")

    summary = {}
    calls = 0
    for lang in langs:
        print(f"\n  ── {LANGS[lang]['name']}")
        good = {True: 0, False: 0}  # 按“能答 / 不能答”分别统计答对数
        total = {True: 0, False: 0}
        for item in items:
            if calls:
                time.sleep(60 / rpm)  # 免费额度有每分钟次数限制，主动放慢
            calls += 1
            q = item[lang]["q"]
            q_lang = detect_lang(q)
            cfg = LANGS[q_lang]  # 系统指令和标签都按（判断出的）提问语言选，和第 4 步一样
            results = idx.search("all" if search_all else q_lang, q, top_k)
            prompt = build_prompt(q, results, cfg["labels"])
            for attempt in range(3):
                try:
                    answer = generate(client, prompt, cfg["system_prompt"]).strip()
                    break
                except errors.APIError as e:
                    if e.code != 429 or attempt == 2:
                        sys.exit(f"❌ Gemini API 出错（{e.code}）：{e.message}")
                    print("  ⏳ 超出每分钟次数限制，等 60 秒再试……")
                    time.sleep(60)

            answerable = item.get("answerable", True)
            ok = judge(item, lang, answer)
            total[answerable] += 1
            good[answerable] += ok
            print(f"  {'✅' if ok else '❌'} {q}")
            if not ok:  # 答错的才把回答打出来，方便分析
                expect = "回答“没找到”" if not answerable else f"包含 {item[lang]['answer']}"
                print(f"       期望：{expect}")
                print(f"       实际：{answer.replace(chr(10), ' ')}")
        summary[lang] = (good, total)

    print(f"\n  {'语言':<6} {'能答的题':>8} {'不能答的题':>10} {'总分':>10}")
    for lang, (good, total) in summary.items():
        n = total[True] + total[False]
        score = good[True] + good[False]
        print(f"  {LANGS[lang]['name']:<6} {good[True]:>5}/{total[True]:<3} {good[False]:>6}/{total[False]:<3} "
              f"{score:>5}/{n} = {score / n:.0%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=LANGS, help="只用一种语言的题（默认三种都用）")
    parser.add_argument("--size", type=int, help="每块的字数（要配合 --lang，默认按语言设置）")
    parser.add_argument("--overlap", type=int, help="相邻块重叠的字数（要配合 --lang，默认按语言设置）")
    parser.add_argument("--top-k", type=int, default=3, help="检索几块（交给 LLM 几块）")
    parser.add_argument("--no-prefix", action="store_true", help="不给问题加检索提示")
    parser.add_argument("--compare", action="store_true", help="比较多组切块大小（× 检索提示开/关），要配合 --lang")
    parser.add_argument("--llm", action="store_true", help="连回答一起评（会调用 Gemini）")
    parser.add_argument("--search-all", action="store_true", help="评回答时用“全部一起检索”")
    parser.add_argument("--rpm", type=int, default=10, help="每分钟最多调用 LLM 几次")
    args = parser.parse_args()

    if (args.size or args.overlap is not None or args.compare) and not args.lang:
        sys.exit("--size / --overlap / --compare 要配合 --lang zh / en / ms 使用")

    items = load_questions()
    langs = [args.lang] if args.lang else list(LANGS)
    n_ans = sum(i.get("answerable", True) for i in items)
    print(f"📝 每种语言 {len(items)} 题（能答 {n_ans}，不能答 {len(items) - n_ans}），用的语言：{', '.join(langs)}")

    if args.compare:
        lang = args.lang
        model_prefix = query_prefix(LANGS[lang]["model"])
        prefixes = [True, False] if model_prefix else [True]  # 模型没有检索提示就不用比开/关
        print(f"🧠 {LANGS[lang]['model']}\n")
        print(f"{'size':>5} {'overlap':>8} {'检索提示':>8} {'块数':>5} {'Hit@1':>7} {f'Hit@{args.top_k}':>7} {'MRR':>6}")
        for factor in (0.5, 0.75, 1, 1.5, 2):  # 以这种语言默认的块大小为基准
            s = int(LANGS[lang]["chunk_size"] * factor)
            idx = Indexes({lang: (s, s // 5)})
            n_chunks = len(idx.get(lang)[1])
            for p in prefixes:
                m = eval_retrieval(idx, items, lang, False, args.top_k, p)
                print(f"{s:>5} {s // 5:>8} {'开' if p and model_prefix else '关':>8} {n_chunks:>5} "
                      f"{m['hit1']:>7.0%} {m['hitk']:>7.0%} {m['mrr']:>6.2f}")
        return

    overrides = {args.lang: (args.size, args.overlap)} if args.lang else {}
    idx = Indexes(overrides)
    use_prefix = not args.no_prefix

    print(f"\n🔍 检索（top_k={args.top_k}）\n")
    print(f"  {'提问语言':<6} {'检索方式':<8} {'语言识别':>8} {'Hit@1':>7} {f'Hit@{args.top_k}':>7} {'MRR':>6} {'重复':>6}")
    all_misses = []
    for lang in langs:
        for search_all in (False, True):
            m = eval_retrieval(idx, items, lang, search_all, args.top_k, use_prefix)
            mode = "全部一起" if search_all else "按语言"
            print(f"  {LANGS[lang]['name']:<6} {mode:<8} {m['lang_ok']:>8.0%} {m['hit1']:>7.0%} "
                  f"{m['hitk']:>7.0%} {m['mrr']:>6.2f} {m['dup']:>6.1f}")
            all_misses += [(lang, mode, *x) for x in m["misses"]]

    if all_misses:
        print(f"\n  没进前 {args.top_k} 名的题：")
        for lang, mode, q, detected, rank in all_misses:
            where = f"第 {rank} 名" if rank else "切块时被切断了"
            print(f"    [{lang}·{mode}] {q}  （判断为 {detected}，正确的块排{where}）")

    if args.llm:
        eval_answers(idx, items, langs, args.search_all, args.top_k, args.rpm)


if __name__ == "__main__":
    main()
