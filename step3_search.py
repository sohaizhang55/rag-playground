"""
第 3 步：Search（把问题转成向量，找出最相似的块）

检索逻辑都在 retriever.py（判断语言、读索引、算相似度、排序），第 4 步和 eval 也用它。
这个脚本只负责命令行：读参数，调用 Retriever，把结果打印出来。

用法：
  python step3_search.py "年假有几天"                 # 自动判断语言 → 查中文版
  python step3_search.py "Berapa hari cuti tahunan?"  # → 查马来文版
  python step3_search.py "年假有几天" --lang en        # 指定查英文版（跨语言检索）
  python step3_search.py "年假有几天" --search-all     # 三种语言一起检索
  python step3_search.py "年假有几天" --top-k 5 --no-prefix
  python step3_search.py                              # 不带问题 → 交互模式，可以连续提问
"""

import argparse
import sys

from config import LANGS
from retriever import Retriever

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错
sys.stderr.reconfigure(encoding="utf-8")  # sys.exit() 的报错信息走 stderr，也要设


def show(query: str, q_lang: str, name: str, results: list[dict]):
    print(f"\n❓ {query}   （语言：{LANGS[q_lang]['name']} → 索引：{name}）\n")
    for rank, r in enumerate(results, 1):
        print(f"  #{rank}  相似度 {r['score']:.3f}   [{r['id']}] {r['source']}")
        for line in r["text"].splitlines():
            if line.strip():
                print(f"        │ {line}")
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="要检索的问题；不填则进入交互模式")
    parser.add_argument("--lang", default="auto", choices=["auto", *LANGS], help="问题的语言（默认自动判断）")
    parser.add_argument("--search-all", action="store_true", help="三种语言一起检索")
    parser.add_argument("--top-k", type=int, default=3, help="返回几块")
    parser.add_argument("--no-prefix", action="store_true", help="不给问题加检索提示")
    args = parser.parse_args()

    retriever = Retriever(use_prefix=not args.no_prefix)

    def run(query: str):
        show(query, *retriever.retrieve(query, args.top_k, args.lang, args.search_all))

    if args.query:
        run(args.query)
        return
    print("输入问题回车检索，直接回车退出。")
    while query := input("\n问题> ").strip():
        run(query)


if __name__ == "__main__":
    main()
