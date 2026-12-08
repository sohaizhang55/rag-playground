"""
第 3 步：Search（把问题转成向量，找出最相似的块）

流程：
  1. 读取第 2 步存好的向量矩阵 (块数, 512) 和对应的块
  2. 用同一个模型把问题也转成一个 512 维向量
     ⚠️ 必须是同一个模型，不同模型的向量空间不通用，比了也没意义
  3. 问题向量和每一块的向量做点积 = 余弦相似度（都已归一化）
  4. 按分数从高到低排序，取前 top_k 块

关于“检索提示”（query instruction）：
  bge 模型建议在“短问题找长段落”时，给问题前面加一句
    “为这个句子生成表示以用于检索相关文章：”
  文档块本身不加。可以用 --no-prefix 关掉，对比两种分数的差别。

用法：
  python step3_search.py "年假有几天"
  python step3_search.py "年假有几天" --top-k 5
  python step3_search.py "年假有几天" --no-prefix
  python step3_search.py                   # 不带问题 → 交互模式，可以连续提问
"""

import argparse
import json
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

from step2_embed import INDEX_DIR, MODEL_NAME

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错
sys.stderr.reconfigure(encoding="utf-8")  # sys.exit() 的报错信息走 stderr，也要设

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def load_index():
    """读取第 2 步的产物：向量矩阵 + 对应的块。"""
    emb_path = INDEX_DIR / "embeddings.npy"
    if not emb_path.exists():
        sys.exit(f"找不到 {emb_path}，请先运行 python step2_embed.py")
    vectors = np.load(emb_path)
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    return vectors, chunks


def search(model, vectors, chunks, query: str, top_k: int, use_prefix: bool = True) -> list[dict]:
    """返回分数最高的 top_k 块，每块附带 score。"""
    text = QUERY_PREFIX + query if use_prefix else query
    q = model.encode([text], normalize_embeddings=True)[0]  # (512,)
    scores = vectors @ q                                    # (块数,) 每块一个分数
    top = np.argsort(scores)[::-1][:top_k]                  # 从高到低取前 top_k 个下标
    return [{**chunks[i], "score": float(scores[i])} for i in top]


def show(query: str, results: list[dict]):
    print(f"\n❓ {query}\n")
    for rank, r in enumerate(results, 1):
        print(f"  #{rank}  相似度 {r['score']:.3f}   [{r['id']}] {r['source']}")
        for line in r["text"].splitlines():
            if line.strip():
                print(f"        │ {line}")
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="要检索的问题；不填则进入交互模式")
    parser.add_argument("--top-k", type=int, default=3, help="返回几块")
    parser.add_argument("--no-prefix", action="store_true", help="不给问题加 bge 的检索提示")
    args = parser.parse_args()

    vectors, chunks = load_index()
    model = SentenceTransformer(MODEL_NAME)
    use_prefix = not args.no_prefix
    print(f"📚 索引：{len(chunks)} 块 × {vectors.shape[1]} 维   检索提示：{'开' if use_prefix else '关'}")

    if args.query:
        show(args.query, search(model, vectors, chunks, args.query, args.top_k, use_prefix))
        return

    print("输入问题回车检索，直接回车退出。")
    while query := input("\n问题> ").strip():
        show(query, search(model, vectors, chunks, query, args.top_k, use_prefix))


if __name__ == "__main__":
    main()
