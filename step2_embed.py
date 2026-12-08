"""
第 2 步：Embed（把每块文字转成向量，并存起来）

什么是 embedding？
  - 用一个模型把一段文字变成一串固定长度的数字（向量），比如 512 个浮点数
  - 意思相近的文字，向量在空间里也靠得近，哪怕用词完全不同
    例：“年假有几天” 和 “带薪休假天数” 字面不同，但向量很接近
  - 这样“找相关内容”就变成了“找距离最近的向量”，第 3 步会用到

用的都是本地模型（免费、离线可跑，第一次运行会自动下载），按语言选择（见 config.py）：
  - zh：BAAI/bge-small-zh-v1.5，专门针对中文，512 维，约 100MB
  - en、ms：BAAI/bge-m3，多语言（中文、英文、马来文等 100 多种语言），1024 维，约 2.2GB
  - all（三种语言合在一起）：也必须用 bge-m3，同一个索引里只能有一种向量空间

向量做了归一化（长度 = 1），这样两个向量的点积就等于余弦相似度，
后面算相似度只需要一个矩阵乘法。

输入：data/chunks/<索引>.json（第 1 步的产物）
输出：data/index/<索引>/embeddings.npy   每行是一块的向量，形状 (块数, 维度)
      data/index/<索引>/chunks.json      和向量一一对应的块（顺序相同）
      data/index/<索引>/meta.json        用的是哪个模型（第 3 步必须用同一个模型）

用法：
  python step2_embed.py                    # 全部：zh、en、ms、all
  python step2_embed.py --lang zh          # 只处理中文
"""

import argparse
import json
import os
import shutil
import sys

# Windows 没开开发者模式时，Hugging Face 缓存会提示无法建 symlink，不影响使用，关掉提示
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

from config import INDEX_NAMES, chunks_path, index_dir, index_model

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错
sys.stderr.reconfigure(encoding="utf-8")  # sys.exit() 的报错信息走 stderr，也要设


def embed(name: str, model: SentenceTransformer, model_name: str):
    chunks_file = chunks_path(name)
    if not chunks_file.exists():
        sys.exit(f"找不到 {chunks_file}，请先运行 python step1_chunk.py")
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))

    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    print(f"── {name}：{len(chunks)} 块 → 向量矩阵 {vectors.shape}（{model_name}）")

    # 小实验：看看哪两块最相似（排除自己和自己）
    sims = vectors @ vectors.T
    np.fill_diagonal(sims, -1)
    i, j = np.unravel_index(sims.argmax(), sims.shape)
    print(f"   最相似的两块（相似度 {sims[i, j]:.3f}）：")
    for k in (i, j):
        preview = chunks[k]["text"][:50].replace("\n", " ⏎ ")
        print(f"     [{k}] {chunks[k]['source']}：{preview}...")

    out_dir = index_dir(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", vectors)
    # 把块也复制一份，保证向量和文字永远对得上（重跑第 1 步不会弄乱索引）
    shutil.copy(chunks_file, out_dir / "chunks.json")
    # 记下模型：第 3 步检索时必须用同一个模型，不同模型的向量空间不通用
    meta = {"model": model_name, "dim": int(vectors.shape[1])}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"   ✅ 已保存到 {out_dir}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=INDEX_NAMES, help="只处理一种语言（默认全部）")
    args = parser.parse_args()

    models = {}  # 同一个模型只加载一次（en、ms、all 都用 bge-m3）
    for name in [args.lang] if args.lang else INDEX_NAMES:
        model_name = index_model(name)
        if model_name not in models:
            print(f"🧠 加载模型 {model_name}（第一次会下载）...\n")
            models[model_name] = SentenceTransformer(model_name)
        embed(name, models[model_name], model_name)


if __name__ == "__main__":
    main()
