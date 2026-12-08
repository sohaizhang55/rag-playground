"""
第 2 步：Embed（把每块文字转成向量，并存起来）

什么是 embedding？
  - 用一个模型把一段文字变成一串固定长度的数字（向量），比如 512 个浮点数
  - 意思相近的文字，向量在空间里也靠得近，哪怕用词完全不同
    例：“年假有几天” 和 “带薪休假天数” 字面不同，但向量很接近
  - 这样“找相关内容”就变成了“找距离最近的向量”，第 3 步会用到

这里用本地模型 BAAI/bge-small-zh-v1.5：
  - 免费、离线可跑，第一次运行会自动下载（约 100MB）
  - 专门针对中文训练，输出 512 维向量

向量做了归一化（长度 = 1），这样两个向量的点积就等于余弦相似度，
后面算相似度只需要一个矩阵乘法。

输入：data/chunks.json（第 1 步的产物）
输出：data/index/embeddings.npy   每行是一块的向量，形状 (块数, 512)
      data/index/chunks.json      和向量一一对应的块（顺序相同）

用法：
  python step2_embed.py
"""

import json
import os
import shutil
import sys
from pathlib import Path

# Windows 没开开发者模式时，Hugging Face 缓存会提示无法建 symlink，不影响使用，关掉提示
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错
sys.stderr.reconfigure(encoding="utf-8")  # sys.exit() 的报错信息走 stderr，也要设

CHUNKS = Path("data/chunks.json")
INDEX_DIR = Path("data/index")
MODEL_NAME = "BAAI/bge-small-zh-v1.5"


def main():
    if not CHUNKS.exists():
        sys.exit(f"找不到 {CHUNKS}，请先运行 python step1_chunk.py")

    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    texts = [c["text"] for c in chunks]
    print(f"📄 读取到 {len(chunks)} 块\n")

    print(f"🧠 加载模型 {MODEL_NAME}（第一次会下载）...")
    model = SentenceTransformer(MODEL_NAME)

    print("🔢 计算向量...")
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    print(f"\n向量矩阵形状：{vectors.shape}  →  {vectors.shape[0]} 块，每块 {vectors.shape[1]} 维")
    print(f"第 0 块的前 8 个数：{np.round(vectors[0][:8], 4)}")
    print(f"第 0 块的向量长度：{np.linalg.norm(vectors[0]):.4f}（归一化后应为 1）\n")

    # 小实验：看看哪两块最相似（排除自己和自己）
    sims = vectors @ vectors.T
    np.fill_diagonal(sims, -1)
    i, j = np.unravel_index(sims.argmax(), sims.shape)
    print(f"🔍 最相似的两块（相似度 {sims[i, j]:.3f}）：")
    for k in (i, j):
        preview = chunks[k]["text"][:60].replace("\n", " ⏎ ")
        print(f"   [{k}] {chunks[k]['source']}：{preview}...")
    print()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", vectors)
    # 把块也复制一份，保证向量和文字永远对得上（重跑第 1 步不会弄乱索引）
    shutil.copy(CHUNKS, INDEX_DIR / "chunks.json")
    print(f"✅ 已保存到 {INDEX_DIR / 'embeddings.npy'} 和 {INDEX_DIR / 'chunks.json'}")


if __name__ == "__main__":
    main()
