"""
第 1 步：Load + Chunk（读取文档，并切成小段）

为什么要切块？
  - embedding 模型一次能处理的长度有限
  - 整篇文档太长，检索出来的内容会很杂；切成小段，检索才能精准命中
  - 送给 LLM 的上下文越精简，回答越准、费用越低

这里用最简单的“固定长度 + 重叠”切法：
  每 CHUNK_SIZE 个字切一段，相邻两段重叠 OVERLAP 个字，
  这样一句话即使被切断，也能在下一段里保留完整的上下文。

用法：
  python step1_chunk.py                    # 默认参数
  python step1_chunk.py --size 100 --overlap 20
"""

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错

DOCS_DIR = Path("data/docs")
OUTPUT = Path("data/chunks.json")


def load_documents(docs_dir: Path) -> list[dict]:
    """读取目录下所有 .md / .txt 文件。"""
    docs = []
    for path in sorted(docs_dir.glob("*")):
        if path.suffix in (".md", ".txt"):
            docs.append({"source": path.name, "text": path.read_text(encoding="utf-8")})
    return docs


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """固定长度切块，相邻块之间有 overlap 个字重叠。"""
    if overlap >= size:
        raise ValueError("overlap 必须小于 size")
    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        if start + size >= len(text):
            break
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=200, help="每块的字数")
    parser.add_argument("--overlap", type=int, default=40, help="相邻块重叠的字数")
    args = parser.parse_args()

    docs = load_documents(DOCS_DIR)
    print(f"📄 读取到 {len(docs)} 篇文档\n")

    all_chunks = []
    for doc in docs:
        pieces = chunk_text(doc["text"], args.size, args.overlap)
        print(f"── {doc['source']}（{len(doc['text'])} 字 → {len(pieces)} 块）")
        for i, piece in enumerate(pieces):
            all_chunks.append({"id": len(all_chunks), "source": doc["source"], "text": piece})
            preview = piece.replace("\n", " ⏎ ")
            print(f"   [{i}] {preview}\n")

    OUTPUT.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 共 {len(all_chunks)} 块，已保存到 {OUTPUT}")


if __name__ == "__main__":
    main()
