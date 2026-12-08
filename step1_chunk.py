"""
第 1 步：Load + Chunk（读取文档，并切成小段）

为什么要切块？
  - embedding 模型一次能处理的长度有限
  - 整篇文档太长，检索出来的内容会很杂；切成小段，检索才能精准命中
  - 送给 LLM 的上下文越精简，回答越准、费用越低

这里用最简单的“固定长度 + 重叠”切法：
  每 CHUNK_SIZE 个字切一段，相邻两段重叠 OVERLAP 个字，
  这样一句话即使被切断，也能在下一段里保留完整的上下文。

手册有中文、英文、马来文三个版本（data/docs/zh、en、ms），每种语言分开切块，
块的大小按语言设置（见 config.py）。另外再生成一份 "all"：把三种语言的块合在一起，
用来对比“全部一起检索”的效果。

用法：
  python step1_chunk.py                    # 全部：zh、en、ms，以及合并的 all
  python step1_chunk.py --lang zh          # 只处理中文，并打印每一块的内容
  python step1_chunk.py --lang zh --size 100 --overlap 20
"""

import argparse
import json
import sys
from pathlib import Path

from config import INDEX_NAMES, LANGS, chunks_path

sys.stdout.reconfigure(encoding="utf-8")  # 防止 Windows 终端打印中文时报错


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


def build_chunks(name: str, size: int | None = None, overlap: int | None = None) -> list[dict]:
    """切出某个索引的全部块。size / overlap 不填就用 config.py 里这种语言的设置。"""
    if name == "all":
        # 合并索引：三种语言各按自己的设置切，来源前面加上语言，方便看出是哪个版本
        chunks = [
            {**c, "source": f"{c['lang']}/{c['source']}"}
            for lang in LANGS
            for c in build_chunks(lang)
        ]
    else:
        cfg = LANGS[name]
        size = size or cfg["chunk_size"]
        overlap = cfg["overlap"] if overlap is None else overlap
        chunks = [
            {"source": doc["source"], "lang": name, "text": piece}
            for doc in load_documents(cfg["docs"])
            for piece in chunk_text(doc["text"], size, overlap)
        ]
    return [{"id": i, **c} for i, c in enumerate(chunks)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=INDEX_NAMES, help="只处理一种语言（默认全部）")
    parser.add_argument("--size", type=int, help="每块的字数（要配合 --lang，默认按语言设置）")
    parser.add_argument("--overlap", type=int, help="相邻块重叠的字数（要配合 --lang，默认按语言设置）")
    args = parser.parse_args()

    if (args.size or args.overlap is not None) and args.lang in (None, "all"):
        sys.exit("--size / --overlap 要配合 --lang zh / en / ms 使用")

    for name in [args.lang] if args.lang else INDEX_NAMES:
        chunks = build_chunks(name, args.size, args.overlap)
        output = chunks_path(name)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"── {name}：{len(chunks)} 块 → {output}")
        if args.lang:  # 只处理一种语言时，把每一块都打印出来看看
            for c in chunks:
                preview = c["text"].replace("\n", " ⏎ ")
                print(f"   [{c['id']}] {c['source']}：{preview}\n")


if __name__ == "__main__":
    main()
