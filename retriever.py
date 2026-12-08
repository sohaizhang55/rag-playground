"""
检索逻辑（第 3 步的核心），第 3 步、第 4 步和 eval 共用。

一次检索的流程：
  1. 判断问题是什么语言，选对应语言的索引（中文问题查中文版手册……）
  2. 读取第 2 步存好的向量矩阵 (块数, 维度) 和对应的块
  3. 用同一个模型把问题也转成向量（模型名记在 meta.json 里，自动读取）
     ⚠️ 必须是同一个模型，不同模型的向量空间不通用，比了也没意义
  4. 问题向量和每一块的向量做点积 = 余弦相似度（都已归一化）
  5. 按分数从高到低排序，取前 top_k 块

为什么按语言检索？
  三种语言的手册内容一样。如果全部放在一起检索，同一条信息会有中、英、马三个版本，
  top_k 很容易被同一个事实的三个版本占满。按提问的语言只查那一种语言的版本，
  结果不重复，同语言比较也最准。search_all=True 可以试试全部一起检索的效果。

判断语言用的是简单规则（detect_lang）：
  有汉字 → 中文（中英混合的问题也算中文）；
  没有汉字 → 数一数马来文和英文的常见词，哪种多就是哪种。

关于“检索提示”（query instruction）：
  有的模型建议在“短问题找长段落”时，给问题前面加一句提示，文档块本身不加。
  比如 bge-small-zh 推荐加“为这个句子生成表示以用于检索相关文章：”；bge-m3 不需要。
  每个模型加什么写在 config.py 的 MODELS 里。

用法（在代码里）：
  from retriever import Retriever
  retriever = Retriever()
  q_lang, index_name, results = retriever.retrieve("年假有几天", top_k=3)
"""

import json
import os
import re
import sys

# Windows 没开开发者模式时，Hugging Face 缓存会提示无法建 symlink，不影响使用，关掉提示
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

from config import index_dir, query_prefix

# 区分马来文和英文的常见词（问题一般很短，用常见的疑问词、虚词就够了）
MS_WORDS = {
    "apa", "apakah", "berapa", "bila", "siapa", "mana", "di", "ke", "dari", "boleh", "perlu", "perlukah",
    "yang", "dan", "untuk", "dengan", "kepada", "saya", "kami", "tidak", "tak", "ada", "adakah", "ini",
    "itu", "kalau", "macam", "nak", "hari", "cuti", "syarikat", "tuntutan", "pejabat", "kerja", "lama",
}
EN_WORDS = {
    "what", "how", "when", "who", "where", "which", "why", "the", "is", "are", "do", "does", "can",
    "i", "my", "me", "to", "of", "for", "a", "an", "in", "on", "many", "much", "need", "should", "will",
}


def detect_lang(text: str) -> str:
    """判断问题的语言：zh / en / ms。"""
    if re.search(r"[一-鿿]", text):
        return "zh"
    words = re.findall(r"[a-z']+", text.lower())
    ms = sum(w in MS_WORDS for w in words)
    en = sum(w in EN_WORDS for w in words)
    return "ms" if ms > en else "en"


def load_index(name: str):
    """读取第 2 步的产物：向量矩阵、对应的块、以及建索引时用的模型名。"""
    d = index_dir(name)
    if not (d / "meta.json").exists():
        sys.exit(f"找不到 {d} 下的索引，请先运行 python step1_chunk.py 和 python step2_embed.py")
    vectors = np.load(d / "embeddings.npy")
    chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return vectors, chunks, meta["model"]


def search(embedder, vectors, chunks, query: str, top_k: int, prefix: str = "") -> list[dict]:
    """返回分数最高的 top_k 块，每块附带 score。prefix 是加在问题前面的检索提示。"""
    q = embedder.encode([prefix + query], normalize_embeddings=True)[0]  # (维度,)
    scores = vectors @ q                                                # (块数,) 每块一个分数
    top = np.argsort(scores)[::-1][:top_k]                              # 从高到低取前 top_k 个下标
    return [{**chunks[i], "score": float(scores[i])} for i in top]


class Retriever:
    """按需加载索引和模型（同一个模型只加载一次），按问题的语言选索引。"""

    def __init__(self, use_prefix: bool = True):
        self.use_prefix = use_prefix
        self.indexes = {}
        self.models = {}

    def index(self, name: str):
        if name not in self.indexes:
            vectors, chunks, model_name = load_index(name)
            if model_name not in self.models:
                self.models[model_name] = SentenceTransformer(model_name)
            self.indexes[name] = (vectors, chunks, model_name)
        return self.indexes[name]

    def retrieve(self, question: str, top_k: int, lang: str = "auto", search_all: bool = False):
        """返回 (提问的语言, 用的索引, 检索结果)。"""
        q_lang = detect_lang(question) if lang == "auto" else lang
        name = "all" if search_all else q_lang
        vectors, chunks, model_name = self.index(name)
        prefix = query_prefix(model_name) if self.use_prefix else ""
        results = search(self.models[model_name], vectors, chunks, question, top_k, prefix)
        return q_lang, name, results
