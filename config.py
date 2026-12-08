"""
语言、模型和路径的配置，所有步骤共用。

同一份员工手册（星屿科技，虚构）有三种语言版本，内容完全相同：
  data/docs/zh/   中文
  data/docs/en/   英文
  data/docs/ms/   马来文

每种语言单独建一个索引；另外还有一个把三种语言放在一起的索引 "all"，
用来对比“按语言检索”和“全部一起检索”哪个更好。
"""

from pathlib import Path

# ── embedding 模型 ────────────────────────────────────────────
# query_prefix：检索时加在“问题”前面的提示语（文档块不加）。不同模型的要求不一样：
#   bge-small-zh 推荐加一句中文提示；bge-m3 不需要
MODELS = {
    "BAAI/bge-small-zh-v1.5": {"query_prefix": "为这个句子生成表示以用于检索相关文章："},
    "BAAI/bge-m3": {"query_prefix": ""},
}

# 三种语言放在同一个索引里时，必须用同一个多语言模型
ALL_MODEL = "BAAI/bge-m3"


def query_prefix(model_name: str) -> str:
    """没登记过的模型默认不加提示。"""
    return MODELS.get(model_name, {}).get("query_prefix", "")


# ── 系统指令（第 4 步发给 LLM 的“行为准则”），按提问的语言选 ─────────
ZH_SYSTEM_PROMPT = """你是「星屿科技」的员工手册助手。
请只根据【参考资料】回答问题：
- 资料里有答案：简洁地回答，并在句末用 [来源：文件名] 注明出处
- 资料没有逐字回答，但能直接推出答案：也要回答。员工的问法和手册的用词常常不同，
  例如问“能不能带家属参加”，资料写“仅限员工本人”，就回答不能；
  问“怎么开通某系统”，资料写“入职时自动开通”，就说明是自动开通的
- 资料里完全没有相关内容：直接说“手册里没有找到相关信息”，不要猜测或编造"""

EN_SYSTEM_PROMPT = """You are the employee handbook assistant of Xingyu Tech.
Answer using only the [Reference material]:
- If the material answers the question: answer briefly and end with [Source: file name]
- If the material does not say it word for word but the answer follows directly from it, still answer. Employees often word things differently from the handbook,
  e.g. asked "can I bring my family?" when the material says "employees only", answer no;
  asked "how do I activate a system?" when the material says "activated automatically when you join", explain that it is automatic
- If the material has nothing relevant: just say "I couldn't find this in the handbook". Do not guess or make things up"""

MS_SYSTEM_PROMPT = """Anda ialah pembantu buku panduan pekerja Xingyu Tech.
Jawab hanya berdasarkan [Bahan rujukan]:
- Jika bahan ada jawapannya: jawab dengan ringkas dan akhiri dengan [Sumber: nama fail]
- Jika bahan tidak menyatakannya secara langsung tetapi jawapannya boleh disimpulkan terus daripadanya, tetap jawab. Pekerja sering menggunakan perkataan yang berbeza daripada buku panduan,
  contohnya ditanya "boleh bawa keluarga?" sedangkan bahan menyatakan "pekerja sahaja", jawab tidak boleh;
  ditanya "macam mana nak aktifkan sistem?" sedangkan bahan menyatakan "diaktifkan secara automatik semasa mula bekerja", terangkan bahawa ia automatik
- Jika bahan langsung tiada maklumat berkaitan: katakan sahaja "Maklumat ini tiada dalam buku panduan". Jangan meneka atau mereka-reka"""

# ── 三种语言 ──────────────────────────────────────────────────
LANGS = {
    "zh": {
        "name": "中文",
        "docs": Path("data/docs/zh"),
        "model": "BAAI/bge-small-zh-v1.5",  # 只有中文时，中文专用的小模型就够了
        "chunk_size": 200,  # 按“字符”数切；中文一个字信息量大，200 字已经不少
        "overlap": 40,
        "system_prompt": ZH_SYSTEM_PROMPT,
        # build_prompt 拼 prompt 时用的标签（要和系统指令里的说法对上）
        "labels": {"context": "【参考资料】", "doc": "--- 资料 {i}（来源：{source}）---", "question": "【问题】"},
        # 拒答用语：回答里出现任意一个 = LLM 说“没找到”
        "refusals": ["没有找到"],
    },
    "en": {
        "name": "英文",
        "docs": Path("data/docs/en"),
        "model": "BAAI/bge-m3",  # bge-small-zh 只懂中文，英文和马来文要用多语言模型
        "chunk_size": 600,  # 同样的内容，英文的字符数大约是中文的 3 倍，块也切大一些
        "overlap": 120,
        "system_prompt": EN_SYSTEM_PROMPT,
        "labels": {"context": "[Reference material]", "doc": "--- Document {i} (source: {source}) ---", "question": "[Question]"},
        "refusals": ["couldn't find", "couldn’t find", "could not find"],
    },
    "ms": {
        "name": "马来文",
        "docs": Path("data/docs/ms"),
        "model": "BAAI/bge-m3",
        "chunk_size": 600,
        "overlap": 120,
        "system_prompt": MS_SYSTEM_PROMPT,
        "labels": {"context": "[Bahan rujukan]", "doc": "--- Dokumen {i} (sumber: {source}) ---", "question": "[Soalan]"},
        "refusals": ["tiada dalam buku panduan"],
    },
}

# 索引名：每种语言一个，加上三种语言合在一起的 "all"
INDEX_NAMES = [*LANGS, "all"]

QUESTIONS = Path("data/eval/questions.json")


def index_model(name: str) -> str:
    """某个索引用的 embedding 模型。"""
    return ALL_MODEL if name == "all" else LANGS[name]["model"]


def chunks_path(name: str) -> Path:
    """第 1 步的输出。"""
    return Path("data/chunks") / f"{name}.json"


def index_dir(name: str) -> Path:
    """第 2 步的输出：每个索引一个目录。"""
    return Path("data/index") / name
