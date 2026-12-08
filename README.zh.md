[English](README.md) | **中文**

# RAG Playground

从零手写一个最小的 RAG，不用任何框架，目的是看清每一步。每一步都是一个可以单独运行、单独查看的脚本。

测试资料是一家虚构公司「星屿科技」的员工手册。内容是编的，LLM 事先不可能知道，所以只要答对了，就说明检索起了作用。

手册有三种语言版本，内容完全相同：中文（`data/docs/zh/`）、英文（`data/docs/en/`）、马来文（`data/docs/ms/`）。程序会自动判断问题是什么语言，然后去查那种语言的手册，所以用三种语言中的任何一种提问都可以。

## 路线

| 步骤 | 脚本 | 做什么 | 状态 |
|---|---|---|---|
| 1 | `step1_chunk.py` | 按语言分别读取文档并切块 | ✅ |
| 2 | `step2_embed.py` | 用本地模型把每块转成向量，每种语言存一个索引 | ✅ |
| 3 | `step3_search.py` + `retriever.py` | 判断问题的语言，在那种语言的索引里找最相似的块 | ✅ |
| 4 | `step4_ask.py` | 把检索结果交给 LLM（Gemini），用提问的语言生成带出处的回答 | ✅ |
| 5 | `eval.py` | 用一组固定的问题打分（`data/eval/questions.json`），比较不同做法的效果 | ✅ |

每种语言的设置都在 `config.py` 里：

| 语言 | embedding 模型 | 块大小 / 重叠 |
|---|---|---|
| 中文（`zh`） | `BAAI/bge-small-zh-v1.5`（只懂中文，512 维，约 100MB） | 200 / 40 字 |
| 英文（`en`） | `BAAI/bge-m3`（多语言，1024 维，约 2.2GB） | 600 / 120 字符 |
| 马来文（`ms`） | `BAAI/bge-m3` | 600 / 120 字符 |
| 三种合在一起（`all`） | `BAAI/bge-m3` | 各语言用自己的设置 |

`all` 索引把三种语言放在一起，用来和“按语言检索”做对比。

## 安装

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # 然后在 .env 里填入 LLM_API_KEY
```

第 4 步需要 Gemini API key（有免费额度），在 https://aistudio.google.com/apikey 申请。

## 运行

不需要激活虚拟环境，直接用 `.venv` 里的 Python 执行：

```powershell
.venv\Scripts\python.exe step1_chunk.py                 # 全部语言，再加上合并的 all
.venv\Scripts\python.exe step1_chunk.py --lang zh --size 100 --overlap 20
.venv\Scripts\python.exe step2_embed.py                 # 第一次会下载模型（约 100MB + 2.2GB）
.venv\Scripts\python.exe step3_search.py "年假有几天"               # 中文问题 → 查中文手册
.venv\Scripts\python.exe step3_search.py "Berapa hari cuti tahunan?" # 马来文问题 → 查马来文手册
.venv\Scripts\python.exe step3_search.py "年假有几天" --lang en      # 指定查英文手册（跨语言检索）
.venv\Scripts\python.exe step3_search.py "年假有几天" --search-all   # 三种语言一起检索
.venv\Scripts\python.exe step3_search.py                 # 交互模式，连续提问
.venv\Scripts\python.exe step4_ask.py "How many days of annual leave?"
.venv\Scripts\python.exe step4_ask.py "年假有几天" --show-prompt      # 看发给 LLM 的完整 prompt
.venv\Scripts\python.exe step4_ask.py "年假有几天" --no-rag           # 不检索，直接问 LLM
.venv\Scripts\python.exe step4_ask.py                    # 交互模式
.venv\Scripts\python.exe eval.py                         # 检索：3 种语言 × 2 种检索方式（免费）
.venv\Scripts\python.exe eval.py --compare --lang en     # 比较某种语言的多组切块大小
.venv\Scripts\python.exe eval.py --llm --lang zh         # 连回答一起评（每题 1 次 API 调用）
```

## 怎么判断语言

`retriever.py` 里的 `detect_lang()` 用的是简单规则：问题里只要有汉字就算中文，所以“年假 can carry forward 吗?”这种中英混合的问题会去查中文手册。没有汉字的，就数一数马来文常见词（`berapa`、`boleh`、`yang`……）和英文常见词（`what`、`how`、`the`……），哪种多就判定为哪种。

## 评测结果

测试题一共 21 道，每道都有中文、英文、马来文三个版本：18 道能在手册里找到答案，3 道手册里没有答案（模型应该回答“没找到”，不能乱编）。

- **检索**：用 Hit@1、Hit@k、MRR 打分，看包含答案的块是不是排第 1，或者至少进了前 k 名。三种语言的手册内容一样，所以找到任意一个语言版本的答案都算命中。
- **回答**：能答的题检查回答里有没有关键词；不能答的题检查有没有老实说“没找到”。

以下结果都是 top-k 3、`gemini-3.5-flash-lite`。

### 按语言检索 vs 全部一起检索

| 提问语言 | 检索方式 | 语言识别 | Hit@1 | Hit@3 | MRR | 前 3 块里同一条信息 |
|---|---|---|---|---|---|---|
| 中文 | 按语言 | 100% | **89%** | 100% | **0.94** | 1.1 |
| 中文 | 全部一起 | 100% | 78% | 100% | 0.88 | 2.4 |
| 英文 | 按语言 | 100% | **100%** | 100% | **1.00** | 1.2 |
| 英文 | 全部一起 | 100% | 78% | 100% | 0.89 | 2.4 |
| 马来文 | 按语言 | 100% | **89%** | 100% | **0.94** | 1.2 |
| 马来文 | 全部一起 | 100% | 83% | 100% | 0.92 | 2.6 |

三种语言都是**按语言检索更好**，答案排第 1 的比例更高。全部一起检索还会浪费前 3 名的位置：3 块里平均有 2.4～2.6 块是同一条信息的不同语言版本，LLM 实际看到的有用信息更少。

### 回答（按语言检索）

| 提问语言 | 能答的题 | 不能答的题 | 总分 |
|---|---|---|---|
| 中文 | 18/18 | 3/3 | **21/21** |
| 英文 | 17/18 | 3/3 | **20/21** |
| 马来文 | 17/18 | 3/3 | **20/21** |

英文和马来文答错的是同一题：“员工 Wi-Fi 密码是什么”。检索对了，但模型说没找到，因为手册写的是员工用 YuTong 账号登录，而不是给出一个密码。这题的中文版答对了，说明翻译后的英文、马来文系统指令，在这种需要推一步的题上，效果还不如中文版。

之前只有中文题时也遇到过同样的问题：第一版系统指令得了 19/21，两题都是太保守；加上“能从资料直接推出答案的，也要回答”之后，提高到了 21/21。

测试题少，而且是看着文档写的，所以这些数字只适合用来检查这个项目改动后有没有变差，不能当作通用的评测基准。

## 配置

`.env`（不会提交）里有两个变量：

| 变量 | 例子 | 哪些步骤用到 |
|---|---|---|
| `LLM_API_KEY` | 你的 Gemini API key | 第 4、5 步 |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | 第 4、5 步 |

语言、embedding 模型、切块大小、系统指令都在 `config.py` 里。所有调用 LLM 的代码都在 `step4_ask.py` 的 `generate()` 里，换成别家 LLM 只需要改这一个函数。
