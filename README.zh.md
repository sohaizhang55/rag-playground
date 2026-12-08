[English](README.md) | **中文**

# RAG Playground

从零手写一个最小的 RAG，不用任何框架，目的是看清每一步。

测试资料是一家虚构公司「星屿科技」的员工手册（`data/docs/`）。内容是编的，LLM 事先不可能知道，所以只要答对了，就说明检索起了作用。

## 路线

| 步骤 | 脚本 | 做什么 | 状态 |
|---|---|---|---|
| 1 | `step1_chunk.py` | 读取文档并切块 | ✅ |
| 2 | `step2_embed.py` | 把每块转成向量并存起来（本地模型 `bge-small-zh-v1.5`） | ✅ |
| 3 | `step3_search.py` | 把问题转成向量，找最相似的块 | ✅ |
| 4 | `step4_ask.py` | 把检索结果交给 LLM（Gemini）生成答案 | ✅ |
| 5 | `eval.py` | 用一组问题打分（`data/eval/questions.json`），比较不同参数的效果 | ✅ |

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
.venv\Scripts\python.exe step1_chunk.py
.venv\Scripts\python.exe step1_chunk.py --size 100 --overlap 20
.venv\Scripts\python.exe step2_embed.py        # 第一次会下载约 100MB 的模型
.venv\Scripts\python.exe step3_search.py "年假有几天"
.venv\Scripts\python.exe step3_search.py "年假有几天" --top-k 5 --no-prefix
.venv\Scripts\python.exe step3_search.py        # 交互模式，连续提问
.venv\Scripts\python.exe step4_ask.py "年假有几天"
.venv\Scripts\python.exe step4_ask.py "年假有几天" --show-prompt   # 看发给 LLM 的完整 prompt
.venv\Scripts\python.exe step4_ask.py "年假有几天" --no-rag        # 不检索，直接问 LLM
.venv\Scripts\python.exe step4_ask.py        # 交互模式
.venv\Scripts\python.exe eval.py                # 只评检索（免费）
.venv\Scripts\python.exe eval.py --compare      # 比较多组切块参数
.venv\Scripts\python.exe eval.py --llm          # 连回答一起评（约 21 次 API 调用）
```

## 评测结果

测试题一共 21 道：18 道能在手册里找到答案，3 道手册里没有答案（模型应该回答“没找到”，不能乱编）。

- **检索**：用 Hit@1、Hit@k、MRR 打分，看包含答案的块是不是排第 1，或者至少进了前 k 名。
- **回答**：能答的题检查回答里有没有关键词；不能答的题检查有没有老实说“没有找到”。

默认参数下的结果（切块 200 字、重叠 40 字、top-k 3、`gemini-3.5-flash-lite`）：

| | 检索 Hit@1 | 检索 Hit@3 | 回答 |
|---|---|---|---|
| 第一版系统指令 | 89% | 100% | 19/21 |
| 改进后的系统指令 | 89% | 100% | **21/21** |

第一版答错的 2 题都是**太保守**：正确的块已经检索到了，但手册的用词和问题不一样，模型就说“没找到”。改进后的指令要求：能从资料直接推出答案的，也要回答。改完后，3 道不能答的题依然老实回答“没找到”。

测试题少，而且是看着文档写的，所以这些数字只适合用来检查这个项目改动后有没有变差，不能当作通用的评测基准。

## 配置

`.env`（不会提交）里有两个变量：

| 变量 | 例子 | 哪些步骤用到 |
|---|---|---|
| `LLM_API_KEY` | 你的 Gemini API key | 第 4、5 步 |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | 第 4、5 步 |

所有调用 LLM 的代码都在 `step4_ask.py` 的 `generate()` 里，换成别家 LLM 只需要改这一个函数。
