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
| 5 | `eval.py` | 用一组问题打分，比较不同参数的效果 | ⏳ |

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
```
