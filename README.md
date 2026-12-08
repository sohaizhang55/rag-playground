**English** | [中文](README.zh.md)

# RAG Playground

A minimal RAG (Retrieval-Augmented Generation) pipeline written from scratch in Python, with no frameworks, so every step is visible. Each step is a single script you can run and inspect.

The test data is the employee handbook of **Xingyu Tech (星屿科技)**, a made-up company (`data/docs/`). Because the content is invented, the LLM cannot know it in advance: a correct answer means retrieval did its job.

> The documents, test questions and code comments are in Chinese, and the embedding model is Chinese-specific.

## Pipeline

| Step | Script | What it does | Status |
|---|---|---|---|
| 1 | `step1_chunk.py` | Load documents and split them into overlapping fixed-size chunks | ✅ |
| 2 | `step2_embed.py` | Embed each chunk with a local model (`BAAI/bge-small-zh-v1.5`) and save the vectors | ✅ |
| 3 | `step3_search.py` | Embed the question and return the most similar chunks (cosine similarity) | ✅ |
| 4 | `step4_ask.py` | Pass the retrieved chunks to an LLM (Gemini) to generate a sourced answer | ✅ |
| 5 | `eval.py` | Score retrieval and answers on a fixed question set (`data/eval/questions.json`) | ✅ |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # then put your key in LLM_API_KEY
```

Step 4 needs a Gemini API key (free tier available) from https://aistudio.google.com/apikey.

## Usage

No need to activate the virtual environment; call the Python inside `.venv` directly:

```powershell
.venv\Scripts\python.exe step1_chunk.py
.venv\Scripts\python.exe step1_chunk.py --size 100 --overlap 20
.venv\Scripts\python.exe step2_embed.py        # first run downloads the model (~100 MB)
.venv\Scripts\python.exe step3_search.py "年假有几天"                  # "How many days of annual leave?"
.venv\Scripts\python.exe step3_search.py "年假有几天" --top-k 5 --no-prefix
.venv\Scripts\python.exe step3_search.py        # interactive mode
.venv\Scripts\python.exe step4_ask.py "年假有几天"
.venv\Scripts\python.exe step4_ask.py "年假有几天" --show-prompt      # print the full prompt sent to the LLM
.venv\Scripts\python.exe step4_ask.py "年假有几天" --no-rag           # ask the LLM without retrieval
.venv\Scripts\python.exe step4_ask.py           # interactive mode
.venv\Scripts\python.exe eval.py                # retrieval only (free, a few seconds)
.venv\Scripts\python.exe eval.py --compare      # compare chunk sizes x query prefix on/off
.venv\Scripts\python.exe eval.py --llm          # also score answers (~21 API calls)
```

## Evaluation

The question set has 21 questions: 18 answerable and 3 whose answer is not in the handbook (the model should say so instead of guessing).

- **Retrieval** is scored by Hit@1, Hit@k and MRR: does the chunk containing the answer rank first, or at least in the top k?
- **Answers** are scored by required keywords, or by a refusal for the unanswerable questions.

Results with the default settings (chunk size 200, overlap 40, top-k 3, `gemini-3.5-flash-lite`):

| | Retrieval Hit@1 | Retrieval Hit@3 | Answers |
|---|---|---|---|
| First system prompt | 89% | 100% | 19/21 |
| Revised system prompt | 89% | 100% | **21/21** |

Both failures with the first prompt were over-cautious refusals: the right chunk was retrieved, but the model said "not found" because the handbook used different wording than the question. The revised prompt tells the model to answer when the answer can be directly inferred, and the unanswerable questions are still refused.

The question set is small and was written with the documents in view, so these numbers are a regression check for this repo, not a benchmark.

## Configuration

`.env` (not committed) holds:

| Variable | Example | Used by |
|---|---|---|
| `LLM_API_KEY` | your Gemini API key | steps 4 and 5 |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | steps 4 and 5 |

All LLM calls go through `generate()` in `step4_ask.py`, so switching to another LLM only means changing that one function.
