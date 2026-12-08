**English** | [中文](README.zh.md)

# RAG Playground

A minimal RAG (Retrieval-Augmented Generation) pipeline written from scratch in Python, with no frameworks, so every step is visible. Each step is a single script you can run and inspect.

The test data is the employee handbook of **Xingyu Tech (星屿科技)**, a made-up company. Because the content is invented, the LLM cannot know it in advance: a correct answer means retrieval did its job.

The handbook comes in three languages with the same content: Chinese (`data/docs/zh/`), English (`data/docs/en/`) and Malay (`data/docs/ms/`). The pipeline detects the language of each question and searches the handbook in that language, so you can ask in any of the three.

> Code comments are in Chinese.

## Pipeline

| Step | Script | What it does | Status |
|---|---|---|---|
| 1 | `step1_chunk.py` | Load documents and split them into overlapping fixed-size chunks, per language | ✅ |
| 2 | `step2_embed.py` | Embed each chunk with a local model and save one index per language | ✅ |
| 3 | `step3_search.py` + `retriever.py` | Detect the question's language and return the most similar chunks from that language's index | ✅ |
| 4 | `step4_ask.py` | Pass the retrieved chunks to an LLM (Gemini) to generate a sourced answer in the question's language | ✅ |
| 5 | `eval.py` | Score retrieval and answers on a fixed question set (`data/eval/questions.json`) | ✅ |

Per-language settings are in `config.py`:

| Language | Embedding model | Chunk size / overlap |
|---|---|---|
| Chinese (`zh`) | `BAAI/bge-small-zh-v1.5` (Chinese only, 512-dim, ~100 MB) | 200 / 40 characters |
| English (`en`) | `BAAI/bge-m3` (multilingual, 1024-dim, ~2.2 GB) | 600 / 120 characters |
| Malay (`ms`) | `BAAI/bge-m3` | 600 / 120 characters |
| All three together (`all`) | `BAAI/bge-m3` | each language's own setting |

The `all` index puts all three languages in one index. It exists to compare against searching by language.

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
.venv\Scripts\python.exe step1_chunk.py                 # all languages, plus the combined "all"
.venv\Scripts\python.exe step1_chunk.py --lang zh --size 100 --overlap 20
.venv\Scripts\python.exe step2_embed.py                 # first run downloads the models (~100 MB + ~2.2 GB)
.venv\Scripts\python.exe step3_search.py "年假有几天"               # Chinese question -> Chinese handbook
.venv\Scripts\python.exe step3_search.py "Berapa hari cuti tahunan?" # Malay question -> Malay handbook
.venv\Scripts\python.exe step3_search.py "年假有几天" --lang en      # force the English handbook (cross-lingual)
.venv\Scripts\python.exe step3_search.py "年假有几天" --search-all   # search all three languages together
.venv\Scripts\python.exe step3_search.py                 # interactive mode
.venv\Scripts\python.exe step4_ask.py "How many days of annual leave?"
.venv\Scripts\python.exe step4_ask.py "年假有几天" --show-prompt      # print the full prompt sent to the LLM
.venv\Scripts\python.exe step4_ask.py "年假有几天" --no-rag           # ask the LLM without retrieval
.venv\Scripts\python.exe step4_ask.py                    # interactive mode
.venv\Scripts\python.exe eval.py                         # retrieval, 3 languages x 2 search modes (free)
.venv\Scripts\python.exe eval.py --compare --lang en     # compare chunk sizes for one language
.venv\Scripts\python.exe eval.py --llm --lang zh         # also score answers (one API call per question)
```

## How language detection works

`detect_lang()` in `retriever.py` uses simple rules: a question with any Chinese characters is Chinese (so a mixed question like "年假 can carry forward 吗?" goes to the Chinese handbook). Otherwise it counts common Malay words (`berapa`, `boleh`, `yang`...) against common English words (`what`, `how`, `the`...) and picks whichever is higher.

## Evaluation

The question set has 21 questions, each written in Chinese, English and Malay: 18 answerable and 3 whose answer is not in the handbook (the model should say so instead of guessing).

- **Retrieval** is scored by Hit@1, Hit@k and MRR: does the chunk containing the answer rank first, or at least in the top k? Since the three handbooks say the same thing, a chunk in any language that contains the answer counts.
- **Answers** are scored by required keywords, or by a refusal for the unanswerable questions.

All results use top-k 3 and `gemini-3.5-flash-lite`.

### Search by language vs. all together

| Question language | Search | Language detected | Hit@1 | Hit@3 | MRR | Same fact in top 3 |
|---|---|---|---|---|---|---|
| Chinese | by language | 100% | **89%** | 100% | **0.94** | 1.1 |
| Chinese | all together | 100% | 78% | 100% | 0.88 | 2.4 |
| English | by language | 100% | **100%** | 100% | **1.00** | 1.2 |
| English | all together | 100% | 78% | 100% | 0.89 | 2.4 |
| Malay | by language | 100% | **89%** | 100% | **0.94** | 1.2 |
| Malay | all together | 100% | 83% | 100% | 0.92 | 2.6 |

Searching by language ranks the answer first more often in all three languages. Searching all together also wastes the top 3: on average 2.4 to 2.6 of the 3 chunks are the same fact in different languages, so the LLM sees less distinct information.

### Answers (search by language)

| Question language | Answerable | Unanswerable | Total |
|---|---|---|---|
| Chinese | 18/18 | 3/3 | **21/21** |
| English | 17/18 | 3/3 | **20/21** |
| Malay | 17/18 | 3/3 | **20/21** |

The English and Malay failures are the same question, "What is the staff Wi-Fi password?". The right chunk was retrieved, but the model said it could not find the answer, because the handbook says staff log in with their YuTong account rather than giving a password. The Chinese version of this question is answered correctly, so the translated system prompts are not yet as effective as the Chinese one on questions that need a small inference.

An earlier round on the Chinese questions showed the same problem. The first system prompt scored 19/21 with two over-cautious refusals; telling the model to answer when the answer can be directly inferred brought it to 21/21.

The question set is small and was written with the documents in view, so these numbers are a regression check for this repo, not a benchmark.

## Configuration

`.env` (not committed) holds:

| Variable | Example | Used by |
|---|---|---|
| `LLM_API_KEY` | your Gemini API key | steps 4 and 5 |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | steps 4 and 5 |

Languages, embedding models, chunk sizes and system prompts are in `config.py`. All LLM calls go through `generate()` in `step4_ask.py`, so switching to another LLM only means changing that one function.
