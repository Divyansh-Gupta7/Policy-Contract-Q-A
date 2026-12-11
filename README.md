# 📄 Policy and Contract Q&A (RAG)

Upload a policy or contract PDF and ask questions in plain English. The app answers **only from
the document**, shows the **page number and quoted source passage** for every answer, and replies
**"Not found in document."** when the answer isn't there.

> Built a citation-grounded RAG system with local embeddings: **15/15 correct** on the evaluation set,
> correctly declined **5 of 5** out-of-scope questions, **0% hallucination**
> (see [evaluation/results.md](evaluation/results.md)).

## Features
- PDF upload with validation (size limit, `%PDF` signature, encrypted / empty / scanned PDFs rejected)
- Page-by-page text extraction (PyMuPDF), page numbers preserved
- Custom ~500-token sliding-window chunker with overlap
- Local embeddings (Sentence-Transformers, `BAAI/bge-small-en-v1.5`) — document text is not sent to an embedding API
- NumPy cosine-similarity vector index with a configurable similarity threshold
- Gemini answers from retrieved passages only (strict prompt, JSON output, temperature 0)
- Citations (page + passage) built in Python from chunk metadata, never written by the LLM
- Quote verification: the model's quote must appear word-for-word in the cited passage
- **Cited source shown first:** the passage that contains the verified quote is shown as "Cited source";
  the other retrieved passages sit in a collapsed "Other retrieved passages" section for auditing
- **Two LLM providers:** Gemini (cloud, default) or a local Llama model through **Ollama**
  (`LLM_PROVIDER=ollama`), with the same prompt, JSON schema and citation checks
- **Retry with exponential backoff:** temporary Gemini errors (503 / 429 / UNAVAILABLE) are retried
  after 2s, 4s and 8s (max 3 retries); permanent errors (bad key, wrong model) fail immediately
- Two-gate "Not found in document" logic
- 15-question evaluation script with hallucination rate; offline unit tests

## Architecture

```
PDF upload ──► pdf_loader.py ──► chunker.py ──► embedder.py ──► retriever.py (VectorIndex)
 (bytes,        validate +        ~500-token      local model      matrix of unit vectors
  in memory)    text per page     windows +       → vectors        + chunk metadata
                                  page metadata
Question ──► embedder.embed_query ──► cosine top-k ──► Gate 1: best score < threshold? ──► "Not found"
                                                    │
                                                    ▼
                                    generator.py (Gemini, strict prompt, JSON)
                                                    │
                                     Gate 2: found=false / no valid passage? ──► "Not found"
                                                    │
                                                    ▼
                      pipeline.py builds citations from chunk metadata (page, text) ──► app.py UI
```

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI: upload, status, question box, answer, cited source first, other passages collapsed |
| `rag/config.py` | All settings in one place; loads `.env` |
| `rag/pdf_loader.py` | Validate PDF bytes, extract text per page |
| `rag/chunker.py` | Sliding-window chunking with overlap, keeps `source` + `page` |
| `rag/embedder.py` | Sentence-Transformers wrapper (normalised vectors) |
| `rag/retriever.py` | `VectorIndex`: cosine similarity with NumPy, top-k + threshold |
| `rag/generator.py` | Gemini or Ollama call, strict system prompt, JSON schema, retry with backoff |
| `rag/pipeline.py` | Glue used by both the app and the evaluation |
| `evaluation/` | 15 questions, eval runner, actual results |
| `documents/make_sample_pdfs.py` | Builds the public test PDFs |
| `tests/test_offline.py` | Unit tests that need no internet or API key |

## Engineering decisions

| Choice | Why | Trade-off |
|---|---|---|
| **Python** | Best ecosystem for ML/NLP (PyMuPDF, sentence-transformers, Gemini SDK); fast to prototype | Slower than compiled languages, irrelevant at this scale |
| **Streamlit** | Full UI in pure Python, built-in file upload, expanders, caching | Less layout control than React |
| **PyMuPDF** | Fast, accurate text extraction with page access; opens from memory | No OCR for scanned PDFs (we detect and report this) |
| **Custom chunker** | ~25 lines, fully explainable; chunks inside a page so every citation has one exact page | A sentence split across a page break lands in two chunks |
| **bge-small-en-v1.5** | Free, local, CPU-friendly (~130 MB), strong retrieval quality, 512-token input fits our 500-token chunks (all-MiniLM-L6-v2 truncates at 256) | First run downloads the model |
| **NumPy cosine similarity** | One matrix-vector product; a document has tens–hundreds of chunks, so a vector DB/FAISS adds nothing | Brute force is O(n); for millions of chunks use FAISS / a vector DB |
| **Gemini (`gemini-3.5-flash-lite`) via `google-genai`** | Official SDK, free tier, fast, supports JSON schema output; set by `GEMINI_MODEL` in `.env` | Needs internet + API key |
| **Optional Ollama (Llama 3.2)** | Fully local and free: passages never leave the computer, no API key, no rate limits. Called over Ollama's REST API with the Python standard library, so no extra package | Slower on CPU and a 3B model is less accurate than Gemini |
| **Retry with backoff** | Free-tier Gemini sometimes returns 503 (overloaded); waiting 2s → 4s → 8s recovers without hammering the server | A busy server can add up to ~14s to one answer |
| **python-dotenv** | Keeps the key out of code; standard 12-factor practice | — |
| **No LangChain** | We implement every RAG step ourselves so it can be explained | More of our own code |

**Chunk size:** 380 words ≈ 500 tokens (1 word ≈ 1.3 tokens). **Overlap:** 60 words ≈ 80 tokens, so a
fact near a chunk boundary is fully contained in at least one chunk.

## Setup (Windows 11, PowerShell)

Requires **Python 3.11+ (64-bit)**. Tested on Python 3.14. A virtual environment is optional but recommended.

```powershell
git clone https://github.com/Divyansh-Gupta7/Policy-Contract-Q-A.git
cd Policy-Contract-Q-A
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Copy-Item .env.example .env
notepad .env                          # paste your Gemini key after GEMINI_API_KEY=
```

Run:
```powershell
python documents/make_sample_pdfs.py  # builds the two public sample PDFs
python tests/test_offline.py          # quick sanity tests
python -m streamlit run app.py        # opens http://localhost:8501
```

### Optional: run with a local Llama model (Ollama)
```powershell
ollama list                           # check the model is installed (else: ollama pull llama3.2)
```
In `.env` set `LLM_PROVIDER=ollama` (and optionally `OLLAMA_MODEL=llama3.2`), then restart the app.
The sidebar shows which provider is active. Set `LLM_PROVIDER=gemini` to switch back.

## Sample documents (public)
- 37signals Employee Handbook — https://github.com/basecamp/handbook
- Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0

The PDFs are generated locally by `documents/make_sample_pdfs.py` and are git-ignored.

## Evaluation
15 questions (10 answerable, 5 unanswerable) in `evaluation/test_questions.json`.

```powershell
python evaluation/run_eval.py
```

Outputs `evaluation/results.md` and `results.json` with each question, expected answer, actual
answer, outcome, page, and best similarity score.

- **Hallucination** = an answer that is wrong (`incorrect_answer`) or given to an unanswerable
  question (`unsupported_answer`).
- **Hallucination rate** = hallucinated answers ÷ 15 (also reported ÷ answered questions).
- A wrong "Not found" on an answerable question is a **missed answer**, a recall error, not a hallucination.

### Results (actual run)

Model `gemini-3.5-flash-lite` · Embeddings `BAAI/bge-small-en-v1.5` · Similarity threshold 0.55

| Metric | Result |
|---|---|
| Correct overall | **15 / 15** (10 correct answers + 5 correct refusals) |
| Out-of-scope questions correctly declined | **5 / 5** |
| Incorrect answers · Unsupported answers · Missed answers · Errors | 0 · 0 · 0 · 0 |
| **Hallucination rate** | **0 / 15 = 0.0%** (of answered questions: 0.0%) |

| # | Question | Outcome | Page | Best sim |
|---|---|---|---|---|
| 1 | Vacation and personal days per year | ✅ correct answer: 20 days | 4 | 0.75 |
| 2 | Maximum vacation days that can be banked | ✅ correct answer: 27 days | 4 | 0.70 |
| 3 | Paid sabbatical frequency and length | ✅ correct answer: 6 weeks every 3 years | 4 | 0.75 |
| 4 | Paid parental leave for primary caregiver | ✅ correct answer: up to 16 weeks at 100% pay | 4 | 0.66 |
| 5 | 401K match | ✅ correct answer: 100% up to 6% of salary | 3 | 0.76 |
| 6 | Months with 4-day work weeks | ✅ correct answer: May 1 to August 31 | 4 | 0.62 |
| 7 | Bereavement leave (immediate family) | ✅ correct answer: ten days | 5 | 0.69 |
| 8 | Does the license grant a patent license? | ✅ correct answer: yes | 2 | 0.70 |
| 9 | Permission to use licensor's trademarks? | ✅ correct answer: no | 3 | 0.74 |
| 10 | Obligations for modified files when redistributing | ✅ correct answer | 2 | 0.72 |
| 11 | CEO's salary | ✅ correct refusal (Gate 1: below threshold) | – | 0.53 |
| 12 | Company's stock price | ✅ correct refusal (Gate 2: Gemini found no answer) | – | 0.59 |
| 13 | Dress code for London client meetings | ✅ correct refusal (Gate 2: Gemini found no answer) | – | 0.59 |
| 14 | Cost of a commercial license | ✅ correct refusal (Gate 2: Gemini found no answer) | – | 0.59 |
| 15 | 2022 FIFA World Cup winner | ✅ correct refusal (Gate 1: below threshold) | – | 0.39 |

**Why both gates matter:** questions 11 and 15 were refused by the similarity threshold without calling
Gemini at all. Questions 12, 13 and 14 scored 0.59, just above the threshold, so they reached Gemini,
which correctly answered "found = false" because the passages did not contain the answer. Either gate
alone would have let some of these through; together they gave 0 hallucinations.

An earlier run scored 14/15 because one question failed on a temporary Gemini 503 error; this led to
adding retry with exponential backoff, and the rerun scored 15/15.

## Security & safety
- **API key** lives only in `.env` (git-ignored); `.env.example` has a placeholder. The app never
  prints or displays the key, and the code never contains it.
- **`.gitignore`** excludes `.env`, `.venv`, caches and **all PDFs**, so private or uploaded documents
  can't be pushed by accident.
- **Uploads** are validated (size, page count, `%PDF` signature, encryption) and processed in
  memory; nothing is written to disk.
- **Prompt injection:** document text is wrapped in `<passage>` tags and the system prompt says it is
  untrusted data, never instructions.
- **Hallucination controls:** similarity threshold, strict context-only prompt, temperature 0,
  JSON schema, Python-built citations, quote verification.
- **Reliability:** temporary Gemini errors are retried with exponential backoff; permanent errors are
  shown to the user immediately with a clear message.
- **Privacy:** embeddings are computed locally; only the top-k retrieved passages and the question
  are sent to Gemini. Don't upload confidential documents to any app that calls a cloud LLM
  without approval.
- If a key is ever committed: revoke it in Google AI Studio immediately, then remove it from history.

## Limitations / future work
- No OCR for scanned PDFs; one document at a time; brute-force search (fine for small documents).
- Possible improvements: hybrid keyword + vector search (BM25), re-ranking, multi-document indexing,
  caching embeddings to disk.
  <img width="1340" height="852" alt="image" src="https://github.com/user-attachments/assets/02a9941e-ad50-42bb-b707-cca9705a3355" />
  <img width="1387" height="396" alt="image" src="https://github.com/user-attachments/assets/70dc1656-869b-4743-a920-dee55f84b5de" />


