# 📄 Policy and Contract Q&A (RAG)

Upload a policy or contract PDF and ask questions in plain English. The app answers **only from
the document**, shows the **page number and quoted source passage** for every answer, and replies
**"Not found in document."** when the answer isn't there.

> Built a citation-grounded RAG system with local embeddings; correctly declined **X of 5**
> out-of-scope questions (see [evaluation/results.md](evaluation/results.md)).

## Features
- PDF upload with validation (size limit, `%PDF` signature, encrypted / empty / scanned PDFs rejected)
- Page-by-page text extraction (PyMuPDF), page numbers preserved
- Custom ~500-token sliding-window chunker with overlap
- Local embeddings (Sentence-Transformers, `BAAI/bge-small-en-v1.5`) — document text is not sent to an embedding API
- NumPy cosine-similarity vector index with a configurable similarity threshold
- Gemini answers from retrieved passages only (strict prompt, JSON output, temperature 0)
- Citations (page + passage) built in Python from chunk metadata, never written by the LLM
- Quote verification: the model's quote must appear word-for-word in the cited passage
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
| `app.py` | Streamlit UI: upload, status, question box, answers, expandable sources |
| `rag/config.py` | All settings in one place; loads `.env` |
| `rag/pdf_loader.py` | Validate PDF bytes, extract text per page |
| `rag/chunker.py` | Sliding-window chunking with overlap, keeps `source` + `page` |
| `rag/embedder.py` | Sentence-Transformers wrapper (normalised vectors) |
| `rag/retriever.py` | `VectorIndex`: cosine similarity with NumPy, top-k + threshold |
| `rag/generator.py` | Gemini call, strict system prompt, JSON schema |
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
| **Gemini via `google-genai`** | Official SDK, free tier, supports JSON schema output | Needs internet + API key |
| **python-dotenv** | Keeps the key out of code; standard 12-factor practice | — |
| **No LangChain** | We implement every RAG step ourselves so it can be explained | More of our own code |

**Chunk size:** 380 words ≈ 500 tokens (1 word ≈ 1.3 tokens). **Overlap:** 60 words ≈ 80 tokens, so a
fact near a chunk boundary is fully contained in at least one chunk.

## Setup (Windows 11, PowerShell)

Requires **Python 3.11 (64-bit)**.

```powershell
git clone https://github.com/<your-username>/Policy-Contract-QA.git
cd Policy-Contract-QA
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt

Copy-Item .env.example .env
notepad .env                          # paste your Gemini key after GEMINI_API_KEY=
```

Run:
```powershell
python documents/make_sample_pdfs.py  # builds the two public sample PDFs
python tests/test_offline.py          # quick sanity tests
streamlit run app.py                  # opens http://localhost:8501
```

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

**Results:** _paste the summary from `evaluation/results.md` here after running._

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
- **Privacy:** embeddings are computed locally; only the top-k retrieved passages and the question
  are sent to Gemini. Don't upload confidential documents to any app that calls a cloud LLM
  without approval.
- If a key is ever committed: revoke it in Google AI Studio immediately, then remove it from history.

## Limitations / future work
- No OCR for scanned PDFs; one document at a time; brute-force search (fine for small documents).
- Possible improvements: hybrid keyword + vector search (BM25), re-ranking, multi-document indexing,
  caching embeddings to disk.
