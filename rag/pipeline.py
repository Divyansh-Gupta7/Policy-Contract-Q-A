"""Glue code used by BOTH the Streamlit app and the evaluation script, so what we
evaluate is exactly what the user runs."""
import re

from rag.chunker import chunk_pages
from rag.config import NOT_FOUND, SIM_THRESHOLD, TOP_K
from rag.generator import generate_answer
from rag.pdf_loader import extract_pages
from rag.retriever import VectorIndex, build_index


def ingest_pdf(data: bytes, filename: str, embedder) -> tuple[VectorIndex, dict]:
    """PDF bytes -> pages -> chunks -> vectors -> index. Returns (index, stats)."""
    pages = extract_pages(data)
    chunks = chunk_pages(pages, source=filename)
    index = build_index(chunks, embedder)
    stats = {"pages_with_text": len(pages), "chunks": len(chunks),
             "words": sum(len(p["text"].split()) for p in pages)}
    return index, stats


def _normalise(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def answer_question(question: str, index: VectorIndex, embedder, client,
                    top_k: int = TOP_K, threshold: float = SIM_THRESHOLD) -> dict:
    """Full RAG answer. Returns a dict the UI / eval can display:
    status: "answered" | "not_found" | "error"
    """
    question = question.strip()
    if not question:
        return {"status": "error", "answer": "Please type a question."}

    q_vec = embedder.embed_query(question)
    hits = index.search(q_vec, top_k=top_k, threshold=threshold)
    best = index.best_score(q_vec)

    # Gate 1 (retrieval): nothing similar enough -> refuse WITHOUT calling the LLM.
    if not hits:
        return {"status": "not_found", "answer": NOT_FOUND, "best_score": best,
                "reason": f"No passage reached the similarity threshold ({threshold:.2f}).",
                "citations": [], "retrieved": []}

    try:
        llm = generate_answer(client, question, hits)
    except Exception as exc:  # network error, wrong model name, quota, bad key...
        return {"status": "error", "answer": f"Gemini call failed: {type(exc).__name__}: {exc}",
                "best_score": best, "citations": [], "retrieved": hits}

    # Keep only passage numbers that really exist (1..len(hits)).
    used = sorted({n for n in llm.used_passages if 1 <= n <= len(hits)})

    # Gate 2 (generation): model says not found, or gives no valid citation.
    if not llm.found or not llm.answer.strip() or not used:
        return {"status": "not_found", "answer": NOT_FOUND, "best_score": best,
                "reason": "Passages were retrieved, but the model found no supported answer.",
                "citations": [], "retrieved": hits}

    # Citations are built from OUR metadata, not from text the model wrote.
    citations = []
    for n in used:
        h = hits[n - 1]
        verified = bool(llm.quote) and _normalise(llm.quote) in _normalise(h["text"])
        citations.append({"source": h["source"], "page": h["page"], "score": h["score"],
                          "text": h["text"], "quote": llm.quote if verified else "",
                          "quote_verified": verified})
    return {"status": "answered", "answer": llm.answer.strip(), "best_score": best,
            "citations": citations, "retrieved": hits,
            "quote_verified": any(c["quote_verified"] for c in citations)}
