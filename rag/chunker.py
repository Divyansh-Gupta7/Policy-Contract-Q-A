"""Step 2: split page text into ~500-token chunks with overlap (custom sliding window).

Design choice: we chunk *inside each page*. A chunk never spans two pages, so every
chunk has exactly one page number and the citation shown to the user is always exact.
Trade-off: a sentence that crosses a page break is split, but overlap and top-k
retrieval usually still recover the answer.
"""
from rag.config import CHUNK_WORDS, OVERLAP_WORDS


def chunk_pages(pages: list[dict], source: str,
                chunk_words: int = CHUNK_WORDS,
                overlap_words: int = OVERLAP_WORDS) -> list[dict]:
    """Turn [{"page", "text"}] into [{"id", "source", "page", "text"}].

    Sliding window: take `chunk_words` words, then move forward by
    (chunk_words - overlap_words) so neighbouring chunks share `overlap_words` words.
    """
    if overlap_words >= chunk_words:
        raise ValueError("overlap must be smaller than chunk size")
    step = chunk_words - overlap_words

    chunks = []
    for p in pages:
        words = p["text"].split()
        start = 0
        while start < len(words):
            piece = words[start:start + chunk_words]
            chunks.append({
                "id": len(chunks),       # position in the index = row in the matrix
                "source": source,         # file name, kept for the citation
                "page": p["page"],        # 1-based page number, kept for the citation
                "text": " ".join(piece),
            })
            if start + chunk_words >= len(words):
                break                     # last window reached the end of the page
            start += step
    return chunks
