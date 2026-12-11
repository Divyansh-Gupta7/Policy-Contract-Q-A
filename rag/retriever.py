"""Step 4: an in-memory vector index + cosine-similarity search written with NumPy."""
import numpy as np

from rag.config import SIM_THRESHOLD, TOP_K


class VectorIndex:
    """Row i of `vectors` is the embedding of `chunks[i]`. Keeping both in the same
    order is what links a search hit back to its page number and text."""

    def __init__(self, chunks: list[dict], vectors: np.ndarray):
        assert len(chunks) == len(vectors), "every chunk needs exactly one vector"
        self.chunks = chunks
        self.vectors = vectors  # shape (n_chunks, dim), rows already unit length

    def search(self, query_vec: np.ndarray, top_k: int = TOP_K,
               threshold: float = SIM_THRESHOLD) -> list[dict]:
        """Return up to top_k chunks whose cosine similarity >= threshold, best first.

        cosine(a, b) = a.b / (|a| |b|). Because all vectors are normalised (|v| = 1),
        this is just a.b, so one matrix-vector product scores every chunk at once.
        """
        q = query_vec / (np.linalg.norm(query_vec) + 1e-12)   # safety re-normalise
        scores = self.vectors @ q                              # (n_chunks,)
        best = np.argsort(-scores)[:top_k]                     # indices, highest first
        hits = []
        for i in best:
            if scores[i] < threshold:
                break                                          # rest are even lower
            hits.append({**self.chunks[i], "score": float(scores[i])})
        return hits

    def best_score(self, query_vec: np.ndarray) -> float:
        """Highest similarity in the index (used by the evaluation to tune the threshold)."""
        q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        return float((self.vectors @ q).max())


def build_index(chunks: list[dict], embedder) -> VectorIndex:
    vectors = embedder.embed_passages([c["text"] for c in chunks])
    return VectorIndex(chunks, vectors)
