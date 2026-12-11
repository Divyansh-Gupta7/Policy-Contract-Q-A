"""Step 3: turn text into vectors with a local Sentence-Transformers model."""
import numpy as np

from rag.config import EMBED_MODEL, QUERY_PREFIX


class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        # Imported here so the rest of the code (and tests) load fast.
        from sentence_transformers import SentenceTransformer
        # First run downloads the model (~130 MB) to the local cache; then it is offline.
        self.model = SentenceTransformer(model_name)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Return an (n, d) float32 matrix. normalize_embeddings=True makes every
        row length 1, so cosine similarity becomes a plain dot product."""
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                 convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)

    def embed_query(self, question: str) -> np.ndarray:
        """Return a (d,) vector for the question (with the bge query instruction)."""
        return self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True,
                                 convert_to_numpy=True)[0].astype(np.float32)
