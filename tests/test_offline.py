"""Offline tests: no internet, no API key, no model download needed.

Run from the project root:  python tests/test_offline.py
A fake embedder (word hashing) and a fake Gemini client stand in for the real ones,
so we can test chunking, validation, retrieval gating and citation building.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunker import chunk_pages                       # noqa: E402
from rag.generator import (LLMAnswer, OllamaClient, call_with_retry,  # noqa: E402
                           generate_answer)
from rag.pdf_loader import PDFError, extract_pages         # noqa: E402
from rag.pipeline import answer_question                   # noqa: E402
from rag.retriever import VectorIndex                      # noqa: E402


class FakeEmbedder:
    """Bag-of-words hashed into 512 dims, L2-normalised. Good enough for tests."""
    def _vec(self, text):
        v = np.zeros(512, dtype=np.float32)
        for w in text.lower().split():
            v[hash(w.strip(".,?")) % 512] += 1
        return v / (np.linalg.norm(v) + 1e-12)

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, q):
        return self._vec(q)


class FakeClient:
    """Mimics client.models.generate_content(...).parsed"""
    def __init__(self, answer: LLMAnswer):
        self.calls = 0
        self.models = SimpleNamespace(generate_content=self._gen)
        self._answer = answer

    def _gen(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(parsed=self._answer, text="")


def test_chunker_overlap_and_pages():
    words = [f"w{i}" for i in range(1000)]
    chunks = chunk_pages([{"page": 3, "text": " ".join(words)}], "a.pdf", 380, 60)
    assert len(chunks) == 3, len(chunks)
    assert all(c["page"] == 3 and c["source"] == "a.pdf" for c in chunks)
    assert chunks[0]["text"].split()[-60:] == chunks[1]["text"].split()[:60]  # overlap
    assert chunks[-1]["text"].split()[-1] == "w999"                            # nothing lost


def test_pdf_validation():
    for bad in (b"", b"hello this is not a pdf"):
        try:
            extract_pages(bad)
            raise AssertionError("should have failed")
        except PDFError:
            pass


def test_real_pdf_extraction():
    pdf = Path(__file__).resolve().parent.parent / "documents" / "apache_license_2.0.pdf"
    if pdf.exists():
        pages = extract_pages(pdf.read_bytes())
        assert pages[0]["page"] == 1 and "Apache License" in pages[0]["text"]


def make_index():
    emb = FakeEmbedder()
    chunks = [
        {"id": 0, "source": "h.pdf", "page": 4, "text": "Employees get 20 days of paid vacation leave every year."},
        {"id": 1, "source": "h.pdf", "page": 7, "text": "Laptops are replaced every three years by the ops team."},
    ]
    return emb, VectorIndex(chunks, emb.embed_passages([c["text"] for c in chunks]))


def test_not_found_without_calling_llm():
    emb, idx = make_index()
    client = FakeClient(LLMAnswer(found=True, answer="x", used_passages=[1], quote=""))
    r = answer_question("CEO salary stock price", idx, emb, client, threshold=0.3)
    assert r["status"] == "not_found" and client.calls == 0


def test_answer_with_python_built_citation():
    emb, idx = make_index()
    client = FakeClient(LLMAnswer(found=True, answer="20 days per year.", used_passages=[1, 9],
                                  quote="Employees get 20 days of paid vacation leave every year."))
    r = answer_question("how many days of paid vacation leave", idx, emb, client, threshold=0.3)
    assert r["status"] == "answered", r
    assert [c["page"] for c in r["citations"]] == [4]   # invalid passage 9 dropped
    assert r["quote_verified"]


def test_model_says_not_found():
    emb, idx = make_index()
    client = FakeClient(LLMAnswer(found=False, answer="", used_passages=[], quote=""))
    r = answer_question("how many days of paid vacation leave", idx, emb, client, threshold=0.3)
    assert r["status"] == "not_found" and client.calls == 1


def test_fake_quote_is_flagged():
    emb, idx = make_index()
    client = FakeClient(LLMAnswer(found=True, answer="20 days.", used_passages=[1],
                                  quote="Employees get 45 days of vacation."))
    r = answer_question("how many days of paid vacation leave", idx, emb, client, threshold=0.3)
    assert r["status"] == "answered" and not r["quote_verified"]


class FlakyClient(FakeClient):
    """Fails with a 503 'UNAVAILABLE' error the first `failures` times, then works."""
    def __init__(self, answer, failures, code=503):
        super().__init__(answer)
        self.failures, self.code = failures, code

    def _gen(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            err = Exception(f"{self.code} UNAVAILABLE. The model is overloaded.")
            err.code = self.code
            raise err
        return SimpleNamespace(parsed=self._answer, text="")


def test_retry_on_503_then_success():
    waits = []
    ok = LLMAnswer(found=True, answer="20 days.", used_passages=[1], quote="")
    client = FlakyClient(ok, failures=2)
    out = generate_answer(client, "q", [{"page": 1, "text": "t"}], sleep=waits.append)
    assert out.answer == "20 days." and client.calls == 3
    assert waits == [2, 4]                      # exponential backoff


def test_retry_gives_up_after_3_retries():
    waits = []
    client = FlakyClient(LLMAnswer(found=False, answer="", used_passages=[], quote=""), failures=99)
    try:
        generate_answer(client, "q", [{"page": 1, "text": "t"}], sleep=waits.append)
        raise AssertionError("should have raised")
    except Exception as exc:
        assert getattr(exc, "code", None) == 503
    assert client.calls == 4 and waits == [2, 4, 8]


def test_no_retry_on_permanent_error():
    waits, calls = [], []

    def bad_key():
        calls.append(1)
        err = Exception("400 INVALID_ARGUMENT. API key not valid.")
        err.code = 400
        raise err
    try:
        call_with_retry(bad_key, sleep=waits.append)
    except Exception:
        pass
    assert len(calls) == 1 and waits == []      # wrong key: fail fast, no waiting


def test_ollama_client_same_pipeline():
    """Ollama answers go through the same JSON schema and citation checks as Gemini."""
    sent = {}

    class FakeOllama(OllamaClient):
        def _post(self, payload):
            sent.update(payload)
            content = json.dumps({"found": True, "answer": "20 days per year.", "used_passages": [1],
                                  "quote": "Employees get 20 days of paid vacation leave every year."})
            return {"message": {"role": "assistant", "content": content}}

    emb, idx = make_index()
    r = answer_question("how many days of paid vacation leave", idx, emb,
                        FakeOllama(model="llama3.2"), threshold=0.3)
    assert r["status"] == "answered" and r["quote_verified"], r
    assert [c["page"] for c in r["citations"]] == [4]
    assert sent["model"] == "llama3.2" and sent["options"]["temperature"] == 0
    assert sent["messages"][0]["role"] == "system" and "<passage" in sent["messages"][1]["content"]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"All {len(tests)} tests passed.")
