"""Run the 15-question evaluation against the REAL pipeline (local embeddings + Gemini).

Usage (from the project root, with .env configured):
    python documents/make_sample_pdfs.py     # once, creates the test PDFs
    python evaluation/run_eval.py

Writes evaluation/results.json and evaluation/results.md (actual outcomes, nothing invented).

Outcome categories:
  correct_answer     answerable, answered, expected keyword(s) present
  incorrect_answer   answerable, answered, expected keyword(s) missing  -> counted as hallucination
  missed_answer      answerable, but the app said "Not found"          -> not a hallucination, a recall miss
  correct_refusal    unanswerable, app said "Not found"
  unsupported_answer unanswerable, but the app answered               -> hallucination
  error              API / network problem (re-run these)

Keyword matching is an automatic first pass; read results.md and correct any row by hand
if a keyword check is wrong (e.g. the answer says "twenty" instead of "20").
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import config                      # noqa: E402
from rag.embedder import Embedder           # noqa: E402
from rag.generator import make_client       # noqa: E402
from rag.pipeline import answer_question, ingest_pdf  # noqa: E402

DELAY_SECONDS = 7   # stay under the Gemini free-tier requests-per-minute limit


def keywords_ok(answer: str, keywords: list[str]) -> bool:
    # each keyword may contain alternatives separated by |, e.g. "ten|10"
    return all(re.search(rf"\b({k})", answer, re.I) or k.lower() in answer.lower()
               for k in keywords)


def classify(q: dict, r: dict) -> str:
    if r["status"] == "error":
        return "error"
    answered = r["status"] == "answered"
    if q["answerable"]:
        if not answered:
            return "missed_answer"
        return "correct_answer" if keywords_ok(r["answer"], q["keywords"]) else "incorrect_answer"
    return "unsupported_answer" if answered else "correct_refusal"


def main() -> None:
    key = config.get_api_key()
    if not key and not config.USE_OLLAMA:
        sys.exit("GEMINI_API_KEY is not set. Create .env from .env.example first.")
    questions = json.loads((ROOT / "evaluation" / "test_questions.json").read_text("utf-8"))
    embedder, client = Embedder(), make_client(key)

    indexes = {}
    for name in sorted({q["document"] for q in questions}):
        path = ROOT / "documents" / name
        if not path.exists():
            sys.exit(f"Missing {path}. Run: python documents/make_sample_pdfs.py")
        indexes[name], stats = ingest_pdf(path.read_bytes(), name, embedder)
        print(f"Indexed {name}: {stats}")

    rows = []
    for q in questions:
        r = answer_question(q["question"], indexes[q["document"]], embedder, client)
        outcome = classify(q, r)
        rows.append({
            "id": q["id"], "document": q["document"], "question": q["question"],
            "answerable": q["answerable"], "expected": q["expected"],
            "actual": r["answer"], "status": r["status"], "outcome": outcome,
            "correct": outcome in ("correct_answer", "correct_refusal"),
            "hallucinated": outcome in ("incorrect_answer", "unsupported_answer"),
            "pages": [c["page"] for c in r.get("citations", [])],
            "best_similarity": round(r.get("best_score", 0.0), 3),
        })
        print(f"[{q['id']:>2}] {outcome:<18} sim={rows[-1]['best_similarity']:.2f} "
              f"pages={rows[-1]['pages']}  {r['answer'][:90]}")
        time.sleep(0 if config.USE_OLLAMA else DELAY_SECONDS)

    n = len(rows)
    count = lambda o: sum(r["outcome"] == o for r in rows)          # noqa: E731
    answered = sum(r["status"] == "answered" for r in rows)
    halluc = sum(r["hallucinated"] for r in rows)
    summary = {
        "total": n, "correct": sum(r["correct"] for r in rows),
        "correct_answer": count("correct_answer"), "incorrect_answer": count("incorrect_answer"),
        "missed_answer": count("missed_answer"), "correct_refusal": count("correct_refusal"),
        "unsupported_answer": count("unsupported_answer"), "error": count("error"),
        "hallucinated": halluc,
        "hallucination_rate_all": round(halluc / n, 3),
        "hallucination_rate_answered": round(halluc / answered, 3) if answered else 0.0,
        "similarity_threshold": config.SIM_THRESHOLD, "model": config.ACTIVE_MODEL,
    }
    out = ROOT / "evaluation"
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2),
                                      encoding="utf-8")

    md = ["# Evaluation results (actual run)", "",
          f"Model: `{config.ACTIVE_MODEL}` · Embeddings: `{config.EMBED_MODEL}` · "
          f"Threshold: {config.SIM_THRESHOLD}", "",
          "| # | Question | Expected | Actual | Outcome | Hallucinated | Page(s) | Best sim |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cell = lambda s: str(s).replace("|", "/").replace("\n", " ")  # noqa: E731
        md.append(f"| {r['id']} | {cell(r['question'])} | {cell(r['expected'])} | "
                  f"{cell(r['actual'])} | {r['outcome']} | {'yes' if r['hallucinated'] else 'no'} | "
                  f"{', '.join(map(str, r['pages'])) or '-'} | {r['best_similarity']} |")
    md += ["", "## Summary", "",
           f"- Correct: **{summary['correct']}/{n}** "
           f"({summary['correct_answer']} correct answers, {summary['correct_refusal']} correct refusals)",
           f"- Correctly declined **{summary['correct_refusal']} of "
           f"{sum(not q['answerable'] for q in questions)}** out-of-scope questions",
           f"- Incorrect answers: {summary['incorrect_answer']} · Unsupported answers: "
           f"{summary['unsupported_answer']} · Missed (false 'not found'): {summary['missed_answer']}"
           f" · Errors: {summary['error']}",
           f"- **Hallucination rate: {halluc}/{n} = {summary['hallucination_rate_all']:.1%}** "
           f"(of answered questions: {summary['hallucination_rate_answered']:.1%})"]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md[-5:]))
    print(f"\nSaved {out / 'results.md'} and results.json")


if __name__ == "__main__":
    main()
