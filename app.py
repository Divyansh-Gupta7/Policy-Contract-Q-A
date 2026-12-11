"""Streamlit frontend for Policy & Contract Q&A (RAG).

Run:  streamlit run app.py
"""
import hashlib

import streamlit as st

from rag import config
from rag.embedder import Embedder
from rag.generator import make_client
from rag.pdf_loader import PDFError
from rag.pipeline import answer_question, ingest_pdf

st.set_page_config(page_title="Policy Q and A", page_icon="📄", layout="wide")


def safe(text: str) -> str:
    """Escape $ so Streamlit doesn't render dollar amounts as LaTeX math."""
    return text.replace("$", "\\$")


# ---------- cached heavy objects (created once per server process) ----------
@st.cache_resource(show_spinner="Loading local embedding model (first run downloads it)...")
def get_embedder() -> Embedder:
    return Embedder()


@st.cache_resource
def get_client(api_key: str | None):
    return make_client(api_key)


# ---------- session state ----------
st.session_state.setdefault("index", None)
st.session_state.setdefault("doc_info", None)
st.session_state.setdefault("history", [])   # list of (question, result)

# ---------- header ----------
st.title("📄 Policy and Contract Q&A")
st.caption("Upload a policy or contract PDF and ask questions. Answers come **only** from "
           "the document, with the page number and quoted source passage. If the answer "
           "isn't in the document, the app says **\"Not found in document.\"**")

# ---------- sidebar: settings + key status ----------
api_key = config.get_api_key()
llm_ready = config.USE_OLLAMA or bool(api_key)   # Ollama runs locally and needs no key
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Similarity threshold", 0.0, 1.0, config.SIM_THRESHOLD, 0.01,
                          help="Passages scoring below this are treated as irrelevant.")
    top_k = st.slider("Passages sent to Gemini (top-k)", 1, 8, config.TOP_K)
    st.divider()
    if config.USE_OLLAMA:
        st.success(f"Provider: Ollama (local) · `{config.OLLAMA_MODEL}`")
        st.caption("Runs on this computer; passages never leave it. Make sure Ollama is running.")
    elif api_key:
        st.success("Provider: Gemini (cloud) · API key loaded from .env")  # never show the key
    else:
        st.error("GEMINI_API_KEY missing. Copy .env.example to .env and add your key.")
    st.caption(f"LLM: `{config.ACTIVE_MODEL}`  \nEmbeddings: `{config.EMBED_MODEL}` (local)")

left, right = st.columns([1, 2], gap="large")

# ---------- left: document panel ----------
with left:
    st.subheader("Document")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"],
                                help=f"Text-based PDF, max {config.MAX_FILE_MB} MB.")
    if uploaded is not None:
        data = uploaded.getvalue()
        file_hash = hashlib.sha256(data).hexdigest()
        info = st.session_state.doc_info
        if info is None or info["hash"] != file_hash:      # new file -> (re)index
            try:
                with st.spinner("Extracting text, chunking and embedding..."):
                    index, stats = ingest_pdf(data, uploaded.name, get_embedder())
                st.session_state.index = index
                st.session_state.doc_info = {"name": uploaded.name, "hash": file_hash, **stats}
                st.session_state.history = []
            except PDFError as exc:
                st.session_state.index = None
                st.session_state.doc_info = None
                st.error(str(exc))

    info = st.session_state.doc_info
    if info:
        st.success(f"**{info['name']}**  \nIndexed and ready")
        st.caption(f"{info['pages_with_text']} pages with text · {info['chunks']} chunks · "
                   f"{info['words']:,} words")
    else:
        st.info("No document indexed yet.")
    st.caption("Pages are split into ~500-token overlapping chunks and embedded locally. "
               "The file is processed in memory and never saved to disk.")

# ---------- right: question + answers ----------
with right:
    st.subheader("Ask a question")
    with st.form("ask", clear_on_submit=True):
        c1, c2 = st.columns([5, 1])
        question = c1.text_input("Question", placeholder="Ask about this document",
                                 label_visibility="collapsed", max_chars=500)
        ask = c2.form_submit_button("Ask", use_container_width=True, type="primary")

    if ask:
        if st.session_state.index is None:
            st.warning("Upload a PDF first.")
        elif not llm_ready:
            st.warning("Add GEMINI_API_KEY to your .env file and restart the app.")
        elif question.strip():
            llm_name = "the local Llama model" if config.USE_OLLAMA else "Gemini"
            with st.spinner(f"Retrieving passages and asking {llm_name}..."):
                result = answer_question(question, st.session_state.index, get_embedder(),
                                         get_client(api_key), top_k=top_k, threshold=threshold)
            st.session_state.history.insert(0, (question, result))

    if not st.session_state.history:
        st.caption("The answer will appear here with its source.")

    for q, r in st.session_state.history:
        with st.container(border=True):
            st.markdown(f"**Q:** {safe(q)}")
            if r["status"] == "answered":
                st.markdown(f"**Answer:** {safe(r['answer'])}")
                # The passage Gemini actually cited: the one that contains its quote.
                cited = next((c for c in r["citations"] if c["quote_verified"]),
                             r["citations"][0])
                pages = [cited["page"]] + [c["page"] for c in r["citations"] if c is not cited]
                st.caption("Source page(s): " + ", ".join(str(p) for p in pages))
                if not r.get("quote_verified"):
                    st.caption("⚠️ The model's quote could not be matched word-for-word; "
                               "check the source passage below.")
                # 1) Show the cited passage first, with its exact quote.
                st.markdown(f"**📌 Cited source** · page {cited['page']} · {safe(cited['source'])} "
                            f"(similarity {cited['score']:.2f})")
                if cited["quote"]:
                    st.markdown(f"> {safe(cited['quote'])}")
                with st.expander("Full cited passage"):
                    st.markdown(safe(cited["text"]))

                # 2) Everything else retrieval found, collapsed, so the user can audit it.
                others = [h for h in r.get("retrieved", []) if h["text"] != cited["text"]]
                listed = {c["text"] for c in r["citations"]}
                if others:
                    with st.expander(f"Other retrieved passages ({len(others)})"):
                        for h in others:
                            tag = " · also listed by Gemini" if h["text"] in listed else ""
                            st.caption(f"Page {h['page']} · similarity {h['score']:.2f}{tag}")
                            st.markdown(safe(h["text"][:400]) + "...")
            elif r["status"] == "not_found":
                st.error(config.NOT_FOUND)
                st.caption(r.get("reason", "") + f" Best similarity: {r.get('best_score', 0):.2f}.")
                if r.get("retrieved"):
                    with st.expander("Closest passages (not used as an answer)"):
                        for h in r["retrieved"]:
                            st.caption(f"Page {h['page']} · similarity {h['score']:.2f}")
                            st.markdown(safe(h["text"][:400]) + "...")
            else:
                st.warning(r["answer"])
