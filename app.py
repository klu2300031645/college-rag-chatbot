"""College RAG Chatbot - Streamlit front end.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import io

import pandas as pd
import streamlit as st

from config import (
    DEFAULT_DATASET_PATH,
    EVAL_QUESTIONS_PATH,
    KNOWN_LLAMA_MODELS,
    NOT_FOUND_MESSAGE,
    get_settings,
)
from src.data_loader import DatasetError, load_dataset
from src.embeddings import Embedder, EmbeddingError
from src.evaluation import (
    evaluate_answers,
    evaluate_retrieval,
    load_eval_questions,
    results_to_markdown,
    threshold_sweep,
)
from src.llm import GroqLLM, LLMError
from src.rag_pipeline import RAGPipeline, build_store

st.set_page_config(page_title="College RAG Chatbot", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

DEFAULT_SAMPLE_QUESTIONS = [
    "What is the application fee for B.Tech?",
    "Which documents are required for admission?",
    "What are the hostel fees and facilities?",
    "What is the minimum attendance to write exams?",
    "What are the library timings?",
    "What was the highest placement package?",
    "Is an internship mandatory?",
    "What is the fee for the MBBS programme?",  # not in dataset -> should be refused
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{
  --bg:#0d0f14; --panel:#14171f; --panel2:#1a1e28; --line:#252a37; --text:#e6e8ee; --muted:#8b91a1;
  --blue:#5b8cff; --green:#34d399; --pink:#ff5c8a; --amber:#f5b84b;
}
html, body, [class*="css"], .stApp { font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif; }
.stApp { background:var(--bg); }
#MainMenu, footer { visibility:hidden; }
.block-container { padding-top:1.6rem; padding-bottom:5rem; max-width:1200px; }
section[data-testid="stSidebar"] { background:#0a0c10; border-right:1px solid var(--line); }
section[data-testid="stSidebar"] .stButton button { justify-content:flex-start; border-radius:8px; border:1px solid transparent; background:transparent; color:var(--muted); font-weight:500; }
section[data-testid="stSidebar"] .stButton button:hover { background:var(--panel); color:var(--text); border-color:var(--line); }
section[data-testid="stSidebar"] .stButton button[kind="primary"] { background:var(--panel2); color:var(--text); border-color:var(--line); }
.brand { font-size:1.05rem; font-weight:700; letter-spacing:.2px; margin:.2rem 0 .1rem; }
.brand-sub { color:var(--muted); font-size:.78rem; margin-bottom:1rem; }
h1.page-title { font-size:1.7rem; font-weight:700; margin:0 0 .25rem; letter-spacing:-.3px; }
p.page-desc { color:var(--muted); margin:0 0 1.2rem; max-width:70ch; line-height:1.55; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:1.4rem; }
.kpi { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
.kpi .lbl { color:var(--muted); font-size:.78rem; margin-bottom:6px; }
.kpi .val { font-size:1.35rem; font-weight:600; line-height:1.15; word-break:break-word; }
.kpi .val.small { font-size:.98rem; padding-top:.25rem; }
.kpi .tag { font-size:.7rem; font-weight:600; background:#fff; color:#111; border-radius:4px; padding:1px 6px; margin-left:6px; vertical-align:middle; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-bottom:14px; }
.notice { border:1px solid #4a3a16; background:#1d1707; color:#f2d48a; border-radius:10px; padding:10px 14px; font-size:.88rem; margin-bottom:1rem; line-height:1.5; }
.src { background:var(--panel2); border:1px solid var(--line); border-radius:10px; padding:12px 14px; margin:8px 0; }
.src.dim { opacity:.75; }
.src-head { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:8px; }
.chip { font-size:.72rem; font-weight:600; padding:2px 8px; border-radius:999px; border:1px solid var(--line); color:var(--text); background:#0f121a; }
.chip.id { border-color:#2f4a8f; color:#9db9ff; }
.chip.ok { border-color:#1d5c46; color:var(--green); }
.chip.warn { border-color:#6a4d12; color:var(--amber); }
.score { margin-left:auto; display:flex; align-items:center; gap:8px; font-size:.78rem; color:var(--muted); }
.bar { width:90px; height:6px; background:#0f121a; border-radius:99px; overflow:hidden; border:1px solid var(--line); }
.bar > span { display:block; height:100%; background:var(--blue); }
.bar.good > span { background:var(--green); }
.src-q { font-weight:600; font-size:.92rem; margin-bottom:4px; }
.src-a { color:#c9cdd8; font-size:.88rem; line-height:1.5; }
.src-meta { color:var(--muted); font-size:.75rem; margin-top:8px; }
.meta-line { color:var(--muted); font-size:.76rem; margin-top:.3rem; }
.refused { border-left:3px solid var(--amber); padding-left:10px; }
.stChatInput textarea { font-family:inherit; }
@media (max-width: 700px){ h1.page-title{font-size:1.35rem;} .bar{width:60px;} }
</style>
"""


# --------------------------------------------------------------------------- helpers
def esc(x) -> str:
    return html.escape(str(x))


def kpi_row(items: list[tuple[str, str, str | None]]) -> None:
    cards = []
    for label, value, tag in items:
        small = " small" if len(value) > 14 else ""
        tag_html = f'<span class="tag">{esc(tag)}</span>' if tag else ""
        cards.append(f'<div class="kpi"><div class="lbl">{esc(label)}</div><div class="val{small}">{esc(value)}{tag_html}</div></div>')
    st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def source_card(src: dict, dim: bool = False, passed: bool = True) -> str:
    score = float(src["score"])
    pct = max(0.0, min(1.0, score)) * 100
    good = " good" if score >= 0.55 else ""
    chunk = f' <span class="chip">chunk {src["chunk_index"]}/{src["chunk_count"]}</span>' if src["chunk_count"] > 1 else ""
    status = "" if passed else '<span class="chip warn">below threshold</span>'
    return (
        f'<div class="src{" dim" if dim else ""}">'
        f'<div class="src-head"><span class="chip id">{esc(src["doc_id"])}</span>'
        f'<span class="chip">{esc(src["category"])}</span>{chunk}{status}'
        f'<span class="score">similarity {score:.3f}<span class="bar{good}"><span style="width:{pct:.0f}%"></span></span></span></div>'
        f'<div class="src-q">{esc(src["question"])}</div>'
        f'<div class="src-a">{esc(src["answer"])}</div>'
        f'<div class="src-meta">Source: {esc(src["source"])} &middot; Row {src["row_number"]} &middot; {esc(src["data_status"])}</div>'
        f"</div>"
    )


def chunk_to_dict(c) -> dict:
    d = c.document
    return {
        "doc_id": d.doc_id, "category": d.category, "question": d.question, "answer": d.answer,
        "source": d.source, "row_number": d.row_number, "data_status": d.data_status,
        "chunk_index": d.chunk_index, "chunk_count": d.chunk_count, "score": c.score, "rank": c.rank,
    }


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str) -> Embedder:
    return Embedder(model_name)


@st.cache_resource(show_spinner=False)
def get_store(fingerprint: str, model_name: str, max_chunk_chars: int, _df: pd.DataFrame):
    """Embeddings + FAISS index are built once per (dataset, model) and reused on every rerun."""
    return build_store(_df, get_embedder(model_name), max_chunk_chars)


def fingerprint(df: pd.DataFrame) -> str:
    return str(int(pd.util.hash_pandas_object(df.astype(str), index=False).sum()))


# --------------------------------------------------------------------------- state
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("page", "Chat")
    ss.setdefault("messages", [])
    ss.setdefault("dataset_name", DEFAULT_DATASET_PATH.name)
    ss.setdefault("is_default_dataset", True)
    ss.setdefault("uploader_key", 0)
    ss.setdefault("model_options", [])
    ss.setdefault("eval_retrieval", None)
    ss.setdefault("eval_answers", None)
    if "df" not in ss:
        df, report = load_dataset(DEFAULT_DATASET_PATH)
        ss.df, ss.report = df, report


def reset_to_default() -> None:
    df, report = load_dataset(DEFAULT_DATASET_PATH)
    st.session_state.update(
        df=df, report=report, dataset_name=DEFAULT_DATASET_PATH.name, is_default_dataset=True,
        messages=[], eval_retrieval=None, eval_answers=None, upload_sig=None,
    )
    st.session_state.uploader_key += 1


def clear_chat() -> None:
    st.session_state.messages = []


# --------------------------------------------------------------------------- sidebar
def sidebar(settings) -> dict:
    with st.sidebar:
        st.markdown('<div class="brand">🎓 College RAG Chatbot</div><div class="brand-sub">Answers only from your dataset</div>', unsafe_allow_html=True)
        for name, icon in (("Chat", "💬"), ("Dataset", "🗂️"), ("Evaluation", "📊")):
            if st.button(f"{icon}  {name}", key=f"nav_{name}", use_container_width=True,
                         type="primary" if st.session_state.page == name else "secondary"):
                st.session_state.page = name
                st.rerun()

        st.divider()
        st.caption("Retrieval settings")
        top_k = st.slider("Records to retrieve (top-k)", 1, 8, settings.top_k, help="How many nearest records are fetched from FAISS.")
        threshold = st.slider(
            "Similarity threshold", 0.0, 1.0, float(settings.similarity_threshold), 0.01,
            help="Records scoring below this cosine similarity are discarded. If none remain, the bot refuses without calling the LLM.",
        )

        st.caption("Language model (Groq)")
        options = list(dict.fromkeys([settings.groq_model, *KNOWN_LLAMA_MODELS, *st.session_state.model_options]))
        model = st.selectbox("Llama model", options, index=0)
        llm = GroqLLM(model=model)
        if st.button("Fetch available models", use_container_width=True, disabled=not llm.configured):
            try:
                st.session_state.model_options = llm.list_models()
                st.rerun()
            except LLMError as exc:
                st.error(str(exc))
        if llm.configured:
            st.markdown('<span class="chip ok">API key loaded from .env</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="chip warn">GROQ_API_KEY not set</span>', unsafe_allow_html=True)

        st.divider()
        if st.button("🗑️  Clear conversation", use_container_width=True):
            clear_chat()
            st.rerun()
    return {"top_k": top_k, "threshold": threshold, "model": model, "llm": llm}


# --------------------------------------------------------------------------- pages
def page_chat(pipeline: RAGPipeline, llm: GroqLLM) -> None:
    ss = st.session_state
    if not llm.configured:
        st.warning(
            "GROQ_API_KEY is not set, so answers cannot be generated yet. Out-of-dataset questions are still refused. "
            "Copy `.env.example` to `.env`, add your key from console.groq.com/keys and restart the app."
        )

    if not ss.messages:
        st.markdown('<div class="panel">Ask anything about the loaded dataset, or start with a sample question.</div>', unsafe_allow_html=True)
        if ss.is_default_dataset:
            samples = DEFAULT_SAMPLE_QUESTIONS
        else:
            qs = ss.df["question"].tolist()
            step = max(1, len(qs) // 6)
            samples = qs[::step][:6]
        cols = st.columns(2)
        for i, q in enumerate(samples):
            if cols[i % 2].button(q, key=f"sample_{i}", use_container_width=True):
                ss.pending_question = q
                st.rerun()

    for msg in ss.messages:
        with st.chat_message(msg["role"]):
            if msg.get("error"):
                st.error(msg["content"])
                continue
            if msg.get("refused"):
                st.markdown(f'<div class="refused">{esc(msg["content"])}</div>', unsafe_allow_html=True)
            else:
                st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                m = msg["meta"]
                st.markdown(f'<div class="meta-line">Best similarity {m["top_score"]:.3f} · {m["latency"]:.2f}s · {esc(m["model"])}</div>', unsafe_allow_html=True)
                if msg.get("sources"):
                    with st.expander(f"Sources used ({len(msg['sources'])})", expanded=False):
                        st.markdown("".join(source_card(s) for s in msg["sources"]), unsafe_allow_html=True)
                if msg.get("candidates"):
                    used = {s["doc_id"] for s in msg.get("sources", [])}
                    label = "Closest records found" if msg.get("refused") else "All retrieved candidates"
                    with st.expander(f"{label} ({len(msg['candidates'])})", expanded=False):
                        st.caption(f"Threshold at the time: {m['threshold']:.2f}. Records below it are never sent to the LLM.")
                        st.markdown(
                            "".join(source_card(c, dim=c["doc_id"] not in used, passed=c["score"] >= m["threshold"]) for c in msg["candidates"]),
                            unsafe_allow_html=True,
                        )

    typed = st.chat_input("Ask a question about the dataset…")
    question = typed or ss.pop("pending_question", None)
    if not question:
        return

    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and generating an answer…"):
            try:
                resp = pipeline.ask(question)
            except LLMError as exc:
                ss.messages.append({"role": "assistant", "content": str(exc), "error": True})
                st.rerun()
    ss.messages.append(
        {
            "role": "assistant",
            "content": resp.answer,
            "refused": resp.refused,
            "sources": [chunk_to_dict(c) for c in resp.sources],
            "candidates": [chunk_to_dict(c) for c in resp.candidates],
            "meta": {"top_score": resp.top_score, "latency": resp.latency_s, "model": llm.model, "threshold": pipeline.retriever.threshold},
        }
    )
    st.rerun()


def page_dataset(settings) -> None:
    ss = st.session_state
    df, report = ss.df, ss.report

    if ss.is_default_dataset or df["data_status"].str.contains("sample|synthetic|fictional", case=False).any():
        st.markdown(
            '<div class="notice"><b>Sample data.</b> The built-in dataset describes a <b>fictional</b> college (Greenfield Institute of Technology). '
            "Nothing in it is verified real college information. Upload your own CSV/JSON to use real data.</div>",
            unsafe_allow_html=True,
        )

    kpi_row(
        [
            ("Records (after cleaning)", f"{report.rows_final:,}", None),
            ("Rows loaded", f"{report.rows_loaded:,}", None),
            ("Missing-value rows removed", f"{report.rows_missing_values:,}", None),
            ("Duplicates removed", f"{report.rows_duplicate:,}", None),
            ("Categories", f"{df['category'].nunique()}", None),
        ]
    )

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Dataset preview")
        c1, c2 = st.columns([2, 3])
        cat = c1.selectbox("Category", ["All"] + sorted(df["category"].unique()), label_visibility="collapsed")
        text = c2.text_input("Search", placeholder="Filter rows by text…", label_visibility="collapsed")
        view = df if cat == "All" else df[df["category"] == cat]
        if text:
            mask = view[["question", "answer"]].apply(lambda s: s.str.contains(text, case=False, regex=False)).any(axis=1)
            view = view[mask]
        st.dataframe(view, use_container_width=True, hide_index=True, height=380)
        st.caption(f"Showing {len(view)} of {len(df)} records · file: {ss.dataset_name}")
    with right:
        st.subheader("Records per category")
        st.bar_chart(df["category"].value_counts(), horizontal=True, color="#5b8cff", height=380)

    st.subheader("Use your own dataset")
    st.caption("CSV or JSON with at least `question` and `answer` columns. Optional: `id`, `category`, `source`, `data_status`.")
    up = st.file_uploader("Upload dataset", type=["csv", "json"], key=f"uploader_{ss.uploader_key}", label_visibility="collapsed")
    sig = (up.name, up.size) if up is not None else None
    if up is not None and sig != ss.get("upload_sig"):
        try:
            new_df, new_report = load_dataset(io.BytesIO(up.getvalue()), name=up.name)
        except DatasetError as exc:
            st.error(f"Dataset problem: {exc}")
        else:
            ss.update(df=new_df, report=new_report, dataset_name=up.name, is_default_dataset=False,
                      messages=[], eval_retrieval=None, eval_answers=None, upload_sig=sig)
            st.rerun()
    b1, b2, _ = st.columns([1, 1, 3])
    if not ss.is_default_dataset and b1.button("Back to sample dataset", use_container_width=True):
        reset_to_default()
        st.rerun()
    b2.download_button(
        "Download CSV template", "id,category,question,answer,source,data_status\n", "dataset_template.csv", "text/csv", use_container_width=True
    )


def page_evaluation(pipeline: RAGPipeline, llm: GroqLLM) -> None:
    ss = st.session_state
    st.caption(
        "Run the 21 built-in test questions (direct, paraphrased, multi-record, unsupported and unrelated) against the current settings."
        if ss.is_default_dataset
        else "The built-in test questions belong to the sample dataset. Upload your own evaluation CSV below."
    )

    eval_df = None
    if ss.is_default_dataset:
        eval_df = load_eval_questions(EVAL_QUESTIONS_PATH)
    else:
        st.caption("Columns: test_id, type, question, expected_ids (a|b), expected_keywords (x|y), expected_answer, should_refuse (yes/no)")
        up = st.file_uploader("Evaluation CSV", type=["csv"], key="eval_upload")
        if up is not None:
            try:
                eval_df = load_eval_questions(io.BytesIO(up.getvalue()))
            except Exception as exc:  # malformed user file
                st.error(f"Could not read evaluation file: {exc}")
    if eval_df is None:
        return

    st.markdown("#### 1 · Retrieval accuracy (no API key needed)")
    if st.button("Run retrieval evaluation", type="primary"):
        with st.spinner("Retrieving for every test question…"):
            ss.eval_retrieval = evaluate_retrieval(pipeline, eval_df)
    if ss.eval_retrieval:
        results, m = ss.eval_retrieval
        kpi_row(
            [
                ("Hit rate (answerable)", f"{m['hit_rate']:.0%}", f"{m['answerable']} Qs"),
                ("Mean reciprocal rank", f"{m['mrr']:.2f}", None),
                ("Out-of-dataset rejected", f"{m['rejection_rate']:.0%}", f"{m['unanswerable']} Qs"),
                ("top-k / threshold", f"{pipeline.retriever.top_k} / {pipeline.retriever.threshold:.2f}", None),
            ]
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Best similarity score per question**")
            chart = results.set_index("test_id")[["top_score"]].copy()
            chart["Answerable"] = chart["top_score"].where(~results.set_index("test_id")["should_refuse"])
            chart["Not in dataset"] = chart["top_score"].where(results.set_index("test_id")["should_refuse"])
            st.bar_chart(chart[["Answerable", "Not in dataset"]], color=["#34d399", "#ff5c8a"], height=280)
        with c2:
            st.markdown("**Threshold trade-off** — pick a value where both lines are high")
            sweep = threshold_sweep(results).set_index("threshold")
            sweep.columns = ["Answerable kept", "Unsupported rejected"]
            st.line_chart(sweep, color=["#34d399", "#ff5c8a"], height=280)
        show = results.copy()
        show["retrieval_ok"] = show["retrieval_ok"].map({True: "✅", False: "❌"})
        st.dataframe(show, use_container_width=True, hide_index=True)

    st.markdown("#### 2 · Full answer evaluation (calls Groq)")
    if not llm.configured:
        st.info("Set GROQ_API_KEY in .env to enable this.")
    elif st.button("Run full answer evaluation"):
        bar = st.progress(0.0, text="Asking the chatbot…")
        try:
            ss.eval_answers = evaluate_answers(pipeline, eval_df, progress=lambda p: bar.progress(p, text="Asking the chatbot…"))
        except LLMError as exc:
            st.error(str(exc))
        bar.empty()
    if ss.eval_answers is not None:
        res = ss.eval_answers
        passed = int((res["status"] == "PASS").sum())
        kpi_row([("Tests passed", f"{passed}/{len(res)}", None), ("Grounded answers", f"{int((res['grounded'] == 'Yes').sum())}/{len(res)}", None)])
        st.dataframe(res, use_container_width=True, hide_index=True)
        st.download_button(
            "Download report (Markdown)",
            results_to_markdown(res, "# Test Report - College RAG Chatbot"),
            "test_report.md",
            "text/markdown",
        )
        st.caption("PASS/FAIL is an automatic heuristic (refusal text, expected keywords, expected source). Always read the answers yourself too.")


# --------------------------------------------------------------------------- main
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    settings = get_settings()
    try:
        init_state()
    except DatasetError as exc:
        st.error(f"The default dataset could not be loaded: {exc}")
        st.stop()

    ctl = sidebar(settings)
    ss = st.session_state

    st.markdown(f'<h1 class="page-title">{"College RAG Chatbot" if ss.page == "Chat" else ss.page}</h1>', unsafe_allow_html=True)
    if ss.page == "Chat":
        st.markdown(
            '<p class="page-desc">A retrieval-augmented chatbot that answers questions strictly from the loaded dataset. '
            "Each answer shows the records it was based on; if the dataset has no answer, the bot says so instead of guessing.</p>",
            unsafe_allow_html=True,
        )

    try:
        with st.spinner("Loading embedding model and building the FAISS index (first run downloads ~90 MB)…"):
            fp = fingerprint(ss.df)
            store = get_store(fp, settings.embedding_model, settings.max_chunk_chars, ss.df)
    except EmbeddingError as exc:
        st.error(f"Embedding model problem: {exc}")
        st.stop()
    except Exception as exc:  # unexpected indexing failure
        st.error(f"Could not build the vector index: {exc}")
        st.stop()

    pipeline = RAGPipeline(get_embedder(settings.embedding_model), store, ctl["llm"], ctl["top_k"], ctl["threshold"])

    kpi_row(
        [
            ("Dataset records", f"{ss.report.rows_final:,}", None),
            ("Indexed chunks", f"{len(store):,}", None),
            ("Embedding model", settings.embedding_model, None),
            ("LLM", ctl["model"], None),
            ("top-k · threshold", f"{ctl['top_k']} · {ctl['threshold']:.2f}", None),
        ]
    )

    if ss.page == "Chat":
        page_chat(pipeline, ctl["llm"])
    elif ss.page == "Dataset":
        page_dataset(settings)
    else:
        page_evaluation(pipeline, ctl["llm"])


main()
