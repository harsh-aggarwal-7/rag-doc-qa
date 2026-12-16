"""Streamlit web application for the RAG-Based Document Q&A Assistant."""

import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import shutil

import numpy as np
import streamlit as st

from rag.embedder import DEFAULT_EMBEDDING_MODEL, Embedder
from rag.generator import (
    NOT_FOUND_RESPONSE,
    AnswerGenerator,
    GenerationError,
    MissingAPIKeyError,
)
from rag.pipeline import IngestionSummary, RAGPipeline
from rag.vector_store import FAISSVectorStore, SearchResult

INDEX_CACHE_DIR = Path("index_store")
CACHE_VERSION = "v2"
MAX_CACHED_INDEXES = 10
MIN_EXTRACTIVE_SIMILARITY = 0.28

CUSTOM_CSS = """
<style>
@keyframes gradientFlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes pulseDot {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.35); opacity: 0.55; }
}

@keyframes shimmerBar {
    0% { width: 90px; opacity: 0.75; }
    50% { width: 220px; opacity: 1; }
    100% { width: 90px; opacity: 0.75; }
}

/* Subtle animated ambient glow at top of app */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.10), transparent 35%),
                radial-gradient(circle at 88% 12%, rgba(129, 140, 248, 0.10), transparent 35%),
                #0b1120;
}

/* Hero banner */
.hero-card {
    background: linear-gradient(125deg, #0f172a, #16223d, #0f1c2e);
    background-size: 200% 200%;
    animation: gradientFlow 10s ease infinite, fadeSlideUp 0.45s ease-out;
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 16px;
    padding: 1.4rem 1.7rem;
    margin-bottom: 1rem;
    box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(56, 189, 248, 0.4);
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #cbd5e1;
    margin-bottom: 0.6rem;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    animation: pulseDot 1.8s ease-in-out infinite;
}

.dot-ready { background: #34d399; box-shadow: 0 0 8px #34d399; }
.dot-wait  { background: #fbbf24; box-shadow: 0 0 8px #fbbf24; }

.hero-title {
    font-size: 2rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #f8fafc, #38bdf8, #a5b4fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-bar {
    height: 3px;
    border-radius: 999px;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #34d399);
    margin: 0.45rem 0 0.7rem 0;
    animation: shimmerBar 4.5s ease-in-out infinite;
}

.hero-sub {
    color: #94a3b8;
    font-size: 0.95rem;
    margin: 0;
}

/* Pipeline stepper strip */
.pipeline-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 1.1rem;
    animation: fadeSlideUp 0.55s ease-out;
}

.pipe-step {
    background: rgba(17, 28, 51, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 0.7rem 0.9rem;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.pipe-step:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.55);
    box-shadow: 0 6px 18px rgba(56, 189, 248, 0.12);
}

.pipe-step-active {
    border-color: rgba(52, 211, 153, 0.55);
    background: rgba(16, 185, 129, 0.08);
}

.pipe-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #38bdf8;
    font-weight: 700;
}

.pipe-value {
    font-size: 0.92rem;
    color: #f8fafc;
    font-weight: 600;
    margin-top: 2px;
}

/* Animate chat messages as they appear */
[data-testid="stChatMessage"] {
    animation: fadeSlideUp 0.35s ease-out;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    background: rgba(17, 28, 51, 0.55);
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
}

/* Source citation cards inside expander */
.source-card {
    background: rgba(15, 23, 42, 0.85);
    border-left: 3px solid #38bdf8;
    border-radius: 8px;
    padding: 0.65rem 0.85rem;
    margin-bottom: 0.55rem;
    animation: fadeSlideUp 0.3s ease-out;
}

.source-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.85rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 0.3rem;
}

.score-pill {
    background: rgba(52, 211, 153, 0.15);
    color: #34d399;
    border: 1px solid rgba(52, 211, 153, 0.4);
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 0.75rem;
}

.source-snippet {
    font-size: 0.84rem;
    color: #94a3b8;
    line-height: 1.45;
}

/* Primary button hover glow */
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #0284c7, #6366f1);
    border: none;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(56, 189, 248, 0.35);
}
</style>
"""


def inject_custom_styles() -> None:
    """Inject custom CSS animations and dark glassmorphism styles into Streamlit.

    What: Renders CSS keyframes, gradient hero styling, and animated message cards.
    Why: Gives the plain-Python RAG app a polished, responsive visual feel without
    external frontend dependencies.
    """
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading embedding model (all-MiniLM-L6-v2)...")
def get_embedder() -> Embedder:
    """Load and cache the SentenceTransformer embedding model once per app server.

    What: Instantiates the Embedder inside `@st.cache_resource`.
    Why: Loading `all-MiniLM-L6-v2` takes a few seconds; caching it ensures
    every question and Streamlit rerun responds immediately.
    """
    return Embedder()


def compute_corpus_fingerprint(
    file_payloads: list[tuple[str, bytes]],
    chunk_size: int,
    overlap: int,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    cache_version: str = CACHE_VERSION,
) -> str:
    """Create a deterministic SHA-256 hash covering files, chunking, model, and version.

    What: Hashes cache version, embedding model name, chunk settings, filenames,
    and raw PDF bytes.
    Why: Ensures any change to documents, chunking, embedding model, or index
    format produces a new key so stale cached indexes are never served.
    """
    hasher = hashlib.sha256()
    header = (
        f"version={cache_version};model={model_name};"
        f"chunk_size={chunk_size};overlap={overlap};"
    )
    hasher.update(header.encode("utf-8"))
    for filename, data in sorted(file_payloads, key=lambda item: item[0]):
        name_bytes = filename.encode("utf-8")
        hasher.update(f"{len(name_bytes)}:".encode("utf-8"))
        hasher.update(name_bytes)
        hasher.update(f"{len(data)}:".encode("utf-8"))
        hasher.update(data)
    return hasher.hexdigest()[:16]


def prune_index_cache(
    cache_dir: Path = INDEX_CACHE_DIR,
    max_entries: int = MAX_CACHED_INDEXES,
) -> int:
    """Evict the least recently used index directories beyond `max_entries`.

    What: Sorts subdirectories in `cache_dir` by last-modified time and removes
    the oldest ones when count exceeds `max_entries`.
    Why: Content-addressed caches leave old entries on disk when inputs change;
    LRU eviction bounds disk usage automatically.
    """
    if max_entries < 0 or not cache_dir.exists():
        return 0

    entries = [path for path in cache_dir.iterdir() if path.is_dir()]
    if len(entries) <= max_entries:
        return 0

    # Newest mtime first; evict everything past max_entries.
    entries.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    removed = 0
    for stale_dir in entries[max_entries:]:
        shutil.rmtree(stale_dir, ignore_errors=True)
        removed += 1
    return removed


def clear_index_cache(cache_dir: Path = INDEX_CACHE_DIR) -> None:
    """Delete all cached FAISS indexes on disk.

    What: Removes `cache_dir` recursively.
    Why: Gives users explicit cache invalidation when troubleshooting or freeing space.
    """
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)


def process_uploaded_files(
    uploaded_files: list,
    chunk_size: int,
    force_rebuild: bool = False,
    cache_dir: Path = INDEX_CACHE_DIR,
) -> tuple[FAISSVectorStore | None, IngestionSummary, bool]:
    """Process uploaded PDFs into a FAISS index, using disk cache when valid.

    What: Checks `cache_dir/<fingerprint>` unless `force_rebuild=True`; on a miss,
    extracts text, chunks, embeds, saves the FAISS index, and prunes stale entries.
    Why: Avoids re-embedding unchanged PDFs while preventing stale cache hits and
    unbounded disk growth.
    """
    overlap = min(100, max(0, chunk_size // 4))
    file_payloads: list[tuple[str, bytes]] = [
        (uploaded.name, uploaded.getvalue()) for uploaded in uploaded_files
    ]
    fingerprint = compute_corpus_fingerprint(
        file_payloads,
        chunk_size=chunk_size,
        overlap=overlap,
        model_name=DEFAULT_EMBEDDING_MODEL,
        cache_version=CACHE_VERSION,
    )
    cache_path = cache_dir / fingerprint

    if not force_rebuild and cache_path.exists():
        try:
            store = FAISSVectorStore.load(cache_path)
            # Touch directory mtime so LRU eviction treats this as recently used.
            os.utime(cache_path, None)
            summary = IngestionSummary(
                processed_files=sorted({chunk.source for chunk in store.chunks}),
                total_pages=len({(chunk.source, chunk.page) for chunk in store.chunks}),
                total_chunks=store.size,
            )
            return store, summary, True
        except Exception:
            # Remove corrupted/incompatible cache entry before rebuilding cleanly.
            shutil.rmtree(cache_path, ignore_errors=True)

    embedder = get_embedder()
    pipeline = RAGPipeline(embedder=embedder)
    file_inputs = [(name, BytesIO(data)) for name, data in file_payloads]
    summary = pipeline.ingest_pdfs(
        file_inputs, chunk_size=chunk_size, overlap=overlap
    )

    if pipeline.vector_store is not None:
        pipeline.vector_store.save(cache_path)
        prune_index_cache(cache_dir=cache_dir, max_entries=MAX_CACHED_INDEXES)

    return pipeline.vector_store, summary, False


def render_hero_and_pipeline(
    has_index: bool,
    has_api_key: bool,
    num_files: int,
    num_chunks: int,
    top_k: int,
    chunk_size: int,
) -> None:
    """Render the animated hero banner and live 4-stage pipeline status strip.

    What: Displays current app readiness (index + active answer mode) and parameters.
    Why: Gives immediate visual feedback on every stage of the RAG pipeline.
    """
    is_ready = has_index
    dot_class = "dot-ready" if is_ready else "dot-wait"
    if has_index and has_api_key:
        status_label = f"READY • {num_chunks} CHUNKS INDEXED • GEMINI 3.5 FLASH"
    elif has_index:
        status_label = f"READY • {num_chunks} CHUNKS • LOCAL EXTRACTIVE MODE (NO API KEY)"
    else:
        status_label = "WAITING FOR PDF UPLOAD IN SIDEBAR"

    st.markdown(
        f"""
        <div class="hero-card">
          <div class="hero-badge">
            <span class="pulse-dot {dot_class}"></span>
            <span>{status_label}</span>
          </div>
          <h1 class="hero-title">RAG-Based Document Q&amp;A Assistant</h1>
          <div class="hero-bar"></div>
          <p class="hero-sub">
            Plain Python RAG pipeline • <b>Sentence-Transformers</b> (all-MiniLM-L6-v2) +
            <b>FAISS</b> vector search + <b>Gemini 3.5 Flash</b> with verifiable page citations
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    step1_cls = "pipe-step pipe-step-active" if has_index else "pipe-step"
    step2_cls = "pipe-step pipe-step-active" if has_index else "pipe-step"
    step3_cls = "pipe-step pipe-step-active" if has_index else "pipe-step"
    step4_cls = "pipe-step pipe-step-active" if is_ready else "pipe-step"

    st.markdown(
        f"""
        <div class="pipeline-strip">
          <div class="{step1_cls}">
            <div class="pipe-label">1. Documents</div>
            <div class="pipe-value">{num_files} PDF(s) loaded</div>
          </div>
          <div class="{step2_cls}">
            <div class="pipe-label">2. Chunking &amp; FAISS</div>
            <div class="pipe-value">{num_chunks} chunks (~{chunk_size} chars)</div>
          </div>
          <div class="{step3_cls}">
            <div class="pipe-label">3. Vector Search</div>
            <div class="pipe-value">Top-{top_k} cosine match</div>
          </div>
          <div class="{step4_cls}">
            <div class="pipe-label">4. Answer Mode</div>
            <div class="pipe-value">{"Gemini 3.5 Flash" if has_api_key else "Local Extractive (Offline)"}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources: list[SearchResult]) -> None:
    """Display retrieved source filenames, page numbers, and snippets in an expander.

    What: Renders styled source citation cards inside a collapsible expander.
    Why: Lets users verify every answer directly against the exact document page.
    """
    if not sources:
        return

    with st.expander(f"Sources used ({len(sources)} chunks)"):
        for idx, item in enumerate(sources, start=1):
            chunk = item.chunk
            safe_text = (
                chunk.text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            st.markdown(
                f"""
                <div class="source-card">
                  <div class="source-header">
                    <span>{idx}. {chunk.source} — Page {chunk.page}</span>
                    <span class="score-pill">Similarity {item.score:.3f}</span>
                  </div>
                  <div class="source-snippet">{safe_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def init_session_state() -> None:
    """Initialize Streamlit session state keys on first page load.

    What: Sets default keys for chat history, vector store, and queued prompts.
    Why: Streamlit reruns the whole script on every interaction, so state must
    live in `st.session_state` to persist across questions.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None


def _extract_best_sentence(
    question: str,
    chunk_text: str,
    embedder: Embedder | None,
) -> str:
    """Pick the single sentence inside `chunk_text` most relevant to `question`.

    What: Splits the top chunk into sentences and ranks them by cosine similarity.
    Why: Gives offline users a concise, targeted answer instead of only dumping
    a full 500-character paragraph.
    """
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", chunk_text.strip())
        if len(s.strip()) > 12
    ]
    if len(sentences) <= 1 or embedder is None or not question.strip():
        return chunk_text

    q_vec = embedder.embed_query(question)[0]
    s_vecs = embedder.embed_texts(sentences)
    scores = np.dot(s_vecs, q_vec)
    return sentences[int(np.argmax(scores))]


def _confidence_label(score: float) -> str:
    """Map a cosine similarity score to a human-readable confidence tier."""
    if score >= 0.55:
        return "High"
    if score >= 0.35:
        return "Medium"
    return "Low"


def format_extractive_answer(
    results: list[SearchResult],
    question: str = "",
    embedder: Embedder | None = None,
    min_similarity: float = MIN_EXTRACTIVE_SIMILARITY,
) -> str:
    """Build a confidence-gated, source-cited answer without an LLM API.

    What: Rejects unrelated queries below `min_similarity`, extracts the best
    sentence from the top chunk, and reports a confidence tier + source page.
    Why: Prevents misleading matches on out-of-domain questions and highlights
    the exact answering sentence even when running 100% offline.
    """
    if not results or results[0].score < min_similarity:
        best_score = results[0].score if results else 0.0
        return (
            f"{NOT_FOUND_RESPONSE}\n\n"
            f"*Local Extractive Mode: highest similarity score was `{best_score:.3f}` "
            f"(below `{min_similarity:.2f}` relevance threshold).*"
        )

    top = results[0]
    confidence = _confidence_label(top.score)
    best_sentence = _extract_best_sentence(question, top.chunk.text, embedder)

    lines = [
        f"**Extracted Answer ({confidence} confidence • similarity `{top.score:.3f}`):**",
        f"> {best_sentence}",
        "",
        f"**Source:** `{top.chunk.source}` — **Page {top.chunk.page}**",
    ]
    if best_sentence != top.chunk.text:
        lines.extend(["", f"*Full passage:* {top.chunk.text}"])
    lines.extend(
        [
            "",
            "*Answered in Local Extractive Mode (no Gemini API key needed). Add a valid `GEMINI_API_KEY` in `.env` or the sidebar for full LLM synthesis.*",
        ]
    )
    return "\n".join(lines)


def handle_user_question(
    prompt: str,
    generator: AnswerGenerator,
    top_k: int,
    answer_mode: str = "Auto",
) -> None:
    """Process one user question, render the answer, and store it in chat history.

    What: Runs FAISS retrieval and either Gemini generation or local extractive mode.
    Why: Sharing one helper keeps both typed questions and starter-button clicks DRY.
    """
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            reply = "Please upload at least one PDF and click **Process documents** first."
            st.info(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
            return

        pipeline = RAGPipeline(
            embedder=get_embedder(),
            generator=generator,
            vector_store=st.session_state.vector_store,
        )
        use_extractive = (
            answer_mode == "Local Extractive (No API key)"
            or (answer_mode == "Auto" and not generator.has_api_key())
        )
        try:
            if use_extractive:
                with st.spinner("Searching FAISS vectors locally..."):
                    sources = pipeline.retrieve(prompt, top_k=top_k)
                answer_text = format_extractive_answer(
                    sources,
                    question=prompt,
                    embedder=pipeline.embedder,
                )
                if sources and sources[0].score < MIN_EXTRACTIVE_SIMILARITY:
                    sources = []
                st.markdown(answer_text)
                render_sources(sources)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sources": sources,
                    }
                )
            else:
                with st.spinner("Searching FAISS vectors and generating grounded answer..."):
                    rag_response = pipeline.ask(prompt, top_k=top_k)
                st.markdown(rag_response.answer)
                render_sources(rag_response.sources)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": rag_response.answer,
                        "sources": rag_response.sources,
                    }
                )
        except MissingAPIKeyError as exc:
            error_text = str(exc)
            st.error(error_text)
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {error_text}"}
            )
        except GenerationError as exc:
            error_text = str(exc)
            st.error(error_text)
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {error_text}"}
            )
        except Exception as exc:
            error_text = f"Unexpected error while answering: {exc}"
            st.error(error_text)
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {error_text}"}
            )


def main() -> None:
    """Render the Streamlit sidebar, animated hero, and chat interface.

    What: Wires UI controls to the RAGPipeline and handles errors gracefully.
    Why: Keeps all Streamlit presentation logic in one clear entry point.
    """
    st.set_page_config(
        page_title="RAG Document Q&A Assistant",
        page_icon="📄",
        layout="wide",
    )
    inject_custom_styles()
    init_session_state()

    with st.sidebar:
        st.header("Documents & Settings")

        answer_mode = st.selectbox(
            "Answer mode",
            options=[
                "Auto",
                "Local Extractive (No API key)",
                "Gemini 3.5 Flash (API)",
            ],
            index=0,
            help="Auto uses Gemini 3.5 Flash when a key is set, or Local Extractive FAISS search offline.",
        )

        sidebar_api_key = st.text_input(
            "Gemini API Key (optional)",
            type="password",
            help="Leave blank to load GEMINI_API_KEY from .env, or paste a key for this session.",
        )
        generator = AnswerGenerator(api_key=sidebar_api_key or None)

        if not generator.has_api_key():
            st.info(
                "No Gemini key set — running in **Local Extractive Mode** (100% offline). "
                "Add `GEMINI_API_KEY` in `.env` or above anytime for Gemini summaries."
            )

        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        top_k = st.slider(
            "Top-k chunks to retrieve",
            min_value=1,
            max_value=10,
            value=4,
            help="Higher values give the LLM more context, at the cost of extra tokens.",
        )

        chunk_size = st.slider(
            "Chunk size (characters)",
            min_value=200,
            max_value=1200,
            value=500,
            step=50,
            help="Approximate size of each text chunk (with ~100-char overlap).",
        )

        force_rebuild = st.checkbox(
            "Force rebuild (bypass cache)",
            value=False,
            help="Ignore any cached FAISS index on disk and re-extract/re-embed.",
        )

        process_clicked = st.button(
            "Process documents",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )

        if process_clicked and uploaded_files:
            with st.spinner("Extracting text, chunking, and building FAISS index..."):
                store, summary, from_cache = process_uploaded_files(
                    uploaded_files,
                    chunk_size=chunk_size,
                    force_rebuild=force_rebuild,
                )

            for filename, error_msg in summary.failed_files.items():
                st.error(f"{filename}: {error_msg}")

            if store is not None and summary.processed_files:
                st.session_state.vector_store = store
                st.session_state.indexed_files = summary.processed_files
                cache_note = " (loaded from cache)" if from_cache else ""
                msg = (
                    f"Indexed {len(summary.processed_files)} file(s), "
                    f"{summary.total_chunks} chunks{cache_note}."
                )
                st.success(msg)
                st.toast(msg, icon="⚡")
            elif not summary.failed_files:
                st.error("No extractable text was found in the uploaded PDFs.")

        if st.session_state.indexed_files:
            st.divider()
            st.subheader("Active Index")
            st.metric("Chunks indexed", st.session_state.vector_store.size)
            for name in st.session_state.indexed_files:
                st.markdown(f"- `{name}`")

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        if st.button("Clear index cache", use_container_width=True):
            clear_index_cache()
            st.toast("Cleared disk index cache.", icon="🧹")

    has_index = st.session_state.vector_store is not None
    num_chunks = st.session_state.vector_store.size if has_index else 0
    render_hero_and_pipeline(
        has_index=has_index,
        has_api_key=generator.has_api_key(),
        num_files=len(st.session_state.indexed_files),
        num_chunks=num_chunks,
        top_k=top_k,
        chunk_size=chunk_size,
    )

    # Show helpful starter prompts when chat is empty.
    if not st.session_state.messages:
        st.caption("Quick actions — upload PDFs in the sidebar (e.g., from `sample_docs/`), or click a sample prompt once indexed:")
        col1, col2, col3 = st.columns(3)
        sample_prompts = [
            "Summarize the key facts in these documents.",
            "Where did Apollo 11 land and how much lunar sample was collected?",
            "What line length and indentation rules does PEP 8 specify?",
        ]
        for col, sample in zip((col1, col2, col3), sample_prompts):
            with col:
                if st.button(sample, use_container_width=True, disabled=not has_index):
                    st.session_state.queued_prompt = sample
                    st.rerun()

    # Render previous conversation turns.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])

    # Handle either a clicked starter prompt or typed chat input.
    typed_prompt = st.chat_input("Ask a question about your uploaded PDFs...")
    active_prompt = typed_prompt or st.session_state.queued_prompt
    if active_prompt:
        st.session_state.queued_prompt = None
        handle_user_question(
            active_prompt,
            generator=generator,
            top_k=top_k,
            answer_mode=answer_mode,
        )


if __name__ == "__main__":
    main()
