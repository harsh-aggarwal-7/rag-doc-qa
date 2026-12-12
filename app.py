"""Streamlit web application for the RAG-Based Document Q&A Assistant."""

import hashlib
from io import BytesIO
from pathlib import Path

import streamlit as st

from rag.embedder import Embedder
from rag.generator import AnswerGenerator, GenerationError, MissingAPIKeyError
from rag.pipeline import IngestionSummary, RAGPipeline
from rag.vector_store import FAISSVectorStore, SearchResult

INDEX_CACHE_DIR = Path("index_store")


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
) -> str:
    """Create a deterministic SHA-256 hash for a set of PDFs and chunk settings.

    What: Hashes each filename, raw PDF bytes, chunk size, and overlap.
    Why: Lets us cache the built FAISS index on disk and reuse it instantly
    whenever the same documents and settings are processed again.
    """
    hasher = hashlib.sha256()
    hasher.update(f"chunk_size={chunk_size};overlap={overlap};".encode("utf-8"))
    for filename, data in sorted(file_payloads, key=lambda item: item[0]):
        hasher.update(filename.encode("utf-8"))
        hasher.update(data)
    return hasher.hexdigest()[:16]


def process_uploaded_files(
    uploaded_files: list,
    chunk_size: int,
) -> tuple[FAISSVectorStore | None, IngestionSummary, bool]:
    """Process uploaded PDFs into a FAISS index, using disk cache when available.

    What: Checks `index_store/<fingerprint>` first; if missing, extracts text,
    chunks, embeds, builds the FAISS index, and saves it to disk.
    Why: Avoids re-running PDF extraction and embedding on unchanged documents.
    """
    overlap = min(100, max(0, chunk_size // 4))
    file_payloads: list[tuple[str, bytes]] = [
        (uploaded.name, uploaded.getvalue()) for uploaded in uploaded_files
    ]
    fingerprint = compute_corpus_fingerprint(file_payloads, chunk_size, overlap)
    cache_path = INDEX_CACHE_DIR / fingerprint

    if cache_path.exists():
        try:
            store = FAISSVectorStore.load(cache_path)
            summary = IngestionSummary(
                processed_files=sorted({chunk.source for chunk in store.chunks}),
                total_pages=len({(chunk.source, chunk.page) for chunk in store.chunks}),
                total_chunks=store.size,
            )
            return store, summary, True
        except Exception:
            # Fall back to rebuilding cleanly if a cached index is incomplete.
            pass

    embedder = get_embedder()
    pipeline = RAGPipeline(embedder=embedder)
    file_inputs = [(name, BytesIO(data)) for name, data in file_payloads]
    summary = pipeline.ingest_pdfs(
        file_inputs, chunk_size=chunk_size, overlap=overlap
    )

    if pipeline.vector_store is not None:
        pipeline.vector_store.save(cache_path)

    return pipeline.vector_store, summary, False


def render_sources(sources: list[SearchResult]) -> None:
    """Display retrieved source filenames, page numbers, and snippets in an expander.

    What: Renders each retrieved chunk inside a collapsible Streamlit expander.
    Why: Lets users verify every answer directly against the exact document page.
    """
    if not sources:
        return

    with st.expander(f"Sources used ({len(sources)} chunks)"):
        for idx, item in enumerate(sources, start=1):
            chunk = item.chunk
            st.markdown(
                f"**{idx}. `{chunk.source}` — Page {chunk.page}** "
                f"(similarity: `{item.score:.3f}`)"
            )
            st.caption(chunk.text)


def init_session_state() -> None:
    """Initialize Streamlit session state keys on first page load.

    What: Sets default keys for chat history, vector store, and processed files.
    Why: Streamlit reruns the whole script on every interaction, so state must
    live in `st.session_state` to persist across questions.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []


def main() -> None:
    """Render the Streamlit sidebar, document uploader, and chat interface.

    What: Wires UI controls to the RAGPipeline and handles errors gracefully.
    Why: Keeps all Streamlit presentation logic in one clear entry point.
    """
    st.set_page_config(
        page_title="RAG Document Q&A Assistant",
        page_icon="📄",
        layout="wide",
    )
    init_session_state()

    st.title("RAG-Based Document Q&A Assistant")
    st.caption(
        "Upload PDFs, index them locally with Sentence-Transformers + FAISS, "
        "and ask grounded questions answered by Gemini."
    )

    generator = AnswerGenerator()

    with st.sidebar:
        st.header("Documents & Settings")

        if not generator.has_api_key():
            st.warning(
                "GEMINI_API_KEY is not set. Add it to a `.env` file in the project root "
                "before asking questions."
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

        process_clicked = st.button(
            "Process documents",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )

        if process_clicked and uploaded_files:
            with st.spinner("Extracting text, chunking, and building FAISS index..."):
                store, summary, from_cache = process_uploaded_files(
                    uploaded_files, chunk_size=chunk_size
                )

            for filename, error_msg in summary.failed_files.items():
                st.error(f"{filename}: {error_msg}")

            if store is not None and summary.processed_files:
                st.session_state.vector_store = store
                st.session_state.indexed_files = summary.processed_files
                cache_note = " (loaded from cache)" if from_cache else ""
                st.success(
                    f"Indexed {len(summary.processed_files)} file(s), "
                    f"{summary.total_chunks} chunks{cache_note}."
                )
            elif not summary.failed_files:
                st.error("No extractable text was found in the uploaded PDFs.")

        if st.session_state.indexed_files:
            st.divider()
            st.subheader("Active Index")
            st.write(f"Chunks indexed: **{st.session_state.vector_store.size}**")
            for name in st.session_state.indexed_files:
                st.markdown(f"- `{name}`")

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Render previous conversation turns.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"])

    # Handle new user questions.
    if prompt := st.chat_input("Ask a question about your uploaded PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if st.session_state.vector_store is None:
                reply = "Please upload at least one PDF and click **Process documents** first."
                st.info(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                pipeline = RAGPipeline(
                    embedder=get_embedder(),
                    generator=generator,
                    vector_store=st.session_state.vector_store,
                )
                try:
                    with st.spinner("Searching documents and generating answer..."):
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


if __name__ == "__main__":
    main()
