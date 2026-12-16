<p align="center">
  <img src="assets/banner.svg" alt="RAG-Based Document Q&A Assistant Banner" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Sentence-Transformers"/>
  <img src="https://img.shields.io/badge/Vector%20DB-FAISS%20CPU-0081FB?style=for-the-badge&logo=meta&logoColor=white" alt="FAISS"/>
  <img src="https://img.shields.io/badge/LLM-Gemini%203.5%20Flash-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini 3.5 Flash"/>
  <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Framework-Plain%20Python%20(No%20LangChain)-10B981?style=for-the-badge" alt="No LangChain"/>
</p>

<p align="center">
  <a href="#-architecture--live-flow">Architecture</a> •
  <a href="#-key-features">Features</a> •
  <a href="#-evaluation-results">Benchmarks</a> •
  <a href="#-how-it-works">How It Works</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="RESULTS.md">RESULTS.md</a> •
  <a href="INTERVIEW_NOTES.md">Interview Prep</a>
</p>

---

## Overview

A modular, production-structured **Retrieval-Augmented Generation (RAG)** web application built in **plain Python**—no LangChain or heavy orchestration wrappers—so every step from PDF text extraction to vector search and prompt grounding is transparent and easy to explain.

Upload one or more PDF documents in the Streamlit sidebar, index them locally using **Sentence-Transformers (`all-MiniLM-L6-v2`)** and **FAISS (`IndexFlatIP`)**, and ask questions in natural language. **Gemini 3.5 Flash** synthesizes answers strictly from the retrieved context (with an automatic **Local Extractive Mode** fallback when offline) and attaches expandable citations with the exact **source filename, page number, and cosine similarity score**.

---

## ⚡ Architecture & Live Flow

<p align="center">
  <img src="assets/rag-flow-animated.svg" alt="Animated RAG Architecture Flowchart" width="100%"/>
</p>

### End-to-End Pipeline Flowchart

```mermaid
flowchart LR
    subgraph Ingestion ["1. Document Ingestion"]
        A["📄 Upload PDFs"] --> B["📖 pypdf Extraction<br/>(Source + Page #)"]
        B --> C["✂️ Boundary-Aware Chunker<br/>(~500 chars, 100 overlap)"]
        C --> D["🧠 SentenceTransformer<br/>(all-MiniLM-L6-v2, 384-d)"]
        D --> E[("⚡ FAISS IndexFlatIP<br/>+ chunks.json")]
    end

    subgraph Query ["2. Retrieval & Grounded Generation"]
        F["💬 User Question"] --> G["🔎 Embed Query<br/>(L2-normalized)"]
        G --> H["🎯 Top-k Cosine Search"]
        E --> H
        H --> I["🛡️ Grounded Prompt<br/>(Context-Only Rules)"]
        I --> J["✨ Gemini 3.5 Flash<br/>(temp = 0.1)"]
        J --> K["✅ Answer + Expandable<br/>File & Page Citations"]
    end
```

<details>
<summary><b>Click to view Request / Response Sequence Diagram</b></summary>

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (app.py)
    participant Cache as Disk Cache (index_store/)
    participant Pipe as RAGPipeline (rag/pipeline.py)
    participant FAISS as FAISSVectorStore
    participant LLM as Gemini 3.5 Flash

    User->>UI: Upload PDFs & click "Process documents"
    UI->>Cache: Check SHA-256(files, chunk_size, overlap)
    alt Cache Hit
        Cache-->>UI: Load index.faiss + chunks.json
    else Cache Miss
        UI->>Pipe: ingest_pdfs(files, chunk_size, overlap)
        Pipe->>FAISS: Build IndexFlatIP with 384-d vectors
        FAISS-->>Cache: Save index.faiss + chunks.json
    end

    User->>UI: Ask question in chat
    UI->>Pipe: ask(question, top_k=4)
    Pipe->>FAISS: search(query_vector, top_k)
    FAISS-->>Pipe: Top-k chunks + similarity scores
    Pipe->>LLM: Prompt with strict context-only rules
    LLM-->>Pipe: Grounded answer (or "I couldn't find this...")
    Pipe-->>UI: RAGResponse(answer, sources)
    UI-->>User: Render answer + expandable page citations
```

</details>

---

## ✨ Key Features

| Capability | Implementation Details |
|---|---|
| **Multi-PDF Ingestion** | Upload multiple PDFs simultaneously; extracts text page-by-page while keeping exact 1-based page numbers (`rag/loader.py`). |
| **Smart Overlapping Chunking** | Splits pages into ~500-character chunks with 100-character overlap, preferring sentence and word boundaries (`rag/chunker.py`). |
| **Fast Local Semantic Search** | L2-normalized `all-MiniLM-L6-v2` embeddings indexed in `faiss.IndexFlatIP` for exact cosine similarity (`rag/embedder.py`, `rag/vector_store.py`). |
| **Zero-Hallucination Guardrails** | Strict prompt rules + `temperature=0.1` instruct `gemini-3.5-flash` to reply `"I couldn't find this in the uploaded documents."` when context is missing (`rag/generator.py`). |
| **Verifiable Page Citations** | Every assistant reply includes an expandable **Sources used** panel displaying filename, page number, similarity score, and chunk text. |
| **Offline Local Extractive Mode** | Works with **zero API key**: extracts the best matching sentence, scores confidence (`High`/`Medium`/`Low`), and refuses out-of-domain queries (`similarity < 0.28`) with `"I couldn't find this in the uploaded documents."` (`app.py`). |
| **Two-Layer Caching & LRU Eviction** | `@st.cache_resource` keeps `all-MiniLM-L6-v2` warm in RAM; versioned SHA-256 keys (`version`, `model_name`, `chunk_size`, `overlap`, length-framed PDF bytes) cache FAISS indexes under `index_store/` with LRU eviction (`max=10`). |
| **Interactive Controls** | Sidebar controls for **Answer mode** (`Auto` / `Local Extractive` / `Gemini 3.5 Flash`), optional session API key, `top-k` (default `4`), `chunk size` (`200–1200`), **Force rebuild**, and **Clear index cache**. |
| **Graceful Error Handling** | Handles empty PDFs, scanned/image-only PDFs, corrupted files, missing `GEMINI_API_KEY`, and Gemini API errors cleanly without crashing. |

---

## 📊 Evaluation Results

Measured directly with [`evaluate.py`](evaluate.py) on [`eval_set.json`](eval_set.json) (**24 ground-truth Q&A pairs** across **3 multi-page sample PDFs**, 9 pages / 19 chunks) using `chunk_size=500`, `overlap=100`, and `top_k=4`. Full per-question breakdown is in [`RESULTS.md`](RESULTS.md).

| Metric | Measured Result | Scope |
|---|---|---|
| **Retrieval Hit Rate @ 4** | **`100.0%`** `(24 / 24)` | Expected `(source, page)` found in top-4 retrieved chunks |
| **Top-1 Retrieval Accuracy** | **`91.7%`** `(22 / 24)` | Expected `(source, page)` ranked #1 by cosine similarity |
| **Avg Retrieval Latency** | **`11.4 ms / query`** | Query embedding + FAISS `IndexFlatIP` search across all 24 queries |
| **Corpus Indexing Time** | **`0.29 s`** | PDF extraction + chunking + embedding 3 PDFs (19 chunks) |
| **End-to-End Gemini Latency** | **`6.82 s / query`** (`6820.4 ms`) | Measured across 7 live `gemini-3.5-flash` queries before free-tier RPM limit |

> **Unit & Integration Tests:** `16 / 16` tests passing (`python -m pytest -v`) covering chunking, metadata preservation, scanned/corrupted PDF errors, FAISS `normalize_L2` + save/load round-trips, cache invalidation + LRU eviction, confidence-gated offline extractive mode, missing API key handling, and mocked generation.

---

## 🧠 How It Works

<details open>
<summary><b>1. Chunking & Overlap</b> — Why we split pages into ~500-character slices</summary>

Embedding an entire multi-paragraph page mixes multiple topics into one blurry vector. Splitting pages into **~500-character chunks** keeps each vector focused on a single fact. Adding a **100-character overlap** ensures sentences sitting right across a split boundary appear intact in at least one chunk.

</details>

<details>
<summary><b>2. Embeddings</b> — Turning meaning into 384 numbers</summary>

`all-MiniLM-L6-v2` maps each text chunk and user question into a 384-dimensional vector. Unlike keyword search (`Ctrl+F`), semantic embeddings place paraphrases and synonyms close together in vector space (e.g., *"lunar soil weight"* matches *"21.55 kilograms of rock samples"*).

</details>

<details>
<summary><b>3. FAISS Vector Search</b> — Millisecond cosine similarity</summary>

All chunk vectors are L2-normalized to unit length (both via `normalize_embeddings=True` in `Embedder` and `faiss.normalize_L2` in `FAISSVectorStore`) and stored in `faiss.IndexFlatIP`. At query time, computing the inner product between the normalized query vector and all chunk vectors yields exact **cosine similarity**, returning the `top_k` best matches in ~11.4 ms.

</details>

<details>
<summary><b>4. Grounded Generation</b> — Why RAG reduces hallucinations</summary>

Instead of asking Gemini to answer from general pretraining memory, `rag/generator.py` injects only the retrieved chunks (labeled with `[Source | Page]`) and enforces strict context-only instructions at low temperature (`0.1`), forcing a safe fallback if the answer is absent.

</details>

---

## 📁 Project Structure

```text
rag-doc-qa/
├── app.py                   # Streamlit chat UI, sidebar controls, and disk/RAM caching
├── rag/
│   ├── __init__.py          # Package exports
│   ├── loader.py            # pypdf page-by-page extraction + scanned/corrupted PDF errors
│   ├── chunker.py           # Boundary-aware ~500-char chunking with 100-char overlap
│   ├── embedder.py          # SentenceTransformer (all-MiniLM-L6-v2) wrapper
│   ├── vector_store.py      # FAISS IndexFlatIP build, search, save, and load
│   ├── generator.py         # Grounded prompt builder + google-genai (gemini-3.5-flash)
│   └── pipeline.py          # End-to-end RAGPipeline orchestrator
├── sample_docs/             # 3 multi-page public-domain sample PDFs + generator script
├── tests/
│   └── test_pipeline.py     # Unit & integration tests (pytest)
├── assets/
│   ├── banner.svg           # Animated project hero banner
│   └── rag-flow-animated.svg# Animated end-to-end RAG flowchart
├── evaluate.py              # Retrieval hit rate & latency benchmarking script
├── eval_set.json            # 24 Q&A ground-truth pairs with expected source & page
├── RESULTS.md               # Recorded benchmark numbers and per-question table
├── INTERVIEW_NOTES.md       # 15 RAG interview questions & concise answers
├── requirements.txt
└── .env.example
```

---

## 🚀 Quickstart

### 1. Clone and create a virtual environment
```bash
git clone https://github.com/harsh-aggarwal-7/rag-doc-qa.git
cd rag-doc-qa
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your Gemini API key
Copy `.env.example` to `.env` and insert a key from [Google AI Studio](https://aistudio.google.com/apikey):
```bash
cp .env.example .env
```
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

### 5. Run tests and evaluation
```bash
# Run unit & integration tests
python -m pytest -v

# Re-run evaluation (automatically measures Gemini latency if GEMINI_API_KEY is set)
python evaluate.py
```

---

## 🔮 Possible Improvements

- **OCR fallback for scanned PDFs:** Add Tesseract or Gemini multimodal page extraction when `pypdf` finds no text layer.
- **Hybrid Search (BM25 + FAISS):** Combine lexical BM25 scoring with dense vector similarity via Reciprocal Rank Fusion for exact IDs, codes, and acronyms.
- **Cross-Encoder Reranking:** Retrieve top-12 candidates with FAISS and rerank down to top-4 for higher precision on large multi-hundred-page corpora.
- **Automated Faithfulness Eval:** Score generated answers for groundedness and citation accuracy when `GEMINI_API_KEY` is configured.
