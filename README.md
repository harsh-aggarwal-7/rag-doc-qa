# RAG-Based Document Q&A Assistant

A plain-Python Retrieval-Augmented Generation (RAG) web application built with **Python, Sentence-Transformers, FAISS, Gemini API, and Streamlit** (no LangChain). Users upload one or more PDF files, index them locally into overlapping text chunks and vector embeddings, and ask natural-language questions through a chat interface. Every answer is generated strictly from the retrieved context by `gemini-2.5-flash` and includes expandable citations showing the exact source filename and page numbers.

---

## Architecture

```mermaid
flowchart LR
    A["1. Upload PDFs (pypdf)"] --> B["2. Chunk Text (~500 chars, 100 overlap)"]
    B --> C["3. Embed Chunks (all-MiniLM-L6-v2)"]
    C --> D["4. Index Vectors (FAISS IndexFlatIP)"]
    Q["User Question"] --> E["Embed Query"]
    E --> F["5. Retrieve Top-k Chunks"]
    D --> F
    F --> G["6. Build Grounded Prompt"]
    G --> H["7. Generate Answer (Gemini 2.5 Flash)"]
    H --> I["8. Answer + Source File & Page Citations"]
```

---

## Setup and Run

### 1. Create and activate a virtual environment
```bash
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

### 3. Configure your Gemini API key
Copy `.env.example` to `.env` and add your key from Google AI Studio:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_api_key_here
```

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```

### 5. Run tests and evaluation
```bash
# Run unit and integration tests
python -m pytest -v

# Run retrieval & latency evaluation (adds LLM latency automatically if GEMINI_API_KEY is set)
python evaluate.py
```

---

## How It Works

1. **Chunking (`rag/chunker.py`):** Long PDF pages are split into smaller ~500-character pieces with a 100-character overlap. Smaller chunks keep each vector focused on one idea, and overlap prevents important sentences from being sliced in half at a boundary.
2. **Embeddings (`rag/embedder.py`):** Each chunk and question is converted into a 384-number vector using `all-MiniLM-L6-v2`. Texts with similar meanings produce vectors pointing in similar directions—even when they use different words.
3. **Vector Search (`rag/vector_store.py`):** FAISS (`IndexFlatIP`) stores all normalized chunk vectors and compares the user's question vector against them using cosine similarity, returning the `top_k` closest matches in milliseconds.
4. **Why RAG Reduces Hallucination (`rag/generator.py`):** Instead of asking Gemini to answer from memory, the prompt supplies only the retrieved chunks and instructs the model to reply *"I couldn't find this in the uploaded documents."* whenever the context does not contain the answer.

---

## Evaluation Results

Evaluated across **24 ground-truth questions** (`eval_set.json`) spanning **3 multi-page sample PDFs** (9 pages, 19 chunks) using `chunk_size=500`, `overlap=100`, and `top_k=4` (see [RESULTS.md](RESULTS.md) for the full per-question table):

| Metric | Measured Result |
|---|---|
| **Retrieval Hit Rate @ 4** | **100.0%** (24 / 24) |
| **Top-1 Retrieval Accuracy** | **91.7%** (22 / 24) |
| **Average Retrieval Response Time** | **6.7 ms / query** |
| **Corpus Indexing Time (3 PDFs)** | **0.70 s** |
| **Average End-to-End Time (with Gemini)** | Not run (`GEMINI_API_KEY` not configured during offline benchmark) |

---

## Possible Improvements

- **OCR fallback for scanned PDFs:** Integrate Tesseract or Gemini multimodal page parsing when `pypdf` extracts no text.
- **Hybrid search (BM25 + FAISS):** Combine keyword matching with dense vector similarity using Reciprocal Rank Fusion for exact IDs, codes, and acronyms.
- **Cross-encoder reranking:** Retrieve `top_k=12` candidates and rerank them down to 4 for higher top-1 precision on large corpora.
- **LLM faithfulness & answer evaluation:** Add automated answer-groundedness scoring alongside retrieval hit rate when `GEMINI_API_KEY` is configured.
