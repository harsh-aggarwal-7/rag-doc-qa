# Interview Notes: RAG-Based Document Q&A Assistant

Short, clear answers to 15 likely technical interview questions about this project.

---

### 1. What is RAG and why did you use it instead of fine-tuning?
RAG (Retrieval-Augmented Generation) retrieves relevant text snippets from your documents at query time and passes them into the LLM prompt. Unlike fine-tuning, RAG requires no GPU training, works immediately when you upload new PDFs, and lets you show exact page citations.

### 2. Why did you split documents into ~500-character chunks instead of embedding whole pages?
Embedding an entire page blends multiple unrelated topics into a single vector, which dilutes semantic similarity. Smaller chunks (~500 characters) keep each vector focused on one idea, improving retrieval accuracy and keeping prompts concise.

### 3. Why use a 100-character overlap between chunks?
Important facts often sit right across a chunk boundary—for example, a sentence starting at character 480 and ending at character 530. A 100-character overlap ensures boundary sentences appear intact in at least one chunk so retrieval does not miss them.

### 4. What happens if `chunk_size` is too small or too large?
- **Too small** (e.g., 100 chars): chunks lose surrounding context (like who "it" refers to), hurting both retrieval and answer quality.
- **Too large** (e.g., 3,000 chars): embeddings become noisy averages of many topics, and prompts waste tokens on irrelevant text.

### 5. What is an embedding, and why did you choose `all-MiniLM-L6-v2`?
An embedding is a dense numeric vector that represents the meaning of text so similar concepts lie close together in vector space. `all-MiniLM-L6-v2` runs fast on CPU, produces compact 384-dimensional vectors, and performs strongly on semantic search benchmarks.

### 6. Why did you normalize embeddings and use FAISS `IndexFlatIP`?
When vectors are L2-normalized (unit length = 1), their inner product (`IndexFlatIP`) equals exact **cosine similarity**. In this project, `Embedder.embed_texts` sets `normalize_embeddings=True` and `FAISSVectorStore.add` / `FAISSVectorStore.search` also call `faiss.normalize_L2(...)` on copies of document and query vectors, keeping similarity scores bounded between `-1` and `1` regardless of text length.

### 7. How is FAISS vector search different from keyword search (like BM25 or Ctrl+F)?
Keyword search matches exact words, so searching *"lunar soil weight"* might miss a sentence saying *"collected 21.55 kg of rock samples"*. FAISS vector search compares semantic meaning using embeddings, so paraphrases and synonyms still match. (Conversely, keyword search is stronger for exact IDs or rare part numbers.)

### 8. Why did you use `IndexFlatIP` instead of an approximate index like IVF or HNSW?
`IndexFlatIP` performs exact nearest-neighbor search with 100% recall and zero index-training complexity. For document Q&A up to tens of thousands of chunks, exact search in FAISS takes only a few milliseconds on CPU. For millions of chunks, switching to `IndexIVFFlat` or `IndexHNSWFlat` would trade a tiny amount of recall for sub-linear search speed.

### 9. How does this system reduce LLM hallucinations?
Two safeguards work together:
1. **Retrieval grounding:** Only the top-k relevant chunks from the user's PDFs are placed in the prompt.
2. **Strict prompt instructions + low temperature (`0.1`):** Gemini is instructed to answer *only* from the provided context and reply *"I couldn't find this in the uploaded documents."* if the answer is missing.

### 10. What are the tradeoffs of the `top_k` setting?
- **Small `top_k` (e.g., 1–2):** Faster, cheaper prompts with less noise, but higher risk of missing the right chunk if retrieval isn't #1.
- **Large `top_k` (e.g., 8–10):** Higher chance of including the answer (higher recall), but slower generation, higher token cost, and more irrelevant context that can distract the LLM.

### 11. Why did you build this in plain Python instead of LangChain?
Writing the loader, chunker, embedder, FAISS wrapper, and Gemini call directly in ~590 lines of plain Python across `rag/` (592 lines total) makes every step transparent, easy to debug, dependency-light, and straightforward to explain in an interview without framework magic.

### 12. How do you preserve and verify source citations?
Each `PageText` from `pypdf` records `(source, page)` (1-based). When `chunk_pages()` splits a page, every `TextChunk` keeps that metadata, and `FAISSVectorStore` stores the aligned `chunks.json` list alongside `index.faiss`. In Streamlit, retrieved chunks and similarity scores are displayed in an expander under each answer.

### 13. How did you handle caching so the app feels fast?
Two layers of caching are used:
1. `@st.cache_resource` caches the `Embedder` (`all-MiniLM-L6-v2`) in memory so the model loads once per server run.
2. A versioned SHA-256 fingerprint of `(CACHE_VERSION, model_name, chunk_size, overlap, filenames, PDF bytes)` caches `index.faiss` and `chunks.json` under `index_store/` to prevent stale cache hits, paired with LRU eviction (`max=10` entries) and **Force rebuild** / **Clear index cache** buttons.

### 14. What are the main limitations of your current system?
- **Scanned PDFs / images:** `pypdf` only reads embedded text layers; image-only PDFs are rejected gracefully rather than OCR'd (could add Tesseract/Vision OCR).
- **Tables & multi-column layouts:** `pypdf` extracts text linearly, which can scramble complex tables.
- **Exact keyword/ID lookups:** Pure semantic search can underperform on exact error codes or serial numbers (could add hybrid BM25 + FAISS search with Reciprocal Rank Fusion).

### 15. How did you evaluate the system, and what metrics matter most?
`evaluate.py` runs 24 ground-truth questions across 3 multi-page PDFs (`eval_set.json`) and measures:
- **Retrieval Hit Rate @ k:** % of questions whose expected `(source, page)` appears in the top-k chunks (if retrieval misses the page, the LLM cannot answer accurately).
- **Top-1 Accuracy & Query Latency:** How often the best chunk is ranked #1 and how many milliseconds retrieval takes per query.
