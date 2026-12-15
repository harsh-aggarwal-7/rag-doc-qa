# Evaluation Results

Measured by running `python evaluate.py` against `eval_set.json` and `sample_docs/`.

## Configuration
- **Embedding model:** `all-MiniLM-L6-v2` (384-dim, L2-normalized)
- **Vector index:** `faiss.IndexFlatIP` (exact cosine similarity)
- **Documents indexed:** 3 PDFs (9 pages, 19 chunks)
- **Chunking:** `chunk_size=500`, `overlap=100`
- **Retrieval setting:** `top_k=4`
- **Corpus indexing time:** 0.40 s

## Summary Metrics
- **Retrieval Hit Rate @ 4:** **100.0%** (24/24 questions matched the expected source & page)
- **Top-1 Retrieval Accuracy:** **91.7%** (22/24)
- **Average Retrieval Response Time:** **8.8 ms** per query
- **Average End-to-End Response Time (Retrieval + Gemini):** Not run (GEMINI_API_KEY not configured; measured retrieval latency only.)

## Per-Question Breakdown

| # | Expected Source | Hit @ Top-k | Top-1 | Retrieval (ms) | Question |
|---|---|---|---|---|---|
| 1 | `nasa_apollo_11_summary.pdf (p.1)` | PASS | PASS | 17.9 | On what date and from which launch complex did Apollo 11 launch? |
| 2 | `nasa_apollo_11_summary.pdf (p.1)` | PASS | PASS | 9.5 | Who were the three astronauts on the Apollo 11 crew and what were their roles? |
| 3 | `nasa_apollo_11_summary.pdf (p.1)` | PASS | PASS | 6.6 | How tall was the Saturn V rocket and what propellants did its first-stage engines burn? |
| 4 | `nasa_apollo_11_summary.pdf (p.2)` | PASS | PASS | 13.8 | Where on the Moon did the Lunar Module Eagle touch down on July 20, 1969? |
| 5 | `nasa_apollo_11_summary.pdf (p.2)` | PASS | PASS | 6.4 | How many kilograms of lunar rock and soil samples did Armstrong and Aldrin collect? |
| 6 | `nasa_apollo_11_summary.pdf (p.3)` | PASS | MISS | 7.2 | How long did Armstrong and Aldrin spend on the lunar surface before lifting off in Eagle? |
| 7 | `nasa_apollo_11_summary.pdf (p.3)` | PASS | PASS | 6.4 | Which aircraft carrier recovered the Apollo 11 crew after splashdown in the Pacific Ocean? |
| 8 | `nasa_apollo_11_summary.pdf (p.3)` | PASS | PASS | 7.7 | Why did the Apollo 11 astronauts spend 21 days in biological quarantine after returning? |
| 9 | `python_pep8_style_guide.pdf (p.1)` | PASS | PASS | 7.7 | How many spaces per indentation level does PEP 8 recommend for Python code? |
| 10 | `python_pep8_style_guide.pdf (p.1)` | PASS | PASS | 9.1 | What are the PEP 8 maximum line length limits for code and for docstrings or comments? |
| 11 | `python_pep8_style_guide.pdf (p.2)` | PASS | MISS | 14.1 | In what order should imports be grouped at the top of a Python file according to PEP 8? |
| 12 | `python_pep8_style_guide.pdf (p.2)` | PASS | PASS | 14.0 | How many blank lines should surround top-level function and class definitions in PEP 8? |
| 13 | `python_pep8_style_guide.pdf (p.2)` | PASS | PASS | 6.4 | What naming conventions does PEP 8 specify for functions, classes, and constants? |
| 14 | `python_pep8_style_guide.pdf (p.3)` | PASS | PASS | 6.2 | How should comparisons to None be written in Python according to PEP 8? |
| 15 | `python_pep8_style_guide.pdf (p.3)` | PASS | PASS | 6.7 | How should you check whether a sequence like a list or string is empty in PEP 8? |
| 16 | `python_pep8_style_guide.pdf (p.3)` | PASS | PASS | 6.1 | Why does PEP 8 advise against using a bare except clause? |
| 17 | `us_national_parks_overview.pdf (p.1)` | PASS | PASS | 6.4 | When was Yellowstone National Park established and across which three states does it span? |
| 18 | `us_national_parks_overview.pdf (p.1)` | PASS | PASS | 6.4 | How often does Yellowstone's Old Faithful geyser erupt and how high does it shoot water? |
| 19 | `us_national_parks_overview.pdf (p.1)` | PASS | PASS | 5.4 | Which president signed the 1916 Organic Act that created the National Park Service? |
| 20 | `us_national_parks_overview.pdf (p.2)` | PASS | PASS | 6.5 | Which river carved the Grand Canyon in northern Arizona? |
| 21 | `us_national_parks_overview.pdf (p.2)` | PASS | PASS | 6.1 | How long and how deep is the Grand Canyon? |
| 22 | `us_national_parks_overview.pdf (p.2)` | PASS | PASS | 15.5 | Which rim of the Grand Canyon stays open year-round and which closes in heavy winter snow? |
| 23 | `us_national_parks_overview.pdf (p.3)` | PASS | PASS | 11.8 | What are the two iconic granite monoliths in Yosemite Valley mentioned in the overview? |
| 24 | `us_national_parks_overview.pdf (p.3)` | PASS | PASS | 6.2 | Where is the General Sherman Tree located and why is it famous? |
