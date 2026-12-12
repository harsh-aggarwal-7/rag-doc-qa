"""Evaluation script for measuring RAG retrieval hit rate and query latency.

Loads the sample PDFs, indexes them with the configured chunk size and overlap,
runs all questions from `eval_set.json`, and writes real measured numbers to
`RESULTS.md`.
"""

import argparse
import json
from pathlib import Path
import time

from rag.embedder import DEFAULT_EMBEDDING_MODEL, Embedder
from rag.generator import AnswerGenerator, GenerationError, MissingAPIKeyError
from rag.pipeline import RAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"
DEFAULT_EVAL_SET = PROJECT_ROOT / "eval_set.json"
DEFAULT_RESULTS_FILE = PROJECT_ROOT / "RESULTS.md"


def run_evaluation(
    eval_path: Path = DEFAULT_EVAL_SET,
    docs_dir: Path = SAMPLE_DOCS_DIR,
    results_path: Path = DEFAULT_RESULTS_FILE,
    top_k: int = 4,
    chunk_size: int = 500,
    overlap: int = 100,
    with_llm: bool = True,
) -> dict:
    """Run retrieval (and optional LLM generation) across the evaluation set.

    What: Indexes `sample_docs/*.pdf`, checks whether `(expected_source, expected_page)`
    appears in the top-k retrieved chunks, and records query latency.
    Why: Produces real, reproducible metrics instead of guesses.
    """
    pdf_paths = sorted(docs_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in '{docs_dir}'.")

    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    if not eval_items:
        raise ValueError(f"Evaluation set '{eval_path}' is empty.")

    embedder = Embedder()
    generator = AnswerGenerator()
    pipeline = RAGPipeline(embedder=embedder, generator=generator)

    ingest_start = time.perf_counter()
    summary = pipeline.ingest_pdfs(
        pdf_paths, chunk_size=chunk_size, overlap=overlap
    )
    ingest_seconds = time.perf_counter() - ingest_start

    llm_enabled = with_llm and generator.has_api_key()
    llm_skipped_reason = (
        None
        if llm_enabled
        else "GEMINI_API_KEY not configured; measured retrieval latency only."
    )

    hits = 0
    top1_hits = 0
    retrieval_times_ms: list[float] = []
    e2e_times_ms: list[float] = []
    rows: list[dict] = []

    for item in eval_items:
        question = item["question"]
        expected_source = item["expected_source"]
        expected_page = int(item["expected_page"])

        t0 = time.perf_counter()
        results = pipeline.retrieve(question, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        retrieval_times_ms.append(retrieval_ms)

        retrieved_pages = [
            (res.chunk.source, res.chunk.page) for res in results
        ]
        hit = (expected_source, expected_page) in retrieved_pages
        top1_hit = bool(retrieved_pages) and retrieved_pages[0] == (
            expected_source,
            expected_page,
        )

        if hit:
            hits += 1
        if top1_hit:
            top1_hits += 1

        e2e_ms: float | None = None
        if llm_enabled:
            try:
                t_llm_start = time.perf_counter()
                _ = generator.generate(question=question, results=results)
                llm_ms = (time.perf_counter() - t_llm_start) * 1000.0
                e2e_ms = retrieval_ms + llm_ms
                e2e_times_ms.append(e2e_ms)
            except (MissingAPIKeyError, GenerationError) as exc:
                llm_enabled = False
                llm_skipped_reason = str(exc)

        rows.append(
            {
                "id": item["id"],
                "question": question,
                "expected": f"{expected_source} (p.{expected_page})",
                "top_retrieved": ", ".join(
                    f"{src} (p.{pg})" for src, pg in retrieved_pages
                ),
                "hit": hit,
                "top1_hit": top1_hit,
                "retrieval_ms": retrieval_ms,
                "e2e_ms": e2e_ms,
            }
        )

    total = len(eval_items)
    hit_rate = (hits / total) * 100.0
    top1_rate = (top1_hits / total) * 100.0
    avg_retrieval_ms = sum(retrieval_times_ms) / total
    avg_e2e_ms = (
        sum(e2e_times_ms) / len(e2e_times_ms) if e2e_times_ms else None
    )

    metrics = {
        "total_questions": total,
        "documents_indexed": len(summary.processed_files),
        "total_pages": summary.total_pages,
        "total_chunks": summary.total_chunks,
        "top_k": top_k,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "ingest_seconds": ingest_seconds,
        "hits": hits,
        "hit_rate_pct": hit_rate,
        "top1_hits": top1_hits,
        "top1_rate_pct": top1_rate,
        "avg_retrieval_ms": avg_retrieval_ms,
        "avg_e2e_ms": avg_e2e_ms,
        "llm_evaluated_count": len(e2e_times_ms),
        "llm_skipped_reason": llm_skipped_reason,
        "rows": rows,
    }

    _write_results_markdown(results_path, metrics)
    return metrics


def _write_results_markdown(results_path: Path, metrics: dict) -> None:
    """Save the measured evaluation metrics and per-question breakdown to RESULTS.md.

    What: Formats summary KPIs and a Markdown table of all evaluated questions.
    Why: Keeps resume-ready numbers reproducible and directly traceable to `evaluate.py`.
    """
    avg_e2e_line = (
        f"{metrics['avg_e2e_ms']:.1f} ms ({metrics['avg_e2e_ms'] / 1000:.2f} s) "
        f"across {metrics['llm_evaluated_count']} queries"
        if metrics["avg_e2e_ms"] is not None
        else f"Not run ({metrics['llm_skipped_reason']})"
    )

    lines = [
        "# Evaluation Results",
        "",
        "Measured by running `python evaluate.py` against `eval_set.json` and `sample_docs/`.",
        "",
        "## Configuration",
        f"- **Embedding model:** `{DEFAULT_EMBEDDING_MODEL}` (384-dim, L2-normalized)",
        "- **Vector index:** `faiss.IndexFlatIP` (exact cosine similarity)",
        f"- **Documents indexed:** {metrics['documents_indexed']} PDFs ({metrics['total_pages']} pages, {metrics['total_chunks']} chunks)",
        f"- **Chunking:** `chunk_size={metrics['chunk_size']}`, `overlap={metrics['overlap']}`",
        f"- **Retrieval setting:** `top_k={metrics['top_k']}`",
        f"- **Corpus indexing time:** {metrics['ingest_seconds']:.2f} s",
        "",
        "## Summary Metrics",
        f"- **Retrieval Hit Rate @ {metrics['top_k']}:** **{metrics['hit_rate_pct']:.1f}%** ({metrics['hits']}/{metrics['total_questions']} questions matched the expected source & page)",
        f"- **Top-1 Retrieval Accuracy:** **{metrics['top1_rate_pct']:.1f}%** ({metrics['top1_hits']}/{metrics['total_questions']})",
        f"- **Average Retrieval Response Time:** **{metrics['avg_retrieval_ms']:.1f} ms** per query",
        f"- **Average End-to-End Response Time (Retrieval + Gemini):** {avg_e2e_line}",
        "",
        "## Per-Question Breakdown",
        "",
        "| # | Expected Source | Hit @ Top-k | Top-1 | Retrieval (ms) | Question |",
        "|---|---|---|---|---|---|",
    ]

    for row in metrics["rows"]:
        hit_label = "PASS" if row["hit"] else "MISS"
        top1_label = "PASS" if row["top1_hit"] else "MISS"
        safe_q = row["question"].replace("|", "\\|")
        lines.append(
            f"| {row['id']} | `{row['expected']}` | {hit_label} | {top1_label} | "
            f"{row['retrieval_ms']:.1f} | {safe_q} |"
        )

    lines.append("")
    results_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """CLI entry point for running retrieval and latency evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and response time.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve per query.")
    parser.add_argument("--chunk-size", type=int, default=500, help="Target chunk size in characters.")
    parser.add_argument("--overlap", type=int, default=100, help="Overlap size in characters.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip Gemini API calls even if GEMINI_API_KEY is set.",
    )
    args = parser.parse_args()

    metrics = run_evaluation(
        top_k=args.top_k,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        with_llm=not args.retrieval_only,
    )

    print(f"Documents indexed : {metrics['documents_indexed']} ({metrics['total_chunks']} chunks)")
    print(f"Questions tested  : {metrics['total_questions']}")
    print(f"Retrieval hit rate: {metrics['hit_rate_pct']:.1f}% ({metrics['hits']}/{metrics['total_questions']}) @ top_k={metrics['top_k']}")
    print(f"Top-1 accuracy    : {metrics['top1_rate_pct']:.1f}% ({metrics['top1_hits']}/{metrics['total_questions']})")
    print(f"Avg retrieval time: {metrics['avg_retrieval_ms']:.1f} ms/query")
    if metrics["avg_e2e_ms"] is not None:
        print(f"Avg end-to-end    : {metrics['avg_e2e_ms']:.1f} ms/query (Retrieval + Gemini)")
    else:
        print(f"Avg end-to-end    : skipped ({metrics['llm_skipped_reason']})")
    print(f"Saved report to   : {DEFAULT_RESULTS_FILE}")


if __name__ == "__main__":
    main()
