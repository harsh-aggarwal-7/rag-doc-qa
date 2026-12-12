"""Text chunking module.

Splits long PDF pages into smaller overlapping chunks (~500 characters with
100-character overlap by default) while preserving source file and page metadata.
"""

from dataclasses import dataclass
import re

from rag.loader import PageText


@dataclass(frozen=True)
class TextChunk:
    """Represents one searchable slice of text with its source citation."""

    chunk_id: str
    text: str
    source: str
    page: int
    chunk_index: int


def _normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and newlines into single spaces.

    Why: PDF extraction often inserts erratic line breaks mid-sentence; cleaning
    them prevents fragmented words from hurting embedding quality.
    """
    return re.sub(r"\s+", " ", text).strip()


def _find_split_end(text: str, start: int, target_end: int) -> int:
    """Find a clean word or sentence boundary near target_end.

    What: Looks backward from target_end for punctuation or whitespace.
    Why: Splitting on word boundaries keeps words intact so semantic embeddings
    remain accurate without changing the approximate chunk size.
    """
    if target_end >= len(text):
        return len(text)

    midpoint = start + (target_end - start) // 2
    window = text[midpoint:target_end]

    # Prefer ending on a sentence boundary if one is near the end of the chunk.
    for separator in (". ", "? ", "! ", "; "):
        pos = window.rfind(separator)
        if pos != -1:
            return midpoint + pos + 1

    # Otherwise fall back to the last space so we do not cut a word in half.
    space_pos = window.rfind(" ")
    if space_pos != -1:
        return midpoint + space_pos

    return target_end


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[str]:
    """Split a string into overlapping character chunks.

    What: Divides text into chunks of roughly `chunk_size` characters where each
    chunk shares `overlap` characters with the previous chunk.
    Why: Small chunks fit cleanly into vector search and LLM prompts, while
    overlap prevents answers from being lost when a fact spans a boundary.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        target_end = min(start + chunk_size, text_length)
        end = _find_split_end(cleaned, start, target_end)

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Step backward by `overlap` so adjacent chunks share context.
        next_start = max(end - overlap, start + 1)
        # Advance past leading whitespace so the next chunk starts cleanly.
        while next_start < text_length and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[TextChunk]:
    """Convert extracted PDF pages into metadata-tagged TextChunk objects.

    What: Runs `chunk_text` on each PageText and attaches source + page numbers.
    Why: Chunking per page keeps page-level citations exact for every chunk.
    """
    all_chunks: list[TextChunk] = []

    for page_item in pages:
        pieces = chunk_text(page_item.text, chunk_size=chunk_size, overlap=overlap)
        for idx, piece in enumerate(pieces):
            chunk_id = f"{page_item.source}::p{page_item.page}::c{idx}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source=page_item.source,
                    page=page_item.page,
                    chunk_index=idx,
                )
            )

    return all_chunks
