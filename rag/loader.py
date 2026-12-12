"""PDF text extraction module.

Reads PDF files page by page using pypdf and preserves the source filename
and 1-based page number so retrieved chunks can be cited accurately.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class PageText:
    """Stores extracted text for a single PDF page alongside its citation metadata."""

    source: str
    page: int
    text: str


class DocumentLoadError(Exception):
    """Raised when a PDF is empty, corrupted, or contains no extractable text."""


def _resolve_source_name(
    file_source: Union[str, Path, BinaryIO], source_name: str | None
) -> str:
    """Pick a clean display filename for citations.

    Why: Streamlit UploadedFile objects have a `.name` attribute, while file
    paths are strings/Paths. Standardizing this keeps citations consistent.
    """
    if source_name:
        return source_name
    if isinstance(file_source, (str, Path)):
        return Path(file_source).name
    return getattr(file_source, "name", "uploaded_document.pdf")


def load_pdf(
    file_source: Union[str, Path, BinaryIO],
    source_name: str | None = None,
) -> list[PageText]:
    """Extract text page by page from a PDF file or binary stream.

    What: Reads every page of a PDF and returns a list of PageText objects.
    Why: Keeping page numbers attached to text lets the RAG pipeline show users
    exactly which document and page supported an answer.
    """
    filename = _resolve_source_name(file_source, source_name)

    try:
        # Reset stream position if a file-like object was already read earlier.
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        reader = PdfReader(file_source)
    except (PdfReadError, OSError, ValueError) as exc:
        raise DocumentLoadError(
            f"Could not read '{filename}'. The file may be corrupted or not a valid PDF."
        ) from exc

    if len(reader.pages) == 0:
        raise DocumentLoadError(f"'{filename}' is an empty PDF (0 pages).")

    pages: list[PageText] = []
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise DocumentLoadError(
                f"Failed to extract text from page {page_index} of '{filename}'."
            ) from exc

        cleaned_text = raw_text.strip()
        if cleaned_text:
            pages.append(PageText(source=filename, page=page_index, text=cleaned_text))

    if not pages:
        raise DocumentLoadError(
            f"No extractable text found in '{filename}'. "
            "It appears to be a scanned or image-only PDF."
        )

    return pages
