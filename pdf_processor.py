"""
pdf_processor.py
Page-aware PDF text extraction and metadata chunking module.
"""

from typing import List, Dict, Any, Union
import io
import os
import re
from pypdf import PdfReader


def extract_pages_from_pdf(
    file_bytes_or_path: Union[str, bytes, io.BytesIO, Any],
    source_name: str = "document.pdf",
) -> List[Dict[str, Any]]:
    """
    Extracts text per page from a PDF file path, raw bytes, or file-like buffer.

    Returns:
        List[Dict[str, Any]]: A list of page dictionaries:
            [{"page": 1, "text": "...", "source": filename}, ...]

    Raises:
        ValueError: If the PDF is corrupted, empty, scanned/image-only, or total
                    extracted non-whitespace text is less than 50 characters.
    """
    try:
        if isinstance(file_bytes_or_path, (str, os.PathLike)):
            if not os.path.exists(file_bytes_or_path):
                raise FileNotFoundError(f"PDF file not found: {file_bytes_or_path}")
            source = os.path.basename(str(file_bytes_or_path))
            reader = PdfReader(file_bytes_or_path)
        elif isinstance(file_bytes_or_path, bytes):
            source = source_name
            reader = PdfReader(io.BytesIO(file_bytes_or_path))
        else:
            # File-like stream (BytesIO, Streamlit UploadedFile, etc.)
            source = getattr(file_bytes_or_path, "name", None) or source_name
            reader = PdfReader(file_bytes_or_path)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(
            "No extractable text found. This PDF may be empty or scanned/image-only."
        ) from exc

    pages: List[Dict[str, Any]] = []
    total_non_ws_chars = 0

    try:
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception:
                page_text = ""

            # Normalize whitespace while preserving paragraph breaks
            cleaned_text = re.sub(r"[ \t]+", " ", page_text)
            cleaned_text = re.sub(r"\n\s*\n+", "\n\n", cleaned_text).strip()

            non_ws_count = len(re.sub(r"\s+", "", cleaned_text))
            total_non_ws_chars += non_ws_count

            if cleaned_text:
                pages.append({
                    "page": page_num,
                    "text": cleaned_text,
                    "source": source,
                })
    except Exception as exc:
        raise ValueError(
            "No extractable text found. This PDF may be empty or scanned/image-only."
        ) from exc

    # Validate extractable text content (minimum 50 non-whitespace characters)
    if total_non_ws_chars < 50:
        raise ValueError(
            "No extractable text found. This PDF may be empty or scanned/image-only."
        )

    return pages


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[Dict[str, Any]]:
    """
    Splits page-level text into chunks along sentence/paragraph boundaries within each page.
    Retains page number and source attribution for every chunk.

    Args:
        pages: List of page dicts from extract_pages_from_pdf.
        chunk_size: Max target characters per chunk (must be >= 200).
        overlap: Character overlap between consecutive chunks (0 <= overlap < chunk_size).

    Returns:
        List[Dict[str, Any]]: Structured chunk dicts:
            [{"chunk_id": idx, "page": page_num, "source": filename, "text": chunk_text}, ...]
    """
    if chunk_size < 200:
        raise ValueError("chunk_size must be at least 200")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    chunks: List[Dict[str, Any]] = []
    chunk_id = 0
    boundary_pattern = re.compile(r"(?<=[.!?])\s+|\n\n+")

    for page in pages:
        page_num = page["page"]
        source = page.get("source", "document.pdf")
        text = page.get("text", "").strip()

        if not text:
            continue

        text_len = len(text)
        if text_len <= chunk_size:
            chunks.append({
                "chunk_id": chunk_id,
                "page": page_num,
                "source": source,
                "text": text,
            })
            chunk_id += 1
            continue

        start = 0
        while start < text_len:
            end = min(start + chunk_size, text_len)

            if end < text_len:
                # Search for clean paragraph or sentence break near target end
                window_start = max(start, end - 150)
                window_end = min(end + 100, text_len)
                window = text[window_start:window_end]

                matches = list(boundary_pattern.finditer(window))
                if matches:
                    # Pick boundary closest to target end
                    best_pos = None
                    min_distance = float("inf")
                    for m in matches:
                        cand_pos = window_start + m.end()
                        if cand_pos > start:
                            dist = abs(cand_pos - end)
                            if dist < min_distance:
                                min_distance = dist
                                best_pos = cand_pos
                    if best_pos is not None:
                        end = best_pos

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page_num,
                    "source": source,
                    "text": chunk_text,
                })
                chunk_id += 1

            if end >= text_len:
                break

            # Advance start accounting for overlap, guaranteeing forward progress
            next_start = end - overlap
            if next_start <= start:
                next_start = start + 1
            start = next_start

    return chunks


__all__ = ["extract_pages_from_pdf", "chunk_pages"]
