from typing import List
import os
import re

# try common PDF reader packages
try:
    from pypdf import PdfReader  # newer package name
except Exception:
    try:
        from PyPDF2 import PdfReader
    except Exception:
        PdfReader = None  # will raise at runtime with helpful message


def extract_text_from_pdf(path: str) -> str:
    """
    Extracts text from all pages of a PDF and returns a single string.
    Raises RuntimeError if no PDF reader is available or file can't be read.
    """
    if PdfReader is None:
        raise RuntimeError("No PDF reader available. Install 'pypdf' or 'PyPDF2'.")

    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        try:
            text = p.extract_text() or ""
        except Exception:
            # fallback: attempt to access /Contents (older readers) — keep empty if fails
            text = ""
        pages.append(text)
    full_text = "\n\n".join(pages)
    # normalize whitespace
    full_text = re.sub(r"\s+\n", "\n", full_text)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)
    full_text = full_text.strip()
    return full_text


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Splits text into character-based chunks with specified overlap.
    Tries to avoid cutting inside sentences by extending chunk to next sentence boundary when reasonable.
    """
    if not text:
        return []

    chunk_size = int(chunk_size)
    overlap = int(overlap)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        overlap = 0
    if overlap >= chunk_size:
        overlap = max(0, int(chunk_size * 0.1))

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    # simple sentence boundary regex to prefer splits at punctuation
    sentence_end_re = re.compile(r"[\.!?…]\s")

    while start < text_len:
        end = min(start + chunk_size, text_len)
        candidate = text[start:end]

        # if not at end and we can extend to sentence end within a small margin, do that
        if end < text_len:
            remainder = text[end : min(end + 200, text_len)]
            m = sentence_end_re.search(remainder)
            if m:
                # extend to the end of the matched sentence end
                end += m.end()
                candidate = text[start:end]

        chunks.append(candidate.strip())

        # advance start position accounting for overlap
        start = end - overlap
        if start < 0:
            start = 0

    # deduplicate empty strings and return
    return [c for c in chunks if c]


__all__ = ["extract_text_from_pdf", "chunk_text"]
