"""
Extract plain text from PDF and DOCX files.
Returns a list of (chunk_number, text) tuples.
Each chunk is ~600-900 characters for good LLM retrieval.
"""

import os
import re


def _is_toc_line(line: str) -> bool:
    """Return True for Table-of-Contents garbage lines (dot-leaders, ????? rows)."""
    stripped = line.strip()
    if not stripped:
        return False
    # Lines that are ONLY filler characters (question marks, dots, dashes, digits, spaces)
    if re.match(r'^[\s\d?.!\-_|]+$', stripped):
        return True
    # Lines where > 55% of characters are filler (TOC dot-leader lines)
    filler = sum(1 for c in stripped if c in '.?_-|\t')
    if len(stripped) > 4 and filler / len(stripped) > 0.55:
        return True
    # TOC pattern: "Some Title ......... 4" or "Some Title ????? 4"
    if re.search(r'[\s.]{4,}\d{1,4}\s*$', stripped):
        return True
    if re.search(r'\?{3,}', stripped):
        return True
    return False


def _clean_text(text: str) -> str:
    """Remove garbage characters and normalize whitespace."""
    # Keep only printable ASCII + common extended Latin
    text = re.sub(r'[^\x20-\x7E\n\r\t]+', ' ', text)

    # Drop TOC / dot-leader lines
    lines = [ln for ln in text.splitlines() if not _is_toc_line(ln)]
    text = "\n".join(lines)

    text = re.sub(r'\.{3,}', '', text)     # remove "......." patterns
    text = re.sub(r'\?{2,}', '', text)     # remove "?????" garbled TOC remnants
    text = re.sub(r'\s{3,}', '  ', text)   # collapse large whitespace runs
    text = re.sub(r'\n{3,}', '\n\n', text) # collapse multiple blank lines
    return text.strip()


def _split_into_chunks(text: str, max_chars: int = 1200) -> list:
    """Split a large text block into chunks of ~max_chars without cutting sentences."""
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    chunks, current = [], []
    current_len = 0
    for para in paragraphs:
        if current_len + len(para) > max_chars and current:
            chunks.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(para)
        current_len += len(para)
    if current:
        chunks.append("\n\n".join(current))
    return chunks or [text[:max_chars]]


def extract_pdf(path: str) -> list:
    """Extract text from a PDF — one chunk per page, split further if page is large."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        result = []
        chunk_num = 1
        for page in reader.pages:
            raw = (page.extract_text() or "").strip()
            if not raw:
                continue
            cleaned = _clean_text(raw)
            if not cleaned:
                continue
            for chunk in _split_into_chunks(cleaned):
                if chunk.strip():
                    result.append((chunk_num, chunk.strip()))
                    chunk_num += 1
        return result
    except Exception as e:
        print(f"[DocExtract] PDF error ({path}): {e}")
        return []


def extract_docx(path: str) -> list:
    """Extract text from a DOCX — group paragraphs into chunks of ~800 chars."""
    try:
        from docx import Document
        doc = Document(path)
        paragraphs = []
        for para in doc.paragraphs:
            raw = para.text.strip()
            if not raw:
                continue
            # Skip TOC / dot-leader lines:
            #   "Introduction .......... 4"
            #   "1.1 LMS ????? 5"
            #   "2. Scope and Applicability  .2"
            #   "3.  Stake holders  2"
            if re.match(r'^.{1,100}[\s.]{2,}\d[\d\-]*\s*$', raw):
                continue
            if re.search(r'\?{2,}', raw):
                continue
            if _is_toc_line(raw):
                continue
            text = _clean_text(raw)
            if text:
                paragraphs.append(text)

        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                cells = [_clean_text(cell.text) for cell in row.cells if cell.text.strip()]
                if cells:
                    paragraphs.append(" | ".join(cells))

        full_text = "\n\n".join(paragraphs)
        chunks = _split_into_chunks(full_text, max_chars=1200)
        return [(i + 1, c) for i, c in enumerate(chunks) if c.strip()]
    except Exception as e:
        print(f"[DocExtract] DOCX error ({path}): {e}")
        return []


def extract(path: str) -> list:
    """Auto-detect file type and extract text chunks."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_pdf(path)
    elif ext == ".docx":
        return extract_docx(path)
    return []
