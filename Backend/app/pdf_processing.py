from __future__ import annotations

import re
from pathlib import Path

import fitz
import tiktoken

from .config import settings

SECTION_PATTERN = re.compile(r"Section\s+\d+[A-Z]?", re.IGNORECASE)
CASE_PATTERN = re.compile(r"([A-Z]{2,}\w*[-_\s]?\d+[_/\-]\d{4})")


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []

    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:
        encoding = None

    if encoding is None:
        words = text.split()
        if not words:
            return []
        chunks: list[str] = []
        step = max(chunk_size - overlap, 1)
        for i in range(0, len(words), step):
            window = words[i : i + chunk_size]
            if not window:
                continue
            chunks.append(" ".join(window))
            if i + chunk_size >= len(words):
                break
        return chunks

    token_ids = encoding.encode(text)
    if not token_ids:
        return []

    chunks: list[str] = []
    step = max(chunk_size - overlap, 1)
    for i in range(0, len(token_ids), step):
        window = token_ids[i : i + chunk_size]
        if not window:
            continue
        chunk_text_value = encoding.decode(window).strip()
        if chunk_text_value:
            chunks.append(chunk_text_value)
        if i + chunk_size >= len(token_ids):
            break
    return chunks


def extract_pdf_text_with_pages(path: Path) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    doc = fitz.open(path)
    try:
        for idx, page in enumerate(doc, start=1):
            pages.append((idx, normalize_text(page.get_text("text"))))
    finally:
        doc.close()
    return pages


def derive_file_metadata(path: Path, doc_type: str) -> dict:
    name = path.stem
    if doc_type == "bare_act":
        section_match = SECTION_PATTERN.search(name)
        return {
            "act_name": name,
            "section_hint": section_match.group(0) if section_match else None,
        }

    case_match = CASE_PATTERN.search(name)
    return {
        "case_number": case_match.group(1) if case_match else name[:80],
        "court": "Unknown Court",
    }


def build_chunks(path: Path, doc_type: str) -> list[dict]:
    pages = extract_pdf_text_with_pages(path)
    all_chunks: list[dict] = []
    file_meta = derive_file_metadata(path, doc_type)
    source_file = path.name

    for page_no, page_text in pages:
        if not page_text:
            continue
        chunks = chunk_text(page_text, settings.max_chunk_tokens, settings.chunk_overlap_tokens)
        for i, chunk in enumerate(chunks):
            item = {
                "text": chunk,
                "doc_type": doc_type,
                "source_file": source_file,
                "page_start": page_no,
                "chunk_index": i,
                "language": "en",
            }
            item.update(file_meta)
            all_chunks.append(item)

    return all_chunks
