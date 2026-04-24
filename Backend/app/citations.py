from __future__ import annotations

from .schemas import Citation
from .vector_store import RetrievedDoc


def _build_chunk_preview(text: str | None, limit: int = 460) -> str | None:
    if not text:
        return None
    normalized = " ".join(text.split())
    if not normalized:
        return None
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit].rstrip()}..."


def extract_citations(retrieved_docs: list[RetrievedDoc]) -> list[Citation]:
    seen = set()
    citations: list[Citation] = []
    for doc in retrieved_docs:
        m = doc.metadata
        key = (m.get("source_file"), m.get("page_start"), m.get("section_hint"), m.get("case_number"))
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                act_name=m.get("act_name"),
                section_hint=m.get("section_hint"),
                doc_type=m.get("doc_type"),
                source_file=m.get("source_file"),
                page_start=m.get("page_start"),
                case_number=m.get("case_number"),
                court=m.get("court"),
                chunk_preview=_build_chunk_preview(doc.text),
            )
        )
    return citations
