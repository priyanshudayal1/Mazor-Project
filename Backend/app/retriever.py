from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

from .config import settings
from .embeddings import embed_texts
from .vector_store import RetrievedDoc, vector_store

logger = logging.getLogger(__name__)

ACT_YEAR_PATTERN = re.compile(r"\b(18|19|20)\d{2}\b")
ACT_WITH_YEAR_PATTERN = re.compile(
    r"\b([A-Za-z][A-Za-z\s()&.,\-/]{2,}?\bact)\s*[,\-]?\s*((18|19|20)\d{2})\b",
    flags=re.IGNORECASE,
)


def _extract_act_phrase(query: str) -> str | None:
    act_with_year_match = ACT_WITH_YEAR_PATTERN.search(query)
    if act_with_year_match:
        act_phrase = " ".join(act_with_year_match.group(1).split()).strip()
        act_year = act_with_year_match.group(2).strip()
        combined = f"{act_phrase} {act_year}".lower()
        return combined if len(combined) >= 8 else None

    normalized = re.sub(r"[^a-zA-Z0-9\s]", " ", query).lower()
    tokens = [t for t in normalized.split() if t]
    if "act" not in tokens:
        return None

    act_idx = tokens.index("act")
    if act_idx == 0:
        return None

    stop_words = {
        "what",
        "does",
        "is",
        "are",
        "the",
        "a",
        "an",
        "about",
        "of",
        "says",
        "say",
        "tell",
        "me",
        "under",
        "regarding",
        "on",
    }

    start = max(0, act_idx - 4)
    phrase_tokens = tokens[start : act_idx + 1]
    while phrase_tokens and phrase_tokens[0] in stop_words:
        phrase_tokens = phrase_tokens[1:]

    if not phrase_tokens or phrase_tokens[-1] != "act":
        return None

    phrase = " ".join(phrase_tokens).strip()
    return phrase if len(phrase) >= 8 else None


def _merge_unique_docs(*doc_groups: list[RetrievedDoc], max_items: int) -> list[RetrievedDoc]:
    merged: list[RetrievedDoc] = []
    seen: set[tuple[str | None, int | None, int | None, str | None]] = set()
    for docs in doc_groups:
        for doc in docs:
            md = doc.metadata or {}
            key = (
                md.get("source_file"),
                md.get("page_start"),
                md.get("chunk_index"),
                md.get("doc_type"),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)
            if len(merged) >= max_items:
                return merged
    return merged


def _tokenize_for_match(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = [t for t in cleaned.split() if len(t) > 1]
    return tokens


@lru_cache(maxsize=1)
def _list_law_source_files() -> list[str]:
    out: list[str] = []
    for path in settings.laws_dir.rglob("*.pdf"):
        out.append(path.name)
    return out


def _rank_matching_law_source_files(act_phrase: str) -> list[str]:
    act_year_match = ACT_YEAR_PATTERN.search(act_phrase)
    act_year = act_year_match.group(0) if act_year_match else None

    phrase_tokens = [t for t in _tokenize_for_match(act_phrase) if t not in {"the"}]
    if not phrase_tokens:
        return []

    generic_legal_tokens = {
        "act",
        "law",
        "regulation",
        "rules",
        "rule",
        "section",
        "sections",
        "money",
        "lending",
        "micro",
        "finance",
        "institutions",
        "amendment",
    }
    distinctive_tokens = [token for token in phrase_tokens if token not in generic_legal_tokens and not token.isdigit()]

    ranked: list[tuple[float, str]] = []

    for file_name in _list_law_source_files():
        file_name_lower = file_name.lower()
        file_tokens = set(_tokenize_for_match(file_name.replace(".pdf", "")))
        if not file_tokens:
            continue

        # If the query contains distinctive tokens (for example, a State name),
        # require at least one such token in the candidate filename.
        if distinctive_tokens and not any(token in file_tokens for token in distinctive_tokens):
            continue

        # If the query names an Act year, prioritize same-year statutes only.
        if act_year and act_year not in file_name_lower:
            continue

        overlap = sum(1 for token in phrase_tokens if token in file_tokens)
        score = overlap / len(phrase_tokens)

        normalized_phrase = " ".join(phrase_tokens)
        normalized_file = " ".join(_tokenize_for_match(file_name_lower))
        if normalized_phrase and normalized_phrase in normalized_file:
            score += 0.2

        ranked.append((score, file_name))

    # Require a strong lexical match to avoid pulling unrelated Acts.
    ranked = [item for item in ranked if item[0] >= 0.66]
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [name for _, name in ranked[:5]]


def _run_parallel_queries(
    query_specs: list[tuple[str, list[float], dict | None, str | None]],
    fetch_k: int,
) -> dict[str, list[RetrievedDoc]]:
    if not query_specs:
        return {}

    max_workers = max(1, min(len(query_specs), 4))
    results: dict[str, list[RetrievedDoc]] = {}

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="retrieval") as executor:
        future_map = {
            executor.submit(vector_store.query, vector, fetch_k, filters, contains): label
            for label, vector, filters, contains in query_specs
        }
        for future in as_completed(future_map):
            label = future_map[future]
            try:
                results[label] = future.result()
            except Exception:
                logger.exception("Parallel retrieval query '%s' failed.", label)
                results[label] = []

    return results


def retrieve(query: str, doc_type_filter: str | None = None, k: int | None = None) -> list[RetrievedDoc]:
    try:
        target_k = k or settings.retrieval_k
        fetch_k = max(target_k, settings.retrieval_fetch_k)

        filter_dict = None
        if doc_type_filter:
            filter_dict = {"doc_type": {"$eq": doc_type_filter}}

        # When a query names a specific Act, prioritize chunks that contain that phrase.
        act_phrase = _extract_act_phrase(query)
        embedding_inputs = [query]
        if act_phrase and act_phrase.lower() != query.lower():
            embedding_inputs.append(act_phrase)
        embedded_vectors = embed_texts(embedding_inputs)
        query_vector = embedded_vectors[0]
        act_query_vector = embedded_vectors[1] if len(embedded_vectors) > 1 else query_vector

        query_specs: list[tuple[str, list[float], dict | None, str | None]] = [
            ("semantic", query_vector, filter_dict, None),
        ]

        if act_phrase:
            matched_files = _rank_matching_law_source_files(act_phrase)
            query_specs.extend(
                [
                    ("act_semantic", act_query_vector, filter_dict, None),
                    ("lexical", query_vector, filter_dict, act_phrase),
                ]
            )
            for index, matched_file in enumerate(matched_files):
                file_filter = dict(filter_dict or {})
                file_filter["doc_type"] = {"$eq": "bare_act"}
                file_filter["source_file"] = {"$eq": matched_file}
                query_specs.append((f"file:{index}:{matched_file}", act_query_vector, file_filter, None))

        results = _run_parallel_queries(query_specs, fetch_k)
        semantic_docs = results.get("semantic", [])

        if act_phrase:
            act_semantic_docs = results.get("act_semantic", [])
            lexical_docs = results.get("lexical", [])
            act_file_docs: list[RetrievedDoc] = []
            matched_file_name: str | None = None
            for label, docs_for_file in results.items():
                if not label.startswith("file:") or not docs_for_file:
                    continue
                _, _, matched_file = label.split(":", 2)
                act_file_docs = docs_for_file
                matched_file_name = matched_file
                break
            if matched_file_name:
                logger.info(
                    "Act-phrase file boost matched source_file='%s' (%s docs)",
                    matched_file_name,
                    len(act_file_docs),
                )
            if lexical_docs or act_semantic_docs or act_file_docs:
                logger.info(
                    "Act-phrase retrieval boost enabled for '%s' (file=%s lexical=%s semantic=%s)",
                    act_phrase,
                    len(act_file_docs),
                    len(lexical_docs),
                    len(act_semantic_docs),
                )
                return _merge_unique_docs(
                    act_file_docs,
                    lexical_docs,
                    act_semantic_docs,
                    semantic_docs,
                    max_items=target_k,
                )

        return semantic_docs[:target_k]
    except Exception as exc:
        logger.exception("Retrieval failed for query='%s' (%s). Returning empty results.", query[:120], exc)
        return []
