from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from .config import settings
from .embeddings import embed_texts, get_embedding_model
from .pdf_processing import build_chunks
from .registry import IngestionRegistry
from .vector_store import vector_store

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    run_id: str
    mode: str
    started_at: datetime
    finished_at: datetime
    summary: dict


def discover_documents(registry: IngestionRegistry) -> dict[str, int]:
    discovered = 0
    duplicates_skipped = 0

    logger.info("Discovery started: scanning PDFs and computing hashes...")

    for relative_path, full_path, doc_type in registry.iter_pdf_paths():
        file_hash = registry.compute_file_hash(full_path)
        stat = full_path.stat()
        doc_id, status = registry.upsert_discovered(relative_path, doc_type, file_hash, stat.st_size, stat.st_mtime_ns)
        discovered += 1

        if discovered % 25 == 0:
            logger.info(
                "Discovery progress: %s files scanned | Duplicate-skipped=%s",
                discovered,
                duplicates_skipped,
            )

        if status in ("pending", "reindex_required") and registry.hash_exists(file_hash):
            duplicates_skipped += 1
            registry.set_status(doc_id, "skipped_duplicate")
            registry.log_event("skip_duplicate", {"relative_path": relative_path, "file_hash": file_hash})

    logger.info(
        "Discovery finished: scanned=%s | duplicate-skipped=%s",
        discovered,
        duplicates_skipped,
    )
    return {"discovered": discovered, "duplicates_skipped": duplicates_skipped}


def run_ingestion(mode: str, force_rebuild: bool = False, reset_first: bool = False, max_workers: int = 4) -> RunResult:
    if mode == "full-rebuild" and not force_rebuild:
        raise ValueError("full-rebuild mode requires force_rebuild=True")
    if max_workers <= 0:
        raise ValueError("max_workers must be a positive integer")

    registry = IngestionRegistry()
    started_at = datetime.now(UTC)

    if reset_first:
        logger.warning(
            "Reset requested: clearing registry and local Chroma collection '%s'",
            settings.chroma_collection_name,
        )
        registry.reset_all()
        vector_store.clear_namespace()

    run_id = registry.start_run(mode)

    discover_info = discover_documents(registry)
    docs = [] if mode == "scan-only" else registry.list_for_mode(mode)

    processed = 0
    indexed = 0
    failed = 0
    counter_lock = threading.Lock()
    embed_lock = threading.Lock()
    total_docs = len(docs)

    logger.info("Warming up embedding model '%s'", settings.embedding_model_name)
    get_embedding_model()
    logger.info("Embedding model ready")

    def _process_doc(doc):
        logger.info("Worker started: %s", doc.relative_path)
        full_path = settings.project_root / doc.relative_path
        chunks = build_chunks(full_path, doc.doc_type)
        if not chunks:
            raise ValueError("No extractable text found")

        logger.info("Chunking complete: %s | chunks=%s", doc.relative_path, len(chunks))

        # SentenceTransformer can become unstable under heavy concurrent encode calls.
        with embed_lock:
            vectors = embed_texts([c["text"] for c in chunks])

        logger.info("Embedding complete: %s | vectors=%s", doc.relative_path, len(vectors))
        upsert_count = vector_store.upsert_chunks(chunks, vectors, doc.file_hash)
        logger.info("Upsert complete: %s | upserted=%s", doc.relative_path, upsert_count)
        return upsert_count

    logger.info("Starting ingestion with %s worker(s) over %s document(s)", max_workers, total_docs)

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ingest-worker") as executor:
        futures = {executor.submit(_process_doc, doc): doc for doc in docs}
        for future in as_completed(futures):
            doc = futures[future]
            with counter_lock:
                processed += 1
            try:
                upsert_count = future.result()
                registry.set_indexed(doc.id, upsert_count, settings.chroma_collection_name)
                registry.log_event("indexed", {"relative_path": doc.relative_path, "chunks": upsert_count})
                with counter_lock:
                    indexed += 1
                    ok = indexed
                    bad = failed
                    done = processed
                logger.info(
                    "Progress %s/%s | Indexed=%s | Failed=%s | File=%s",
                    done,
                    total_docs,
                    ok,
                    bad,
                    doc.relative_path,
                )
            except Exception as exc:
                registry.set_failed(doc.id, str(exc))
                registry.log_event("ingest_failed", {"relative_path": doc.relative_path, "error": str(exc)})
                with counter_lock:
                    failed += 1
                    ok = indexed
                    bad = failed
                    done = processed
                logger.error(
                    "Progress %s/%s | Indexed=%s | Failed=%s | File=%s | Error=%s",
                    done,
                    total_docs,
                    ok,
                    bad,
                    doc.relative_path,
                    str(exc),
                )

    summary = {
        **registry.summary(),
        "mode": mode,
        "processed": processed,
        "indexed_this_run": indexed,
        "failed_this_run": failed,
        **discover_info,
    }
    registry.finish_run(run_id, summary)
    finished_at = datetime.now(UTC)

    return RunResult(run_id=run_id, mode=mode, started_at=started_at, finished_at=finished_at, summary=summary)
