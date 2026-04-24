from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.errors import NotFoundError

from .config import settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievedDoc:
    text: str
    score: float
    metadata: dict[str, Any]


class ChromaVectorStore:
    def __init__(self) -> None:
        self.available = True
        self.namespace = settings.chroma_collection_name
        self.client = None
        self.collection = None
        self._collection_lock = threading.Lock()
        try:
            settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
            self._refresh_collection()
        except Exception as exc:
            logger.exception("Chroma initialization failed: %s", exc)
            self.available = False

    def _refresh_collection(self) -> None:
        if self.client is None:
            self.collection = None
            return
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[dict], vectors: list[list[float]], document_hash: str) -> int:
        if not self.available or self.collection is None:
            return 0

        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []
        documents: list[str] = []
        embeddings: list[list[float]] = []

        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            vector_id = f"{document_hash}-{i}"
            ids.append(vector_id)
            metadatas.append(chunk)
            documents.append(str(chunk.get("text", "")))
            embeddings.append(vector)

        for i in range(0, len(ids), 100):
            payload = {
                "ids": ids[i : i + 100],
                "embeddings": embeddings[i : i + 100],
                "metadatas": metadatas[i : i + 100],
                "documents": documents[i : i + 100],
            }
            try:
                self.collection.upsert(**payload)
            except NotFoundError:
                # Collection handle can go stale after reset; recreate and retry once.
                logger.warning("Chroma collection not found during upsert. Recreating collection and retrying.")
                with self._collection_lock:
                    self._refresh_collection()
                if self.collection is None:
                    raise
                self.collection.upsert(**payload)
        return len(ids)

    def clear_namespace(self) -> None:
        if not self.available or self.client is None:
            return
        with self._collection_lock:
            try:
                self.client.delete_collection(name=settings.chroma_collection_name)
            except NotFoundError:
                pass
            self._refresh_collection()

    def query(
        self,
        query_vector: list[float],
        k: int,
        filter_dict: dict | None = None,
        where_document_contains: str | None = None,
    ) -> list[RetrievedDoc]:
        if not self.available or self.collection is None:
            return []

        where = filter_dict or None
        if where:
            converted_pairs: list[tuple[str, Any]] = []
            for key, value in where.items():
                if isinstance(value, dict) and "$eq" in value:
                    converted_pairs.append((key, value["$eq"]))
                else:
                    converted_pairs.append((key, value))

            if len(converted_pairs) == 1:
                only_key, only_value = converted_pairs[0]
                where = {only_key: only_value}
            else:
                where = {"$and": [{k: v} for k, v in converted_pairs]}

        def _run_query() -> dict[str, Any]:
            if self.collection is None:
                return {}
            where_document = None
            needle = (where_document_contains or "").strip()
            if needle:
                where_document = {"$contains": needle}
            return self.collection.query(
                query_embeddings=[query_vector],
                n_results=k,
                where=where,
                where_document=where_document,
                include=["metadatas", "distances", "documents"],
            )

        try:
            res = _run_query()
        except NotFoundError:
            # If reset deleted collection while app is running, recover transparently.
            logger.warning("Chroma collection missing during query. Recreating and returning empty results.")
            with self._collection_lock:
                self._refresh_collection()
            return []
        except Exception as exc:
            # Chroma can intermittently raise internal planner/id errors on stale state.
            logger.exception("Chroma query failed (%s). Refreshing collection and retrying once.", exc)
            with self._collection_lock:
                self._refresh_collection()
            try:
                res = _run_query()
            except Exception as retry_exc:
                logger.exception("Chroma query retry failed (%s). Returning empty retrieval set.", retry_exc)
                return []

        metadatas = (res.get("metadatas") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        documents = (res.get("documents") or [[]])[0]

        out: list[RetrievedDoc] = []
        for metadata, distance, document in zip(metadatas, distances, documents):
            md = dict(metadata or {})
            text = str(md.get("text") or document or "")
            # For cosine distance, smaller is better. Convert to a higher-is-better score.
            score = max(0.0, 1.0 - float(distance))
            out.append(RetrievedDoc(text=text, score=score, metadata=md))
        return out


vector_store = ChromaVectorStore()
