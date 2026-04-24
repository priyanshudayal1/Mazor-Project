from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

from .config import settings


@dataclass
class DocumentRecord:
    id: str
    relative_path: str
    doc_type: str
    file_hash: str
    file_size: int
    mtime_ns: int
    status: str


class IngestionRegistry:
    def __init__(self, db_path: Path | None = None, audit_path: Path | None = None) -> None:
        self.db_path = db_path or settings.registry_db_path
        self.audit_path = audit_path or settings.audit_log_path
        self._audit_lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    relative_path TEXT NOT NULL UNIQUE,
                    doc_type TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    vector_namespace TEXT,
                    last_error TEXT,
                    discovered_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_runs (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    summary_json TEXT
                )
                """
            )

    def log_event(self, event_type: str, payload: dict) -> None:
        line = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event_type": event_type,
            "payload": payload,
        }
        with self._audit_lock:
            with self.audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=True) + "\n")

    def reset_all(self) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM ingestion_runs")
        # Truncate audit log to keep only events from the fresh run.
        self.audit_path.write_text("", encoding="utf-8")

    @staticmethod
    def compute_file_hash(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def get_by_path(self, relative_path: str) -> DocumentRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, relative_path, doc_type, file_hash, file_size, mtime_ns, status FROM documents WHERE relative_path = ?",
                (relative_path,),
            ).fetchone()
        if not row:
            return None
        return DocumentRecord(**dict(row))

    def hash_exists(self, file_hash: str) -> bool:
        with self._conn() as conn:
            row = conn.execute("SELECT 1 FROM documents WHERE file_hash = ? AND status = 'indexed' LIMIT 1", (file_hash,)).fetchone()
        return row is not None

    def upsert_discovered(self, relative_path: str, doc_type: str, file_hash: str, file_size: int, mtime_ns: int) -> tuple[str, str]:
        now = datetime.now(UTC).isoformat()
        existing = self.get_by_path(relative_path)
        if existing is None:
            doc_id = str(uuid.uuid4())
            status = "pending"
            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT INTO documents (
                        id, relative_path, doc_type, file_hash, file_size, mtime_ns, status, discovered_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (doc_id, relative_path, doc_type, file_hash, file_size, mtime_ns, status, now, now),
                )
            self.log_event("discovered", {"relative_path": relative_path, "status": status})
            return doc_id, status

        changed = existing.file_hash != file_hash or existing.file_size != file_size or existing.mtime_ns != mtime_ns
        if changed:
            status = "reindex_required"
            with self._conn() as conn:
                conn.execute(
                    """
                    UPDATE documents
                    SET file_hash = ?, file_size = ?, mtime_ns = ?, status = ?, updated_at = ?, last_error = NULL
                    WHERE id = ?
                    """,
                    (file_hash, file_size, mtime_ns, status, now, existing.id),
                )
            self.log_event("changed", {"relative_path": relative_path, "status": status})
            return existing.id, status

        return existing.id, existing.status

    def list_for_mode(self, mode: str) -> list[DocumentRecord]:
        if mode == "ingest-new":
            statuses = ("pending",)
        elif mode == "reingest-changed":
            statuses = ("reindex_required",)
        elif mode == "retry-failed":
            statuses = ("failed",)
        elif mode == "full-rebuild":
            statuses = ("pending", "reindex_required", "indexed", "failed")
        else:
            statuses = tuple()

        if not statuses:
            return []

        placeholders = ",".join(["?"] * len(statuses))
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT id, relative_path, doc_type, file_hash, file_size, mtime_ns, status FROM documents WHERE status IN ({placeholders})",
                statuses,
            ).fetchall()
        return [DocumentRecord(**dict(r)) for r in rows]

    def set_indexed(self, doc_id: str, chunk_count: int, namespace: str) -> None:
        now = datetime.now(UTC).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE documents SET status = 'indexed', chunk_count = ?, vector_namespace = ?, updated_at = ?, last_error = NULL WHERE id = ?",
                (chunk_count, namespace, now, doc_id),
            )

    def set_failed(self, doc_id: str, error_message: str) -> None:
        now = datetime.now(UTC).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE documents SET status = 'failed', last_error = ?, updated_at = ? WHERE id = ?",
                (error_message[:2000], now, doc_id),
            )

    def set_status(self, doc_id: str, status: str, last_error: str | None = None) -> None:
        now = datetime.now(UTC).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE documents SET status = ?, last_error = ?, updated_at = ? WHERE id = ?",
                (status, last_error, now, doc_id),
            )

    def summary(self) -> dict[str, int]:
        with self._conn() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS c FROM documents GROUP BY status").fetchall()
        out = {"discovered": 0, "pending": 0, "indexed": 0, "failed": 0}
        total = 0
        for row in rows:
            status = row["status"]
            count = int(row["c"])
            total += count
            if status in out:
                out[status] = count
        out["discovered"] = total
        return out

    def start_run(self, mode: str) -> str:
        run_id = str(uuid.uuid4())
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO ingestion_runs (id, mode, started_at) VALUES (?, ?, ?)",
                (run_id, mode, datetime.now(UTC).isoformat()),
            )
        return run_id

    def finish_run(self, run_id: str, summary: dict) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE ingestion_runs SET finished_at = ?, summary_json = ? WHERE id = ?",
                (datetime.now(UTC).isoformat(), json.dumps(summary, ensure_ascii=True), run_id),
            )

    def iter_pdf_paths(self) -> Iterable[tuple[str, Path, str]]:
        for base_dir, doc_type in ((settings.laws_dir, "bare_act"), (settings.judgements_dir, "judgement")):
            if not base_dir.exists():
                continue
            for path in base_dir.rglob("*.pdf"):
                try:
                    relative_path = str(path.relative_to(settings.project_root)).replace("\\", "/")
                except ValueError:
                    relative_path = path.as_posix()
                yield relative_path, path, doc_type
