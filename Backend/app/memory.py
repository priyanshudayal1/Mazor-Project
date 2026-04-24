from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from .config import settings


@dataclass
class SessionState:
    messages: list[dict] = field(default_factory=list)
    last_seen: datetime = field(default_factory=lambda: datetime.now(UTC))


class SessionMemoryStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def _prune(self) -> None:
        ttl = timedelta(minutes=settings.session_memory_ttl_minutes)
        now = datetime.now(UTC)
        stale_keys = [k for k, v in self._sessions.items() if now - v.last_seen > ttl]
        for k in stale_keys:
            del self._sessions[k]

    def append(self, session_id: str, role: str, content: str) -> None:
        self._prune()
        state = self._sessions.setdefault(session_id, SessionState())
        state.messages.append({"role": role, "content": content, "created_at": datetime.now(UTC)})
        state.last_seen = datetime.now(UTC)

    def get_messages(self, session_id: str) -> list[dict]:
        self._prune()
        state = self._sessions.get(session_id)
        return list(state.messages) if state else []

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


memory_store = SessionMemoryStore()
