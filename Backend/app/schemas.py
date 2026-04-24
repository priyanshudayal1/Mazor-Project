from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


DocType = Literal["bare_act", "judgement"]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    doc_type_filter: DocType | None = None
    language_hint: str | None = None


class Citation(BaseModel):
    act_name: str | None = None
    section_hint: str | None = None
    doc_type: str | None = None
    source_file: str | None = None
    page_start: int | None = None
    case_number: str | None = None
    court: str | None = None
    chunk_preview: str | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    language_detected: str
    session_id: str
    rewritten_query: str
    audio_base64: str | None = None
    audio_mime_type: str | None = None
    audio_error: str | None = None


class PetitionDraftRequest(BaseModel):
    user_query: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    doc_type_filter: DocType | None = "bare_act"
    language_hint: str | None = None


class PetitionIntentExtraction(BaseModel):
    petition_type: str
    parties: list[str] = Field(default_factory=list)
    facts: list[str] = Field(default_factory=list)
    relief_sought: list[str] = Field(default_factory=list)


class PetitionSection(BaseModel):
    section_key: str
    title: str
    content: str
    citations: list[Citation] = Field(default_factory=list)


class PetitionDraftResponse(BaseModel):
    intent: PetitionIntentExtraction
    sections: list[PetitionSection]
    full_text: str
    citations: list[Citation]
    language_detected: str
    session_id: str
    rewritten_query: str
    retrieval_query: str


class ResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1)


class ApiMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: list[ApiMessage]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    vector_store: str
    llm: str
    timestamp: datetime


class IngestionSummary(BaseModel):
    discovered: int
    pending: int
    indexed: int
    failed: int


class IngestRunRequest(BaseModel):
    mode: Literal["scan-only", "ingest-new", "reingest-changed", "retry-failed", "full-rebuild"] = "ingest-new"
    force_rebuild: bool = False


class IngestRunResponse(BaseModel):
    run_id: str
    mode: str
    started_at: datetime
    finished_at: datetime
    summary: dict[str, Any]
