from __future__ import annotations

import base64
import logging
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .chain import LEGAL_SYSTEM_PROMPT, finalize_chat_response, prepare_chat_context, run_chat, run_petition_draft
from .config import settings
from .embeddings import warm_embedding_model
from .ingestion import run_ingestion
from .llm import llm_service
from .memory import memory_store
from .registry import IngestionRegistry
from .schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRunRequest,
    IngestRunResponse,
    PetitionDraftRequest,
    PetitionDraftResponse,
    SessionHistoryResponse,
)
from .vector_store import vector_store
from .voice import voice_service

logging.basicConfig(
    level=getattr(logging, settings.app_log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _warm_models_on_startup() -> None:
    warm_embedding_model()


async def _safe_ws_send_json(websocket: WebSocket, payload: dict) -> bool:
    try:
        await websocket.send_json(payload)
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


async def _safe_ws_close(websocket: WebSocket, code: int = 1000) -> None:
    if websocket.client_state.name == "DISCONNECTED" or websocket.application_state.name == "DISCONNECTED":
        return
    try:
        await websocket.close(code=code)
    except (WebSocketDisconnect, RuntimeError):
        return


def _resolve_source_file_path(source_file: str) -> Path | None:
    candidate = source_file.strip()
    if not candidate:
        return None

    direct_paths = [
        settings.laws_dir / candidate,
        settings.judgements_dir / candidate,
    ]
    for path in direct_paths:
        if path.exists() and path.is_file():
            return path

    # Fallback lookup by filename under known data roots.
    filename = Path(candidate).name
    for root in (settings.laws_dir, settings.judgements_dir):
        try:
            for path in root.rglob(filename):
                if path.is_file():
                    return path
        except Exception:
            logger.exception("Failed to scan for source_file=%s under root=%s", source_file, root)

    return None


def _normalize_language_hint(language_hint: str | None) -> str | None:
    if not language_hint:
        return None
    normalized = language_hint.strip().lower()
    if normalized.startswith("hi") or "hindi" in normalized:
        return "hi"
    if normalized.startswith("en") or "english" in normalized:
        return "en"
    return None


def _attach_tts_to_response(response: ChatResponse, preferred_language_hint: str | None = None) -> ChatResponse:
    if not settings.voice_chat_enabled:
        response.audio_error = "Voice chat is disabled."
        return response

    if not voice_service.available:
        response.audio_error = "Voice provider is unavailable."
        return response

    try:
        explicit_hint = _normalize_language_hint(preferred_language_hint)
        inferred_hint = _infer_tts_language_hint(response.answer, response.language_detected)
        hint = explicit_hint or inferred_hint
        tts_text = response.answer
        used_hindi_translation = False

        # If user explicitly selected Hindi but answer text is still mostly non-Hindi,
        # translate only the spoken audio text to Hindi for consistent voice output.
        if explicit_hint == "hi" and inferred_hint != "hi":
            translated_for_tts = _translate_text_for_hindi_tts(response.answer)
            if translated_for_tts:
                tts_text = translated_for_tts
                used_hindi_translation = True

        logger.info(
            "TTS decision session_id=%s explicit_hint=%s inferred_hint=%s final_hint=%s lang_detected=%s translated_for_hindi=%s",
            response.session_id,
            explicit_hint,
            inferred_hint,
            hint,
            response.language_detected,
            used_hindi_translation,
        )

        audio_reply, output_mime = voice_service.synthesize_speech(
            tts_text,
            hint,
        )
        response.audio_base64 = base64.b64encode(audio_reply).decode("ascii")
        response.audio_mime_type = output_mime
        response.audio_error = None
    except Exception:
        logger.exception("TTS generation failed for session_id=%s", response.session_id)
        response.audio_error = "Answer generated, but audio synthesis failed."

    return response


def _infer_tts_language_hint(answer: str, fallback_language: str | None) -> str:
    devanagari_count = sum(1 for ch in answer if "\u0900" <= ch <= "\u097F")
    latin_count = sum(1 for ch in answer if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))

    # Prefer Hindi voice if answer visibly contains Hindi script.
    if devanagari_count >= max(3, int(latin_count * 0.2)):
        return "hi"
    if latin_count >= max(4, int(devanagari_count * 1.1)):
        return "en"

    normalized = (fallback_language or "").strip().lower()
    if normalized.startswith("hi"):
        return "hi"
    return "en"


def _translate_text_for_hindi_tts(text: str) -> str | None:
    if not text.strip():
        return None

    prompt = (
        "Translate the following legal information to natural, clear Hindi for speech output. "
        "Preserve all legal references (section numbers, Act names, dates, case identifiers). "
        "Return only Hindi text without markdown or extra notes.\n\n"
        f"Text:\n{text}\n\nHindi:"
    )

    translated = llm_service.invoke("Hindi TTS translation", prompt).strip()
    if not translated:
        logger.debug("Hindi TTS translation returned empty output.")
        return None
    if translated == text:
        logger.debug("Hindi TTS translation unchanged from source text.")
        return None
    if "I could not find sufficient information" in translated:
        logger.debug("Hindi TTS translation returned fallback sentinel text.")
        return None
    logger.debug("Hindi TTS translation generated successfully.")
    return translated


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    vector_status = "available" if vector_store.available else "unavailable"
    llm_status = "available" if llm_service.available else "unavailable"
    status = "ok" if vector_store.available and llm_service.available else "degraded"
    return HealthResponse(status=status, vector_store=vector_status, llm=llm_status, timestamp=datetime.now(UTC))


@app.get("/documents/open")
def open_document(source_file: str = Query(..., min_length=1)) -> FileResponse:
    path = _resolve_source_file_path(source_file)
    if path is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=path.name,
        content_disposition_type="inline",
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    try:
        response = run_chat(payload.query, payload.session_id, payload.doc_type_filter, payload.language_hint)
        return _attach_tts_to_response(response, payload.language_hint)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chat pipeline failed: {exc}") from exc


@app.post("/draft/petition", response_model=PetitionDraftResponse)
def draft_petition(payload: PetitionDraftRequest) -> PetitionDraftResponse:
    try:
        return run_petition_draft(
            payload.user_query,
            payload.session_id,
            payload.doc_type_filter,
            payload.language_hint,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Petition drafting pipeline failed: {exc}") from exc


@app.websocket("/chat/ws")
async def chat_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        payload_raw = await websocket.receive_json()
        payload = ChatRequest.model_validate(payload_raw)

        await websocket.send_json(
            {
                "type": "progress",
                "stage": "understanding",
                "label": "Understanding your legal query",
                "status": "active",
            }
        )

        rewritten_query, docs, context, language = prepare_chat_context(
            payload.query,
            payload.session_id,
            payload.doc_type_filter,
            payload.language_hint,
        )
        await websocket.send_json(
            {
                "type": "progress",
                "stage": "understanding",
                "label": "Understanding your legal query",
                "status": "done",
            }
        )
        await websocket.send_json(
            {
                "type": "progress",
                "stage": "retrieval",
                "label": f"Found {len(docs)} relevant legal sources",
                "status": "done",
            }
        )
        await websocket.send_json(
            {
                "type": "progress",
                "stage": "drafting",
                "label": "Drafting legal answer",
                "status": "active",
            }
        )
        await websocket.send_json(
            {
                "type": "start",
                "session_id": payload.session_id,
                "rewritten_query": rewritten_query,
            }
        )

        answer_parts: list[str] = []
        for chunk in llm_service.invoke_stream(LEGAL_SYSTEM_PROMPT.format(context=context), payload.query):
            answer_parts.append(chunk)
            await websocket.send_json({"type": "token", "delta": chunk})

        answer = "".join(answer_parts).strip()
        await websocket.send_json(
            {
                "type": "progress",
                "stage": "drafting",
                "label": "Drafting legal answer",
                "status": "done",
            }
        )
        response = finalize_chat_response(payload.query, payload.session_id, language, rewritten_query, docs, answer)
        await websocket.send_json(
            {
                "type": "progress",
                "stage": "voice",
                "label": "Generating voice response",
                "status": "active",
            }
        )
        response = _attach_tts_to_response(response, payload.language_hint)
        await websocket.send_json(
            {
                "type": "progress",
                "stage": "voice",
                "label": "Generating voice response",
                "status": "done",
            }
        )
        logger.info("LLM streaming response complete for session_id=%s", payload.session_id)

        await websocket.send_json({"type": "final", "response": response.model_dump()})
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected by client.")
    except Exception:
        logger.exception("WebSocket chat pipeline failed.")
        await _safe_ws_send_json(websocket, {"type": "error", "message": "Chat pipeline failed."})
    finally:
        await _safe_ws_close(websocket)


@app.websocket("/voice/ws")
async def voice_ws(websocket: WebSocket) -> None:
    if not settings.voice_chat_enabled:
        await websocket.accept()
        await websocket.send_json({"type": "error", "message": "Voice chat is disabled."})
        await websocket.close(code=1008)
        return

    if not voice_service.available:
        await websocket.accept()
        await websocket.send_json({"type": "error", "message": "Voice provider is unavailable."})
        await websocket.close(code=1011)
        return

    await websocket.accept()

    session_id: str | None = None
    doc_type_filter: str | None = None
    language_hint: str | None = None
    mime_type = "audio/webm"
    audio_parts: list[bytes] = []
    received_audio_bytes = 0

    try:
        while True:
            event = await websocket.receive_json()
            event_type = event.get("type")

            if event_type == "voice_start":
                session_id = str(event.get("session_id") or "").strip()
                if not session_id:
                    await websocket.send_json({"type": "error", "message": "session_id is required in voice_start."})
                    await websocket.close(code=1008)
                    return
                doc_type_filter = event.get("doc_type_filter")
                language_hint = event.get("language_hint")
                audio_parts = []
                received_audio_bytes = 0
                await websocket.send_json(
                    {
                        "type": "progress",
                        "stage": "listening",
                        "label": "Listening to your voice",
                        "status": "active",
                    }
                )
                await websocket.send_json({"type": "ready", "session_id": session_id})
                continue

            if event_type == "audio_chunk":
                if session_id is None:
                    await websocket.send_json({"type": "error", "message": "Send voice_start before audio_chunk."})
                    continue

                chunk_base64 = str(event.get("chunk") or "")
                if not chunk_base64:
                    await websocket.send_json({"type": "error", "message": "audio_chunk event requires chunk."})
                    continue

                try:
                    chunk = base64.b64decode(chunk_base64, validate=True)
                except Exception:
                    await websocket.send_json({"type": "error", "message": "Invalid base64 audio chunk."})
                    continue

                if len(chunk) > settings.voice_max_chunk_bytes:
                    await websocket.send_json({"type": "error", "message": "Audio chunk exceeds size limit."})
                    continue

                received_audio_bytes += len(chunk)
                if received_audio_bytes > settings.voice_max_audio_bytes:
                    await websocket.send_json({"type": "error", "message": "Audio payload exceeds size limit."})
                    await websocket.close(code=1009)
                    return

                mime_type = str(event.get("mime_type") or mime_type)
                audio_parts.append(chunk)
                continue

            if event_type == "voice_end":
                if session_id is None:
                    await websocket.send_json({"type": "error", "message": "Send voice_start before voice_end."})
                    continue

                if not audio_parts:
                    await websocket.send_json({"type": "error", "message": "No audio received for this turn."})
                    continue

                audio_payload = b"".join(audio_parts)

                await websocket.send_json(
                    {
                        "type": "progress",
                        "stage": "listening",
                        "label": "Listening to your voice",
                        "status": "done",
                    }
                )
                await websocket.send_json(
                    {
                        "type": "progress",
                        "stage": "transcribing",
                        "label": "Transcribing voice input",
                        "status": "active",
                    }
                )

                transcript = voice_service.transcribe_audio(audio_payload, mime_type)
                if not transcript:
                    await websocket.send_json({"type": "error", "message": "Could not transcribe audio."})
                    continue

                await websocket.send_json(
                    {
                        "type": "progress",
                        "stage": "transcribing",
                        "label": "Transcribing voice input",
                        "status": "done",
                    }
                )

                await websocket.send_json({"type": "partial_transcript", "text": transcript, "final": True})

                rewritten_query, docs, context, language = prepare_chat_context(
                    transcript,
                    session_id,
                    doc_type_filter,
                    language_hint,
                )
                await websocket.send_json(
                    {
                        "type": "progress",
                        "stage": "retrieval",
                        "label": f"Found {len(docs)} relevant legal sources",
                        "status": "done",
                    }
                )
                await websocket.send_json(
                    {
                        "type": "progress",
                        "stage": "drafting",
                        "label": "Drafting legal answer",
                        "status": "active",
                    }
                )
                await websocket.send_json(
                    {
                        "type": "start",
                        "session_id": session_id,
                        "rewritten_query": rewritten_query,
                    }
                )

                answer_parts: list[str] = []
                for chunk in llm_service.invoke_stream(LEGAL_SYSTEM_PROMPT.format(context=context), transcript):
                    answer_parts.append(chunk)
                    await websocket.send_json({"type": "token", "delta": chunk})

                answer = "".join(answer_parts).strip()
                await websocket.send_json(
                    {
                        "type": "progress",
                        "stage": "drafting",
                        "label": "Drafting legal answer",
                        "status": "done",
                    }
                )
                response = finalize_chat_response(transcript, session_id, language, rewritten_query, docs, answer)
                await websocket.send_json({"type": "final", "response": response.model_dump()})

                try:
                    await websocket.send_json(
                        {
                            "type": "progress",
                            "stage": "voice",
                            "label": "Generating voice response",
                            "status": "active",
                        }
                    )
                    response = _attach_tts_to_response(response, language_hint)
                    if response.audio_base64 and response.audio_mime_type:
                        await websocket.send_json(
                            {
                                "type": "tts_audio",
                                "mime_type": response.audio_mime_type,
                                "audio_base64": response.audio_base64,
                            }
                        )
                    elif response.audio_error:
                        await websocket.send_json({"type": "error", "message": response.audio_error})
                    await websocket.send_json(
                        {
                            "type": "progress",
                            "stage": "voice",
                            "label": "Generating voice response",
                            "status": "done",
                        }
                    )
                except Exception:
                    logger.exception("TTS generation failed for session_id=%s", session_id)
                    await websocket.send_json({"type": "error", "message": "Answer generated, but audio synthesis failed."})

                audio_parts = []
                received_audio_bytes = 0
                continue

            await websocket.send_json({"type": "error", "message": "Unknown voice event type."})
    except WebSocketDisconnect:
        logger.info("Voice WebSocket disconnected by client.")
    except Exception:
        logger.exception("Voice WebSocket pipeline failed.")
        await _safe_ws_send_json(websocket, {"type": "error", "message": "Voice chat pipeline failed."})
    finally:
        await _safe_ws_close(websocket)


@app.post("/chat/reset")
def reset_chat(payload: dict) -> dict:
    session_id = payload.get("session_id")
    if not session_id:
        raise HTTPException(status_code=422, detail="session_id is required")
    memory_store.clear(session_id)
    return {"status": "ok", "session_id": session_id}


@app.get("/sessions/{session_id}/history", response_model=SessionHistoryResponse)
def session_history(session_id: str) -> SessionHistoryResponse:
    messages = memory_store.get_messages(session_id)
    return SessionHistoryResponse(session_id=session_id, messages=messages)


@app.get("/ingestion/summary")
def ingestion_summary() -> dict:
    registry = IngestionRegistry()
    return registry.summary()


@app.post("/ingestion/run", response_model=IngestRunResponse)
def ingestion_run(payload: IngestRunRequest) -> IngestRunResponse:
    try:
        result = run_ingestion(payload.mode, payload.force_rebuild)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return IngestRunResponse(
        run_id=result.run_id,
        mode=result.mode,
        started_at=result.started_at,
        finished_at=result.finished_at,
        summary=result.summary,
    )
