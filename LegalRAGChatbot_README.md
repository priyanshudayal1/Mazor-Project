# Legal RAG Chatbot

Implementation-accurate technical README for your current codebase.

This document explains:
- Complete frontend and backend tech stack
- Runtime architecture and request/response lifecycle
- Text and voice flows
- Ingestion and indexing pipeline
- API contracts and environment variables
- How components connect in practice

## 1. Project Summary

This project is a multilingual legal assistant focused on Indian legal documents.
It supports:
- Retrieval-augmented responses from your local legal corpus (Laws + Judgements)
- Source citations with PDF open links
- Session-based conversational memory
- Text chat over HTTP and WebSocket streaming
- Voice features (speech-to-text and text-to-speech)

Current architecture uses:
- Frontend: React + TypeScript + Vite + Tailwind
- Backend: FastAPI + ChromaDB + Sentence Transformers + pluggable LLM provider (Bedrock or Gemini)

## 2. High-Level Architecture

```mermaid
flowchart LR
    U[User]
    FE[Frontend React App\nApp.tsx + Components]
    API[FastAPI Backend\nmain.py]
    RAG[RAG Chain\nchain.py + retriever.py]
    EMB[Embedding Model\nsentence-transformers]
    VS[Chroma Vector Store\nstorage/chroma]
    MEM[Session Memory Store\nmemory.py]
    DOCS[PDF Corpus\nData/Laws + Data/Judgements]
    INGEST[Ingestion Pipeline\ningestion.py + pdf_processing.py]
    LLM[LLM Service\nBedrock or Gemini]
    VOICE[Voice Service\nWhisper + edge-tts/pyttsx3]

    U --> FE
    FE -->|/chat, /chat/ws| API
    FE -->|/documents/open| API
    API --> RAG
    RAG --> MEM
    RAG --> EMB
    EMB --> VS
    RAG --> LLM

    DOCS --> INGEST
    INGEST --> EMB
    INGEST --> VS

    API --> VOICE
    FE <-->|audio base64 + playback| API
```

## 3. Tech Stack Details

## 3.1 Frontend Stack

| Layer | Technology | Purpose in your app |
|---|---|---|
| Build tool | Vite 8 | Dev server, bundling, env injection |
| UI library | React 19 | Component-based chat interface |
| Language | TypeScript 5.9 | Type-safe request/response models |
| Styling | Tailwind CSS 4 + custom CSS variables | Brand styling, responsive layout |
| Animation | Framer Motion | Sidebar transitions and motion interactions |
| Icons | React Icons | Chat, source, mic, action icons |
| Markdown rendering | react-markdown + remark-gfm | Render assistant answers with markdown |
| Networking | Axios | HTTP calls for /chat, /chat/reset, /health |
| Realtime transport | Native WebSocket | Token streaming and progress updates from /chat/ws |
| Browser speech input | Web Speech API | Mic capture and live transcription in browser |

Primary frontend modules:
- `src/App.tsx`: main chat orchestration, streaming lifecycle, source modal, mic UX
- `src/components/MessageBubble.tsx`: user/assistant rendering, markdown, audio playback controls
- `src/components/Sidebar.tsx`: filter and language controls, reset behavior
- `src/services/api.ts`: HTTP and websocket-first fallback behavior
- `src/services/websocket.ts`: /chat/ws event protocol handling
- `src/types/chat.ts`: shared frontend payload and stream event typing

## 3.2 Backend Stack

| Layer | Technology | Purpose in your app |
|---|---|---|
| Web framework | FastAPI | REST + WebSocket endpoints |
| Validation | Pydantic v2 + pydantic-settings | Request/response schema and env config |
| Vector database | ChromaDB (PersistentClient) | Local persistent vector index |
| Embeddings | sentence-transformers | Generate 768-d vectors for docs and queries |
| Default embedding model | joelito/legal-xlm-roberta-base | Multilingual legal-domain semantic retrieval |
| Chunking tokenization | tiktoken (cl100k_base) | Fixed token chunking with overlap |
| PDF parsing | PyMuPDF (fitz) | Extract page-wise text from PDFs |
| Language detection | langdetect + script heuristics | Hindi/English routing hints |
| LLM providers | AWS Bedrock and Gemini | Answer generation + query rewrite |
| Voice STT | faster-whisper | Audio transcription |
| Voice TTS | edge-tts (preferred), pyttsx3 fallback | Audio answer generation |
| Registry/Audit | SQLite + JSONL | Ingestion state, dedupe tracking, event audit logs |

Primary backend modules:
- `app/main.py`: endpoint layer, WebSocket orchestration, TTS attachment
- `app/chain.py`: rewrite, retrieval prep, language detection, answer finalization
- `app/retriever.py`: embedding query + metadata-filtered vector query
- `app/vector_store.py`: Chroma wrapper for upsert/query/collection recovery
- `app/ingestion.py`: multi-threaded ingestion pipeline and progress accounting
- `app/pdf_processing.py`: page extraction, chunking, metadata creation
- `app/llm.py`: provider abstraction with Bedrock/Gemini initialization + fallback
- `app/voice.py`: STT/TTS backends and voice selection logic
- `app/memory.py`: session memory with TTL pruning
- `app/registry.py`: SQLite registry and ingestion run tracking

## 4. End-to-End Runtime Flow

## 4.1 Text Chat Flow (WebSocket-first)

Your frontend uses WebSocket streaming first, then falls back to HTTP if needed.

```mermaid
sequenceDiagram
    participant User
    participant FE as Frontend (App.tsx)
    participant WS as /chat/ws
    participant Chain as chain.py
    participant Ret as retriever.py + Chroma
    participant LLM as llm.py

    User->>FE: Enter question
    FE->>WS: Open ws + send ChatRequest JSON
    WS->>FE: progress(understanding: active)
    WS->>Chain: prepare_chat_context(query, session, filter, hint)
    Chain->>Chain: rewrite_query(using recent memory)
    Chain->>Ret: retrieve(rewritten_query, doc_type_filter)
    Ret-->>Chain: top-k retrieved docs
    WS->>FE: progress(retrieval done)
    WS->>FE: progress(drafting active)
    WS->>LLM: invoke_stream(system_prompt(context), user_query)
    loop token stream
        LLM-->>WS: token delta
        WS-->>FE: token event
        FE-->>User: incremental rendering
    end
    WS->>Chain: finalize_chat_response(...)
    Chain->>Chain: normalize answer + enforce legal disclaimer + save memory + extract citations
    WS->>WS: attach optional TTS audio
    WS-->>FE: final response payload
    FE-->>User: final answer + sources + optional audio playback
```

Fallback behavior:
- `postChatStreamOrFallback` tries `/chat/ws`
- If socket fails, it posts to `/chat` and receives full answer in one response

## 4.2 Voice Flow

There are two voice paths in your codebase:
1. Active UI path in `App.tsx`: browser speech recognition captures voice and sends transcribed text as normal chat.
2. Backend full voice socket path in `voiceWebsocket.ts` + `/voice/ws`: sends audio chunks for backend transcription and optional returned TTS audio events.

```mermaid
flowchart TD
    A[User taps mic] --> B[Browser SpeechRecognition]
    B --> C[Interim + final transcript in UI]
    C --> D[Auto-send after silence]
    D --> E[/chat/ws text pipeline]
    E --> F[Backend answer + citations + optional audio_base64]

    G[Alternative: /voice/ws audio mode] --> H[voice_start + audio_chunk + voice_end]
    H --> I[faster-whisper transcription]
    I --> J[RAG + LLM answer]
    J --> K[edge-tts or pyttsx3 audio]
    K --> L[tts_audio event to client]
```

## 4.3 Response Composition Rules

In finalization (`chain.py`), backend ensures:
- Answer is normalized for markdown rendering (br/p cleanup)
- Legal disclaimer is always appended if missing
- User and assistant messages are persisted into session memory
- Citations are deduplicated and include source metadata and chunk preview

## 5. Ingestion and Indexing Flow

## 5.1 Discovery and Registry

`run_ingestion` uses a registry-driven incremental process:
- Scan PDFs under Laws and Judgements
- Compute SHA-256 hash for each file
- Upsert discovered records in SQLite registry
- Mark duplicate-hash files as skipped_duplicate
- Select documents for mode: ingest-new, reingest-changed, retry-failed, full-rebuild

## 5.2 Chunking and Embedding

Current behavior in `pdf_processing.py`:
- Extract text page-by-page using PyMuPDF
- Normalize whitespace and null characters
- Chunk using token windows (default 1024 tokens, 205 overlap)
- Metadata per chunk includes:
  - doc_type
  - source_file
  - page_start
  - chunk_index
  - language
  - act_name / section_hint for laws
  - case_number / court for judgements

## 5.3 Vector Storage

`vector_store.py`:
- Uses persistent Chroma collection with cosine space
- Upserts chunk metadata and document text
- Handles stale collection handles by recreating collection automatically
- Query converts metadata filters to Chroma where format and returns score-normalized results

```mermaid
sequenceDiagram
    participant CLI as scripts/ingest.py
    participant ING as ingestion.py
    participant REG as registry.py (SQLite)
    participant PDF as pdf_processing.py
    participant EMB as embeddings.py
    participant CH as Chroma

    CLI->>ING: run_ingestion(mode,...)
    ING->>REG: discover_documents + upsert_discovered
    ING->>EMB: warm embedding model
    loop for selected documents
        ING->>PDF: build_chunks(pdf, doc_type)
        PDF-->>ING: chunk list + metadata
        ING->>EMB: embed_texts(chunk texts)
        EMB-->>ING: vectors
        ING->>CH: upsert_chunks(chunks, vectors, file_hash)
        ING->>REG: set_indexed or set_failed
    end
    ING->>REG: finish_run(summary)
```

## 6. Backend API Reference

## 6.1 HTTP Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Service status (vector store + llm availability) |
| POST | /chat | Non-streaming chat response |
| POST | /chat/reset | Clear session memory |
| GET | /sessions/{session_id}/history | Retrieve session conversation |
| GET | /documents/open?source_file=... | Open cited PDF file |
| GET | /ingestion/summary | Current ingestion registry counts |
| POST | /ingestion/run | Trigger ingestion modes |

## 6.2 WebSocket Endpoints

| Path | Purpose |
|---|---|
| /chat/ws | Streaming text answer tokens + progress events |
| /voice/ws | Audio-in pipeline (transcription + answer + optional audio stream) |

## 6.3 Core Payloads

Chat request:
```json
{
  "query": "Explain IPC Section 302",
  "session_id": "a-uuid-or-any-id",
  "doc_type_filter": "bare_act",
  "language_hint": "en"
}
```

Chat response (shape):
```json
{
  "answer": "...",
  "citations": [
    {
      "act_name": "...",
      "section_hint": "...",
      "doc_type": "bare_act",
      "source_file": "...pdf",
      "page_start": 1,
      "case_number": null,
      "court": null,
      "chunk_preview": "..."
    }
  ],
  "language_detected": "en",
  "session_id": "...",
  "rewritten_query": "...",
  "audio_base64": null,
  "audio_mime_type": null,
  "audio_error": null
}
```

## 7. Environment Configuration

Backend reads env from `Backend/.env` through pydantic settings.

Commonly relevant variables:

General:
- APP_NAME
- APP_HOST
- APP_PORT
- APP_LOG_LEVEL

Data and storage:
- DATA_DIR
- CHROMA_PERSIST_DIR
- CHROMA_COLLECTION_NAME

Embeddings:
- EMBEDDING_MODEL_NAME
- HF_TOKEN
- HF_HOME

LLM:
- LLM_PROVIDER (bedrock or gemini)
- LLM_TEMPERATURE
- LLM_MAX_TOKENS

Bedrock:
- AWS_ACCESS_KEY_ID
- AWS_SECRET_ACCESS_KEY
- AWS_REGION
- BEDROCK_MODEL_ID

Gemini:
- GEMINI_API_KEY
- GEMINI_MODEL

Voice:
- VOICE_CHAT_ENABLED
- VOICE_STT_MODEL
- VOICE_TTS_PROVIDER
- VOICE_TTS_VOICE_NAME
- VOICE_TTS_VOICE_NAME_HI
- VOICE_TTS_RATE_PCT
- VOICE_TTS_PITCH_HZ
- VOICE_TTS_RATE
- VOICE_TTS_VOLUME

Retrieval and chunking:
- RETRIEVAL_K
- RETRIEVAL_FETCH_K
- MAX_CHUNK_TOKENS
- CHUNK_OVERLAP_TOKENS
- SESSION_MEMORY_TTL_MINUTES

Frontend env:
- VITE_API_BASE_URL (default http://localhost:8000)
- VITE_ENABLE_VOICE_CHAT (default true)

## 8. Run and Development Workflow

## 8.1 Backend

From backend folder:
```bash
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## 8.2 Frontend

From frontend folder:
```bash
npm install
npm run dev
```

## 8.3 Ingestion

From backend folder:
```bash
python scripts/ingest.py --mode ingest-new --workers 4
```

Useful ingestion modes:
- scan-only
- ingest-new
- reingest-changed
- retry-failed
- full-rebuild (requires --force-rebuild)

Example full rebuild:
```bash
python scripts/ingest.py --mode full-rebuild --force-rebuild --reset-first
```

## 9. Internal Data and State Model

Session state:
- In-memory dictionary keyed by session_id
- Stores ordered user/assistant turns with UTC timestamps
- Automatic TTL pruning based on SESSION_MEMORY_TTL_MINUTES

Ingestion state:
- SQLite document registry tracks status and hashes
- JSONL audit file captures ingestion events over time
- Chroma collection stores vectors + metadata + document text

Citations:
- Built from retrieved chunks
- Deduplicated by source/page/section/case signature
- Includes chunk preview for source inspection in UI modal

## 10. Practical Frontend-Backend Contract

User actions in frontend map to backend behavior as follows:
- Send text: `App.tsx` -> `postChatStreamOrFallback` -> `/chat/ws` then `/chat` fallback
- Change filter: sends `doc_type_filter` for metadata-constrained retrieval
- Change language: sends `language_hint` to bias response language
- View source: opens `/documents/open?source_file=...` in new tab
- Reset memory: calls `/chat/reset` and rotates local session_id
- Voice mic: browser transcribes speech -> same text chat pipeline

## 11. Reliability and Fallback Strategy

Current safeguards in code:
- LLM unavailable: returns safe fallback legal response template
- WebSocket stream failure: frontend falls back to HTTP `/chat`
- Voice provider unavailable: backend still returns text with audio_error set
- Chroma collection missing/stale: vector layer attempts collection recovery
- Ingestion duplicate protection: hash-based dedupe + registry state machine

## 12. Suggested Next Documentation Additions

If you want this README to become production-grade docs, next additions can be:
- Deployment guide (Docker, reverse proxy, SSL, CORS restrictions)
- Security hardening section (auth, rate limits, origin allow-list)
- Observability section (structured logs, tracing, metrics)
- Test strategy and CI pipeline

---

This README intentionally matches your current implementation rather than generic RAG templates, so new contributors can understand the real architecture quickly.
