# Lawgic AI: Retrieval-Augmented Legal Assistant and Petition Drafting System

## 1. Abstract
Lawgic AI is an AI-enabled legal information and drafting platform designed to support Indian legal research and structured petition preparation. The system integrates Retrieval-Augmented Generation (RAG) with a domain-focused embedding model and a local vector database to answer legal queries from a curated corpus of Bare Acts and Judgements. It also supports bilingual interaction (English and Hindi), source-grounded citations, and optional voice input/output.

From an Artificial Intelligence and Data Science perspective, the project demonstrates practical application of semantic search, multilingual query handling, LLM-assisted response generation, and context-aware document retrieval. Instead of relying on parametric memory of large models alone, the architecture grounds responses in indexed legal documents, improving factual alignment, explainability, and user trust. The platform further extends this capability to generate structured court-petition drafts using intent extraction and statute-focused retrieval.

## 2. Problem Statement
### 2.1 Real-World Problem
Legal information access for students, early practitioners, and common citizens is often difficult because:
- Legal texts are large, unstructured, and scattered across multiple sources.
- Traditional search systems are keyword-heavy and fail on semantic intent.
- Users need both statute-level information and judgement-level context.
- Drafting legal petitions requires structured, formal language and legal grounding.
- Multilingual users often ask questions in Hindi while source documents are largely English.

### 2.2 Motivation and Significance
The project addresses this gap by building a legal assistant that:
- Retrieves context from local legal corpora using semantic embeddings.
- Provides answer citations with document source and page metadata.
- Supports Hindi-English interaction with language-aware retrieval logic.
- Assists in generating structured petition drafts with court-ready sections.
- Offers voice interaction for accessibility.

The significance lies in combining AI retrieval, language intelligence, and legal-domain workflow design into a deployable engineering system rather than only a model demo.

## 3. Objectives
The key objectives of the system are:
- Build a production-style legal RAG pipeline for Indian law documents.
- Support question answering with source citations from Bare Acts and Judgements.
- Provide streaming responses through WebSocket for better UX.
- Maintain session-wise conversational continuity through memory.
- Implement petition drafting pipeline with structured legal sections.
- Enable multilingual experience (Hindi/English) with language-aware retrieval.
- Add voice-based interaction through speech-to-text and text-to-speech.
- Maintain ingestion registry and audit traceability for document indexing.

## 4. System Overview
Lawgic AI follows a client-server architecture with a React frontend and FastAPI backend.

### 4.1 High-Level Functionality
- User asks legal query in text or voice.
- Backend rewrites follow-up queries using session history.
- System retrieves top legal chunks from Chroma vector store.
- LLM generates answer strictly conditioned on retrieved context.
- Response is returned with citations and optional synthesized audio.
- For petition mode, system extracts intent and generates sectioned petition draft.

### 4.2 End-to-End Workflow
1. Documents are downloaded/stored in Data/Laws and Data/Judgements.
2. Ingestion pipeline extracts PDF text, chunks it, creates embeddings, and upserts to Chroma.
3. During chat, user request is validated and processed via /chat or /chat/ws.
4. Retrieval module fetches relevant chunk set (with optional doc type filter).
5. LLM module generates grounded answer or fallback message if context insufficient.
6. Citation module maps chunks to source metadata.
7. Frontend renders markdown answer, source cards, and optional PDF preview.

## 5. Technology Stack
### 5.1 Frontend
- React 19 + TypeScript 5.9: Strong component architecture and compile-time type safety.
- Vite 8: Fast dev server and build pipeline.
- Tailwind CSS 4 + custom CSS: Rapid styling and custom legal-theme interface.
- Axios + WebSocket: Hybrid transport for REST and streaming interactions.
- TipTap editor stack: Rich petition editing workspace after AI draft generation.
- react-markdown + remark-gfm: Structured markdown answer rendering.
- Framer Motion: Sidebar and UI transitions.

Why chosen:
- React + TypeScript gives maintainable stateful UI for complex chat and drafting flows.
- WebSocket streaming improves perceived speed and transparency.
- TipTap enables practical post-generation legal drafting refinement.

### 5.2 Backend
- FastAPI: Async-friendly APIs and WebSocket endpoints with schema validation.
- Pydantic v2 + pydantic-settings: Strong request models and environment config.
- Uvicorn: ASGI runtime for high-concurrency IO-bound services.

Why chosen:
- FastAPI naturally supports both REST and realtime channels needed by the system.
- Pydantic ensures clean request-response contracts for frontend integration.

### 5.3 Database and Storage
- ChromaDB (PersistentClient): Local vector store for semantic retrieval.
- SQLite (ingestion registry): Tracks document states, run metadata, and failures.
- JSONL audit logs: Immutable ingestion event trail.

Why chosen:
- Chroma is lightweight and suitable for local retrieval experiments and prototyping.
- SQLite + JSONL provide transparent, low-overhead operational observability.

### 5.4 AI/ML and NLP Stack
- sentence-transformers with joelito/legal-xlm-roberta-base embeddings.
- tiktoken for token-based chunking.
- langdetect + script heuristics for language routing.
- LLM abstraction for AWS Bedrock and Gemini providers.
- faster-whisper for STT, edge-tts/pyttsx3 for TTS.

Why chosen:
- Legal-XLM-R embeddings provide multilingual legal semantic representation.
- Provider abstraction keeps LLM layer replaceable without changing core APIs.
- Whisper and TTS stack enable accessibility and multimodal interaction.

## 6. System Architecture
### 6.1 Architectural Style
The implementation is a modular monolith with clear layered separation:
- Presentation layer: React UI components.
- API orchestration layer: FastAPI endpoints.
- Domain services: chain, retriever, voice, petition drafting logic.
- Data layer: Chroma vector store, SQLite registry, filesystem corpus.

### 6.2 Core Backend Components
- Backend/app/main.py: API surface, WebSocket lifecycle, endpoint routing.
- Backend/app/chain.py: Core orchestration for chat and petition flows.
- Backend/app/retriever.py: Hybrid retrieval boosting and parallel query strategy.
- Backend/app/vector_store.py: Chroma query/upsert wrapper and fault recovery.
- Backend/app/llm.py: Provider init, invoke, invoke_stream, fallback control.
- Backend/app/ingestion.py and Backend/app/pdf_processing.py: ETL pipeline.

### 6.3 Data Flow Between Components
User Query -> Frontend -> FastAPI -> Query Rewrite -> Retrieval -> Context Build -> LLM -> Response Normalization -> Citation Extraction -> Frontend Render.

Voice flow adds STT before query processing and TTS after answer generation.

## 7. Module-wise Implementation
### 7.1 Frontend Module
Key implementation points:
- App.tsx maintains global conversational state: messages, sessionId, language hint, mode, recording state.
- Chat mode and petition mode are explicitly separated at UI logic level.
- WebSocket-first strategy via postChatStreamOrFallback in services/api.ts with automatic HTTP fallback.
- Streaming token updates append content incrementally for assistant placeholder message.
- Source modal supports citation accordion and in-app PDF preview using /documents/open endpoint.
- Sidebar supports doc filters (all, bare_act, judgement), language preferences, and reset memory action.

State management approach:
- Local React state hooks are used rather than Redux, which is sufficient because state scope is page-local.
- Progressive thinking steps provide transparent stage-wise pipeline feedback.

Routing:
- Single-page interaction model with mode switching, no multi-route router used.

### 7.2 Backend Module
Main API endpoints:
- GET /health
- POST /chat
- POST /draft/petition
- POST /chat/reset
- GET /sessions/{session_id}/history
- GET /documents/open
- GET /ingestion/summary
- POST /ingestion/run
- WS /chat/ws
- WS /voice/ws

Business logic highlights:
- prepare_chat_context performs language detection, rewrite, retrieval, and context synthesis.
- finalize_chat_response appends legal disclaimer and stores interaction in session memory.
- run_petition_draft executes intent extraction, retrieval query construction, draft JSON parsing/repair, section normalization, and HTML composition.
- Robust fallback paths exist for invalid JSON or insufficient context.

### 7.3 Database and Schema Design
#### Vector Store (Chroma)
Each chunk stores:
- text
- doc_type
- source_file
- page_start
- chunk_index
- language
- act_name/section_hint or case_number/court

Querying:
- Cosine similarity search with optional metadata filters.
- Optional lexical contains matching for Act-specific boost.

#### Registry (SQLite)
documents table tracks:
- relative_path (unique), hash, size, mtime, status, chunk_count, last_error, timestamps.

ingestion_runs table tracks:
- run mode, start/end timestamps, summary JSON.

### 7.4 Authentication and Authorization
Current implementation status:
- No user authentication (JWT/session login) is implemented.
- CORS is currently open (allow_origins=*).

Implication:
- System is suitable for controlled/local deployment but requires auth hardening before public production exposure.

### 7.5 AI/ML Components
1. Embedding pipeline:
- SentenceTransformer model loads once (cached) and supports CPU/CUDA auto-selection.
- Text chunks and query strings are embedded into dense vectors.

2. Retrieval intelligence:
- Act phrase extraction from query (regex + token heuristics).
- File-level boost for strongly matched Bare Act filenames.
- Parallel retrieval branches merged with duplicate suppression.

3. Generation pipeline:
- System prompts enforce legal-only, context-grounded behavior.
- Recovery pass attempts answer regeneration if fallback occurs despite available documents.

4. Petition drafting pipeline:
- LLM extracts drafting intent as JSON.
- Retrieval query is expanded from petition type, facts, and reliefs.
- Draft sections normalized into fixed legal structure:
	heading, parties, facts, grounds, prayer, verification.

## 8. Algorithms and Techniques Used
### 8.1 Retrieval-Augmented Generation (RAG)
The system uses RAG to avoid hallucination-prone free-form answers:
- Retrieve top-k legal chunks.
- Build compact context window.
- Ask LLM to answer only from provided context.

### 8.2 Query Rewriting
Follow-up question rewriting uses recent session history so incomplete user questions can be transformed into standalone legal queries.

### 8.3 Language-Aware Retrieval
For Hindi queries:
- Original language query is retained for answer language.
- Translated English retrieval query is additionally executed.
- Results from both paths are merged to increase recall.

### 8.4 Chunking Strategy
- Token-based chunking with overlap preserves continuity across adjacent legal provisions.
- Default settings from config:
	max_chunk_tokens=1024, chunk_overlap_tokens=205.

### 8.5 Citation Deduplication
Citations are keyed and deduplicated by source_file/page_start/section_hint/case_number combination to avoid repetitive source listing.

## 9. API Design
### 9.1 Important Endpoints
- /chat (POST): Single-response chat.
- /chat/ws (WS): Token streaming chat with stage updates.
- /draft/petition (POST): Petition draft generation.
- /voice/ws (WS): Audio chunk ingest, transcription, response, and optional tts_audio.
- /documents/open (GET): Inline PDF rendering for cited source.

### 9.2 Request/Response Structure
Example chat request payload:
- query
- session_id
- doc_type_filter
- language_hint

Chat response includes:
- answer
- citations[] with source metadata and chunk preview
- language_detected
- rewritten_query
- optional audio_base64/audio_mime_type/audio_error

### 9.3 Integration Flow
- Frontend sends payload via WebSocket.
- Backend emits progress, token, and final events.
- Frontend renders partial tokens and replaces placeholder with finalized response.

## 10. Data Flow and Processing
### 10.1 Offline Data Processing (Ingestion)
1. Discover PDF files from Laws and Judgements directories.
2. Compute SHA-256 hash and update registry state.
3. Skip duplicates using indexed-hash check.
4. Extract page text and generate chunks.
5. Embed chunks via SentenceTransformer.
6. Upsert embeddings + metadata into Chroma.
7. Persist run summary and event logs.

### 10.2 Online Inference Processing (Chat)
1. Validate request schema.
2. Detect language and rewrite query.
3. Retrieve top legal chunks.
4. Build LLM context prompt with source descriptors.
5. Stream/generate final answer.
6. Normalize markdown and append legal disclaimer.
7. Extract citations and update session memory.
8. Optionally synthesize audio and return response.

### 10.3 Petition Draft Processing
1. Extract drafting intent (type, parties, facts, reliefs).
2. Construct retrieval-oriented petition query.
3. Retrieve legal support chunks.
4. Generate JSON sections using drafting prompt.
5. Repair/normalize malformed outputs if required.
6. Return editable HTML draft and citations.

## 11. Security Mechanisms
### 11.1 Implemented Mechanisms
- Input validation through Pydantic models with field constraints.
- Audio payload size limits for voice websocket (chunk and total byte caps).
- Source file resolver restricts file lookup to configured legal directories.
- Exception handling and safe websocket close helpers reduce crash propagation.

### 11.2 Security Gaps Identified
- No authentication and no role-based authorization.
- Open CORS policy is permissive.
- No explicit rate limiting for API abuse protection.
- No encryption-at-rest strategy defined for local stores.
- Data download scripts currently contain plaintext cloud credentials (high-risk practice).

### 11.3 Recommended Hardening
- Introduce JWT-based auth + refresh tokens.
- Restrict CORS origins by environment.
- Add API throttling and request quotas.
- Move credentials to environment secrets manager.
- Add audit trails for user actions in addition to ingestion events.

## 12. Deployment Architecture
### 12.1 Current Implementation Readiness
The codebase is structured for local and controlled server deployment:
- Backend: FastAPI service on configurable host/port.
- Frontend: Vite build/static hosting.
- Storage: Local filesystem + Chroma persistence + SQLite registry.

### 12.2 Production Deployment Pattern (Recommended)
- Frontend hosted on Vercel/Netlify or Nginx static host.
- Backend hosted on cloud VM/container service (AWS EC2, ECS, or equivalent).
- Reverse proxy with TLS termination (Nginx/Caddy).
- Persistent attached volume for Chroma and registry DB.
- Secrets via environment manager (not source-controlled).

### 12.3 CI/CD Status
- No CI/CD workflow files are present in repository at this stage.
- Deployment currently appears manual.

## 13. Performance Considerations
### 13.1 Existing Optimizations
- Embedding model warmup at startup reduces first-request latency.
- LRU-cached embedding model avoids repeated model load.
- Batch embedding and threaded ingestion improve indexing throughput.
- Retrieval uses parallel query branches for boosted recall.
- WebSocket token streaming improves responsiveness for long outputs.
- Session memory pruning by TTL controls in-memory growth.

### 13.2 Scalability Considerations
- Current architecture is suitable for single-node deployments.
- Horizontal scale requires externalizing memory store and possibly vector DB.
- High-concurrency voice workloads may require dedicated worker pool and async queue.

### 13.3 Potential Bottlenecks
- Large corpus retrieval latency on local vector storage.
- LLM provider latency or timeout variance.
- CPU-bound STT/TTS under concurrent voice sessions.

## 14. Challenges Faced and Solutions
### 14.1 Legal Retrieval Precision
Challenge:
- Generic semantic retrieval can miss Act-specific intent.

Solution:
- Added act phrase extraction, lexical boosting, and file-level matched Act prioritization in retriever module.

### 14.2 Multilingual Query Handling
Challenge:
- Hindi user queries against predominantly English source corpus.

Solution:
- Language detection plus translated retrieval query execution and merged result sets.

### 14.3 Unreliable LLM JSON for Petition Drafts
Challenge:
- LLM outputs may include malformed JSON, markdown fences, trailing commas.

Solution:
- Implemented fence stripping, JSON repair routines, partial section salvage, and deterministic fallback section generator.

### 14.4 Citation Reliability and Explainability
Challenge:
- Repeated or noisy references reduce usability.

Solution:
- Metadata-keyed citation deduplication and chunk preview generation for transparent evidence display.

### 14.5 User Experience During Long Operations
Challenge:
- Users perceive delay in retrieval and generation.

Solution:
- WebSocket progress stages and token streaming with frontend thinking-step UI.

## 15. Results and Outcomes
### 15.1 Functional Outcomes
The implemented system successfully provides:
- Context-grounded legal Q&A with source citations.
- Document type filtering (Bare Act/Judgement/all).
- Session memory and chat reset controls.
- Petition drafting with structured legal section output.
- Voice-enabled interaction with STT + TTS integration.
- Ingestion observability through summary API and audit logs.

### 15.2 Engineering Outcomes
- Demonstrates complete AI application lifecycle:
	data ingestion -> vector indexing -> retrieval -> LLM generation -> UI rendering.
- Maintains modular backend services that can be independently upgraded.
- Supports model/provider extensibility via LLM abstraction layer.

### 15.3 Measurable Metrics
This repository version does not include benchmark dashboards or formal quantitative evaluation scripts. Therefore, outcomes are currently validated by functional correctness and end-to-end behavior rather than standardized metrics like precision@k, latency percentiles, or BLEU/ROUGE.

## 16. Future Scope
Practical next enhancements include:
- Add authentication, role-based access, and secure session persistence.
- Introduce reranking (cross-encoder) for improved retrieval precision.
- Add legal citation formatter and paragraph-level source highlighting.
- Build evaluation harness for retrieval accuracy and answer faithfulness.
- Replace in-memory chat memory with Redis/PostgreSQL for multi-instance deployment.
- Add Docker and CI/CD workflows for reproducible deployment.
- Integrate OCR pipeline for scanned judgements and vernacular PDFs.
- Add user feedback loop to improve retrieval and prompt templates.
- Implement structured analytics for latency, token usage, and failure monitoring.

## 17. Conclusion
Lawgic AI is a comprehensive AI + Data Science major project that combines legal-domain document intelligence, multilingual NLP handling, and user-centric application engineering. The system is not a standalone language model wrapper; it is a complete RAG-driven legal platform with ingestion governance, retrieval optimization, citation grounding, and drafting assistance workflows.

From an academic and engineering perspective, the project demonstrates strong integration of AI methods with practical software architecture. It highlights the importance of grounded generation, robust fallback design, and explainability in high-stakes domains like law. With security hardening, deployment automation, and evaluation instrumentation, this system can evolve into a production-grade legal intelligence assistant.
