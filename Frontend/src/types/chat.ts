export type DocTypeFilter = 'bare_act' | 'judgement' | null

export interface Citation {
  act_name?: string | null
  section_hint?: string | null
  doc_type?: string | null
  source_file?: string | null
  page_start?: number | null
  case_number?: string | null
  court?: string | null
  chunk_preview?: string | null
}

export interface ChatRequest {
  query: string
  session_id: string
  doc_type_filter: 'bare_act' | 'judgement' | null
  language_hint: string | null
}

export interface ChatResponse {
  answer: string
  citations: Citation[]
  language_detected: string
  session_id: string
  rewritten_query: string
  audio_base64?: string | null
  audio_mime_type?: string | null
  audio_error?: string | null
}

export interface PetitionIntentExtraction {
  petition_type: string
  parties: string[]
  facts: string[]
  relief_sought: string[]
}

export interface PetitionSection {
  section_key: 'heading' | 'parties' | 'facts' | 'grounds' | 'prayer' | 'verification' | string
  title: string
  content: string
  citations: Citation[]
}

export interface PetitionDraftRequest {
  user_query: string
  session_id: string
  doc_type_filter: 'bare_act' | 'judgement' | null
  language_hint: string | null
}

export interface PetitionDraftResponse {
  intent: PetitionIntentExtraction
  sections: PetitionSection[]
  full_text: string
  citations: Citation[]
  language_detected: string
  session_id: string
  rewritten_query: string
  retrieval_query: string
}

export interface ProgressStep {
  stage: string
  label: string
  status: 'pending' | 'active' | 'done'
}

export type ChatStreamEvent =
  | { type: 'start'; session_id: string; rewritten_query: string }
  | { type: 'progress'; stage: string; label: string; status: 'active' | 'done' }
  | { type: 'token'; delta: string }
  | { type: 'final'; response: ChatResponse }
  | { type: 'error'; message: string }

export type VoiceStreamEvent =
  | { type: 'ready'; session_id: string }
  | { type: 'progress'; stage: string; label: string; status: 'active' | 'done' }
  | { type: 'partial_transcript'; text: string; final: boolean }
  | { type: 'start'; session_id: string; rewritten_query: string }
  | { type: 'token'; delta: string }
  | { type: 'final'; response: ChatResponse }
  | { type: 'tts_audio'; mime_type: string; audio_base64: string }
  | { type: 'error'; message: string }

export interface UIMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  createdAt: string
  isStreaming?: boolean
  thinkingSteps?: ProgressStep[]
  isGeneratingAudio?: boolean
  audioDataUrl?: string
  audioError?: string | null
  petitionDraft?: PetitionDraftResponse
}
