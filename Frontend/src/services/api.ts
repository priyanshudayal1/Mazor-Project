import axios from 'axios'
import type { ChatRequest, ChatResponse, PetitionDraftRequest, PetitionDraftResponse } from '../types/chat'
import { postChatWebSocket } from './websocket'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'
const PETITION_TIMEOUT_MS = Number(import.meta.env.VITE_PETITION_TIMEOUT_MS ?? 240000)

const client = axios.create({
  baseURL: API_BASE,
  timeout: 45000,
  headers: {
    'Content-Type': 'application/json',
  },
})

export async function postChat(payload: ChatRequest): Promise<ChatResponse> {
  const { data } = await client.post<ChatResponse>('/chat', payload)
  return data
}

export async function postChatStreamOrFallback(
  payload: ChatRequest,
  onToken: (delta: string) => void,
  onProgress?: (step: { stage: string; label: string; status: 'active' | 'done' }) => void,
): Promise<ChatResponse> {
  try {
    return await postChatWebSocket(payload, onToken, onProgress)
  } catch {
    return postChat(payload)
  }
}

export async function resetChat(sessionId: string): Promise<void> {
  await client.post('/chat/reset', { session_id: sessionId })
}

export async function postPetitionDraft(payload: PetitionDraftRequest): Promise<PetitionDraftResponse> {
  const { data } = await client.post<PetitionDraftResponse>('/draft/petition', payload, {
    timeout: PETITION_TIMEOUT_MS,
  })
  return data
}

export async function getHealth(): Promise<{ status: string; vector_store: string; llm: string }> {
  const { data } = await client.get('/health')
  return data
}
