import type { ChatResponse, DocTypeFilter, VoiceStreamEvent } from '../types/chat'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

interface VoiceRequestMeta {
  sessionId: string
  docTypeFilter: DocTypeFilter
  languageHint: string | null
}

interface VoiceTurnResult {
  transcript: string
  response: ChatResponse
  audioBase64?: string
  audioMimeType?: string
  audioError?: string | null
}

interface VoiceCallbacks {
  onTranscript: (text: string) => void
  onToken: (delta: string) => void
  onFinal?: (response: ChatResponse) => void
  onProgress?: (step: { stage: string; label: string; status: 'active' | 'done' }) => void
}

function getVoiceWebSocketUrl(): string {
  const url = new URL(API_BASE)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  url.pathname = '/voice/ws'
  return url.toString()
}

function toBase64(bytes: Uint8Array): string {
  let binary = ''
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i])
  }
  return btoa(binary)
}

async function blobToBase64(blob: Blob): Promise<string> {
  const arrayBuffer = await blob.arrayBuffer()
  const bytes = new Uint8Array(arrayBuffer)
  return toBase64(bytes)
}

export async function postVoiceTurn(
  meta: VoiceRequestMeta,
  audioBlob: Blob,
  callbacks: VoiceCallbacks,
): Promise<VoiceTurnResult> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(getVoiceWebSocketUrl())
    let settled = false
    let transcript = ''
    let response: ChatResponse | null = null
    let audioBase64: string | undefined
    let audioMimeType: string | undefined
    let audioError: string | null = null

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          type: 'voice_start',
          session_id: meta.sessionId,
          doc_type_filter: meta.docTypeFilter,
          language_hint: meta.languageHint,
        }),
      )
    }

    ws.onmessage = async (event) => {
      try {
        const parsed = JSON.parse(event.data as string) as VoiceStreamEvent

        if (parsed.type === 'ready') {
          const chunkBase64 = await blobToBase64(audioBlob)
          ws.send(
            JSON.stringify({
              type: 'audio_chunk',
              chunk: chunkBase64,
              mime_type: audioBlob.type || 'audio/webm',
            }),
          )
          ws.send(JSON.stringify({ type: 'voice_end' }))
          return
        }

        if (parsed.type === 'partial_transcript') {
          transcript = parsed.text
          callbacks.onTranscript(parsed.text)
          return
        }

        if (parsed.type === 'progress') {
          callbacks.onProgress?.({ stage: parsed.stage, label: parsed.label, status: parsed.status })
          return
        }

        if (parsed.type === 'token') {
          callbacks.onToken(parsed.delta)
          return
        }

        if (parsed.type === 'final') {
          response = parsed.response
          callbacks.onFinal?.(parsed.response)
          if (audioBase64) {
            settled = true
            ws.close()
            resolve({ transcript, response, audioBase64, audioMimeType, audioError })
          }
          return
        }

        if (parsed.type === 'tts_audio') {
          audioBase64 = parsed.audio_base64
          audioMimeType = parsed.mime_type
          audioError = null
          if (response) {
            settled = true
            ws.close()
            resolve({ transcript, response, audioBase64, audioMimeType, audioError })
          }
          return
        }

        if (parsed.type === 'error') {
          if (response) {
            audioError = parsed.message || 'Audio generation failed'
            settled = true
            ws.close()
            resolve({ transcript, response, audioBase64, audioMimeType, audioError })
            return
          }
          settled = true
          ws.close()
          reject(new Error(parsed.message || 'Voice stream error'))
          return
        }
      } catch (error) {
        settled = true
        ws.close()
        reject(error)
      }
    }

    ws.onerror = () => {
      if (!settled) {
        settled = true
        reject(new Error('Voice WebSocket connection failed'))
      }
    }

    ws.onclose = () => {
      if (!settled) {
        if (response) {
          settled = true
          resolve({ transcript, response, audioBase64, audioMimeType, audioError })
          return
        }
        settled = true
        reject(new Error('Voice WebSocket closed before completion'))
      }
    }
  })
}
