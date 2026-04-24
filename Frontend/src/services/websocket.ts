import type { ChatRequest, ChatResponse, ChatStreamEvent } from '../types/chat'

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

function getWebSocketUrl(): string {
  const url = new URL(API_BASE)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  url.pathname = '/chat/ws'
  return url.toString()
}

export function postChatWebSocket(
  payload: ChatRequest,
  onToken: (delta: string) => void,
  onProgress?: (step: { stage: string; label: string; status: 'active' | 'done' }) => void,
): Promise<ChatResponse> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(getWebSocketUrl())
    let settled = false

    ws.onopen = () => {
      ws.send(JSON.stringify(payload))
    }

    ws.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data as string) as ChatStreamEvent
        if (parsed.type === 'token') {
          onToken(parsed.delta)
          return
        }

        if (parsed.type === 'progress') {
          onProgress?.({ stage: parsed.stage, label: parsed.label, status: parsed.status })
          return
        }

        if (parsed.type === 'final') {
          settled = true
          ws.close()
          resolve(parsed.response)
          return
        }

        if (parsed.type === 'error') {
          settled = true
          ws.close()
          reject(new Error(parsed.message || 'WebSocket stream error'))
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
        reject(new Error('WebSocket connection failed'))
      }
    }

    ws.onclose = () => {
      if (!settled) {
        settled = true
        reject(new Error('WebSocket closed before completion'))
      }
    }
  })
}
