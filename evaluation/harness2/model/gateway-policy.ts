import { createHash, timingSafeEqual } from 'node:crypto'

export const MAX_REQUEST_BODY_BYTES = 128 * 1024 * 1024
export const MAX_RESPONSE_BODY_BYTES = 32 * 1024 * 1024
export const LEGACY_MAIN_SELECTOR = 'openai-codex/gpt-6-astra'
export const OPENAI_MAIN_SELECTOR = 'openai/gpt-6-astra'
export const SIWC_MAIN_SELECTOR = 'openai-siwc-sg/gpt-6-astra'
export const safeId = (value: string | null) => value && /^[\w.:/-]{1,200}$/.test(value) ? value : null

export class GatewayError extends Error {
  constructor(readonly status: number, readonly code: string) { super(code) }
}

export function gatewayError(error: unknown, requestId?: string) {
  const known = error instanceof GatewayError ? error : new GatewayError(502, 'upstream_unavailable')
  return Response.json({ error: { code: known.code, message: known.code, ...(requestId ? { request_id: requestId } : {}) } }, {
    status: known.status, headers: { 'cache-control': 'no-store', ...(requestId ? { 'x-request-id': requestId } : {}) },
  })
}

// Authenticate before inspecting bodies or choosing any upstream credentials.
export function guardRequest(request: Request, expectedAuthorization: Buffer): Response | undefined {
  if (request.headers.has('origin')) return gatewayError(new GatewayError(403, 'browser_access_denied'))
  const supplied = Buffer.from(request.headers.get('authorization') ?? '')
  if (supplied.length !== expectedAuthorization.length || !timingSafeEqual(supplied, expectedAuthorization)) {
    return gatewayError(new GatewayError(401, 'unauthorized'))
  }
  const path = new URL(request.url).pathname
  if ((request.method === 'GET' && path === '/v1/models') ||
      (request.method === 'POST' && (path === '/v1/chat/completions' || path === '/v1/decisions'))) return
  return gatewayError(new GatewayError(404, 'not_found'))
}

export async function readJsonBody(message: Request | Response, maxBytes = message instanceof Response ? MAX_RESPONSE_BODY_BYTES : MAX_REQUEST_BODY_BYTES): Promise<unknown> {
  const declared = Number(message.headers.get('content-length'))
  if (Number.isFinite(declared) && declared > maxBytes) throw new GatewayError(413, 'body_too_large')
  if (!message.body) throw new GatewayError(400, 'invalid_json')
  const reader = message.body.getReader()
  const decoder = new TextDecoder('utf-8', { fatal: true })
  let text = '', bytes = 0
  try {
    while (true) {
      const chunk = await reader.read()
      if (chunk.done) break
      bytes += chunk.value.byteLength
      if (bytes > maxBytes) throw new GatewayError(413, 'body_too_large')
      text += decoder.decode(chunk.value, { stream: true })
    }
    return JSON.parse(text + decoder.decode())
  } catch (error) {
    await reader.cancel().catch(() => {})
    throw error instanceof GatewayError ? error : new GatewayError(400, 'invalid_json')
  } finally { reader.releaseLock() }
}

export function attribution(headers: Headers): Record<string, string> {
  return Object.fromEntries([
    'x-pyrua-episode', 'x-pyrua-role', 'x-pyrua-request-id',
    'x-dsh-session-id', 'x-dsh-agent-id', 'x-dsh-request-id',
  ].flatMap(key => { const value = safeId(headers.get(key)); return value ? [[key, value]] : [] }))
}

export function sessionCacheKey(session: string) {
  return `s1-${createHash('sha256').update(session).digest('hex')}`
}

/**
 * DSH projects `developer/message` into chat-completions `{ role: "system" }` messages.
 * Leading system messages stay `system` (forming the immutable system prompt / `instructions`),
 * while any non-leading `system` message (appearing after a non-system message) is normalized
 * to `developer` so downstream Responses/Codex adapters keep it in place at the conversation
 * tail instead of hoisting it into `instructions` and invalidating the KV-cache prefix.
 */
export function normalizeTailDeveloperMessages(messages: unknown): void {
  if (!Array.isArray(messages)) return
  let seenNonSystem = false
  for (const message of messages) {
    if (!message || typeof message !== 'object' || Array.isArray(message)) continue
    const record = message as { role?: unknown }
    if (record.role === 'system') {
      if (seenNonSystem) record.role = 'developer'
    } else {
      seenNonSystem = true
    }
  }
}

export function gatewayOptions(args: string[], environment: Record<string, string | undefined>) {
  let directory: string | undefined
  let authProvider = environment.PYRUA_DECISIONS_AUTH_PROVIDER
  let authOrigin = environment.PYRUA_DECISIONS_AUTH_ORIGIN
  let mainModel = LEGACY_MAIN_SELECTOR
  let probe = false, allowChatOnly = false, codeEvolutionLow = false
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]
    if (arg === '--probe-decisions') probe = true
    else if (arg === '--allow-chat-only') allowChatOnly = true
    else if (arg === '--code-evolution-low') codeEvolutionLow = true
    else if (arg === '--main-model' || arg === '--decisions-auth-provider' || arg === '--decisions-auth-origin') {
      const value = args[++index]
      if (!value || value.startsWith('--')) throw new GatewayError(400, 'invalid_gateway_option')
      if (arg === '--main-model') mainModel = value
      else if (arg === '--decisions-auth-provider') authProvider = value
      else authOrigin = value
    } else if (arg.startsWith('-') || directory !== undefined) throw new GatewayError(400, 'invalid_gateway_option')
    else directory = arg
  }
  if (mainModel !== LEGACY_MAIN_SELECTOR && mainModel !== OPENAI_MAIN_SELECTOR && mainModel !== SIWC_MAIN_SELECTOR) {
    throw new GatewayError(400, 'invalid_main_model')
  }
  if (codeEvolutionLow && mainModel !== SIWC_MAIN_SELECTOR) throw new GatewayError(400, 'code_evolution_low_requires_siwc')
  if (authProvider !== undefined && !/^[a-zA-Z0-9][\w.-]{0,127}$/.test(authProvider)) throw new GatewayError(400, 'invalid_auth_provider')
  if (authOrigin !== undefined && (!authProvider || authOrigin !== 'https://api.openai.com')) throw new GatewayError(400, 'invalid_auth_origin')
  return { directory, mainModel, authProvider, authOrigin, probe, allowChatOnly, codeEvolutionLow }
}

// Native chat errors can include upstream response bodies. Preserve successful
// frames and real deltas, but replace error envelopes before they reach DSH.
export function cleanChatErrors(onErrorCode?: (code: unknown) => void) {
  let pending = ''
  let errorEvent = false
  const cleanError = 'data: {"error":{"code":"upstream_error","message":"Upstream request failed"}}\n'
  const decoder = new TextDecoder(), encoder = new TextEncoder()
  function line(raw: string, output: TransformStreamDefaultController<Uint8Array>) {
    if (raw.startsWith('event:')) errorEvent = raw.slice(6).trim() === 'error'
    if (raw.startsWith('data:') && raw.slice(5).trim() !== '[DONE]') {
      try {
        const value = JSON.parse(raw.slice(5))
        if (errorEvent || value?.error != null) {
          onErrorCode?.(value?.error?.code ?? value?.code)
          raw = cleanError
        }
      } catch { onErrorCode?.(undefined); raw = cleanError }
    }
    if (!raw.trim()) errorEvent = false
    output.enqueue(encoder.encode(raw))
  }
  return new TransformStream<Uint8Array, Uint8Array>({
    transform(bytes, output) {
      pending += decoder.decode(bytes, { stream: true })
      let newline: number
      while ((newline = pending.indexOf('\n')) >= 0) {
        line(pending.slice(0, newline + 1), output)
        pending = pending.slice(newline + 1)
      }
    },
    flush(output) { pending += decoder.decode(); if (pending) line(pending, output) },
  })
}
