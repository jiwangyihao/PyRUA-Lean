import { AsyncLocalStorage } from 'node:async_hooks'
import type { FetchImpl } from '@oh-my-pi/pi-utils'

// This policy applies only to the native chat router's generation transport.
// Auth discovery/refresh, catalog access and Decisions keep their own paths.
export const CHAT_TRANSPORT_POLICY = Object.freeze({
  schema: 'pyrualean-chat-transport-v1', protocol: 'sse', max_dispatches: 1,
  retry_policy: 'block_before_dispatch',
})

export interface BackoffEvent {
  attempt: number
  http_status: number
  retry_after_ms: number | null
  slept_ms: number
  started_at: string
  ended_at: string
}

export interface PreResponseBackoffOptions {
  /** Max automatic pre-response retries on transient HTTP 429/408/5xx or pre-headers stalls (0 = disabled). */
  maxRetries: number
  /** Max wait for a single retry (ms). Server hints exceeding this fail fast. */
  maxSingleDelayMs: number
  /** Max cumulative backoff wait across all retries for one request (ms). */
  maxTotalDelayMs: number
  /** Optional per-attempt ceiling (ms) waiting for initial HTTP response headers before retrying. */
  attemptHeadersTimeoutMs?: number
  /** Fallback base delay (ms) when no server Retry-After header is present. */
  baseDelayMs?: number
  /** Optional jitter (ms) added after delay/Retry-After to clear window boundaries. */
  jitterMs?: () => number
  /** Optional abortable sleep hook for deterministic tests. */
  sleep?: (ms: number, signal: AbortSignal) => Promise<void>
}

export const DEFAULT_MAIN_BACKOFF_POLICY: Readonly<Pick<PreResponseBackoffOptions, 'maxRetries' | 'maxSingleDelayMs' | 'maxTotalDelayMs' | 'attemptHeadersTimeoutMs' | 'baseDelayMs'>> = Object.freeze({
  maxRetries: 6,
  maxSingleDelayMs: 360_000,
  maxTotalDelayMs: 600_000,
  attemptHeadersTimeoutMs: 60_000,
  baseDelayMs: 5_000,
})

export const DEFAULT_PREWRITE_BACKOFF_POLICY: Readonly<Pick<PreResponseBackoffOptions, 'maxRetries' | 'maxSingleDelayMs' | 'maxTotalDelayMs' | 'attemptHeadersTimeoutMs' | 'baseDelayMs'>> = Object.freeze({
  maxRetries: 2,
  maxSingleDelayMs: 30_000,
  maxTotalDelayMs: 45_000,
  attemptHeadersTimeoutMs: 25_000,
  baseDelayMs: 3_000,
})

const TERMINAL_ERROR_BODY_RE = /credit_balance_exhausted|insufficient_quota|billing_hard_limit_reached|account_deactivated|invalid_api_key|authentication_error/i
const MAX_ERROR_PEEK_BYTES = 4096

function isRetryablePreResponseStatus(status: number): boolean {
  return status === 429 || status === 408 || status === 500 || status === 502 || status === 503 || status === 504
}

export function parseRetryAfterMs(headers: Headers, nowMs = Date.now()): number | undefined {
  const retryAfterMs = headers.get('retry-after-ms')
  if (retryAfterMs !== null) {
    const parsed = Number(retryAfterMs)
    if (Number.isFinite(parsed) && parsed >= 0) return Math.ceil(parsed)
  }
  const retryAfter = headers.get('retry-after')
  if (retryAfter !== null) {
    const seconds = Number(retryAfter)
    if (Number.isFinite(seconds)) return Math.max(0, Math.ceil(seconds * 1000))
    const dateMs = Date.parse(retryAfter)
    if (!Number.isNaN(dateMs)) return Math.max(0, Math.ceil(dateMs - nowMs))
  }
  const resetAfter = headers.get('x-ratelimit-reset-after')
  if (resetAfter !== null) {
    const seconds = Number(resetAfter)
    if (Number.isFinite(seconds) && seconds >= 0) return Math.ceil(seconds * 1000)
  }
  const resetMs = headers.get('x-ratelimit-reset-ms')
  if (resetMs !== null) {
    const value = Number(resetMs)
    if (Number.isFinite(value) && value > 0) {
      const targetMs = value > 1e12 ? value : value > 1e9 ? value * 1000 : undefined
      return targetMs === undefined ? Math.ceil(value) : Math.max(0, Math.ceil(targetMs - nowMs))
    }
  }
  const resetSec = headers.get('x-ratelimit-reset')
  if (resetSec !== null) {
    const value = Number(resetSec)
    if (Number.isFinite(value) && value > 0) {
      const targetMs = value > 1e9 ? value * 1000 : nowMs + value * 1000
      return Math.max(0, Math.ceil(targetMs - nowMs))
    }
  }
  return undefined
}

async function isTerminalErrorResponse(response: Response): Promise<boolean> {
  if (response.headers.get('x-should-retry')?.trim().toLowerCase() === 'false') return true
  if (!response.body) return false
  try {
    const cloned = response.clone()
    const reader = cloned.body?.getReader()
    if (!reader) return false
    const decoder = new TextDecoder('utf-8', { fatal: false })
    let text = '', bytes = 0
    try {
      while (bytes < MAX_ERROR_PEEK_BYTES) {
        const chunk = await reader.read()
        if (chunk.done) break
        const slice = chunk.value.byteLength + bytes > MAX_ERROR_PEEK_BYTES
          ? chunk.value.subarray(0, MAX_ERROR_PEEK_BYTES - bytes)
          : chunk.value
        bytes += slice.byteLength
        text += decoder.decode(slice, { stream: true })
      }
      text += decoder.decode()
    } finally {
      await reader.cancel().catch(() => {})
      reader.releaseLock()
    }
    return TERMINAL_ERROR_BODY_RE.test(text)
  } catch {
    return false
  }
}

function defaultAbortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.reject(new Error('chat_request_aborted'))
  if (ms <= 0) return Promise.resolve()
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer)
      reject(new Error('chat_request_aborted'))
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

export interface ChatTransportReceipt {
  schema: string
  protocol: string
  max_dispatches: number
  retry_policy: string
  dispatched_attempts: number
  blocked_retries: number
  automatic_retries: number
  first_attempt_outcome: 'not_dispatched' | 'pending' | 'response' | 'transport_error'
  first_http_status: number | null
  upstream_failure_cause: null
  last_http_status?: number | null
  rate_limit_backoff_ms?: number
  backoff_events?: BackoffEvent[]
}

export interface ChatAttempt {
  retryBlocked: () => boolean
  blockRetry: () => never
  hasDispatched: () => boolean
  isBackingOff: () => boolean
  backoffMs: () => number
  snapshot: () => ChatTransportReceipt
  dispatch: (implementation: FetchImpl, ...args: Parameters<FetchImpl>) => Promise<Response>
}

export function createChatAttempt(controller: AbortController, backoff?: PreResponseBackoffOptions): ChatAttempt {
  const backoffEnabled = backoff !== undefined && backoff.maxRetries > 0
  let dispatched = 0, blocked = 0, automaticRetries = 0
  let firstHttpStatus: number | null = null
  let lastHttpStatus: number | null = null
  let firstOutcome: 'not_dispatched' | 'pending' | 'response' | 'transport_error' = 'not_dispatched'
  let backingOff = false
  let totalBackoffMs = 0
  const backoffEvents: BackoffEvent[] = []
  const blockRetry = (): never => {
    blocked++
    const error = new Error('chat_retry_blocked')
    controller.abort(error)
    throw error
  }
  return {
    retryBlocked: () => blocked > 0,
    blockRetry,
    hasDispatched: () => dispatched > 0,
    isBackingOff: () => backingOff,
    backoffMs: () => totalBackoffMs,
    snapshot: () => {
      const base: ChatTransportReceipt = {
        ...CHAT_TRANSPORT_POLICY,
        ...(backoffEnabled ? { max_dispatches: 1 + backoff.maxRetries, retry_policy: 'pre_response_backoff_only' } : {}),
        dispatched_attempts: dispatched,
        blocked_retries: blocked,
        automatic_retries: automaticRetries,
        first_attempt_outcome: firstOutcome,
        first_http_status: firstHttpStatus,
        // A 200 before replay does not disclose why the provider/SDK abandoned it.
        upstream_failure_cause: null,
      }
      if (backoffEnabled) {
        base.last_http_status = lastHttpStatus
        base.rate_limit_backoff_ms = totalBackoffMs
        base.backoff_events = backoffEvents.map(event => ({ ...event }))
      }
      return base
    },
    async dispatch(implementation: FetchImpl, input: Parameters<FetchImpl>[0], init?: Parameters<FetchImpl>[1]) {
      if (dispatched) blockRetry()
      if (controller.signal.aborted || init?.signal?.aborted) throw new Error('chat_request_aborted')
      const sleepSignal = init?.signal ? AbortSignal.any([controller.signal, init.signal]) : controller.signal
      const sleepImpl = backoff?.sleep ?? defaultAbortableSleep
      const jitterImpl = backoff?.jitterMs ?? (() => 1000 + Math.floor(Math.random() * 2000))
      const baseDelayMs = backoff?.baseDelayMs ?? 5_000
      const headersTimeoutMs = backoff?.attemptHeadersTimeoutMs
      const bodyReplayable = !(input instanceof Request && input.body !== null)

      for (let retry = 0; ; retry++) {
        if (sleepSignal.aborted) throw new Error('chat_request_aborted')
        dispatched++
        if (retry === 0) firstOutcome = 'pending'
        let response: Response
        const attemptController = backoffEnabled && headersTimeoutMs && headersTimeoutMs > 0 ? new AbortController() : undefined
        const headersTimer = attemptController
          ? setTimeout(() => attemptController.abort(new Error('chat_headers_timeout')), headersTimeoutMs)
          : undefined
        const attemptInit = attemptController
          ? { ...(init ?? {}), signal: AbortSignal.any([sleepSignal, attemptController.signal]) }
          : init
        try {
          // Do not inspect, copy, log or rewrite provider bodies/headers/credentials.
          response = await implementation(input, attemptInit)
          if (headersTimer !== undefined) clearTimeout(headersTimer)
          if (firstHttpStatus === null) firstHttpStatus = response.status
          lastHttpStatus = response.status
          if (retry === 0) firstOutcome = 'response'
        } catch (error) {
          if (headersTimer !== undefined) clearTimeout(headersTimer)
          if (retry === 0) firstOutcome = 'transport_error'
          const canRetryTransport = backoffEnabled
            && !sleepSignal.aborted
            && retry < backoff.maxRetries
            && bodyReplayable
          if (!canRetryTransport) throw error
          const jitter = Math.max(0, Math.floor(jitterImpl()))
          const desiredMs = Math.min(backoff.maxSingleDelayMs, baseDelayMs * (2 ** retry) + jitter)
          if (totalBackoffMs + desiredMs > backoff.maxTotalDelayMs) throw error
          const sleepStart = Date.now()
          backingOff = true
          try {
            await sleepImpl(desiredMs, sleepSignal)
          } finally {
            backingOff = false
            const sleepEnd = Date.now()
            const sleptMs = Math.max(0, sleepEnd - sleepStart)
            totalBackoffMs += sleptMs
            backoffEvents.push({
              attempt: retry + 1,
              http_status: 0,
              retry_after_ms: null,
              slept_ms: sleptMs,
              started_at: new Date(sleepStart).toISOString(),
              ended_at: new Date(sleepEnd).toISOString(),
            })
          }
          automaticRetries++
          continue
        }

        if (!backoffEnabled || response.ok || retry >= backoff.maxRetries || !bodyReplayable || !isRetryablePreResponseStatus(response.status)) {
          return response
        }

        if (await isTerminalErrorResponse(response)) {
          return response
        }

        const hintMs = parseRetryAfterMs(response.headers)
        if (hintMs !== undefined && hintMs > backoff.maxSingleDelayMs) {
          return response
        }

        const jitter = Math.max(0, Math.floor(jitterImpl()))
        const desiredMs = hintMs !== undefined
          ? Math.min(backoff.maxSingleDelayMs, Math.max(0, hintMs) + jitter)
          : Math.min(backoff.maxSingleDelayMs, baseDelayMs * (2 ** retry) + jitter)

        if (totalBackoffMs + desiredMs > backoff.maxTotalDelayMs) {
          return response
        }

        await response.body?.cancel().catch(() => {})
        const sleepStart = Date.now()
        backingOff = true
        try {
          await sleepImpl(desiredMs, sleepSignal)
        } finally {
          backingOff = false
          const sleepEnd = Date.now()
          const sleptMs = Math.max(0, sleepEnd - sleepStart)
          totalBackoffMs += sleptMs
          backoffEvents.push({
            attempt: retry + 1,
            http_status: response.status,
            retry_after_ms: hintMs ?? null,
            slept_ms: sleptMs,
            started_at: new Date(sleepStart).toISOString(),
            ended_at: new Date(sleepEnd).toISOString(),
          })
        }
        automaticRetries++
      }
    },
  }
}

export function createChatTransport(implementation: FetchImpl = fetch) {
  const scope = new AsyncLocalStorage<ChatAttempt>()
  return {
    run: <T>(attempt: ChatAttempt, operation: () => T): T => scope.run(attempt, operation),
    fetch: ((input, init?) => {
      const attempt = scope.getStore()
      if (!attempt) throw new Error('chat_transport_scope_missing')
      return attempt.dispatch(implementation, input, init)
    }) satisfies FetchImpl,
  }
}

type StreamEnd = 'end' | 'retry-blocked' | 'aborted' | 'stream-error' | 'cancelled'

const encoder = new TextEncoder()
const keepaliveFrame = encoder.encode(': keepalive\n\n')
const failureFrames = {
  'retry-blocked': encoder.encode('data: {"error":{"code":"chat_retry_blocked","message":"Upstream replay blocked; this call failed"}}\n\n'),
  aborted: encoder.encode('data: {"error":{"code":"chat_request_aborted","message":"Chat request aborted"}}\n\n'),
  'stream-error': encoder.encode('data: {"error":{"code":"chat_stream_interrupted","message":"Chat stream interrupted"}}\n\n'),
}

// A native encoder may stop yielding without closing after its signal aborts.
// Terminate downstream ourselves; never await a retry tail or synthesize DONE.
export function chatResponseStream(reader: ReadableStreamDefaultReader<Uint8Array>, options: {
  signal: AbortSignal
  attempt: ChatAttempt
  onEnd: (status: StreamEnd) => void
  onChunk: () => void
  onCancel: () => void
  keepaliveIntervalMs?: number
}) {
  let ended = false
  let onAbort: () => void
  let keepaliveTimer: ReturnType<typeof setInterval> | undefined
  const finish = (status: StreamEnd) => {
    if (ended) return
    ended = true
    if (keepaliveTimer !== undefined) {
      clearInterval(keepaliveTimer)
      keepaliveTimer = undefined
    }
    options.signal.removeEventListener('abort', onAbort)
    options.onEnd(status)
  }
  const fail = (output: ReadableStreamDefaultController<Uint8Array>, status: keyof typeof failureFrames) => {
    finish(status)
    // A served response must signal failure in-band: erroring its body can
    // reject Bun's HTTP writer after the request handler has already returned.
    output.enqueue(failureFrames[status])
    output.close()
  }
  return new ReadableStream<Uint8Array>({
    start(output) {
      onAbort = () => {
        if (ended) return
        fail(output, options.attempt.retryBlocked() ? 'retry-blocked' : 'aborted')
        void reader.cancel().catch(() => {})
      }
      options.signal.addEventListener('abort', onAbort, { once: true })
      if (options.signal.aborted) { onAbort(); return }
      if (options.keepaliveIntervalMs && options.keepaliveIntervalMs > 0) {
        keepaliveTimer = setInterval(() => {
          if (ended || !options.attempt.isBackingOff()) return
          try { output.enqueue(keepaliveFrame) } catch {}
        }, options.keepaliveIntervalMs)
      }
    },
    async pull(output) {
      if (ended) return
      try {
        const next = await reader.read()
        if (ended) return
        if (next.done) { finish('end'); output.close(); return }
        options.onChunk()
        output.enqueue(next.value)
      } catch {
        if (ended) return
        fail(output, 'stream-error')
        options.onCancel()
      }
    },
    async cancel() {
      if (ended) return
      finish('cancelled')
      options.onCancel()
      await reader.cancel().catch(() => {})
    },
  })
}
