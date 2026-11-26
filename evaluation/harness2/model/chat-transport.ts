import { AsyncLocalStorage } from 'node:async_hooks'
import type { FetchImpl } from '@oh-my-pi/pi-utils'

// This policy applies only to the native chat router's generation transport.
// Auth discovery/refresh, catalog access and Decisions keep their own paths.
export const CHAT_TRANSPORT_POLICY = Object.freeze({
  schema: 'pyrualean-chat-transport-v1', protocol: 'sse', max_dispatches: 1,
  retry_policy: 'block_before_dispatch',
})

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
}

export interface ChatAttempt {
  retryBlocked: () => boolean
  blockRetry: () => never
  hasDispatched: () => boolean
  snapshot: () => ChatTransportReceipt
  dispatch: (implementation: FetchImpl, ...args: Parameters<FetchImpl>) => Promise<Response>
}

export function createChatAttempt(controller: AbortController): ChatAttempt {
  let dispatched = 0, blocked = 0
  let firstHttpStatus: number | null = null
  let firstOutcome: 'not_dispatched' | 'pending' | 'response' | 'transport_error' = 'not_dispatched'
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
    snapshot: () => ({ ...CHAT_TRANSPORT_POLICY, dispatched_attempts: dispatched, blocked_retries: blocked,
      automatic_retries: 0, first_attempt_outcome: firstOutcome, first_http_status: firstHttpStatus,
      // A 200 before replay does not disclose why the provider/SDK abandoned it.
      upstream_failure_cause: null }),
    async dispatch(implementation: FetchImpl, input: Parameters<FetchImpl>[0], init?: Parameters<FetchImpl>[1]) {
      if (dispatched) blockRetry()
      if (controller.signal.aborted) throw new Error('chat_request_aborted')
      dispatched++
      firstOutcome = 'pending'
      try {
        // Do not inspect, copy, log or rewrite provider bodies/headers/credentials.
        const response = await implementation(input, init)
        firstHttpStatus = response.status
        firstOutcome = 'response'
        return response
      } catch (error) {
        firstOutcome = 'transport_error'
        throw error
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
}) {
  let ended = false
  let onAbort: () => void
  const finish = (status: StreamEnd) => {
    if (ended) return
    ended = true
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
      if (options.signal.aborted) onAbort()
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
