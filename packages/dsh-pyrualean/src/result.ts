import { createHash, randomUUID } from 'node:crypto'
import { closeSync, fsyncSync, openSync, renameSync, unlinkSync, writeSync } from 'node:fs'
import { StringDecoder } from 'node:string_decoder'
import { isRecord } from './type-guard.js'

const CHUNK_CHARS = 64 * 1024
export const MAX_RESULT_BYTES = 64 * 1024 * 1024
export const MAX_PAYLOAD_BYTES = 1024 * 1024

/** Preserve JSON.stringify's value normalization without constructing the whole document. */
function prepare(value: unknown, key: string): unknown {
  if (value !== null && (typeof value === 'object' || typeof value === 'bigint')) {
    const toJSON = (value as { toJSON?: unknown }).toJSON
    if (typeof toJSON === 'function') value = toJSON.call(value, key)
  }
  if (value instanceof Number || value instanceof String || value instanceof Boolean || value instanceof BigInt) return value.valueOf()
  return value
}

function omitted(value: unknown): boolean {
  return value === undefined || typeof value === 'function' || typeof value === 'symbol'
}

/** Visit JSON without ever allocating a document-sized string. */
function visitJSON(value: unknown, sink: (text: string) => void, pretty = true): void {
  let chunks: string[] = []
  let characters = 0
  const flush = (): void => {
    if (characters) sink(chunks.join(''))
    chunks = []
    characters = 0
  }
  const emit = (text: string): void => {
    chunks.push(text)
    characters += text.length
    if (characters >= CHUNK_CHARS) flush()
  }
  const indents = ['']
  const indent = (depth: number): string => indents[depth] ??= '  '.repeat(depth)
  const active = new Set<object>()
  const encode = (item: unknown, depth: number): void => {
    if (item === null || typeof item !== 'object') { emit(JSON.stringify(item)!); return }
    if (active.has(item)) throw new TypeError('Converting circular structure to JSON')
    active.add(item)
    try {
      if (Array.isArray(item)) {
        emit('[')
        const length = item.length
        for (let index = 0; index < length; index++) {
          if (index) emit(',')
          if (pretty) emit('\n' + indent(depth + 1))
          const child = prepare(item[index], String(index))
          encode(omitted(child) ? null : child, depth + 1)
        }
        if (length && pretty) emit('\n' + indent(depth))
        emit(']')
      } else {
        emit('{')
        let first = true
        for (const key of Object.keys(item)) {
          const child = prepare((item as Record<string, unknown>)[key], key)
          if (omitted(child)) continue
          if (!first) emit(',')
          first = false
          if (pretty) emit('\n' + indent(depth + 1))
          emit(JSON.stringify(key) + (pretty ? ': ' : ':'))
          encode(child, depth + 1)
        }
        if (!first && pretty) emit('\n' + indent(depth))
        emit('}')
      }
    } finally { active.delete(item) }
  }
  const prepared = prepare(value, '')
  if (omitted(prepared)) throw new TypeError('Result must be JSON serializable')
  encode(prepared, 0)
  flush()
}

interface PayloadSummary { omitted: true; sha256: string; bytes: number; preview: string }
interface PayloadInfo { summary: PayloadSummary; summaryBytes: number }

function payloadInfo(value: unknown, cache: Map<unknown, PayloadInfo>): PayloadInfo {
  const cached = cache.get(value)
  if (cached) return cached
  const hash = createHash('sha256')
  const decoder = new StringDecoder('utf8')
  let bytes = 0, previewBytes = 0, preview = ''
  visitJSON(value, text => {
    const chunk = Buffer.from(text, 'utf8')
    hash.update(chunk)
    bytes += chunk.length
    if (previewBytes < 256) {
      const prefix = chunk.subarray(0, 256 - previewBytes)
      preview += decoder.write(prefix)
      previewBytes += prefix.length
    }
  }, false)
  const summary: PayloadSummary = { omitted: true, sha256: hash.digest('hex'), bytes, preview }
  const info = { summary, summaryBytes: Buffer.byteLength(JSON.stringify(summary)) }
  cache.set(value, info)
  return info
}

// Only final evidence payloads are projected. Event envelopes, policy evidence,
// identity/timing fields and counters are never changed or removed.
const EVENT_METADATA = new Set([
  'id', 'type', 'kind', 'name', 'seq', 'time', 'timestamp', 'sessionId',
  'rootCallId', 'parentCallId', 'subCallId', 'callId', 'toolCallId',
  'counts', 'usage', 'tokenUsage', 'tokens', 'index', 'step', 'status', 'reason',
  'isError', 'elapsedMs', 'elapsed_ms', 'elapsed_s', 'durationMs',
])

function projectResult(value: unknown, threshold: number, cache: Map<unknown, PayloadInfo>): unknown {
  if (!isRecord(value) || !('run_result' in value || 'partial_notifications' in value)) return value
  const payload = (item: unknown): unknown => {
    if (omitted(item)) return item
    const { summary, summaryBytes } = payloadInfo(item, cache)
    return summary.bytes > threshold && summary.bytes > summaryBytes ? summary : item
  }
  const fields = (record: Record<string, unknown>): Record<string, unknown> => Object.fromEntries(
    Object.entries(record).map(([key, item]) => [key, EVENT_METADATA.has(key) ? item : payload(item)]),
  )
  const events = new Map<object, unknown>()
  const event = (item: unknown): unknown => {
    if (!isRecord(item) || !Object.hasOwn(item, 'data')) return item
    if (events.has(item)) return events.get(item)
    const projected = { ...item, data: isRecord(item.data) ? fields(item.data) : payload(item.data) }
    events.set(item, projected)
    return projected
  }
  const notification = (item: unknown): unknown => {
    if (!isRecord(item) || !isRecord(item.params)) return item
    return { ...item, params: item.method === 'session.event'
      ? { ...item.params, event: event(item.params.event) } : fields(item.params) }
  }
  const result = { ...value }
  if (isRecord(value.run_result)) {
    result.run_result = {
      ...value.run_result,
      ...Array.isArray(value.run_result.events) ? { events: value.run_result.events.map(event) } : {},
      ...Array.isArray(value.run_result.notifications) ? { notifications: value.run_result.notifications.map(notification) } : {},
      ...Object.hasOwn(value.run_result, 'finalResponse') ? { finalResponse: payload(value.run_result.finalResponse) } : {},
    }
  }
  if (Array.isArray(value.partial_notifications)) result.partial_notifications = value.partial_notifications.map(notification)
  return result
}

function boundedProjection(value: unknown): unknown {
  const cache = new Map<unknown, PayloadInfo>()
  const exceeded = Symbol('result byte limit')
  for (let threshold = MAX_PAYLOAD_BYTES; ; threshold = threshold < 4096 ? 0 : Math.floor(threshold / 4)) {
    const projected = projectResult(value, threshold, cache)
    let bytes = 1 // Final newline.
    try {
      visitJSON(projected, text => {
        bytes += Buffer.byteLength(text)
        if (bytes > MAX_RESULT_BYTES) throw exceeded
      })
      return projected
    } catch (error) {
      if (error !== exceeded) throw error
      if (threshold === 0) throw new RangeError('SDK result metadata exceeds 64 MiB after payload summaries')
    }
  }
}

/** Atomically write a complete envelope, with bounded, hash-bound payload evidence. */
export function writeResult(path: string, value: unknown): void {
  const projected = boundedProjection(value)
  const temporary = `${path}.${randomUUID()}.tmp`
  let descriptor: number | undefined
  let created = false, committed = false, total = 0
  try {
    descriptor = openSync(temporary, 'wx', 0o600)
    created = true
    const write = (text: string): void => {
      const bytes = Buffer.from(text, 'utf8')
      total += bytes.length
      if (total > MAX_RESULT_BYTES) throw new RangeError('SDK result exceeds 64 MiB')
      for (let offset = 0; offset < bytes.length;) {
        const count = writeSync(descriptor!, bytes, offset, bytes.length - offset)
        if (count === 0) throw new Error('Result write made no progress')
        offset += count
      }
    }
    visitJSON(projected, write)
    write('\n')
    fsyncSync(descriptor)
    closeSync(descriptor)
    descriptor = undefined
    renameSync(temporary, path)
    committed = true
  } finally {
    if (descriptor !== undefined) closeSync(descriptor)
    if (created && !committed) unlinkSync(temporary)
  }
}
