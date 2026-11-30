import type { Fiber } from '@deepseek-ai/cordis'
import { randomUUID } from 'node:crypto'
import { renameSync, writeFileSync } from 'node:fs'
import { isAbsolute, relative, sep } from 'node:path'
import { createConnection } from 'node:net'
import type { ProgramImage, RobotReady } from './protocol.js'
import { pngBytes } from './protocol.js'
import { bearerAuthorization } from './credentials.js'
import { isRecord } from './type-guard.js'

/** Atomic, owner-private control output, outside the model's working directory. */
export function writeControl(path: string, value: unknown): void {
  const temporary = `${path}.${randomUUID()}.tmp`
  writeFileSync(temporary, `${JSON.stringify(value, null, 2)}\n`, { flag: 'wx', mode: 0o600 })
  renameSync(temporary, path)
}

export function outsideWorkspace(workspace: string, path: string): void {
  const local = relative(workspace, path)
  if (!isAbsolute(path) || local === '' || (!isAbsolute(local) && local !== '..' && !local.startsWith(`..${sep}`))) {
    throw new Error('PyRUA-Lean control files must be absolute and outside the policy workspace')
  }
}

/** Cancellable deadline timer, capped at Node's timer range. */
export function armDeadline(deadline: number | (() => number), callback: () => void): () => void {
  let timer: NodeJS.Timeout | undefined
  const schedule = (): void => {
    const remaining = (typeof deadline === 'function' ? deadline() : deadline) - Date.now()
    if (remaining <= 0) { callback(); return }
    timer = setTimeout(schedule, Math.min(remaining, 2_147_483_647))
  }
  schedule()
  return () => { clearTimeout(timer) }
}

export interface PolicyClockState {
  schema: 'atomic-rate-limit-clock-v1'
  deadline_ms: number
  absolute_deadline_ms: number
  rate_limit_unresolved: boolean
}

function validPolicyClock(value: unknown): value is PolicyClockState {
  return isRecord(value) && value.schema === 'atomic-rate-limit-clock-v1'
    && typeof value.deadline_ms === 'number' && Number.isFinite(value.deadline_ms) && value.deadline_ms > 0
    && typeof value.absolute_deadline_ms === 'number' && Number.isFinite(value.absolute_deadline_ms) && value.absolute_deadline_ms > 0
    && typeof value.rate_limit_unresolved === 'boolean'
}

/** Invalid/missing clock evidence never extends the frozen ready deadline. */
export function parsePolicyClock(ready: RobotReady, value: unknown): PolicyClockState {
  const fallback: PolicyClockState = { schema: 'atomic-rate-limit-clock-v1',
    deadline_ms: ready.deadline_ms, absolute_deadline_ms: ready.absolute_deadline_ms, rate_limit_unresolved: false }
  if (!validPolicyClock(value)) return fallback
  return { schema: fallback.schema,
    deadline_ms: value.deadline_ms,
    absolute_deadline_ms: Math.min(ready.absolute_deadline_ms, value.absolute_deadline_ms),
    rate_limit_unresolved: value.rate_limit_unresolved }
}

export function policyDeadline(ready: RobotReady, value: unknown): number {
  const clock = parsePolicyClock(ready, value)
  return Math.min(clock.deadline_ms, clock.absolute_deadline_ms)
}

/** Shared launcher/plugin clock reader; no inferred pause or provider retry state. */
export class PolicyClock {
  state: PolicyClockState
  private pending: Promise<PolicyClockState> | undefined
  private readonly authorization: string
  constructor(readonly ready: RobotReady, capability: string, private readonly fetcher: typeof fetch = fetch) {
    this.authorization = bearerAuthorization(capability)
    this.state = parsePolicyClock(ready, null)
  }
  deadline(): number { return Math.min(this.state.deadline_ms, this.state.absolute_deadline_ms) }
  refresh(signal?: AbortSignal): Promise<PolicyClockState> {
    return this.pending ??= this.readClock(signal, false).finally(() => { this.pending = undefined })
  }
  /** A speculative dispatch cannot reuse an in-flight watcher read or frozen fallback. */
  async refreshFresh(signal: AbortSignal): Promise<PolicyClockState> {
    if (this.pending) await this.pending
    signal.throwIfAborted()
    return this.pending = this.readClock(signal, true).finally(() => { this.pending = undefined })
  }
  private async readClock(signal: AbortSignal | undefined, authoritative: boolean): Promise<PolicyClockState> {
    let value: unknown
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(new Error('Policy clock timeout')), 1000)
    try {
      const requestSignal = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal
      requestSignal.throwIfAborted()
      const response = await this.fetcher(this.ready.policy_clock_url, {
        headers: { Authorization: this.authorization }, redirect: 'error', signal: requestSignal,
      })
      if (response.ok) value = await response.json()
      if (authoritative && !validPolicyClock(value)) throw new Error('Authoritative policy clock unavailable')
      requestSignal.throwIfAborted()
    } catch {
      if (authoritative) throw new Error('Authoritative policy clock unavailable')
      // Ordinary watcher failures use frozen evidence, never the last extension.
      value = undefined
    } finally { clearTimeout(timer) }
    this.state = parsePolicyClock(this.ready, value)
    return this.state
  }
  watch(update: (clock: PolicyClockState) => void, expired: (reason: 'deadline' | 'rate_limit_unresolved') => void): () => void {
    const controller = new AbortController()
    let timer: NodeJS.Timeout | undefined
    const poll = async (): Promise<void> => {
      const state = await this.refresh(controller.signal)
      if (controller.signal.aborted) return
      update(state)
      if (state.rate_limit_unresolved || Date.now() >= this.deadline()) {
        expired(state.rate_limit_unresolved ? 'rate_limit_unresolved' : 'deadline')
        return
      }
      timer = setTimeout(() => { void poll() }, Math.min(250, this.deadline() - Date.now()))
    }
    void poll()
    return () => { controller.abort(); clearTimeout(timer) }
  }
}

interface HostClaim { ok: true; episode_id: string }
export interface InterruptAction extends HostClaim { interrupted: boolean }
export interface ProgramBegin extends HostClaim { program: number; executions_used: number; budget_exhausted: boolean }
export interface ProgramEnd extends HostClaim { program: number; counted: boolean; executions_used: number; images: ProgramImage[]; image_errors: string[] }
export interface SnapshotOptions {
  mode?: 'text' | 'vision'
  cameras?: readonly string[]
  resolution?: 'low' | 'medium' | 'high'
  format?: 'image/png' | 'image/jpeg' | 'image/webp'
  jpegQuality?: number
  maxImages?: number
  maxImageBytes?: number
  captureTimeoutMs?: number
}
export interface SnapshotIdentity { program: number; sequence: number }
export interface ObservationSnapshot extends HostClaim, SnapshotIdentity {
  terminal: boolean
  state?: unknown
  images: Array<{ name: string; mimeType: NonNullable<SnapshotOptions['format']>; data: string }>
  available_cameras: string[]
  configured_cameras: string[]
  note?: string
}
export interface HostControlOptions {
  signal?: AbortSignal
  timeoutMs?: number
  options?: SnapshotOptions
  program?: number
  sequence?: number
}
export interface HostResponses { claim: HostClaim; program_begin: ProgramBegin; program_end: ProgramEnd; observe_snapshot: ObservationSnapshot; interrupt_action: InterruptAction }
export type HostOperation = keyof HostResponses

const MAX_SNAPSHOT_IMAGES = 3
const MAX_SNAPSHOT_IMAGE_BYTES = 2 * 1024 * 1024
const MAX_SNAPSHOT_CAPTURE_TIMEOUT_MS = 10_000
const BASE64_IMAGE = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/
const actionSnapshots = new WeakMap<symbol, SnapshotIdentity>()
const completedPrograms = new WeakMap<RobotReady, number>()

/** A new open window invalidates final evidence until its own serial drain completes. */
export function forgetCompletedProgram(ready: RobotReady): void { completedPrograms.delete(ready) }

/** Final admission evidence belongs to the program whose physical drain completed. */
export function rememberCompletedProgram(ready: RobotReady, end: ProgramEnd): void {
  completedPrograms.set(ready, end.program)
}

export function completedProgram(ready: RobotReady): number | undefined {
  return completedPrograms.get(ready)
}

/** Preserve private action evidence when registered/injected tools unwrap their value. */
export function rememberActionSnapshot(exec: { token: symbol }, response: unknown): void {
  if (!isRecord(response)) return
  const identity = response.system1_snapshot
  if (isRecord(identity) && Number.isSafeInteger(identity.program) && (identity.program as number) >= 0
    && Number.isSafeInteger(identity.sequence) && (identity.sequence as number) > 0) {
    actionSnapshots.set(exec.token, { program: identity.program as number, sequence: identity.sequence as number })
  }
}

export function actionSnapshot(exec: { token: symbol }): SnapshotIdentity | undefined {
  return actionSnapshots.get(exec.token)
}

export function snapshotOptions(options: SnapshotOptions = {}): Required<Omit<SnapshotOptions, 'cameras'>> & Pick<SnapshotOptions, 'cameras'> {
  if (!options || typeof options !== 'object' || Array.isArray(options)) throw new Error('Invalid System 1 snapshot options')
  const result = {
    mode: options.mode === undefined ? 'vision' as const : options.mode,
    resolution: options.resolution === undefined ? 'low' as const : options.resolution,
    format: options.format === undefined ? 'image/jpeg' as const : options.format,
    jpegQuality: options.jpegQuality === undefined ? 75 : options.jpegQuality,
    maxImages: options.maxImages === undefined ? 2 : options.maxImages,
    maxImageBytes: options.maxImageBytes === undefined ? MAX_SNAPSHOT_IMAGE_BYTES : options.maxImageBytes,
    captureTimeoutMs: options.captureTimeoutMs === undefined ? 2000 : options.captureTimeoutMs,
    ...(options.cameras === undefined ? {} : { cameras: options.cameras }),
  }
  const integer = (value: number, min: number, max: number): boolean => Number.isSafeInteger(value) && value >= min && value <= max
  if (!['text', 'vision'].includes(result.mode) || !['low', 'medium', 'high'].includes(result.resolution)
    || !['image/png', 'image/jpeg', 'image/webp'].includes(result.format)
    || !integer(result.jpegQuality, 1, 100) || !integer(result.maxImages, 1, MAX_SNAPSHOT_IMAGES)
    || !integer(result.maxImageBytes, 1, MAX_SNAPSHOT_IMAGE_BYTES) || !integer(result.captureTimeoutMs, 1, MAX_SNAPSHOT_CAPTURE_TIMEOUT_MS)
    || (result.cameras !== undefined && (!Array.isArray(result.cameras) || !result.cameras.length
      || result.cameras.length > result.maxImages || new Set(result.cameras).size !== result.cameras.length
      || result.cameras.some(camera => typeof camera !== 'string' || !camera.trim() || camera.length > 256)))) {
    throw new Error('Invalid System 1 snapshot options')
  }
  return result
}

/** Check bounded JPEG framing without decoding or allocating a pixel buffer. */
function validJpegStructure(bytes: Buffer): boolean {
  if (bytes.length < 4 || bytes.readUInt16BE(0) !== 0xffd8) return false
  let offset = 2
  let components = 0
  let scanned = false
  while (offset < bytes.length) {
    if (bytes[offset++] !== 0xff) return false
    while (offset < bytes.length && bytes[offset] === 0xff) offset++
    if (offset >= bytes.length) return false
    const marker = bytes[offset++]!
    if (marker === 0xd9) return scanned && offset === bytes.length
    if (marker === 0x01) continue
    if (marker === 0x00 || marker === 0xd8 || marker >= 0xd0 && marker <= 0xd7 || offset + 2 > bytes.length) return false
    const length = bytes.readUInt16BE(offset)
    if (length < 2 || offset + length > bytes.length) return false
    if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
      if (components || length < 11) return false
      components = bytes[offset + 7]!
      if (components < 1 || components > 4 || length !== 8 + 3 * components
        || !bytes[offset + 2] || !bytes.readUInt16BE(offset + 3) || !bytes.readUInt16BE(offset + 5)) return false
    }
    if (marker === 0xda) {
      if (!components || length < 8) return false
      const scanComponents = bytes[offset + 2]!
      if (!scanComponents || scanComponents > components || length !== 6 + 2 * scanComponents) return false
      offset += length
      let hasEntropy = false
      while (offset < bytes.length) {
        if (bytes[offset] !== 0xff) { hasEntropy = true; offset++; continue }
        const next = bytes[offset + 1]
        if (next === 0x00) { hasEntropy = true; offset += 2; continue }
        if (next !== undefined && next >= 0xd0 && next <= 0xd7) { offset += 2; continue }
        break
      }
      if (!hasEntropy) return false
      scanned = true
      continue
    }
    offset += length
  }
  return false
}

/** Require an actual static VP8/VP8L frame, not just a RIFF or VP8X header. */
function validWebpStructure(bytes: Buffer): boolean {
  if (bytes.length < 20 || bytes.readUInt32LE(0) !== 0x46464952 || bytes.readUInt32LE(8) !== 0x50424557
    || bytes.readUInt32LE(4) + 8 !== bytes.length) return false
  let offset = 12
  let canvasWidth = 0
  let canvasHeight = 0
  let image = false
  let alpha = false
  while (offset + 8 <= bytes.length) {
    const chunk = bytes.readUInt32LE(offset)
    const length = bytes.readUInt32LE(offset + 4)
    const start = offset + 8
    const end = start + length
    if (end > bytes.length || length % 2 && (end >= bytes.length || bytes[end] !== 0)) return false
    let width = 0
    let height = 0
    if (chunk === 0x58385056) { // VP8X: extended canvas header.
      if (offset !== 12 || length !== 10 || bytes[start]! & 0xc3 || bytes.readUIntLE(start + 1, 3) !== 0) return false
      canvasWidth = bytes.readUIntLE(start + 4, 3) + 1
      canvasHeight = bytes.readUIntLE(start + 7, 3) + 1
    } else if (chunk === 0x4c385056) { // VP8L: five-byte frame header followed by compressed pixels.
      if (image || length <= 5 || bytes[start] !== 0x2f) return false
      const bits = bytes.readUInt32LE(start + 1)
      if (bits >>> 29) return false
      width = (bits & 0x3fff) + 1
      height = ((bits >>> 14) & 0x3fff) + 1
    } else if (chunk === 0x20385056) { // VP8: key-frame header and a nonempty first partition.
      if (image || length <= 10) return false
      const tag = bytes.readUIntLE(start, 3)
      const partition = tag >>> 5
      if (tag & 1 || (tag >>> 1 & 7) > 3 || !(tag & 0x10) || !partition || partition + 10 > length
        || bytes.readUIntLE(start + 3, 3) !== 0x2a019d) return false
      width = bytes.readUInt16LE(start + 6) & 0x3fff
      height = bytes.readUInt16LE(start + 8) & 0x3fff
      if (!width || !height) return false
    } else if (chunk === 0x48504c41) { // ALPH precedes its lossy color frame.
      if (!canvasWidth || image || alpha || length < 2) return false
      alpha = true
    } else if (chunk === 0x4d494e41 || chunk === 0x464d4e41) return false // No animated camera snapshots.
    if (width) {
      if (canvasWidth && (width !== canvasWidth || height !== canvasHeight)) return false
      image = true
    }
    offset = end + length % 2
  }
  return offset === bytes.length && image
}

function validateSnapshot(value: Record<string, unknown>, request: HostControlOptions): ObservationSnapshot {
  const limits = snapshotOptions(request.options)
  const fail = (reason: string): never => { throw new Error(`Invalid System 1 snapshot: ${reason}`) }
  if (typeof value.terminal !== 'boolean' || !Number.isSafeInteger(value.program) || (value.program as number) < 0
    || !Number.isSafeInteger(value.sequence) || (value.sequence as number) < 0) fail('missing action identity or terminal state')
  if (request.program !== undefined && (value.program !== request.program || value.sequence !== request.sequence)) fail('action identity mismatch')
  const cameras = (input: unknown, max: number): input is string[] => Array.isArray(input) && input.length <= max
    && input.every(camera => typeof camera === 'string' && camera.trim().length > 0 && camera.length <= 256)
    && new Set(input).size === input.length
  if (!cameras(value.available_cameras, limits.mode === 'text' ? 0 : 256)
    || !cameras(value.configured_cameras, limits.mode === 'text' ? 0 : limits.maxImages)) fail('invalid camera discovery')
  const available = value.available_cameras as string[]
  const configured = value.configured_cameras as string[]
  if (configured.some(camera => !available.includes(camera))) fail('configured camera is unavailable')
  if (limits.mode === 'vision' && limits.cameras && (configured.length !== limits.cameras.length || configured.some((camera, i) => camera !== limits.cameras![i]))) fail('camera negotiation mismatch')
  if (value.note !== undefined && (typeof value.note !== 'string' || value.note.length > 16_384)) fail('invalid diagnostic note')
  if (!Array.isArray(value.images) || value.images.length > (limits.mode === 'text' ? 0 : limits.maxImages)) fail('image count exceeds limit')
  let previousCamera = -1
  for (const image of value.images as unknown[]) {
    if (!isRecord(image) || typeof image.name !== 'string' || typeof image.data !== 'string'
      || image.mimeType !== limits.format || image.data.length > Math.ceil(limits.maxImageBytes / 3) * 4
      || !BASE64_IMAGE.test(image.data)) fail('invalid image encoding, format or size')
    const record = image as { name: string; data: string; mimeType: string }
    const cameraIndex = configured.indexOf(record.name)
    if (cameraIndex <= previousCamera) fail('image camera order or name mismatch')
    previousCamera = cameraIndex
    const bytes = record.mimeType === 'image/png' ? pngBytes(record.data) : Buffer.from(record.data, 'base64')
    if (!bytes.length || bytes.length > limits.maxImageBytes || bytes.toString('base64') !== record.data) fail('invalid image bytes')
    if (record.mimeType === 'image/png') continue
    if (record.mimeType === 'image/jpeg' && !validJpegStructure(bytes)) fail('invalid JPEG bytes: missing frame or scan data')
    if (record.mimeType === 'image/webp' && !validWebpStructure(bytes)) fail('invalid WebP bytes: missing image frame payload')
  }
  if ((limits.mode === 'vision' && !(value.images as unknown[]).length || limits.mode === 'text' && (value.state === undefined || value.state === null))
    && !(typeof value.note === 'string' && value.note.trim())) fail('missing observation evidence without diagnostic')
  return value as unknown as ObservationSnapshot
}

export function validateHostResponse<O extends HostOperation>(ready: RobotReady, operation: O, value: unknown, request: HostControlOptions = {}): HostResponses[O] {
  const fail = (): never => { throw new Error(`PyRUA-Lean host control ${operation} rejected or returned invalid identity`) }
  if (!isRecord(value) || value.ok !== true || value.episode_id !== ready.episode_id) return fail()
  if (operation === 'observe_snapshot') return validateSnapshot(value, request) as HostResponses[O]
  if (operation === 'interrupt_action') {
    if (typeof value.interrupted !== 'boolean') return fail()
    return value as unknown as HostResponses[O]
  }
  if (operation !== 'claim') {
    if (!Number.isSafeInteger(value.program) || (value.program as number) <= 0
      || !Number.isSafeInteger(value.executions_used) || (value.executions_used as number) < 0
      || (value.executions_used as number) > ready.max_executions) return fail()
    if (operation === 'program_begin') {
      if (typeof value.budget_exhausted !== 'boolean') return fail()
    } else {
      if (typeof value.counted !== 'boolean' || !Array.isArray(value.images)
        || !Array.isArray(value.image_errors) || !value.image_errors.every(error => typeof error === 'string')) return fail()
      for (const image of value.images) {
        if (!isRecord(image) || typeof image.name !== 'string' || !image.name || image.mimeType !== 'image/png') return fail()
        pngBytes(image.data)
      }
    }
  }
  return value as unknown as HostResponses[O]
}

/** One PID/token-authenticated line per connection; snapshot cancellation never cancels program_end. */
export async function hostControl<O extends HostOperation>(ready: RobotReady, token: string, operation: O, options: HostControlOptions = {}): Promise<HostResponses[O]> {
  if (ready.mode !== 'ptc' || !ready.host_control_socket) throw new Error('PyRUA-Lean has no host control channel')
  options.signal?.throwIfAborted()
  const capture = operation === 'observe_snapshot' ? snapshotOptions(options.options) : undefined
  if ((options.program === undefined) !== (options.sequence === undefined)
    || options.program !== undefined && (!Number.isSafeInteger(options.program) || options.program < 0
      || !Number.isSafeInteger(options.sequence) || options.sequence! <= 0)) throw new Error('Invalid snapshot action identity')
  // Ending a program drains accepted physical actions; interrupting waits for the active backend action to halt.
  const drainTimeoutMs = operation === 'program_end'
    ? Math.max(1, Math.min(2_147_483_647, ready.absolute_deadline_ms - Date.now()))
    : operation === 'interrupt_action' ? 20_000 : 5_000
  const timeoutMs = options.timeoutMs ?? capture?.captureTimeoutMs ?? drainTimeoutMs
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs <= 0 || timeoutMs > (capture ? MAX_SNAPSHOT_CAPTURE_TIMEOUT_MS : 2_147_483_647)) throw new Error('Invalid host control timeout')
  const request = `${JSON.stringify({ episode_id: ready.episode_id, token, operation,
    ...(capture ? { options: capture } : {}),
    ...(options.program === undefined ? {} : { program: options.program, sequence: options.sequence }),
  })}\n`
  if (!token.trim() || Buffer.byteLength(request) > 4096) throw new Error('Invalid host control request')
  const maxBytes = capture ? capture.maxImages * Math.ceil(capture.maxImageBytes / 3) * 4 + 512 * 1024 : 64 * 1024 * 1024
  return new Promise((resolve, reject) => {
    const socket = createConnection({ path: `\0${ready.host_control_socket!.slice(1)}` })
    let data = ''
    let bytes = 0
    let settled = false
    const finish = (error?: unknown, value?: HostResponses[O]): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      options.signal?.removeEventListener('abort', onAbort)
      socket.destroy()
      if (error !== undefined) reject(error)
      else resolve(value!)
    }
    const onAbort = (): void => finish(options.signal?.reason ?? new Error('Host control aborted'))
    const timer = setTimeout(() => finish(new Error(`PyRUA-Lean host control ${operation} timed out after ${timeoutMs}ms`)), timeoutMs)
    options.signal?.addEventListener('abort', onAbort, { once: true })
    if (options.signal?.aborted) { onAbort(); return }
    socket.setEncoding('utf8')
    socket.on('error', error => finish(error))
    socket.on('close', () => finish(new Error(`PyRUA-Lean host control ${operation} closed without a response`)))
    socket.on('connect', () => socket.write(request))
    socket.on('data', (chunk: string) => {
      bytes += Buffer.byteLength(chunk)
      if (bytes > maxBytes) { finish(new Error('PyRUA-Lean host control response exceeds size limit')); return }
      data += chunk
      const newline = data.indexOf('\n')
      if (newline === -1) return
      try { finish(undefined, validateHostResponse(ready, operation, JSON.parse(data.slice(0, newline)), options)) }
      catch (error) { finish(error) }
    })
  })
}


export interface ErrorRecord { name: string; message: string; stack?: string; cause?: ErrorRecord; errors?: ErrorRecord[] }
export function errorRecord(error: unknown, seen = new Set<unknown>()): ErrorRecord {
  if (!(error instanceof Error)) return { name: 'ThrownValue', message: String(error) }
  if (seen.has(error)) return { name: error.name, message: '[circular error cause]' }
  seen.add(error)
  return {
    name: error.name, message: error.message, stack: error.stack,
    ...error.cause === undefined ? {} : { cause: errorRecord(error.cause, seen) },
    ...error instanceof AggregateError ? { errors: error.errors.map(item => errorRecord(item, seen)) } : {},
  }
}

/** Only the published Cordis lifecycle is observable; this is not transport-close proof. */
export type McpFiberLifecycle = Pick<Fiber, 'dispose' | 'await' | 'uid' | 'inertia'>

export async function disposeMcpFiber(fiber: McpFiberLifecycle, timeoutMs = 5_000): Promise<void> {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0 || timeoutMs > 2_147_483_647) {
    throw new RangeError('MCP Fiber cleanup timeout must be positive and within the Node timer range')
  }
  let timer: NodeJS.Timeout | undefined
  const work = Promise.resolve().then(async () => {
    await fiber.dispose()
    // A repeated public disposer can be single-shot. await() joins the retained
    // lifecycle inertia even after teardown has detached status observers.
    await fiber.await()
    if (fiber.uid !== null || fiber.inertia !== undefined) throw new Error('MCP Fiber lifecycle did not settle after disposal')
  })
  const timeout = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error(`MCP Fiber cleanup timed out after ${timeoutMs} ms`)), timeoutMs)
  })
  try { await Promise.race([work, timeout]) }
  finally { clearTimeout(timer) }
}
