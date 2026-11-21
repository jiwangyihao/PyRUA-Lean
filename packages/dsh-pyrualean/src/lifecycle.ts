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

/** Invalid/missing clock evidence never extends the frozen ready deadline. */
export function parsePolicyClock(ready: RobotReady, value: unknown): PolicyClockState {
  const fallback: PolicyClockState = { schema: 'atomic-rate-limit-clock-v1',
    deadline_ms: ready.deadline_ms, absolute_deadline_ms: ready.absolute_deadline_ms, rate_limit_unresolved: false }
  if (!isRecord(value) || value.schema !== fallback.schema
    || typeof value.deadline_ms !== 'number' || !Number.isFinite(value.deadline_ms) || value.deadline_ms <= 0
    || typeof value.absolute_deadline_ms !== 'number' || !Number.isFinite(value.absolute_deadline_ms) || value.absolute_deadline_ms <= 0
    || typeof value.rate_limit_unresolved !== 'boolean') return fallback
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
    return this.pending ??= (async () => {
      let value: unknown
      try {
        const timeout = AbortSignal.timeout(1_000)
        const response = await this.fetcher(this.ready.policy_clock_url, {
          headers: { Authorization: this.authorization }, redirect: 'error',
          signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
        })
        if (response.ok) value = await response.json()
      } catch { /* A read failure uses frozen evidence, not the last extension. */ }
      this.state = parsePolicyClock(this.ready, value)
      return this.state
    })().finally(() => { this.pending = undefined })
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
export interface ProgramBegin extends HostClaim { program: number; executions_used: number; budget_exhausted: boolean }
export interface ProgramEnd extends HostClaim { program: number; counted: boolean; executions_used: number; images: ProgramImage[]; image_errors: string[] }
export interface HostResponses { claim: HostClaim; program_begin: ProgramBegin; program_end: ProgramEnd }
export type HostOperation = keyof HostResponses

export function validateHostResponse<O extends HostOperation>(ready: RobotReady, operation: O, value: unknown): HostResponses[O] {
  const fail = (): never => { throw new Error('PyRUA-Lean host control failed') }
  if (!isRecord(value) || value.ok !== true || value.episode_id !== ready.episode_id) return fail()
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

/** One authenticated line per connection. Cleanup is independent of tool cancellation. */
export async function hostControl<O extends HostOperation>(ready: RobotReady, token: string, operation: O): Promise<HostResponses[O]> {
  if (ready.mode !== 'ptc' || !ready.host_control_socket) throw new Error('PyRUA-Lean has no host control channel')
  const request = `${JSON.stringify({ episode_id: ready.episode_id, token, operation })}\n`
  if (!token.trim() || Buffer.byteLength(request) > 4096) throw new Error('Invalid host control request')
  return new Promise((resolve, reject) => {
    const socket = createConnection({ path: `\0${ready.host_control_socket!.slice(1)}` })
    let data = ''
    let settled = false
    const finish = (value?: HostResponses[O]): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      socket.destroy()
      if (value === undefined) reject(new Error('PyRUA-Lean host control failed'))
      else resolve(value)
    }
    const timer = setTimeout(() => finish(), 5_000)
    socket.setEncoding('utf8')
    socket.on('error', () => finish())
    socket.on('close', () => finish())
    socket.on('connect', () => socket.write(request))
    socket.on('data', chunk => {
      data += chunk
      const newline = data.indexOf('\n')
      if (newline === -1) return
      try { finish(validateHostResponse(ready, operation, JSON.parse(data.slice(0, newline)))) }
      catch { finish() }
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
