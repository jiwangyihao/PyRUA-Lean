import { createHash } from 'node:crypto'
import { constants } from 'node:fs'
import { open } from 'node:fs/promises'
import { isAbsolute } from 'node:path'
import type { StreamChunk } from '@deepseek-ai/dsh-llm'
import type { SdkPromptContentBlock } from '@deepseek-ai/dsh-sdk-client'
import type { ToolDefinition } from '@deepseek-ai/dsh-tools'
import { isRecord } from './type-guard.js'

export const PROTOCOL = 'pyrualean-native-ptc-v1'
export const READY_SCHEMA = 'pyrualean-robot-service-v1'
export const RAW_TOOLS = ['robot_call', 'robot_get', 'finish'] as const
export const ROBOT_TOOLS = RAW_TOOLS.map(name => `mcp__pyrualean__${name}`)
const FINISH_STATUSES = ['success', 'failure', 'stuck']
const TERMINAL_REASONS = ['finished', 'backend_terminal', 'timeout', 'cancelled', 'closing']
const SHA256 = /^[a-f0-9]{64}$/
const BASE64 = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/

export interface SurfaceTool {
  name: string
  description: string
  input_schema: Record<string, unknown>
}
export interface SurfaceManifest {
  protocol: typeof PROTOCOL
  robot: string
  primitives: 'full' | 'no-vla'
  tools: SurfaceTool[]
  api_reference: string
  result_contract: unknown
}
export interface ReadyImage {
  mimeType: 'image/png'
  data: string
  sha256: string
}
export interface RobotReady {
  schema: typeof READY_SCHEMA
  protocol: typeof PROTOCOL
  episode_id: string
  mcp_url: string
  token_env: string
  robot: string
  primitives: 'full' | 'no-vla'
  surface_digest: string
  surface_manifest: SurfaceManifest
  prompt: string
  images: ReadyImage[]
  deadline_ms: number
  max_turns: number
  out_dir: string
}

function required(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(`PyRUA-Lean: ${message}`)
}
function nonempty(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

// Python sorts Unicode scalar values, not JavaScript's UTF-16 code units.
function unicodeOrder(left: string, right: string): number {
  const a = Array.from(left, char => char.codePointAt(0)!)
  const b = Array.from(right, char => char.codePointAt(0)!)
  for (let index = 0; index < Math.min(a.length, b.length); index++) {
    if (a[index] !== b[index]) return a[index]! - b[index]!
  }
  return a.length - b.length
}

/** Canonical manifest JSON: sorted Unicode keys, compact UTF-8, no nonfinite values. */
export function canonicalJson(value: unknown): string {
  if (value === null || typeof value === 'boolean') return JSON.stringify(value)
  if (typeof value === 'string') {
    required(!Array.from(value).some(char => char.length === 1 && char.charCodeAt(0) >= 0xd800 && char.charCodeAt(0) <= 0xdfff), 'unpaired surrogate in manifest')
    return JSON.stringify(value)
  }
  if (typeof value === 'number') {
    required(Number.isFinite(value), 'nonfinite manifest number')
    return JSON.stringify(value)
  }
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`
  required(isRecord(value), 'manifest must be lossless JSON')
  return `{${Object.keys(value).sort(unicodeOrder).map(key => `${canonicalJson(key)}:${canonicalJson(value[key])}`).join(',')}}`
}
export function digestManifest(value: unknown): string {
  return createHash('sha256').update(canonicalJson(value), 'utf8').digest('hex')
}

export function validateReady(value: unknown, now = Date.now()): RobotReady {
  required(isRecord(value), 'ready document must be an object')
  required(value.schema === READY_SCHEMA && value.protocol === PROTOCOL, 'unsupported ready schema or protocol')
  required(nonempty(value.episode_id) && nonempty(value.robot), 'missing episode or robot identity')
  required(value.primitives === 'full' || value.primitives === 'no-vla', 'invalid primitives selection')
  required(typeof value.token_env === 'string' && /^[A-Za-z_][A-Za-z0-9_]*$/.test(value.token_env), 'invalid token environment name')
  required(!['PATH', 'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP'].includes(value.token_env.toUpperCase()), 'token environment name is retained by Node startup')
  required(typeof value.mcp_url === 'string', 'missing MCP endpoint')
  const endpoint = new URL(value.mcp_url)
  required(endpoint.protocol === 'http:' && ['127.0.0.1', '[::1]'].includes(endpoint.hostname), 'MCP endpoint must use literal loopback HTTP')
  required(!endpoint.username && !endpoint.password && !endpoint.search && !endpoint.hash && !!endpoint.port, 'MCP URL must not contain credentials or query data and must specify a port')
  required(Number.isSafeInteger(value.deadline_ms) && (value.deadline_ms as number) > now, 'episode deadline expired or invalid')
  required(Number.isSafeInteger(value.max_turns) && (value.max_turns as number) > 0, 'max_turns must be a positive integer')
  required(nonempty(value.out_dir) && isAbsolute(value.out_dir), 'out_dir must be absolute')
  required(nonempty(value.prompt), 'missing initial task prompt')
  required(typeof value.surface_digest === 'string' && SHA256.test(value.surface_digest), 'invalid surface digest')
  const manifest = value.surface_manifest
  required(isRecord(manifest) && manifest.protocol === PROTOCOL && manifest.primitives === value.primitives && nonempty(manifest.robot), 'surface identity mismatch')
  required(typeof manifest.api_reference === 'string' && manifest.result_contract !== undefined, 'incomplete surface manifest')
  required(Array.isArray(manifest.tools) && manifest.tools.length === RAW_TOOLS.length, 'surface must contain exactly three robot tools')
  const names = new Set<string>()
  for (const tool of manifest.tools) {
    required(isRecord(tool) && typeof tool.name === 'string' && RAW_TOOLS.some(name => name === tool.name), 'unexpected surface tool')
    required(!names.has(tool.name), 'duplicate surface tool')
    names.add(tool.name)
    required(typeof tool.description === 'string' && isRecord(tool.input_schema), 'invalid tool description or input schema')
    required(tool.input_schema.type === 'object' && tool.input_schema.additionalProperties === false, 'robot tool arguments must reject extra fields')
  }
  required(digestManifest(manifest) === value.surface_digest, 'surface manifest digest mismatch')
  required(Array.isArray(value.images), 'images must be an array')
  for (const image of value.images) {
    required(isRecord(image) && image.mimeType === 'image/png' && typeof image.data === 'string' && BASE64.test(image.data), 'invalid initial PNG encoding')
    required(typeof image.sha256 === 'string' && SHA256.test(image.sha256), 'invalid initial image digest')
    const bytes = Buffer.from(image.data, 'base64')
    required(bytes.toString('base64') === image.data && bytes.length > 8 && bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])), 'invalid initial PNG bytes')
    required(createHash('sha256').update(bytes).digest('hex') === image.sha256, 'initial image digest mismatch')
  }
  return value as unknown as RobotReady
}

/** Read an owner-private regular control file, never a policy-workspace symlink. */
export async function readReady(path: string): Promise<RobotReady> {
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0))
  try {
    const stat = await file.stat()
    required(stat.isFile(), 'ready file must be a regular file')
    required(process.platform === 'win32' || (stat.mode & 0o077) === 0, 'ready file must be owner-private')
    return validateReady(JSON.parse(await file.readFile('utf8')))
  } finally {
    await file.close()
  }
}

/** Inline images go to the SDK's attachment admission, never into model-visible text. */
export function initialContent(ready: RobotReady): SdkPromptContentBlock[] {
  return [
    { type: 'text', text: `Robot episode task:\n${ready.prompt}` },
    ...ready.images.map(image => ({ type: 'image' as const, data: image.data, mimeType: image.mimeType })),
  ]
}

/** Inspect official discovery output; do not create a second tool/schema implementation. */
export function assertSurface(ready: RobotReady, definitions: readonly Pick<ToolDefinition, 'name' | 'description' | 'parameters'>[]): void {
  required(definitions.length === RAW_TOOLS.length, 'Agent has tools outside the robot surface')
  for (const expected of ready.surface_manifest.tools) {
    const actual = definitions.find(tool => tool.name === `mcp__pyrualean__${expected.name}`)
    required(actual && actual.description === expected.description && canonicalJson(actual.parameters) === canonicalJson(expected.input_schema), `MCP discovery disagrees with manifest for ${expected.name}`)
  }
}

/** Complete structured MCP value, or the exact JSON error envelope retained by the official bridge. */
export function robotResponse(result: unknown): Record<string, unknown> | undefined {
  if (!isRecord(result)) return undefined
  if (result.isError === true) {
    if (!isRecord(result.error) || typeof result.error.message !== 'string') return undefined
    try {
      const value: unknown = JSON.parse(result.error.message)
      return isRecord(value) ? value : undefined
    } catch { return undefined }
  }
  if (!isRecord(result.value)) return undefined
  if (isRecord(result.value.structuredContent)) return result.value.structuredContent
  if (!Array.isArray(result.value.content)) return undefined
  const text = result.value.content.find(block => isRecord(block) && block.type === 'text' && typeof block.text === 'string')
  if (!isRecord(text) || typeof text.text !== 'string') return undefined
  try {
    const value: unknown = JSON.parse(text.text)
    return isRecord(value) ? value : undefined
  } catch { return undefined }
}

/** Only finish markers and all-zero token usage leave an attempt without output. */
export function isModelOutput(chunk: StreamChunk): boolean {
  if (chunk.type === 'finish') return false
  if (chunk.type !== 'usage') return true
  const usage = chunk.usage
  return usage.inputTokens !== 0 || usage.outputTokens !== 0
    || (usage.totalTokens ?? 0) !== 0 || (usage.cacheReadTokens ?? 0) !== 0
    || (usage.cacheWriteTokens ?? 0) !== 0 || (usage.reasoningTokens ?? 0) !== 0
}

export class EpisodeGate {
  readonly embodied: { terminal: boolean; reason: string | null; declaration: { status: string; summary: string } | null } = { terminal: false, reason: null, declaration: null }
  stopReason: string | null = null
  admittedGenerations = 0
  providerAttempts = 0
  imageOffloadAttempts = 0
  rateLimitedAttempts = 0
  rateLimitWaitMs = 0
  transientFailedAttempts = 0
  transientWaitMs = 0
  programResults = 0
  robotResults = 0
  private rateLimitedInStep = 0
  private transientFailuresInStep = 0
  private modelOutputObserved = false
  private attemptFinished = false
  constructor(readonly ready: RobotReady) {}

  close(reason: string): void { this.stopReason ??= reason }

  denial(now = Date.now()): string | undefined {
    if (this.embodied.terminal) return `episode_terminal:${this.embodied.reason}`
    if (now >= this.ready.deadline_ms) this.close('deadline')
    return this.stopReason === null ? undefined : `episode_closed:${this.stopReason}`
  }

  admitStep(now = Date.now()): boolean {
    if (this.denial(now)) return false
    if (this.admittedGenerations >= this.ready.max_turns) { this.close('generation_limit'); return false }
    this.admittedGenerations++
    this.rateLimitedInStep = 0
    this.transientFailuresInStep = 0
    return true
  }

  get attemptHasOutput(): boolean { return this.modelOutputObserved }

  /** Retain raw SDK attempts, without charging known output-free recovery to the generation budget. */
  beginProviderAttempt(): boolean {
    this.modelOutputObserved = false
    this.attemptFinished = false
    this.providerAttempts++
    if (this.providerAttempts - this.rateLimitedAttempts - this.transientFailedAttempts
      - this.imageOffloadAttempts > this.ready.max_turns) {
      this.close('generation_limit')
      return false
    }
    return true
  }

  /** The SDK owns image offload and retry; only record its local preparation rejection here. */
  observeModelChunk(chunk: StreamChunk): boolean {
    if (this.attemptFinished) return false
    if (isModelOutput(chunk)) this.modelOutputObserved = true
    if (chunk.type !== 'finish') return false
    this.attemptFinished = true
    if (this.modelOutputObserved || chunk.reason.kind !== 'error') return false
    const failure = chunk.reason.failure
    if (failure.code !== 'IMAGE_OFFLOAD_REQUIRED' || typeof failure.offloadImages !== 'number'
      || !Number.isSafeInteger(failure.offloadImages) || failure.offloadImages <= 0) return false
    this.imageOffloadAttempts++
    return true
  }

  /** Rate limits consume episode time, not the generation allowance. */
  rateLimitPause(random = Math.random, now = Date.now()): number | undefined {
    this.rateLimitedAttempts++
    this.rateLimitedInStep++
    if (this.denial(now)) return undefined
    const base = Math.min(120_000, 5_000 * 2 ** Math.min(this.rateLimitedInStep - 1, 5))
    const pause = Math.max(0, Math.min(Math.round(base * (0.5 + random())), Math.floor(this.ready.deadline_ms - now)))
    this.rateLimitWaitMs += pause
    return pause
  }

  /** Only the first ten no-output transient failures may re-issue a request. */
  transientPause(now = Date.now()): number | undefined {
    this.transientFailedAttempts++
    this.transientFailuresInStep++
    if (this.denial(now) || this.transientFailuresInStep > 10) return undefined
    const pause = Math.max(0, Math.min(60_000, 2_000 * this.transientFailuresInStep, Math.floor(this.ready.deadline_ms - now)))
    this.transientWaitMs += pause
    return pause
  }

  admitTool(name: string, nested: boolean, now = Date.now()): string | undefined {
    const denied = this.denial(now)
    if (denied) return denied
    if (name === 'run_code' && !nested) return undefined
    if (nested && ROBOT_TOOLS.includes(name)) return undefined
    return 'Only run_code and its three program-only robot bindings are admitted'
  }

  observe(name: string, result: unknown): void {
    if (name === 'run_code') { this.programResults++; return }
    if (!ROBOT_TOOLS.includes(name)) return
    this.robotResults++
    // A failed suffix cannot undo an earlier authoritative terminal response.
    if (this.embodied.terminal) return
    const response = robotResponse(result)
    if (response === undefined) { this.close('robot_transport_error'); return }
    const episode = response.episode
    if (!isRecord(episode) || episode.id !== this.ready.episode_id || typeof episode.terminal !== 'boolean'
      || !(episode.reason === null || typeof episode.reason === 'string')
      || Object.keys(episode).some(key => !['id', 'terminal', 'reason'].includes(key))) {
      this.close('invalid_robot_response'); return
    }
    if (!episode.terminal) {
      if (episode.reason !== null) this.close('invalid_robot_response')
      return
    }
    if (typeof episode.reason !== 'string' || !TERMINAL_REASONS.includes(episode.reason)) {
      this.close('invalid_robot_response'); return
    }
    this.embodied.terminal = true
    this.embodied.reason = episode.reason
    if (episode.reason === 'finished' && name === 'mcp__pyrualean__finish' && response.ok === true
      && typeof response.status === 'string' && FINISH_STATUSES.includes(response.status) && typeof response.summary === 'string') {
      this.embodied.declaration = { status: response.status, summary: response.summary }
    }
  }

  snapshot() {
    return {
      schema: 'pyrualean-dsh-policy-v1', protocol: PROTOCOL, episode_id: this.ready.episode_id,
      surface_digest: this.ready.surface_digest, stop_reason: this.stopReason, embodied: { ...this.embodied },
      counts: {
        admitted_generations: this.admittedGenerations, provider_attempts: this.providerAttempts,
        image_offload_attempts: this.imageOffloadAttempts,
        rate_limited_attempts: this.rateLimitedAttempts, rate_limit_wait_ms: this.rateLimitWaitMs,
        transient_failed_attempts: this.transientFailedAttempts, transient_wait_ms: this.transientWaitMs,
        program_results: this.programResults, robot_results: this.robotResults,
      },
    }
  }
}
