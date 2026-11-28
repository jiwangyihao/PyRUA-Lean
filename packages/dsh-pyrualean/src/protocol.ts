import { createHash } from 'node:crypto'
import { constants, lstatSync, readdirSync, readFileSync, realpathSync } from 'node:fs'
import { open, realpath } from 'node:fs/promises'
import { dirname, isAbsolute, join, posix, relative, resolve, sep } from 'node:path'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import type { SdkPromptContentBlock } from '@deepseek-ai/dsh-sdk-client'
import type { ToolDefinition } from '@deepseek-ai/dsh-tools'
import { outsideWorkspace } from './lifecycle.js'
import { isRecord } from './type-guard.js'

export const PROTOCOL = 'pyrualean-dsh-surface-v2'
export const READY_SCHEMA = 'pyrualean-dsh-ready-v2'
export type Mode = 'ptc' | 'direct'
export const RAW_TOOLS = { ptc: ['robot_call', 'robot_get', 'finish'], direct: ['python', 'finish'] } as const
export type SurfaceInterfaceName = 'mcp' | 'registered' | 'injected' | 'native'
const FINISH_STATUSES = ['success', 'failure', 'stuck']
const TERMINAL_REASONS = ['finished', 'backend_terminal', 'timeout', 'cancelled', 'closing', 'call_budget']
const SHA256 = /^[a-f0-9]{64}$/
const BASE64 = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/

export interface SurfaceTool {
  name: string
  description: string
  input_schema: Record<string, unknown>
}
export interface InterfaceTool extends SurfaceTool {
  kind: 'method' | 'property' | 'finish'
  positional: string[]
  signature: string
}
/** PTC: one registered tool per robo member; direct: natively registered python/finish. */
export type SurfaceInterface =
  | { name: 'registered' | 'injected'; data_mode: 'json' | 'ndarray'; tools: InterfaceTool[] }
  | { name: 'registered'; tools: ['finish', 'python'] }
export interface SurfaceManifest {
  protocol: typeof PROTOCOL
  mode: Mode
  tools: SurfaceTool[]
  api_reference: string
  result_contract: Record<string, unknown>
  interface?: SurfaceInterface
}
export interface ReadyImage {
  mimeType: 'image/png'
  data: string
  sha256: string
}
export interface ProgramImage {
  name: string
  mimeType: 'image/png'
  data: string
}
export interface RobotReady {
  schema: typeof READY_SCHEMA
  mode: Mode
  episode_id: string
  mcp_url: string
  surface_digest: string
  surface_manifest: SurfaceManifest
  prompt: string
  images: ReadyImage[]
  deadline_ms: number
  absolute_deadline_ms: number
  policy_clock_url: string
  capability_env: 'ATOMIC_RELAY_CAPABILITY'
  host_control_socket: string | null
  host_control_token_env: 'PYRUALEAN_HOST_CONTROL_TOKEN' | null
  max_turns: number
  max_executions: number
  /** Explicit host configuration only; absence means unknown, never no-VLA. */
  vla_enabled?: boolean
  out_dir: string
  workspace: string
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

/** Python canonical JSON for the shared manifest's integer-only numeric vocabulary. */
export function canonicalJson(value: unknown): string {
  if (value === null || typeof value === 'boolean') return JSON.stringify(value)
  if (typeof value === 'string') {
    required(!Array.from(value).some(char => char.length === 1 && char.charCodeAt(0) >= 0xd800 && char.charCodeAt(0) <= 0xdfff), 'unpaired surrogate in manifest')
    return JSON.stringify(value)
  }
  if (typeof value === 'number') {
    required(Number.isSafeInteger(value) && !Object.is(value, -0), 'manifest numbers must be safe integers (no floats)')
    return String(value)
  }
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`
  required(isRecord(value), 'manifest must be lossless JSON')
  return `{${Object.keys(value).sort(unicodeOrder).map(key => `${canonicalJson(key)}:${canonicalJson(value[key])}`).join(',')}}`
}
export function digestManifest(value: unknown): string {
  return createHash('sha256').update(canonicalJson(value), 'utf8').digest('hex')
}

function loopback(value: unknown, label: string): URL {
  required(typeof value === 'string', `missing ${label} URL`)
  const endpoint = new URL(value)
  required(endpoint.protocol === 'http:' && ['127.0.0.1', '[::1]'].includes(endpoint.hostname), `${label} must use literal loopback HTTP`)
  required(!endpoint.username && !endpoint.password && !endpoint.search && !endpoint.hash && !!endpoint.port, `${label} URL must specify a port without credentials or query data`)
  return endpoint
}

export function pngBytes(data: unknown): Buffer {
  required(typeof data === 'string' && BASE64.test(data), 'invalid PNG encoding')
  const bytes = Buffer.from(data, 'base64')
  required(bytes.toString('base64') === data && bytes.length > 8
    && bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])), 'invalid PNG bytes')
  return bytes
}

export function validateReady(value: unknown, now = Date.now()): RobotReady {
  required(isRecord(value) && value.schema === READY_SCHEMA, 'unsupported ready schema')
  required(value.mode === 'ptc' || value.mode === 'direct', 'invalid execution mode')
  required(nonempty(value.episode_id), 'missing episode identity')
  loopback(value.mcp_url, 'MCP')
  const clock = loopback(value.policy_clock_url, 'policy clock')
  required(clock.pathname === '/v1/policy-clock', 'invalid policy clock path')
  required(value.capability_env === 'ATOMIC_RELAY_CAPABILITY', 'invalid relay capability environment')
  required(Number.isSafeInteger(value.deadline_ms) && (value.deadline_ms as number) > now, 'episode deadline expired or invalid')
  required(Number.isSafeInteger(value.absolute_deadline_ms) && (value.absolute_deadline_ms as number) >= (value.deadline_ms as number), 'invalid absolute deadline')
  if (value.mode === 'ptc') {
    required(value.host_control_socket === `@pyrualean-host-control-${value.episode_id}`
      && Buffer.byteLength(value.host_control_socket as string) <= 107
      && !(value.host_control_socket as string).includes('\0'), 'invalid host control socket')
    required(value.host_control_token_env === 'PYRUALEAN_HOST_CONTROL_TOKEN', 'invalid host control token environment')
  } else {
    required(value.host_control_socket === null && value.host_control_token_env === null, 'direct mode cannot have host control')
  }
  required(Number.isSafeInteger(value.max_turns) && Number.isSafeInteger(value.max_executions)
    && (value.max_turns as number) > 0 && (value.max_turns as number) <= 100
    && (value.max_executions as number) > 0 && (value.max_executions as number) <= 100,
  'episode budgets must be safe integers from 1 to 100')
  required(value.vla_enabled === undefined || typeof value.vla_enabled === 'boolean', 'invalid VLA mode')
  required(nonempty(value.workspace) && isAbsolute(value.workspace) && !value.workspace.includes('\0'), 'workspace must be absolute')
  required(nonempty(value.out_dir) && isAbsolute(value.out_dir) && !value.out_dir.includes('\0'), 'out_dir must be absolute')
  outsideWorkspace(value.workspace, value.out_dir)
  required(nonempty(value.prompt), 'missing initial task prompt')
  required(typeof value.surface_digest === 'string' && SHA256.test(value.surface_digest), 'invalid surface digest')
  const manifest = value.surface_manifest
  required(isRecord(manifest) && manifest.protocol === PROTOCOL && manifest.mode === value.mode, 'surface identity mismatch')
  required(typeof manifest.api_reference === 'string' && isRecord(manifest.result_contract), 'incomplete surface manifest')
  const expected: readonly string[] = RAW_TOOLS[value.mode]
  required(Array.isArray(manifest.tools) && manifest.tools.length === expected.length, 'wrong mode tool set')
  const names = new Set<string>()
  for (const tool of manifest.tools) {
    required(isRecord(tool) && typeof tool.name === 'string' && expected.includes(tool.name), 'unexpected surface tool')
    required(!names.has(tool.name), 'duplicate surface tool')
    names.add(tool.name)
    required(typeof tool.description === 'string' && isRecord(tool.input_schema)
      && tool.input_schema.type === 'object', 'invalid tool description or input schema')
  }
  const surface = manifest.interface
  if (surface !== undefined) {
    required(isRecord(surface), 'invalid surface interface')
    if (value.mode === 'direct') {
      required(surface.name === 'registered' && canonicalJson(surface.tools) === '["finish","python"]'
        && Object.keys(surface).length === 2, 'invalid direct interface')
    } else {
      required((surface.name === 'registered' || surface.name === 'injected')
        && (surface.data_mode === 'json' || surface.data_mode === 'ndarray')
        && Array.isArray(surface.tools) && Object.keys(surface).length === 3, 'invalid PTC interface')
      const seen = new Set<string>()
      for (const tool of surface.tools) {
        required(isRecord(tool) && typeof tool.name === 'string' && /^[a-z][a-z0-9_]*$/.test(tool.name)
          && tool.name !== 'run_code' && !seen.has(tool.name), 'invalid interface tool name')
        seen.add(tool.name)
        required(['method', 'property', 'finish'].includes(String(tool.kind)) && typeof tool.description === 'string'
          && typeof tool.signature === 'string' && isRecord(tool.input_schema) && tool.input_schema.type === 'object'
          && Array.isArray(tool.positional) && tool.positional.every(name => typeof name === 'string'),
        `invalid interface tool ${tool.name}`)
      }
      required(surface.tools.filter(tool => tool.kind === 'finish').length === 1
        && surface.tools.some(tool => tool.name === 'finish' && tool.kind === 'finish'), 'interface lacks finish')
    }
  }
  required(digestManifest(manifest) === value.surface_digest, 'surface manifest digest mismatch')
  required(Array.isArray(value.images), 'images must be an array')
  for (const image of value.images) {
    required(isRecord(image) && image.mimeType === 'image/png', 'invalid initial image')
    required(typeof image.sha256 === 'string' && SHA256.test(image.sha256), 'invalid initial image digest')
    required(createHash('sha256').update(pngBytes(image.data)).digest('hex') === image.sha256, 'initial image digest mismatch')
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
    const source = await file.readFile('utf8')
    // The host guarantees no float literals. Enforce that before JSON.parse
    // erases the distinction between Python's 1.0 and integer 1.
    const value: unknown = JSON.parse(source, function (_key, item, context?: { source?: string }) {
      if (typeof item === 'number' && context?.source && /[.eE]/.test(context.source)) {
        throw new Error('PyRUA-Lean ready numbers must be integer literals')
      }
      return item
    })
    const ready = validateReady(value)
    const workspace = await realpath(ready.workspace)
    outsideWorkspace(workspace, await realpath(path))
    outsideWorkspace(workspace, await realpath(ready.out_dir))
    return ready
  } finally {
    await file.close()
  }
}

export function surfaceInterface(ready: RobotReady): SurfaceInterfaceName {
  const surface = ready.surface_manifest.interface
  if (surface === undefined) return 'mcp'
  return ready.mode === 'direct' ? 'native' : surface.name
}

/** Interface-v3 PTC tools; empty for MCP and direct surfaces. */
export function interfaceTools(ready: RobotReady): InterfaceTool[] {
  const surface = ready.surface_manifest.interface
  return ready.mode === 'ptc' && surface !== undefined ? (surface as { tools: InterfaceTool[] }).tools : []
}

/** Names the model may call: nested names in PTC, top-level names in direct mode. */
export function surfaceNames(ready: RobotReady): string[] {
  switch (surfaceInterface(ready)) {
    case 'mcp': return RAW_TOOLS[ready.mode].map(name => `mcp__pyrualean__${name}`)
    case 'native': return [...RAW_TOOLS.direct]
    default: return interfaceTools(ready).map(tool => tool.name)
  }
}

/** Inline images go to the SDK's attachment admission, never into model-visible text. */
export function initialContent(ready: RobotReady): SdkPromptContentBlock[] {
  return [
    { type: 'text', text: ready.prompt },
    ...ready.images.map(image => ({ type: 'image' as const, data: image.data, mimeType: image.mimeType })),
  ]
}

/** Inspect official discovery output against the manifest for the episode's interface. */
export function assertSurface(ready: RobotReady, definitions: readonly Pick<ToolDefinition, 'name' | 'description' | 'parameters'>[]): void {
  const names = surfaceNames(ready)
  required(definitions.length === names.length, 'Agent has tools outside its mode surface')
  const iface = surfaceInterface(ready)
  const expected = iface === 'registered' || iface === 'injected' ? interfaceTools(ready)
    : ready.surface_manifest.tools.map(tool => ({ ...tool, name: iface === 'mcp' ? `mcp__pyrualean__${tool.name}` : tool.name }))
  for (const tool of expected) {
    const actual = definitions.find(definition => definition.name === tool.name)
    required(actual && actual.description === tool.description && canonicalJson(actual.parameters) === canonicalJson(tool.input_schema), `Tool discovery disagrees with manifest for ${tool.name}`)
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

export interface Finish { status: string; summary: string }
export function successfulFinish(ready: RobotReady, result: unknown, args?: unknown): Finish | undefined {
  if (!isRecord(result) || result.isError !== false) return undefined
  const value = robotResponse(result)
  // ArmMcpServer's direct finish has no structuredContent and may cut its
  // summary mid-JSON. A successful MCP completion still acknowledges the
  // admitted declaration; retain its original arguments in that case.
  if (!value && ready.mode === 'direct' && isRecord(args)
    && FINISH_STATUSES.includes(String(args.status)) && typeof args.summary === 'string') {
    return { status: String(args.status), summary: args.summary }
  }
  return finishFrom(ready, value)
}

/** A host finish acknowledgement; PTC acknowledgements must also close the episode as finished. */
function finishFrom(ready: RobotReady, value: Record<string, unknown> | undefined): Finish | undefined {
  if (!value || value.ok !== true || value.error !== undefined || !FINISH_STATUSES.includes(String(value.status)) || typeof value.summary !== 'string') return undefined
  if (ready.mode === 'ptc' && (!isRecord(value.episode)
    || value.episode.id !== ready.episode_id || value.episode.terminal !== true || value.episode.reason !== 'finished')) return undefined
  return { status: String(value.status), summary: value.summary }
}

/** Python indexes Unicode characters rather than UTF-16 code units. */
export function trimFeedback(text: string, limit: number): string {
  const chars = Array.from(text)
  if (chars.length <= limit) return text
  const half = Math.floor(limit / 2)
  return `${chars.slice(0, half).join('')}\n... [${chars.length - 2 * half} chars omitted] ...\n${chars.slice(-half).join('')}`
}

/** How one variant shapes program feedback; legacy MCP variants keep the indented envelope. */
export interface FeedbackStyle {
  compact: boolean
  /** Drop the sandbox wrapper's Landlock advisory line from program output. */
  stripAdvisory: boolean
  /** Interface-v3: drop host/runtime frames and map program line numbers back to the model's code. */
  normalize?: { language: 'typescript' | 'python'; preludeLines: number }
}
export const LEGACY_FEEDBACK: FeedbackStyle = Object.freeze({ compact: false, stripAdvisory: false })
const LANDLOCK_ADVISORY = 'landlock-run: partial enforcement (older Landlock ABI)'
// The pinned Node function-body evaluator (`new AsyncFunction`) reports body line 1 as
// `<anonymous>` line 4; its REPL reports statement line 1 as `ptc-repl` line 1 (unified-sdk-v8 smoke).
const FUNCTION_BODY_HEADER_LINES = 3

/** Keep only frames in model code; host paths and runtime frames are not the model's program. */
export function normalizeException(text: string, language: 'typescript' | 'python', preludeLines: number): string {
  const shift = (line: string, header = 0): string => String(Math.max(1, Number(line) - preludeLines - header))
  if (language === 'python') return text.replace(/File "<model>", line (\d+)/g, (_match, line: string) => `File "<model>", line ${shift(line)}`)
  return text.split('\n').flatMap(line => {
    if (!/^\s+at /.test(line)) return [line]
    const rewritten = line.replace(/\(eval at evaluate \([^()]*\), (<anonymous>:\d+:\d+)\)/, '($1)')
    if (!/(?:<anonymous>|ptc-repl):\d+:\d+/.test(rewritten) || /file:\/\/|node:internal/.test(rewritten)) return []
    return [rewritten.replace(/(<anonymous>|ptc-repl):(\d+):(\d+)/g, (_match, file: string, row: string, column: string) =>
      `${file}:${shift(row, file === '<anonymous>' ? FUNCTION_BODY_HEADER_LINES : 0)}:${column}`)]
  }).join('\n')
}

export function feedbackText(cell: number, result: unknown, elapsed: number, images: readonly ProgramImage[] = [], imageErrors: readonly string[] = [], style: FeedbackStyle = LEGACY_FEEDBACK): string {
  let logs: string[] = []
  let value: string | undefined
  let exception: string | undefined
  if (isRecord(result)) {
    if (result.isError === true && isRecord(result.error)) {
      // Official 0.2.2-rc.1 exposes error logs only in CodeRunFailedError.
      // Separate its sandbox footer and captured output from the exception.
      let message = String(result.error.message)
      const footer = message.lastIndexOf('\nFile sandbox: ')
      if (footer !== -1) message = message.slice(0, footer)
      const captured = message.indexOf('\nCaptured output:\n')
      if (captured !== -1) {
        logs = [message.slice(captured + '\nCaptured output:\n'.length)]
        message = message.slice(0, captured)
      }
      exception = style.normalize ? normalizeException(message, style.normalize.language, style.normalize.preludeLines) : message
    } else if (isRecord(result.value)) {
      if (Array.isArray(result.value.logs)) logs = result.value.logs.map(String)
      if (Object.hasOwn(result.value, 'result')) value = JSON.stringify(result.value.result)
    }
  }
  if (style.stripAdvisory) {
    // The sandbox wrapper's advisory is followed by its own blank line; neither is program output.
    const lines = logs.join('\n').split('\n')
    logs = [lines.filter((line, index) => line !== LANDLOCK_ADVISORY && !(line === '' && lines[index - 1] === LANDLOCK_ADVISORY)).join('\n')]
  }
  const body = {
    cell, stdout: trimFeedback(logs.join('\n'), 8000),
    ...value === undefined ? {} : { value: trimFeedback(value, 4000) },
    ...exception === undefined ? {} : { exception: trimFeedback(exception, 4000) },
    elapsed_s: Math.round(Math.max(0, elapsed) * 100) / 100,
    ...images.length ? { images: images.map(image => image.name) } : {},
    ...imageErrors.length ? { image_errors: imageErrors } : {},
  }
  const text = JSON.stringify(body, null, style.compact ? undefined : 2)
  const chars = Array.from(text)
  return chars.length > 20000 ? `${chars.slice(0, 20000).join('')}\n[truncated]` : text
}

/** Reshape only the durable dispatch log; values returned to programs are untouched. */
export function dispatchLogContent(content: ContentBlock[]): ContentBlock[] {
  return content.map(block => {
    if (block.type !== 'text') return block
    const chars = Array.from(block.text)
    if (chars.length <= 65536) return block
    return { type: 'text', text: JSON.stringify({
      sha256: createHash('sha256').update(block.text, 'utf8').digest('hex'),
      chars: chars.length, preview: chars.slice(0, 512).join(''),
    }) }
  })
}

const PHYSICAL_METHODS = new Set([
  'move', 'move_to', 'move_delta', 'move_pose', 'move_both', 'move_base', 'move_waist',
  'rotate_wrist', 'rotate_pitch', 'set_gripper', 'grasp', 'scripted_grasp', 'release',
  'place', 'open', 'close', 'navigate_to', 'home', 'wait_for_check',
  'rldx_skill', 'rldx_arm', 'pi0_pick', 'pi0_doubled', 'lingbot_act',
])
export interface PhysicalActionOptions {
  readonly workspace?: string
  readonly evolutionRepoDir?: string
  readonly evolutionLayers?: readonly string[]
}
interface ProgramToken { value: string; literal: boolean; offset: number }
interface ImportedBinding { readonly spec: string; readonly subSpec?: string; readonly namespace?: boolean }
interface ResolvedModule { readonly file: string; readonly root: string }
type ActionScanOutcome = 'finish' | 'action' | 'none'

const MAX_MODULE_DEPTH = 6
const MAX_MODULE_BYTES = 256 * 1024
const MAX_REPO_FILES = 256
const DEFAULT_EVOLUTION_LAYERS = ['primitives', 'skills', 'workflows'] as const
const STATIC_SKILL_LAYERS = new Set(['skills', 'workflows'])
const LAYER_IDENT = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/
const JS_IDENT = /^[A-Za-z_$][A-Za-z0-9_$]*$/
const REGEX_PRECEDING_KEYWORDS = new Set([
  'return', 'case', 'throw', 'in', 'instanceof', 'of', 'typeof', 'void', 'delete',
  'await', 'yield', 'new', 'else', 'do',
])

/** Lex only executable tokens. Unknown syntax opts out, never executes or evaluates source. */
function programTokens(code: string, language: 'typescript' | 'python'): ProgramToken[] {
  const tokens: ProgramToken[] = []
  const templateBraceDepths: number[] = []
  const scanTemplateChunk = (startIndex: number): number => {
    let i = startIndex
    while (i < code.length) {
      if (code[i] === '\\') { i += 2; continue }
      if (code[i] === '`') {
        tokens.push({ value: '', literal: true, offset: i })
        return i + 1
      }
      if (code[i] === '$' && code[i + 1] === '{') {
        tokens.push({ value: '', literal: true, offset: i })
        templateBraceDepths.push(0)
        return i + 2
      }
      i++
    }
    return -1
  }
  for (let i = 0; i < code.length;) {
    const char = code[i]!
    if (/\s/.test(char)) { i++; continue }
    if (language === 'python' && char === '#' || language === 'typescript' && code.startsWith('//', i)) {
      const end = code.indexOf('\n', i); i = end < 0 ? code.length : end + 1; continue
    }
    if (language === 'typescript' && code.startsWith('/*', i)) {
      const end = code.indexOf('*/', i + 2); if (end < 0) return []; i = end + 2; continue
    }
    if (language === 'typescript' && char === '`') {
      const next = scanTemplateChunk(i + 1)
      if (next < 0) return []
      i = next; continue
    }
    if (language === 'typescript' && templateBraceDepths.length > 0 && char === '{') {
      templateBraceDepths[templateBraceDepths.length - 1]!++
      tokens.push({ value: '{', literal: false, offset: i }); i++; continue
    }
    if (language === 'typescript' && templateBraceDepths.length > 0 && char === '}') {
      const depth = templateBraceDepths[templateBraceDepths.length - 1]!
      if (depth > 0) {
        templateBraceDepths[templateBraceDepths.length - 1] = depth - 1
        tokens.push({ value: '}', literal: false, offset: i }); i++; continue
      }
      templateBraceDepths.pop()
      const next = scanTemplateChunk(i + 1)
      if (next < 0) return []
      i = next; continue
    }
    if (char === '"' || char === "'" || char === '`') {
      const triple = language === 'python' && code.startsWith(char.repeat(3), i)
      const quote = triple ? char.repeat(3) : char
      const tokenOffset = i
      i += quote.length
      const start = i
      let escaped = false
      while (i < code.length && !code.startsWith(quote, i)) {
        if (code[i] === '\\') { escaped = true; i += 2 } else i++
      }
      if (i >= code.length) return []
      tokens.push({ value: escaped || triple || char === '`' ? '' : code.slice(start, i), literal: true, offset: tokenOffset })
      i += quote.length; continue
    }
    // A JavaScript regexp can contain apparent calls. Permit division after value-ending tokens;
    // conservatively skip opaque slash syntax in regex positions.
    if (language === 'typescript' && char === '/') {
      const prev = tokens.at(-1)
      const division = !!prev && !prev.literal && (
        prev.value === ')' || prev.value === ']' || /^[0-9]$/.test(prev.value)
        || (JS_IDENT.test(prev.value) && !REGEX_PRECEDING_KEYWORDS.has(prev.value))
      )
      if (!division) return []
      tokens.push({ value: '/', literal: false, offset: i }); i++; continue
    }
    if (/[A-Za-z_$]/.test(char)) {
      const start = i++
      while (i < code.length && /[A-Za-z0-9_$]/.test(code[i]!)) i++
      tokens.push({ value: code.slice(start, i), literal: false, offset: start }); continue
    }
    tokens.push({ value: char, literal: false, offset: i }); i++
  }
  return templateBraceDepths.length > 0 ? [] : tokens
}

/**
 * Mark tokens inside conditional branches (`if`/`elif`/`else`, short-circuit `&&`/`||`, ternary)
 * so guarded early-exit calls like `if (s.success) await tools.finish(...)` do not suppress
 * System-1 speculative prewriting for preceding physical actions. Unconditional top-level `finish`
 * calls still return `'finish'` and opt out of prewriting.
 */
function conditionalTokenMask(source: string, tokens: readonly ProgramToken[], language: 'typescript' | 'python'): Uint8Array {
  const mask = new Uint8Array(tokens.length)
  if (language === 'typescript') {
    const markStatement = (start: number): number => {
      if (start >= tokens.length) return start
      if (!tokens[start]!.literal && tokens[start]!.value === '{') {
        let depth = 0
        for (let k = start; k < tokens.length; k++) {
          mask[k] = 1
          if (!tokens[k]!.literal && tokens[k]!.value === '{') depth++
          else if (!tokens[k]!.literal && tokens[k]!.value === '}' && --depth === 0) return k
        }
        return tokens.length - 1
      }
      let paren = 0, bracket = 0, brace = 0
      for (let k = start; k < tokens.length; k++) {
        if (k > start && paren === 0 && bracket === 0 && brace === 0) {
          if (!tokens[k]!.literal && (tokens[k]!.value === 'else' || tokens[k]!.value === ')' || tokens[k]!.value === ']' || tokens[k]!.value === '}')) return k - 1
          if (source.slice(tokens[k - 1]!.offset, tokens[k]!.offset).includes('\n')) {
            const prev = tokens[k - 1]!
            const continues = !prev.literal && ['.', '(', '[', '{', ',', '?', ':', '&', '|', '=', '+', '-', '*', '/', 'await', 'return'].includes(prev.value)
            if (!continues) return k - 1
          }
        }
        if (k === start && !tokens[k]!.literal && (tokens[k]!.value === ')' || tokens[k]!.value === ']' || tokens[k]!.value === '}')) return start - 1
        mask[k] = 1
        const tok = tokens[k]!
        if (!tok.literal) {
          if (tok.value === '(') paren++
          else if (tok.value === ')') paren = Math.max(0, paren - 1)
          else if (tok.value === '[') bracket++
          else if (tok.value === ']') bracket = Math.max(0, bracket - 1)
          else if (tok.value === '{') brace++
          else if (tok.value === '}') brace = Math.max(0, brace - 1)
          else if (tok.value === ';' && paren === 0 && bracket === 0 && brace === 0) return k
        }
      }
      return tokens.length - 1
    }
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i]!
      if (tok.literal) continue
      if (tok.value === 'if' && !tokens[i + 1]?.literal && tokens[i + 1]?.value === '(') {
        let paren = 0
        let condEnd = -1
        for (let j = i + 1; j < tokens.length; j++) {
          if (!tokens[j]!.literal && tokens[j]!.value === '(') paren++
          else if (!tokens[j]!.literal && tokens[j]!.value === ')' && --paren === 0) { condEnd = j; break }
        }
        if (condEnd > i + 1) markStatement(condEnd + 1)
      } else if (tok.value === 'else') {
        if (!tokens[i + 1]?.literal && tokens[i + 1]?.value === 'if') continue
        markStatement(i + 1)
      } else if ((tok.value === '&' && !tokens[i + 1]?.literal && tokens[i + 1]?.value === '&')
        || (tok.value === '|' && !tokens[i + 1]?.literal && tokens[i + 1]?.value === '|')) {
        markStatement(i + 2)
      } else if (tok.value === '?') {
        // Guard ternary consequent/alternate (not optional chaining `?.` or nullish coalescing `??` handled below).
        const nextVal = tokens[i + 1]?.value
        if (tokens[i + 1]?.literal || (nextVal !== '.' && nextVal !== '?' && nextVal !== ':')) {
          markStatement(i + 1)
        }
      }
    }
    return mask
  }
  // Python: mark indented suites and same-line bodies of `if`/`elif`/`else`, plus `and`/`or` guards.
  const lineInfo = (offset: number): { lineStart: number; indent: number } => {
    const nl = source.lastIndexOf('\n', offset - 1)
    const lineStart = nl < 0 ? 0 : nl + 1
    let indent = 0
    while (lineStart + indent < source.length && (source[lineStart + indent] === ' ' || source[lineStart + indent] === '\t')) indent++
    return { lineStart, indent }
  }
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i]!
    if (tok.literal) continue
    if (tok.value === 'if' || tok.value === 'elif' || tok.value === 'else') {
      const header = lineInfo(tok.offset)
      // Must begin a statement at line start (not a comprehension/inline expression; inline `a if c else b` is handled below).
      const atLineStart = i === 0 || source.slice(tokens[i - 1]!.offset, tok.offset).includes('\n')
      if (!atLineStart) continue
      let paren = 0, bracket = 0, brace = 0, colonIdx = -1
      for (let j = i + 1; j < tokens.length; j++) {
        const t = tokens[j]!
        if (!t.literal) {
          if (t.value === '(') paren++
          else if (t.value === ')') paren = Math.max(0, paren - 1)
          else if (t.value === '[') bracket++
          else if (t.value === ']') bracket = Math.max(0, bracket - 1)
          else if (t.value === '{') brace++
          else if (t.value === '}') brace = Math.max(0, brace - 1)
          else if (t.value === ':' && paren === 0 && bracket === 0 && brace === 0) { colonIdx = j; break }
        }
      }
      if (colonIdx < 0) continue
      const colonLine = lineInfo(tokens[colonIdx]!.offset).lineStart
      let k = colonIdx + 1
      if (k < tokens.length && lineInfo(tokens[k]!.offset).lineStart === colonLine) {
        // Same-line suite: `if cond: await robo.finish(...)`
        while (k < tokens.length && lineInfo(tokens[k]!.offset).lineStart === colonLine) { mask[k] = 1; k++ }
      } else {
        // Indented block suite
        while (k < tokens.length && lineInfo(tokens[k]!.offset).indent > header.indent) { mask[k] = 1; k++ }
      }
    } else if (tok.value === 'and' || tok.value === 'or') {
      const lineStart = lineInfo(tok.offset).lineStart
      for (let k = i + 1; k < tokens.length && lineInfo(tokens[k]!.offset).lineStart === lineStart; k++) mask[k] = 1
    }
  }
  return mask
}

function realDirectory(dir: string | undefined): string | undefined {
  if (!dir || !isAbsolute(dir) || dir.includes('\0')) return undefined
  try {
    const real = realpathSync(dir)
    return lstatSync(real).isDirectory() ? real : undefined
  } catch { return undefined }
}

type ConfinedFileResult = { readonly status: 'found'; readonly file: string } | { readonly status: 'missing' } | { readonly status: 'rejected' }
type ResolveModuleResult = { readonly status: 'found'; readonly module: ResolvedModule } | { readonly status: 'missing' } | { readonly status: 'rejected' }

function confinedFile(root: string, candidate: string): ConfinedFileResult {
  if (!candidate || candidate.includes('\0')) return { status: 'rejected' }
  let linkStat
  try { linkStat = lstatSync(candidate) } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'ENOENT' ? { status: 'missing' } : { status: 'rejected' }
  }
  try {
    const real = realpathSync(candidate)
    const st = linkStat.isSymbolicLink() ? lstatSync(real) : linkStat
    if (!st.isFile() || st.size > MAX_MODULE_BYTES) return { status: 'rejected' }
    const rel = relative(root, real)
    if (!rel || isAbsolute(rel) || rel === '..' || rel.startsWith(`..${sep}`)) return { status: 'rejected' }
    return { status: 'found', file: real }
  } catch { return { status: 'rejected' } }
}

function candidateModulePaths(base: string, language: 'typescript' | 'python'): string[] {
  if (language === 'python') {
    if (base.endsWith('.py')) return [base]
    return [`${base}.py`, join(base, '__init__.py')]
  }
  if (/\.(?:ts|tsx|mts|cts)$/.test(base)) return [base]
  if (base.endsWith('.js')) return [base, `${base.slice(0, -3)}.ts`, `${base.slice(0, -3)}.tsx`]
  if (base.endsWith('.mjs')) return [base, `${base.slice(0, -4)}.mts`, `${base.slice(0, -4)}.ts`]
  if (base.endsWith('.cjs')) return [base, `${base.slice(0, -4)}.cts`, `${base.slice(0, -4)}.ts`]
  return [`${base}.ts`, `${base}.mts`, `${base}.js`, `${base}.mjs`, join(base, 'index.ts'), join(base, 'index.js')]
}

function resolveModuleFile(
  spec: string,
  language: 'typescript' | 'python',
  roots: readonly string[],
  current?: ResolvedModule,
): ResolveModuleResult {
  if (!spec || spec.includes('\0') || isAbsolute(spec) || /^[a-z]+:/i.test(spec)) return { status: 'rejected' }
  const isRel = spec === '.' || spec === '..' || spec.startsWith('./') || spec.startsWith('../')
  const search: readonly { baseDir: string; root: string }[] = isRel
    ? (current ? [{ baseDir: dirname(current.file), root: current.root }] : roots.map(root => ({ baseDir: root, root })))
    : (current
      ? [{ baseDir: current.root, root: current.root }, ...roots.filter(r => r !== current.root).map(root => ({ baseDir: root, root }))]
      : roots.map(root => ({ baseDir: root, root })))
  let sawRejected = false
  for (const { baseDir, root } of search) {
    const base = resolve(baseDir, spec)
    for (const candidate of candidateModulePaths(base, language)) {
      const checked = confinedFile(root, candidate)
      if (checked.status === 'found') return { status: 'found', module: { file: checked.file, root } }
      if (checked.status === 'rejected') sawRejected = true
    }
  }
  return sawRejected ? { status: 'rejected' } : { status: 'missing' }
}

function isStaticSkillSpec(spec: string): boolean {
  if (!spec || spec.includes('\0') || isAbsolute(spec) || /^[a-z]+:/i.test(spec)) return false
  const normalized = posix.normalize(spec.replace(/\\/g, '/'))
  if (normalized === '..' || normalized.startsWith('../') || normalized.startsWith('/')) return false
  const parts = normalized.split('/')
  return parts.length >= 2 && STATIC_SKILL_LAYERS.has(parts[0]!)
}

function exportedFunctionNames(source: string, language: 'typescript' | 'python'): string[] {
  const names = new Set<string>()
  if (language === 'python') {
    for (const match of source.matchAll(/^(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/gm)) {
      if (match[1] && !match[1].startsWith('_')) names.add(match[1])
    }
    return [...names]
  }
  const tokens = programTokens(source, 'typescript')
  let depth = 0
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]!
    if (token.literal) continue
    if (token.value === '{') { depth++; continue }
    if (token.value === '}') { if (depth > 0) depth--; continue }
    if (depth !== 0 || token.value !== 'export') continue
    let j = i + 1
    if (tokens[j] && !tokens[j]!.literal && tokens[j]!.value === 'default') j++
    if (tokens[j] && !tokens[j]!.literal && tokens[j]!.value === 'async') j++
    if (tokens[j] && !tokens[j]!.literal && tokens[j]!.value === 'function'
      && tokens[j + 1] && !tokens[j + 1]!.literal && JS_IDENT.test(tokens[j + 1]!.value)) {
      names.add(tokens[j + 1]!.value)
    } else if (tokens[j] && !tokens[j]!.literal && ['const', 'let', 'var'].includes(tokens[j]!.value)
      && tokens[j + 1] && !tokens[j + 1]!.literal && JS_IDENT.test(tokens[j + 1]!.value)) {
      names.add(tokens[j + 1]!.value)
    }
  }
  return [...names]
}

function indexEvolutionFunctions(
  repoRoot: string,
  language: 'typescript' | 'python',
  layers: readonly string[],
): Map<string, string | 'ambiguous'> {
  const index = new Map<string, string | 'ambiguous'>()
  const ext = language === 'python' ? '.py' : '.ts'
  let visited = 0
  const walk = (dir: string, depth: number): void => {
    if (depth > MAX_MODULE_DEPTH || visited >= MAX_REPO_FILES) return
    let entries
    try { entries = readdirSync(dir, { withFileTypes: true }) } catch { return }
    for (const entry of entries) {
      if (visited >= MAX_REPO_FILES) return
      if (entry.isSymbolicLink() || entry.name.startsWith('.') || entry.name === '__pycache__' || entry.name === '__init__.py') continue
      const full = join(dir, entry.name)
      if (entry.isDirectory()) {
        if (LAYER_IDENT.test(entry.name)) walk(full, depth + 1)
      } else if (entry.isFile() && entry.name.endsWith(ext)) {
        const checked = confinedFile(repoRoot, full)
        if (checked.status !== 'found') continue
        const file = checked.file
        visited++
        let source: string
        try { source = readFileSync(file, 'utf8') } catch { continue }
        for (const name of exportedFunctionNames(source, language)) {
          const existing = index.get(name)
          if (existing === undefined) index.set(name, file)
          else if (existing !== file) index.set(name, 'ambiguous')
        }
      }
    }
  }
  for (const layer of layers) {
    if (LAYER_IDENT.test(layer)) walk(join(repoRoot, layer), 0)
  }
  return index
}

function extractPythonStubNames(source: string): Set<string> {
  const names = new Set<string>()
  const lines = source.split(/\r?\n/)
  for (let i = 0; i < lines.length; i++) {
    const defMatch = /^([ \t]*)(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/.exec(lines[i]!)
    if (!defMatch) continue
    const baseIndent = defMatch[1]!.replace(/\t/g, '    ').length
    const fnName = defMatch[2]!
    // Walk from the opening '(' to find the header-closing ':'.
    let depth = 0
    let headerLine = i
    let colonPos = -1
    outer: for (let r = i; r < lines.length; r++) {
      const line = lines[r]!
      let quote: string | null = null
      for (let c = (r === i ? defMatch[0]!.length - 1 : 0); c < line.length; c++) {
        const ch = line[c]!
        if (quote) {
          if (ch === '\\') { c++; continue }
          if (line.startsWith(quote, c)) { c += quote.length - 1; quote = null }
          continue
        }
        if (ch === '#') break
        if (ch === '"' || ch === "'") {
          quote = line.startsWith(ch.repeat(3), c) ? ch.repeat(3) : ch
          c += quote.length - 1
          continue
        }
        if (ch === '(' || ch === '[' || ch === '{') depth++
        else if (ch === ')' || ch === ']' || ch === '}') depth = Math.max(0, depth - 1)
        else if (ch === ':' && depth === 0) { headerLine = r; colonPos = c; break outer }
      }
    }
    if (colonPos < 0) continue
    const trailing = lines[headerLine]!.slice(colonPos + 1).replace(/#.*$/, '').trim()
    if (trailing) {
      if (trailing === '...' || trailing === 'pass') names.add(fnName)
      continue
    }
    // Scan indented body lines: allow optional docstring + single `...` or `pass` statement.
    let sawStubMarker = false
    let sawOther = false
    let inDocQuote: string | null = null
    let sawDocstring = false
    for (let r = headerLine + 1; r < lines.length; r++) {
      const raw = lines[r]!
      const trimmed = raw.trim()
      if (inDocQuote) {
        if (raw.includes(inDocQuote)) inDocQuote = null
        continue
      }
      if (!trimmed || trimmed.startsWith('#')) continue
      const indent = raw.match(/^[ \t]*/)![0]!.replace(/\t/g, '    ').length
      if (indent <= baseIndent) break
      const stmt = trimmed.replace(/\s+#.*$/, '').trim()
      if (!sawDocstring && !sawStubMarker && (stmt.startsWith('"""') || stmt.startsWith("'''") || stmt.startsWith('"') || stmt.startsWith("'"))) {
        sawDocstring = true
        const q = stmt.startsWith('"""') ? '"""' : stmt.startsWith("'''") ? "'''" : stmt[0]!
        const rest = stmt.slice(q.length)
        if (!rest.includes(q)) inDocQuote = q
        continue
      }
      if (!sawStubMarker && (stmt === '...' || stmt === 'pass')) {
        sawStubMarker = true
        continue
      }
      sawOther = true
      break
    }
    if (sawStubMarker && !sawOther && !inDocQuote) names.add(fnName)
  }
  return names
}

function extractEvolutionDirectives(source: string, language: 'typescript' | 'python'): {
  declaredSkills: Set<string>
  improvedSkills: Set<string>
} {
  const declaredSkills = new Set<string>()
  const improvedSkills = new Set<string>()
  const improveMarker = language === 'python' ? /^\s*#\s*@improve\s+([A-Za-z_$][A-Za-z0-9_$/.]*)/ : /^\s*\/\/\s*@improve\s+([A-Za-z_$][A-Za-z0-9_$/.]*)/
  for (const line of source.split(/\r?\n/)) {
    const improve = improveMarker.exec(line)
    if (improve) {
      const target = improve[1]!
      const symbol = target.includes('.') ? target.slice(target.lastIndexOf('.') + 1) : target
      if (JS_IDENT.test(symbol)) improvedSkills.add(symbol)
    }
  }
  if (language === 'python') {
    for (const name of extractPythonStubNames(source)) declaredSkills.add(name)
  } else {
    const tokens = programTokens(source, 'typescript')
    for (let i = 0; i < tokens.length; i++) {
      if (tokens[i]!.literal || tokens[i]!.value !== 'declare') continue
      let j = i + 1
      if (tokens[j] && !tokens[j]!.literal && tokens[j]!.value === 'async') j++
      if (tokens[j] && !tokens[j]!.literal && tokens[j]!.value === 'function'
        && tokens[j + 1] && !tokens[j + 1]!.literal && JS_IDENT.test(tokens[j + 1]!.value)) {
        declaredSkills.add(tokens[j + 1]!.value)
      }
    }
  }
  return { declaredSkills, improvedSkills }
}

/** Positive evidence of an exposed action; observations, finish, comments and opaque calls opt out. */
export function containsPhysicalAction(
  ready: RobotReady,
  code: string,
  language: 'typescript' | 'python',
  options?: PhysicalActionOptions,
): boolean {
  const methods = interfaceTools(ready)
  const exposed = new Set(methods.filter(tool => tool.kind === 'method').map(tool => tool.name))
  const physical = (name: string): boolean => PHYSICAL_METHODS.has(name) && (!methods.length || exposed.has(name))
  const workspaceRoot = realDirectory(options?.workspace ?? ready.workspace)
  const evolutionActive = Boolean(options?.evolutionRepoDir?.trim())
  const evolutionRepoRoot = realDirectory(options?.evolutionRepoDir)
  const roots = [workspaceRoot, evolutionRepoRoot].filter((root, idx, arr): root is string => !!root && arr.indexOf(root) === idx)
  const layers = options?.evolutionLayers?.length ? options.evolutionLayers : DEFAULT_EVOLUTION_LAYERS
  let repoFunctions: Map<string, string | 'ambiguous'> | undefined
  const getRepoFunctions = (): Map<string, string | 'ambiguous'> => {
    if (!repoFunctions) {
      repoFunctions = evolutionRepoRoot ? indexEvolutionFunctions(evolutionRepoRoot, language, layers) : new Map()
    }
    return repoFunctions
  }
  const fileCache = new Map<string, ActionScanOutcome>()
  const visiting = new Set<string>()

  const inspectFile = (target: ResolvedModule, depth: number): ActionScanOutcome => {
    const cached = fileCache.get(target.file)
    if (cached !== undefined) return cached
    if (depth > MAX_MODULE_DEPTH || visiting.has(target.file)) return 'none'
    let source: string
    try { source = readFileSync(target.file, 'utf8') } catch { return 'none' }
    visiting.add(target.file)
    try {
      const outcome = inspectSource(source, depth, target)
      fileCache.set(target.file, outcome)
      return outcome
    } finally {
      visiting.delete(target.file)
    }
  }

  const evaluateModule = (
    binding: ImportedBinding,
    memberAccess: boolean,
    depth: number,
    current?: ResolvedModule,
  ): ActionScanOutcome => {
    const specs = memberAccess && binding.subSpec
      ? [binding.subSpec, binding.spec]
      : (binding.subSpec ? [binding.spec, binding.subSpec] : [binding.spec])
    let rejected = false
    for (const spec of specs) {
      const resolved = resolveModuleFile(spec, language, roots, current)
      if (resolved.status === 'found') return inspectFile(resolved.module, depth + 1)
      if (resolved.status === 'rejected') rejected = true
    }
    if (!rejected && depth === 0 && specs.some(isStaticSkillSpec)) return 'action'
    return 'none'
  }

  const inspectSource = (source: string, depth: number, current?: ResolvedModule): ActionScanOutcome => {
    const tokens = programTokens(source, language)
    const conditionalMask = conditionalTokenMask(source, tokens, language)
    const aliases = new Map<string, string>([['tools', '@tools'], ['robo', '@robo']])
    const importedBindings = new Map<string, ImportedBinding>()
    const dottedModules = new Map<string, string>()
    const reExports: string[] = []
    const localDefs = new Set<string>()
    const evolutionDirectives = depth === 0 && evolutionActive
      ? extractEvolutionDirectives(source, language)
      : { declaredSkills: new Set<string>(), improvedSkills: new Set<string>() }
    const value = (index: number): string | undefined => tokens[index]?.value
    const isIdent = (index: number): boolean => !!tokens[index] && !tokens[index]!.literal && JS_IDENT.test(tokens[index]!.value)

    if (depth === 0 && evolutionActive) {
      for (let i = 0; i < tokens.length; i++) {
        if (tokens[i]!.literal) continue
        const tok = value(i)
        if (language === 'typescript') {
          if (tok === 'function' && isIdent(i + 1)) {
            const prev = value(i - 1) === 'async' ? value(i - 2) : value(i - 1)
            if (prev !== 'declare') localDefs.add(value(i + 1)!)
          } else if (tok === 'class' && isIdent(i + 1)) {
            localDefs.add(value(i + 1)!)
          } else if ((tok === 'const' || tok === 'let' || tok === 'var') && isIdent(i + 1)) {
            localDefs.add(value(i + 1)!)
          }
        } else if (tok === 'def' || tok === 'class') {
          if (isIdent(i + 1) && !(tok === 'def' && evolutionDirectives.declaredSkills.has(value(i + 1)!))) {
            localDefs.add(value(i + 1)!)
          }
        }
      }
    }

    const reference = (index: number): { binding: string; end: number } | undefined => {
      if (tokens[index]?.literal) return undefined
      const binding = aliases.get(value(index) ?? '')
      if (!binding) return undefined
      if (binding !== '@tools' && binding !== '@robo') return { binding, end: index + 1 }
      if (value(index + 1) === '.' && tokens[index + 2] && !tokens[index + 2]!.literal) {
        return { binding: value(index + 2)!, end: index + 3 }
      }
      if (value(index + 1) === '[' && tokens[index + 2]?.literal && value(index + 3) === ']') {
        return { binding: value(index + 2)!, end: index + 4 }
      }
      return { binding, end: index + 1 }
    }

    let action = false
    for (let i = 0; i < tokens.length; i++) {
      if (tokens[i]!.literal || value(i - 1) === '.') continue

      // Static ES imports and barrel re-exports in TypeScript.
      if (language === 'typescript' && value(i) === 'import' && value(i + 1) !== '(') {
        const typeOnly = !tokens[i + 1]?.literal && value(i + 1) === 'type'
          && value(i + 2) !== 'from' && value(i + 2) !== ','
        let fromIdx = -1
        for (let k = i + 1; k < tokens.length; k++) {
          if (!tokens[k]!.literal && value(k) === ';') break
          if (!tokens[k]!.literal && value(k) === 'from' && tokens[k + 1]?.literal) {
            fromIdx = k
            break
          }
        }
        if (fromIdx > i) {
          const spec = tokens[fromIdx + 1]!.value
          if (!typeOnly) {
            for (let j = i + 1; j < fromIdx; j++) {
              if (tokens[j]!.literal || value(j) === ',') continue
              if (value(j) === '*' && value(j + 1) === 'as' && isIdent(j + 2)) {
                importedBindings.set(value(j + 2)!, { spec, namespace: true })
                j += 2
              } else if (value(j) === '{') {
                const close = tokens.findIndex((token, index) => index > j && index < fromIdx && !token.literal && token.value === '}')
                const limit = close > j ? close : fromIdx
                for (let m = j + 1; m < limit; m++) {
                  if (tokens[m]!.literal || value(m) === ',') continue
                  if (value(m) === 'type' && isIdent(m + 1) && value(m + 1) !== 'as') {
                    m++
                    if (value(m + 1) === 'as' && isIdent(m + 2)) m += 2
                    continue
                  }
                  if (isIdent(m)) {
                    const alias = value(m + 1) === 'as' && isIdent(m + 2) ? value(m + 2)! : value(m)!
                    importedBindings.set(alias, { spec })
                    if (value(m + 1) === 'as' && isIdent(m + 2)) m += 2
                  }
                }
                j = limit
              } else if (isIdent(j)) {
                importedBindings.set(value(j)!, { spec })
              }
            }
          }
          i = fromIdx + 1
          continue
        }
      }

      if (language === 'typescript' && depth > 0 && value(i) === 'export') {
        const typeOnly = !tokens[i + 1]?.literal && value(i + 1) === 'type'
        let fromIdx = -1
        for (let k = i + 1; k < tokens.length; k++) {
          if (!tokens[k]!.literal && value(k) === ';') break
          if (!tokens[k]!.literal && value(k) === 'from' && tokens[k + 1]?.literal) {
            fromIdx = k
            break
          }
        }
        if (fromIdx > i && !typeOnly) {
          reExports.push(tokens[fromIdx + 1]!.value)
          i = fromIdx + 1
          continue
        }
      }

      // Static Python imports: `from pkg.mod import fn [as alias]` and `import pkg.mod [as alias]`.
      if (language === 'python' && value(i) === 'from') {
        let j = i + 1
        let dots = 0
        while (j < tokens.length && !tokens[j]!.literal && value(j) === '.') { dots++; j++ }
        const segments: string[] = []
        if (isIdent(j)) {
          segments.push(value(j)!)
          j++
          while (j + 1 < tokens.length && !tokens[j]!.literal && value(j) === '.' && isIdent(j + 1)) {
            segments.push(value(j + 1)!)
            j += 2
          }
        }
        if (!tokens[j]?.literal && value(j) === 'import') {
          j++
          const prefix = dots === 0 ? '' : dots === 1 ? './' : '../'.repeat(dots - 1)
          const modPath = segments.join('/')
          const spec = prefix
            ? (modPath ? `${prefix}${modPath}` : (dots === 1 ? '.' : '../'.repeat(dots - 1).slice(0, -1)))
            : modPath
          const parenthesized = !tokens[j]?.literal && value(j) === '('
          if (parenthesized) j++
          while (j < tokens.length) {
            if (parenthesized && !tokens[j]!.literal && value(j) === ')') { j++; break }
            if (!isIdent(j)) {
              if (!tokens[j]!.literal && value(j) === '*') j++
              break
            }
            const orig = value(j)!
            j++
            let alias = orig
            if (!tokens[j]?.literal && value(j) === 'as' && isIdent(j + 1)) {
              alias = value(j + 1)!
              j += 2
            }
            const subSpec = spec === '.' ? `./${orig}` : spec ? `${spec}/${orig}` : orig
            importedBindings.set(alias, { spec, subSpec, namespace: true })
            if (!tokens[j]?.literal && value(j) === ',') { j++; continue }
            if (parenthesized && !tokens[j]?.literal && value(j) === ')') { j++; break }
            break
          }
          i = j - 1
          continue
        }
      }

      if (language === 'python' && value(i) === 'import') {
        let j = i + 1
        while (j < tokens.length && isIdent(j)) {
          const segments: string[] = [value(j)!]
          j++
          while (j + 1 < tokens.length && !tokens[j]!.literal && value(j) === '.' && isIdent(j + 1)) {
            segments.push(value(j + 1)!)
            j += 2
          }
          const dotted = segments.join('.')
          const spec = segments.join('/')
          if (!tokens[j]?.literal && value(j) === 'as' && isIdent(j + 1)) {
            importedBindings.set(value(j + 1)!, { spec, namespace: true })
            j += 2
          } else {
            dottedModules.set(dotted, spec)
            if (segments.length === 1) importedBindings.set(segments[0]!, { spec, namespace: true })
          }
          if (!tokens[j]?.literal && value(j) === ',') { j++; continue }
          break
        }
        if (j > i + 1) { i = j - 1; continue }
      }

      // Plain aliases are followed in source order; reassignment invalidates the old binding.
      if (JS_IDENT.test(value(i)!) && value(i + 1) === '=' && value(i + 2) !== '='
        && value(i - 1) !== '.' && value(i - 1) !== '=') {
        const targetName = value(i)!
        const ref = reference(i + 2)
        aliases.delete(targetName)
        importedBindings.delete(targetName)
        if (ref && value(ref.end) !== '(') {
          aliases.set(targetName, ref.binding)
        } else if (language === 'typescript' && value(i + 2) === 'require' && value(i + 3) === '('
          && tokens[i + 4]?.literal && value(i + 5) === ')') {
          importedBindings.set(targetName, { spec: tokens[i + 4]!.value, namespace: true })
        } else if (isIdent(i + 2) && importedBindings.has(value(i + 2)!)) {
          const bound = importedBindings.get(value(i + 2)!)!
          if (value(i + 3) !== '(' && value(i + 3) !== '.') importedBindings.set(targetName, bound)
          else if (bound.namespace && value(i + 3) === '.' && isIdent(i + 4) && value(i + 5) !== '(') {
            importedBindings.set(targetName, { spec: bound.subSpec ?? bound.spec })
          }
        }
      }

      // Registered TypeScript object destructuring, including renamed methods and CommonJS require().
      if (value(i) === '{' && ['const', 'let', 'var'].includes(value(i - 1) ?? '')) {
        const end = tokens.findIndex((token, index) => index > i && token.value === '}')
        const root = end > i && value(end + 1) === '=' ? reference(end + 2) : undefined
        if (root?.binding === '@tools' || root?.binding === '@robo') {
          for (let j = i + 1; j < end; j++) {
            const member = value(j)!
            if (value(j - 1) !== '{' && value(j - 1) !== ',') continue
            const alias = value(j + 1) === ':' ? value(j + 2) : member
            if (alias) { aliases.set(alias, member); importedBindings.delete(alias) }
          }
        } else if (language === 'typescript' && end > i && value(end + 1) === '=' && value(end + 2) === 'require'
          && value(end + 3) === '(' && tokens[end + 4]?.literal && value(end + 5) === ')') {
          const spec = tokens[end + 4]!.value
          for (let j = i + 1; j < end; j++) {
            const member = value(j)!
            if (value(j - 1) !== '{' && value(j - 1) !== ',') continue
            const alias = value(j + 1) === ':' ? value(j + 2) : member
            if (alias) { importedBindings.set(alias, { spec }); aliases.delete(alias) }
          }
        }
      }

      const ref = reference(i)
      if (ref && value(ref.end) === '(') {
        if (ref.binding === 'finish' || ref.binding === 'mcp__pyrualean__finish') {
          if (!conditionalMask[i]) return 'finish'
          continue
        }
        if (physical(ref.binding)) action = true
        if (ref.binding === 'mcp__pyrualean__robot_call' && value(ref.end + 1) === '{') {
          // The MCP call names its robot method in the first argument object, never in arbitrary strings.
          let braceDepth = 0
          for (let j = ref.end + 1; j < tokens.length; j++) {
            if (['{', '[', '('].includes(value(j)!)) braceDepth++
            if (['}', ']', ')'].includes(value(j)!)) { if (--braceDepth === 0) break }
            if (braceDepth === 1 && value(j) === 'method' && value(j + 1) === ':' && tokens[j + 2]?.literal
              && physical(value(j + 2)!)) action = true
          }
        }
        continue
      }

      // Check invocations of statically imported workspace or evolved skill bindings.
      const bound = importedBindings.get(value(i) ?? '')
      if (bound) {
        const directCall = value(i + 1) === '('
        const memberCall = Boolean(bound.namespace && (
          (value(i + 1) === '.' && isIdent(i + 2) && value(i + 3) === '(')
          || (value(i + 1) === '[' && tokens[i + 2]?.literal && value(i + 3) === ']' && value(i + 4) === '(')
        ))
        if (directCall || memberCall) {
          const outcome = evaluateModule(bound, memberCall, depth, current)
          if (outcome === 'finish') return 'finish'
          if (outcome === 'action') action = true
          continue
        }
      }

      // Check Python dotted module invocations: `import skills.grasp_box; skills.grasp_box.grasp_box(...)`.
      if (language === 'python' && dottedModules.size && isIdent(i) && value(i + 1) === '.') {
        let j = i
        let dotted = value(j)!
        while (j + 2 < tokens.length && !tokens[j + 1]!.literal && value(j + 1) === '.' && isIdent(j + 2)) {
          const matchedSpec = dottedModules.get(dotted)
          if (matchedSpec && value(j + 3) === '(') {
            const outcome = evaluateModule({ spec: matchedSpec, namespace: true }, true, depth, current)
            if (outcome === 'finish') return 'finish'
            if (outcome === 'action') action = true
            break
          }
          j += 2
          dotted += `.${value(j)!}`
        }
      }

      // Check invocations of newly declared or @improve'd Code Evolution skills in the composition.
      if (evolutionActive && depth === 0 && isIdent(i) && value(i + 1) === '('
        && value(i - 1) !== 'function' && value(i - 1) !== 'def' && !localDefs.has(value(i)!)) {
        const name = value(i)!
        if (evolutionDirectives.declaredSkills.has(name)) {
          action = true
          continue
        }
        if (evolutionDirectives.improvedSkills.has(name)) {
          if (evolutionRepoRoot) {
            const targetFile = getRepoFunctions().get(name)
            if (targetFile && targetFile !== 'ambiguous') {
              const outcome = inspectFile({ file: targetFile, root: evolutionRepoRoot }, depth + 1)
              if (outcome === 'finish') return 'finish'
            }
          }
          action = true
          continue
        }
      }

      // Check bare invocations of unambiguous persisted Code Evolution repository functions.
      if (evolutionRepoRoot && (depth === 0 || current?.root === evolutionRepoRoot)
        && isIdent(i) && value(i + 1) === '(' && value(i - 1) !== 'function' && value(i - 1) !== 'def'
        && !localDefs.has(value(i)!)) {
        const targetFile = getRepoFunctions().get(value(i)!)
        if (targetFile && targetFile !== 'ambiguous') {
          const outcome = inspectFile({ file: targetFile, root: evolutionRepoRoot }, depth + 1)
          if (outcome === 'finish') return 'finish'
          if (outcome === 'action') action = true
        }
      }
    }

    for (const spec of reExports) {
      const resolved = resolveModuleFile(spec, language, roots, current)
      if (resolved.status !== 'found') continue
      const outcome = inspectFile(resolved.module, depth + 1)
      if (outcome === 'finish') return 'finish'
      if (outcome === 'action') action = true
    }

    return action ? 'action' : 'none'
  }

  return inspectSource(code, 0) === 'action'
}

export class EpisodeGate {
  readonly embodied: { terminal: boolean; reason: string | null } = { terminal: false, reason: null }
  finish: Finish | null = null
  stopReason: string | null = null
  admittedGenerations = 0
  executions = 0
  admittedSpeculativeExecutions = 0
  private speculativeCall: string | undefined
  runCodeCalls = 0
  robotCalls = 0
  deadlineMs: number
  absoluteDeadlineMs: number
  rateLimitUnresolved = false
  readonly names: readonly string[]
  /** Interface-v3 PTC tools record their own host responses through recordRobot. */
  readonly selfRecording: boolean
  private readonly prefix: string
  constructor(readonly ready: RobotReady) {
    this.deadlineMs = ready.deadline_ms
    this.absoluteDeadlineMs = ready.absolute_deadline_ms
    this.names = surfaceNames(ready)
    const iface = surfaceInterface(ready)
    this.selfRecording = iface === 'registered' || iface === 'injected'
    this.prefix = iface === 'mcp' ? 'mcp__pyrualean__' : ''
  }

  close(reason: string): void { this.stopReason ??= reason }
  effectiveDeadline(): number { return Math.min(this.deadlineMs, this.absoluteDeadlineMs, this.ready.absolute_deadline_ms) }
  updateClock(clock: { deadline_ms: number; absolute_deadline_ms: number; rate_limit_unresolved: boolean }): void {
    this.deadlineMs = clock.deadline_ms
    this.absoluteDeadlineMs = clock.absolute_deadline_ms
    this.rateLimitUnresolved ||= clock.rate_limit_unresolved
    if (this.rateLimitUnresolved) this.close('rate_limit_unresolved')
  }
  denial(now = Date.now()): string | undefined {
    if (this.finish !== null) return 'episode_closed:finished'
    if (now >= this.effectiveDeadline()) this.close(this.rateLimitUnresolved ? 'rate_limit_unresolved' : 'deadline')
    return this.stopReason === null ? undefined : `episode_closed:${this.stopReason}`
  }
  admitStep(now = Date.now()): boolean {
    if (this.denial(now)) return false
    if (this.admittedGenerations >= this.ready.max_turns) { this.close('generation_limit'); return false }
    this.admittedGenerations++
    return true
  }
  canExecuteSpeculative(now = Date.now()): boolean {
    return !this.denial(now) && !this.embodied.terminal && this.executions < this.ready.max_executions
  }
  reserveSpeculative(callId: string): void { this.speculativeCall = callId }
  takeSpeculative(callId: string): boolean {
    const matched = this.speculativeCall !== undefined && this.speculativeCall === callId
    if (matched) this.speculativeCall = undefined
    return matched
  }
  admitTool(name: string, nested: boolean, now = Date.now()): string | undefined {
    const denied = this.denial(now)
    if (denied) return denied
    if (this.ready.mode === 'ptc') {
      if (name === 'run_code' && !nested || nested && this.names.includes(name)) return undefined
    } else if (!nested && this.names.includes(name)) return undefined
    return 'Tool is not callable on this episode execution surface'
  }
  get finishName(): string { return `${this.prefix}finish` }
  /** Validate one host response's episode evidence; false closes the episode. */
  private episodeEvidence(response: Record<string, unknown>): boolean {
    const episode = response.episode
    if (this.ready.mode === 'ptc' || episode !== undefined) {
      if (!isRecord(episode) || episode.id !== this.ready.episode_id || typeof episode.terminal !== 'boolean'
        || (episode.terminal ? !TERMINAL_REASONS.includes(String(episode.reason)) : episode.reason !== null)) {
        this.close('invalid_robot_response'); return false
      }
      if (episode.terminal) { this.embodied.terminal = true; this.embodied.reason = String(episode.reason) }
    }
    return true
  }
  /** Interface-v3 PTC: one host response from a natively registered tool. */
  recordRobot(kind: InterfaceTool['kind'], response: Record<string, unknown> | undefined): Finish | undefined {
    if (kind !== 'finish') this.robotCalls++
    if (response === undefined) { this.close('robot_transport_error'); return undefined }
    if (!this.episodeEvidence(response) || kind !== 'finish') return undefined
    const declaration = finishFrom(this.ready, response)
    if (declaration) { this.finish = declaration; this.close('finished') }
    return declaration
  }
  observe(name: string, result: unknown, args?: unknown): void {
    if (this.selfRecording || name === 'run_code' || !this.names.includes(name)) return
    if (name === `${this.prefix}robot_call` || name === `${this.prefix}robot_get`) this.robotCalls++
    if (this.ready.mode === 'direct' && name === this.finishName) {
      const declaration = successfulFinish(this.ready, result, args)
      if (declaration) { this.finish = declaration; this.close('finished'); return }
    }
    const response = robotResponse(result)
    if (this.ready.mode === 'direct') {
      // Native tool errors are recoverable. Pure feedback can be prefix-cut
      // (not valid JSON), so it is not evidence of a transport failure.
      if (isRecord(result) && result.isError === true) return
      if (name === `${this.prefix}python`) {
        const cell = response?.cell
        this.executions = Math.min(this.ready.max_executions,
          Number.isSafeInteger(cell) && (cell as number) > 0 ? Math.max(this.executions, cell as number) : this.executions + 1)
        if (!response) return
      }
    }
    if (response === undefined) { this.close('robot_transport_error'); return }
    if (!this.episodeEvidence(response)) return
    if (name === this.finishName) {
      const declaration = successfulFinish(this.ready, result)
      if (declaration) { this.finish = declaration; this.close('finished') }
    }
  }
  snapshot() {
    return {
      schema: 'pyrualean-dsh-policy-v2', mode: this.ready.mode, episode_id: this.ready.episode_id,
      surface_digest: this.ready.surface_digest, stop_reason: this.stopReason,
      finish: this.finish, embodied: { ...this.embodied },
      effective_deadline_ms: this.effectiveDeadline(), absolute_deadline_ms: this.absoluteDeadlineMs,
      rate_limit_unresolved: this.rateLimitUnresolved,
      counts: { admitted_generations: this.admittedGenerations, executions: this.executions,
        admitted_speculative_executions: this.admittedSpeculativeExecutions,
        run_code_calls: this.runCodeCalls, robot_calls: this.robotCalls },
    }
  }
}
