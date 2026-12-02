import { AsyncLocalStorage } from 'node:async_hooks'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import type { Model } from '@oh-my-pi/pi-ai'
import type { AuthStorage } from '@oh-my-pi/pi-ai/auth-storage'
import { registerOAuthProvider, type OAuthProviderInterface } from '@oh-my-pi/pi-ai/oauth'
import { buildModel } from '@oh-my-pi/pi-catalog/build'
import { toModelSpec } from '@oh-my-pi/pi-catalog/provider-models/bundled-references'
import type { FetchImpl } from '@oh-my-pi/pi-utils'
import type { ChatAttempt } from './chat-transport'
import { GatewayError, MAX_RESPONSE_BODY_BYTES, normalizeTailDeveloperMessages, readJsonBody, safeId, sessionCacheKey } from './gateway-policy'

export const SIWC_PROVIDER = 'openai-siwc-sg'
export const SIWC_MODEL = 'gpt-6-astra'
export const SIWC_BASE_URL = 'https://api.openai.com/v1'
export const SIWC_RESPONSES_URL = `${SIWC_BASE_URL}/responses`
export const SIWC_REASONING_EFFORT = 'high'
export type SiwcReasoningEffort = 'low' | 'high'
export const SIWC_POLICY = Object.freeze({
  schema: 'pyrualean-siwc-wire-v1', credential_namespace: SIWC_PROVIDER,
  api: 'openai-responses', protocol: 'https-responses-sse', method: 'POST', url: SIWC_RESPONSES_URL,
  model: SIWC_MODEL, reasoning_effort: SIWC_REASONING_EFFORT, redirect: 'error',
  credential_policy: 'one_stored_oauth_account_no_rotation',
})

export function siwcEvidence(codeEvolutionLow: boolean) {
  const efforts = codeEvolutionLow ? ['low', 'high'] : ['high']
  return { code_evolution_low: codeEvolutionLow, main_reasoning_effort: SIWC_REASONING_EFFORT,
    main_reasoning_efforts: efforts, main_auth_provider: SIWC_POLICY.credential_namespace, main_api: SIWC_POLICY.api,
    main_wire: codeEvolutionLow ? { ...SIWC_POLICY, reasoning_effort: 'request-local', reasoning_efforts: efforts,
      default_reasoning_effort: SIWC_REASONING_EFFORT, low_effort_scope: 'attributed_native_implementer_or_improver_uuidv4' } : SIWC_POLICY }
}

// Only the OAuth helper is loaded, never the plugin entrypoint, SG encoder or transport.
// Register on THIS pi-ai instance: the plugin's own dependency can be another instance.
// Runtime plugin loading: this optional user-installed module is absent on legacy-only hosts.
export async function registerSiwcOAuth() {
  const moduleUrl = pathToFileURL(join(homedir(), '.omp/plugins/node_modules/omp-codex-sg/src/siwc-auth.ts')).href
  const { createSiwcOAuth } = await import(moduleUrl)
  const oauth = createSiwcOAuth({
    appName: 'omp-codex-sg', redirectPort: 1455, manualInputOnly: false,
    alwaysDynamicClient: false, transport: 'http', baseUrl: SIWC_BASE_URL,
  }) as Omit<OAuthProviderInterface, 'id'>
  registerOAuthProvider({ ...oauth, id: SIWC_PROVIDER })
}

// Rebuild compat for the standard Responses API. Do not carry Codex transport
// headers, account routing, SG behavior, or a zero-price plugin catalog across.
export function siwcModel(reference: Model | undefined): Model<'openai-responses'> {
  if (!reference || reference.provider !== 'openai-codex' || reference.id !== SIWC_MODEL ||
      !reference.input.includes('image') || !reference.thinking?.efforts?.includes('high')) {
    throw new GatewayError(503, 'siwc_model_unavailable')
  }
  return buildModel({
    ...toModelSpec(reference), api: 'openai-responses', provider: SIWC_PROVIDER,
    baseUrl: SIWC_BASE_URL, requestModelId: SIWC_MODEL, preferWebsockets: false,
    headers: { 'Content-Encoding': 'identity' }, accountAccess: undefined,
    compat: { statefulResponses: false, storeResponses: false, supportsConfigurationUpdate: false },
    remoteCompaction: undefined, serviceTiers: [], serviceTierCost: undefined, omitMaxOutputTokens: true,
  })
}

// SIWC Preview's unsupported wire controls (not an SG prompt/output sanitizer).
const forbiddenFields = [
  'background', 'conversation', 'max_output_tokens', 'max_tool_calls', 'metadata', 'moderation',
  'multi_agent', 'prompt', 'prompt_cache_retention', 'prompt_cache_options', 'safety_identifier',
  'temperature', 'top_logprobs', 'top_p', 'truncation', 'user', 'service_tier', 'stream_options',
  'previous_response_id', 'stream_id', 'generate', 'type',
]
const object = (value: unknown): value is Record<string, any> => value !== null && typeof value === 'object' && !Array.isArray(value)

export const NATIVE_CODE_EVO_SESSION_RE = /^code-evo-(implementer|improver)-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
export const SUBMIT_MODULE_CODE_TOOL = 'submit_module_code'
export const SUBMIT_MODULE_CODE_LARK_GRAMMAR = String.raw`start: "SUMMARY: " SUMMARY_LINE ("\n---SOURCE---\n" source_body | "\n---EDITS---\n" edit_block ("\n" edit_block)*)
source_body: SOURCE_LINE ("\n" SOURCE_LINE)*
edit_block: EDIT_HEADER ("\n" EDIT_LINE)* "\n@@end"
SUMMARY_LINE: /[^\r\n]+/
EDIT_HEADER: /@@(replace [1-9][0-9]*#[ZPMQVRWSNKTXJBYH]{2}( [1-9][0-9]*#[ZPMQVRWSNKTXJBYH]{2})?|insert_after (0#BOF|[1-9][0-9]*#[ZPMQVRWSNKTXJBYH]{2})|insert_before [1-9][0-9]*#[ZPMQVRWSNKTXJBYH]{2})/
EDIT_LINE: /([^` + '`' + String.raw`@\r\n][^\r\n]*|@([^@\r\n][^\r\n]*)?|` + '`' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?|` + '``' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?)?/
SOURCE_LINE: /([^` + '`' + String.raw`\r\n][^\r\n]*|` + '`' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?|` + '``' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?)?/`

function hasNamedChatTool(tools: unknown, name: string): boolean {
  if (!Array.isArray(tools)) return false
  return tools.some(tool =>
    object(tool)
    && (tool.name === name || (object(tool.function) && tool.function.name === name)),
  )
}

function extractCustomToolInput(rawArguments: unknown): string {
  if (typeof rawArguments !== 'string') return ''
  try {
    const parsed = JSON.parse(rawArguments)
    if (object(parsed) && typeof parsed.input === 'string') return parsed.input
  } catch {
    /* Fall back to raw string. */
  }
  return rawArguments
}

/**
 * Resolve the gateway KV-cache session scope for SIWC chat requests.
 * High-effort isomorphic code-evolution forks share their episode's root Main Agent
 * session cache key (while preserving their own x-dsh-session-id attribution header);
 * low-effort forks stay isolated in their own cache namespace.
 */
export function resolveSiwcCacheSession(
  gatewaySessionId: string,
  headers: Headers,
  body: Record<string, any>,
  episodeRootSessions: Map<string, string>,
): string {
  const reqSession = safeId(headers.get('x-dsh-session-id'))
  const episodeId = safeId(headers.get('x-pyrua-episode'))
  const isCodeEvoChild = !!reqSession && NATIVE_CODE_EVO_SESSION_RE.test(reqSession)
  if (episodeId && reqSession && !isCodeEvoChild && !episodeRootSessions.has(episodeId)) {
    episodeRootSessions.set(episodeId, reqSession)
  }
  const sharedRootSession = isCodeEvoChild && episodeId && body.reasoning_effort !== 'low'
    ? episodeRootSessions.get(episodeId)
    : undefined
  return `${gatewaySessionId}:${sharedRootSession ?? reqSession ?? gatewaySessionId}`
}

export function prepareSiwcChat(body: Record<string, any>, session: string, headers: Headers, codeEvolutionLow: boolean): SiwcReasoningEffort {
  normalizeTailDeveloperMessages(body.messages)
  const sessionId = headers.get('x-dsh-session-id') ?? ''
  const role = headers.get('x-pyrua-role')
  const toolFree = body.tools === undefined || (Array.isArray(body.tools) && body.tools.length === 0)
  const isAttributedPrewrite = role === 'system1-prewrite' && !!safeId(sessionId) && toolFree
  const native = NATIVE_CODE_EVO_SESSION_RE.exec(sessionId)
  const isAttributedEvolution = !!native && (role === null || role === native[1])
  let effort: SiwcReasoningEffort = SIWC_REASONING_EFFORT
  if (body.reasoning_effort !== undefined && body.reasoning_effort !== SIWC_REASONING_EFFORT) {
    // Native fork.ts supplies implementer/improver UUIDv4 identity; read-only tool-free
    // system1-prewrite requests are also eligible for low effort when low-effort mode is enabled.
    // Prompt/body role claims never qualify; an explicit conflicting purpose fails closed.
    if (!codeEvolutionLow || body.reasoning_effort !== 'low' || (!isAttributedEvolution && !isAttributedPrewrite)
        || !safeId(headers.get('x-pyrua-episode')) || !safeId(headers.get('x-pyrua-request-id'))) {
      throw new GatewayError(400, 'siwc_requires_high_effort')
    }
    effort = 'low'
  }
  body.reasoning_effort = effort
  // Force dedicated shared code-authoring tool on attributed code-evolution forks without mutating tools[] (preserves KV-cache).
  if (isAttributedEvolution && body.tool_choice === undefined && hasNamedChatTool(body.tools, SUBMIT_MODULE_CODE_TOOL)) {
    body.tool_choice = { type: 'function', function: { name: SUBMIT_MODULE_CODE_TOOL } }
  }
  // Ignore caller cache keys. Retain all 256 hash bits, but omit the shared
  // helper's s1- prefix: native OMP normalizes keys longer than 64 characters.
  // Isolate only low-effort tool-free system1-prewrite from main's high-effort namespace;
  // high-effort isomorphic system1-prewrite shares main's exact prompt_cache_key.
  const cacheSession = isAttributedPrewrite && effort === 'low' ? `${session}:system1-prewrite` : session
  body.prompt_cache_key = sessionCacheKey(cacheSession).slice(3)
  return effort
}

/**
 * Prepare standard non-SG `openai-codex/gpt-6-astra` or official `openai/gpt-6-astra` chat requests
 * with full KV-cache parity: tail `developer` normalization, shared episode `prompt_cache_key`,
 * `high` reasoning effort, and forced `submit_module_code` tool choice on attributed code-evolution
 * forks without mutating `tools[]` or rewriting user message roles.
 */
export function prepareCodexChat(body: Record<string, any>, session: string, headers: Headers): SiwcReasoningEffort {
  normalizeTailDeveloperMessages(body.messages)
  const sessionId = headers.get('x-dsh-session-id') ?? ''
  const role = headers.get('x-pyrua-role')
  const native = NATIVE_CODE_EVO_SESSION_RE.exec(sessionId)
  const isAttributedEvolution = !!native && (role === null || role === native[1])
  if (body.reasoning_effort === undefined) {
    body.reasoning_effort = SIWC_REASONING_EFFORT
  }
  if (isAttributedEvolution && body.tool_choice === undefined && hasNamedChatTool(body.tools, SUBMIT_MODULE_CODE_TOOL)) {
    body.tool_choice = { type: 'function', function: { name: SUBMIT_MODULE_CODE_TOOL } }
  }
  body.prompt_cache_key = sessionCacheKey(session).slice(3)
  return body.reasoning_effort === 'low' ? 'low' : SIWC_REASONING_EFFORT
}

function imageCount(value: unknown): number {
  if (Array.isArray(value)) return value.reduce((sum, item) => sum + imageCount(item), 0)
  if (!object(value)) return 0
  if (value.type === 'input_image') return 1
  return imageCount(value.content) + imageCount(value.output)
}

export type SiwcStage = 'native_route' | 'oauth_resolve' | 'native_encode' | 'wire_prepare' |
  'upstream_dispatch' | 'upstream_headers' | 'upstream_sse'

// Never persist an arbitrary error code: providers can put account context in
// any field, including code. Unknown native/provider codes deliberately stay null.
const knownErrorCodes = new Set([
  'siwc_credential_namespace_mismatch', 'siwc_oauth_unavailable', 'siwc_request_scope_missing',
  'siwc_destination_blocked', 'siwc_requires_plain_json', 'siwc_invalid_wire_request',
  'siwc_stateful_request_blocked', 'siwc_unsupported_capability', 'siwc_cache_key_missing',
  'siwc_invalid_reasoning_effort',
  'siwc_redirect_blocked', 'siwc_requires_responses_sse', 'siwc_invalid_sse',
  'siwc_sse_frame_too_large', 'siwc_incomplete_sse_frame', 'siwc_incomplete_sse_stream',
  'body_too_large', 'invalid_json', 'invalid_api_key', 'insufficient_quota', 'model_not_found',
  'rate_limit_exceeded', 'invalid_request_error', 'context_length_exceeded', 'server_error',
])

export interface SiwcWireReceipt {
  schema: string
  credential_namespace: string
  api: string
  protocol: string
  stage: SiwcStage
  failure_stage: SiwcStage | null
  error_code: string | null
  method: string | null
  url: string | null
  model: string | null
  reasoning_effort: string | null
  images: number | null
  http_status: number | null
  response_format: 'text/event-stream' | 'other' | null
  response_status: 'completed' | 'incomplete' | 'failed' | 'error' | null
  sse_events: number
}

export function createSiwcWireReceipt(): SiwcWireReceipt {
  return { schema: SIWC_POLICY.schema, credential_namespace: SIWC_PROVIDER, api: SIWC_POLICY.api,
    protocol: SIWC_POLICY.protocol, stage: 'native_route', failure_stage: null, error_code: null,
    method: null, url: null, model: null, reasoning_effort: null,
    images: null, http_status: null, response_format: null, response_status: null, sse_events: 0 }
}

export function recordSiwcFailure(receipt: SiwcWireReceipt, error?: unknown) {
  receipt.failure_stage ??= receipt.stage
  if (receipt.error_code === null && object(error) && typeof error.code === 'string' && knownErrorCodes.has(error.code)) {
    receipt.error_code = error.code
  }
}

function rewriteCustomToolItemToFunction(item: Record<string, any>): Record<string, any> {
  const { input: rawInput, ...rest } = item
  return {
    ...rest,
    type: 'function_call',
    arguments: JSON.stringify({ input: typeof rawInput === 'string' ? rawInput : '' }),
  }
}

// Observe standard Responses framing and terminal status. Ordinary SSE frames pass through
// untouched; only `custom_tool_call` events for `submit_module_code` are bridged to standard
// streaming `function_call` JSON (`{"input":"..."}`) so Chat Completions clients parse them cleanly.
function observeSiwcSse(receipt: SiwcWireReceipt) {
  const decoder = new TextDecoder('utf-8', { fatal: true })
  const encoder = new TextEncoder()
  let pending = '', data = '', event = ''
  let rawLines: string[] = []
  const customById = new Map<string, { openedJson: boolean; closedJson: boolean }>()
  const customByIndex = new Map<number, { openedJson: boolean; closedJson: boolean }>()
  function fail(code: string): never {
    const error = new GatewayError(502, code)
    recordSiwcFailure(receipt, error)
    throw error
  }
  const formatEvent = (type: string, payload: Record<string, any>) =>
    encoder.encode(`event: ${type}\ndata: ${JSON.stringify(payload)}\n\n`)
  const lookupCustom = (value: Record<string, any>) =>
    (typeof value.item_id === 'string' ? customById.get(value.item_id) : undefined)
    ?? (typeof value.output_index === 'number' ? customByIndex.get(value.output_index) : undefined)
  const frame = (output: TransformStreamDefaultController<Uint8Array>) => {
    const raw = rawLines
    rawLines = []
    if (!data) {
      if (raw.length > 0) output.enqueue(encoder.encode(`${raw.join('\n')}\n\n`))
      event = ''
      return
    }
    if (data.trim() === '[DONE]') {
      output.enqueue(encoder.encode(`${raw.join('\n')}\n\n`))
      data = ''; event = ''
      return
    }
    let value: unknown
    try { value = JSON.parse(data) } catch { fail('siwc_invalid_sse') }
    if (!object(value) || typeof value.type !== 'string' ||
        (!value.type.startsWith('response.') && value.type !== 'error') || (event && event !== value.type)) {
      fail('siwc_invalid_sse')
    }
    receipt.sse_events++
    if (value.type === 'response.completed' || value.type === 'response.incomplete' || value.type === 'response.failed') {
      const status = value.type.slice('response.'.length)
      if (!object(value.response) || value.response.status !== status) fail('siwc_invalid_sse')
      receipt.response_status = status as 'completed' | 'incomplete' | 'failed'
      if (status !== 'completed') recordSiwcFailure(receipt, value.response.error)
    } else if (value.type === 'error') {
      receipt.response_status = 'error'
      recordSiwcFailure(receipt, value.error ?? value)
    }

    let rewritten = false
    if (value.type === 'response.output_item.added' && object(value.item)
        && value.item.type === 'custom_tool_call' && value.item.name === SUBMIT_MODULE_CODE_TOOL) {
      const state = { openedJson: false, closedJson: false }
      if (typeof value.item.id === 'string') customById.set(value.item.id, state)
      if (typeof value.output_index === 'number') customByIndex.set(value.output_index, state)
      const { input: _ignored, ...restItem } = value.item
      output.enqueue(formatEvent(value.type, { ...value, item: { ...restItem, type: 'function_call', arguments: '' } }))
      rewritten = true
    } else if (value.type === 'response.custom_tool_call_input.delta') {
      const state = lookupCustom(value)
      if (state) {
        let delta = JSON.stringify(typeof value.delta === 'string' ? value.delta : '').slice(1, -1)
        if (!state.openedJson) {
          state.openedJson = true
          delta = `{"input":"${delta}`
        }
        output.enqueue(formatEvent('response.function_call_arguments.delta', {
          ...value,
          type: 'response.function_call_arguments.delta',
          delta,
        }))
        rewritten = true
      }
    } else if (value.type === 'response.custom_tool_call_input.done') {
      const state = lookupCustom(value)
      if (state) {
        if (state.openedJson && !state.closedJson) {
          state.closedJson = true
          output.enqueue(formatEvent('response.function_call_arguments.delta', {
            type: 'response.function_call_arguments.delta',
            output_index: value.output_index,
            item_id: value.item_id,
            delta: '"}',
          }))
        }
        const { input: rawInput, ...rest } = value
        output.enqueue(formatEvent('response.function_call_arguments.done', {
          ...rest,
          type: 'response.function_call_arguments.done',
          arguments: JSON.stringify({ input: typeof rawInput === 'string' ? rawInput : '' }),
        }))
        rewritten = true
      }
    } else if (value.type === 'response.output_item.done' && object(value.item)
        && value.item.type === 'custom_tool_call' && value.item.name === SUBMIT_MODULE_CODE_TOOL) {
      const state = (typeof value.item.id === 'string' ? customById.get(value.item.id) : undefined)
        ?? (typeof value.output_index === 'number' ? customByIndex.get(value.output_index) : undefined)
      if (state && state.openedJson && !state.closedJson) {
        state.closedJson = true
        output.enqueue(formatEvent('response.function_call_arguments.delta', {
          type: 'response.function_call_arguments.delta',
          output_index: value.output_index,
          item_id: value.item.id,
          delta: '"}',
        }))
      }
      output.enqueue(formatEvent(value.type, { ...value, item: rewriteCustomToolItemToFunction(value.item) }))
      rewritten = true
    } else if ((value.type === 'response.completed' || value.type === 'response.incomplete')
        && object(value.response) && Array.isArray(value.response.output)
        && value.response.output.some((item: unknown) => object(item) && item.type === 'custom_tool_call' && item.name === SUBMIT_MODULE_CODE_TOOL)) {
      const nextOutput = value.response.output.map((item: unknown) =>
        object(item) && item.type === 'custom_tool_call' && item.name === SUBMIT_MODULE_CODE_TOOL
          ? rewriteCustomToolItemToFunction(item)
          : item,
      )
      output.enqueue(formatEvent(value.type, { ...value, response: { ...value.response, output: nextOutput } }))
      rewritten = true
    }

    if (!rewritten) {
      output.enqueue(encoder.encode(`${raw.join('\n')}\n\n`))
    }
    data = ''; event = ''
  }
  const line = (value: string, output: TransformStreamDefaultController<Uint8Array>) => {
    if (!value) {
      frame(output)
      return
    }
    rawLines.push(value)
    if (value.startsWith('data:')) data += `${value.slice(5).replace(/^ /, '')}\n`
    else if (value.startsWith('event:')) event = value.slice(6).trim()
    if (data.length + pending.length > MAX_RESPONSE_BODY_BYTES) fail('siwc_sse_frame_too_large')
  }
  return new TransformStream<Uint8Array, Uint8Array>({
    transform(bytes, output) {
      pending += decoder.decode(bytes, { stream: true })
      let newline: number
      while ((newline = pending.indexOf('\n')) >= 0) {
        const next = pending.slice(0, newline).replace(/\r$/, '')
        pending = pending.slice(newline + 1)
        line(next, output)
      }
      if (pending.length + data.length > MAX_RESPONSE_BODY_BYTES) fail('siwc_sse_frame_too_large')
    },
    flush() {
      pending += decoder.decode()
      if (pending || data || event) fail('siwc_incomplete_sse_frame')
      if (!receipt.response_status) fail('siwc_incomplete_sse_stream')
    },
  })
}

export async function prepareSiwcWire(input: Parameters<FetchImpl>[0], init: Parameters<FetchImpl>[1] | undefined, effort: SiwcReasoningEffort) {
  if (effort !== 'high' && effort !== 'low') throw new GatewayError(502, 'siwc_invalid_reasoning_effort')
  const request = new Request(input, init)
  if (request.url !== SIWC_RESPONSES_URL || request.method !== 'POST') throw new GatewayError(502, 'siwc_destination_blocked')
  if (request.headers.has('content-encoding') && request.headers.get('content-encoding') !== 'identity') {
    throw new GatewayError(502, 'siwc_requires_plain_json')
  }
  const body = await readJsonBody(request)
  if (!object(body) || body.model !== SIWC_MODEL || !Array.isArray(body.input)) throw new GatewayError(502, 'siwc_invalid_wire_request')
  if (body.previous_response_id != null) throw new GatewayError(502, 'siwc_stateful_request_blocked')
  for (const item of body.input) {
    if (object(item) && (item.type === 'compaction_trigger' || item.type === 'configuration_update')) {
      throw new GatewayError(400, 'siwc_unsupported_capability')
    }
  }
  if (Array.isArray(body.tools) && body.tools.some(tool => object(tool) && tool.type === 'tool_search')) {
    throw new GatewayError(400, 'siwc_unsupported_capability')
  }
  // Upgrade shared `submit_module_code` tool to an OpenAI CFG Lark custom tool identically on
  // Main Agent, Prewriter, and Code-Evo Subagent (preserving byte-identical tools[] KV-cache prefix).
  let hasCustomSubmitTool = false
  if (Array.isArray(body.tools)) {
    body.tools = body.tools.map((tool: unknown) => {
      if (object(tool) && tool.type === 'function' && tool.name === SUBMIT_MODULE_CODE_TOOL) {
        hasCustomSubmitTool = true
        return {
          type: 'custom',
          name: SUBMIT_MODULE_CODE_TOOL,
          description: typeof tool.description === 'string' ? tool.description : '',
          format: {
            type: 'grammar',
            syntax: 'lark',
            definition: SUBMIT_MODULE_CODE_LARK_GRAMMAR,
          },
        }
      }
      if (object(tool) && tool.type === 'custom' && tool.name === SUBMIT_MODULE_CODE_TOOL) {
        hasCustomSubmitTool = true
      }
      return tool
    })
  }
  if (hasCustomSubmitTool) {
    if (object(body.tool_choice) && body.tool_choice.type === 'function' && body.tool_choice.name === SUBMIT_MODULE_CODE_TOOL) {
      body.tool_choice = { type: 'custom', name: SUBMIT_MODULE_CODE_TOOL }
    }
    // Keep multi-turn history wire-consistent if a prior `submit_module_code` call appears in `input`.
    const customCallIds = new Set<string>()
    body.input = body.input.map((item: unknown) => {
      if (object(item) && item.type === 'function_call' && item.name === SUBMIT_MODULE_CODE_TOOL) {
        if (typeof item.call_id === 'string') customCallIds.add(item.call_id)
        const { arguments: rawArgs, ...rest } = item
        return { ...rest, type: 'custom_tool_call', input: extractCustomToolInput(rawArgs) }
      }
      return item
    })
    if (customCallIds.size > 0) {
      body.input = body.input.map((item: unknown) => {
        if (object(item) && item.type === 'function_call_output' && typeof item.call_id === 'string' && customCallIds.has(item.call_id)) {
          return { ...item, type: 'custom_tool_call_output' }
        }
        return item
      })
    }
  }
  for (const field of forbiddenFields) delete body[field]
  body.store = false
  body.stream = true
  body.reasoning = { ...(object(body.reasoning) ? body.reasoning : {}), effort }
  // The SIWC-only 64-character SHA-256 hex key survives native normalization.
  if (typeof body.prompt_cache_key !== 'string' || !/^[a-f0-9]{64}$/.test(body.prompt_cache_key)) {
    throw new GatewayError(502, 'siwc_cache_key_missing')
  }
  // An allowlist also excludes future Codex/SG/organization headers and Host
  // overrides, rather than trusting a growing blacklist of account metadata.
  const authorization = request.headers.get('authorization') ?? ''
  if (!/^Bearer \S+$/.test(authorization)) throw new GatewayError(503, 'siwc_oauth_unavailable')
  const headers = new Headers({ authorization })
  headers.set('content-type', 'application/json')
  headers.set('accept', 'text/event-stream')
  headers.set('session-id', body.prompt_cache_key)
  headers.set('session_id', body.prompt_cache_key)
  headers.set('thread-id', body.prompt_cache_key)
  return { body, init: { method: 'POST', headers, body: JSON.stringify(body), signal: request.signal,
    redirect: 'error', credentials: 'omit' } satisfies RequestInit }
}

// Native AuthStorage owns all token access and refresh. Select one stored OAuth
// row from its read-only account list once, then resolve ONLY that row for this
// gateway's lifetime. No raw credential files, exports, account IDs or tokens
// are retained in receipts. Decisions keeps the original, unwrapped storage.
export interface SiwcTransport {
  storage: AuthStorage
  run: <T>(attempt: ChatAttempt, wire: SiwcWireReceipt, effort: SiwcReasoningEffort, operation: () => T) => T
  fetch: FetchImpl
}

export function createSiwcTransport(storage: AuthStorage, implementation: FetchImpl = fetch): SiwcTransport {
  const source = storage.keys.source(SIWC_PROVIDER, { env: 'aliases' })
  if (!source?.concrete || source.kind !== 'oauth') throw new GatewayError(503, 'siwc_stored_oauth_required')
  const accounts = storage.oauth.accounts(SIWC_PROVIDER)
  const credentialId = (accounts.find(account => account.active) ?? accounts[0])?.credentialId
  if (credentialId === undefined) throw new GatewayError(503, 'siwc_stored_oauth_required')
  const scope = new AsyncLocalStorage<{ attempt: ChatAttempt; wire: SiwcWireReceipt; effort: SiwcReasoningEffort; resolved: boolean }>()
  const current = () => {
    const state = scope.getStore()
    if (!state) throw new GatewayError(502, 'siwc_request_scope_missing')
    return state
  }
  const select: AuthStorage['keys']['getWithCredential'] = async (provider, _session, options) => {
    const state = current()
    state.wire.stage = 'oauth_resolve'
    try {
      if (provider !== SIWC_PROVIDER) throw new GatewayError(503, 'siwc_credential_namespace_mismatch')
      if (state.resolved || options?.forceRefresh || state.attempt.hasDispatched()) state.attempt.blockRetry()
      state.resolved = true
      const access = await storage.oauth.accessById(provider, credentialId, {
        ...options, baseUrl: SIWC_BASE_URL, modelId: SIWC_MODEL,
      })
      if (!access?.ok || access.credentialId !== credentialId || !access.accessToken || access.apiKey !== access.accessToken ||
          (access.apiEndpoint !== undefined && access.apiEndpoint.replace(/\/+$/, '') !== SIWC_BASE_URL)) {
        throw new GatewayError(503, 'siwc_oauth_unavailable')
      }
      state.wire.stage = 'native_encode'
      return { apiKey: access.apiKey, oauthAccess: access.accessToken, credentialId }
    } catch (error) {
      recordSiwcFailure(state.wire, error)
      throw error
    }
  }
  // Preserve native namespaces and method receivers; override only request-time
  // credential lookup/rotation on the main router, never the shared auth store.
  const keys = new Proxy(storage.keys, { get(target, property) {
    if (property === 'getWithCredential') return select
    const value = Reflect.get(target, property, target)
    return typeof value === 'function' ? value.bind(target) : value
  } })
  const limits = new Proxy(storage.limits, { get(target, property) {
    if (property === 'rotate') return () => current().attempt.blockRetry()
    const value = Reflect.get(target, property, target)
    return typeof value === 'function' ? value.bind(target) : value
  } })
  const routerStorage = new Proxy(storage, { get(target, property) {
    if (property === 'keys') return keys
    if (property === 'limits') return limits
    const value = Reflect.get(target, property, target)
    return typeof value === 'function' ? value.bind(target) : value
  } })
  return {
    storage: routerStorage,
    run: <T>(attempt: ChatAttempt, wire: SiwcWireReceipt, effort: SiwcReasoningEffort, operation: () => T): T =>
      scope.run({ attempt, wire, effort, resolved: false }, operation),
    fetch: (async (input, init) => {
      const { attempt, wire, effort, resolved } = current()
      try {
        if (attempt.hasDispatched()) attempt.blockRetry()
        wire.stage = 'wire_prepare'
        if (!resolved) throw new GatewayError(503, 'siwc_oauth_unavailable')
        const prepared = await prepareSiwcWire(input, init, effort)
        Object.assign(wire, { method: 'POST', url: SIWC_RESPONSES_URL, model: prepared.body.model,
          reasoning_effort: prepared.body.reasoning.effort, images: imageCount(prepared.body.input) })
        // The gate counts actual HTTPS dispatches, not rejected URL/body attempts.
        wire.stage = 'upstream_dispatch'
        const response = await attempt.dispatch(implementation, SIWC_RESPONSES_URL, prepared.init)
        wire.stage = 'upstream_headers'
        wire.http_status = response.status
        wire.response_format = response.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase() === 'text/event-stream'
          ? 'text/event-stream' : 'other'
        if (response.redirected || (response.status >= 300 && response.status < 400)) {
          await response.body?.cancel().catch(() => {})
          throw new GatewayError(502, 'siwc_redirect_blocked')
        }
        if (!response.ok) { recordSiwcFailure(wire); return response }
        // Media type is evidence about headers, not proof of the wire format.
        // Native Responses decodes the body; the observer requires a real terminal event.
        if (!response.body) throw new GatewayError(502, 'siwc_requires_responses_sse')
        wire.stage = 'upstream_sse'
        return new Response(response.body.pipeThrough(observeSiwcSse(wire)), { status: response.status, headers: response.headers })
      } catch (error) {
        recordSiwcFailure(wire, error)
        throw error
      }
    }) satisfies FetchImpl,
  }
}
