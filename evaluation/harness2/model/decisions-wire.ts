import { parseImageMetadata, type ImageMetadata } from '@oh-my-pi/pi-utils'
import { GatewayError, sessionCacheKey } from './gateway-policy'

export const DECISIONS_SELECTOR = 'openai/gpt-6-luna-decisions'
export const DECISIONS_MODEL = 'gpt-6-luna'
export const DECISIONS_BASE_URL = 'https://api.openai.com/v1'
export const DECISIONS_BILLING_MODE = 'openai-platform-decisions'
export const DECISIONS_LIMITS = Object.freeze({
  messages: 8192, textChars: 4 * 1024 * 1024, questions: 16, options: 64,
  images: 128, imageBytes: 8 * 1024 * 1024, totalImageBytes: 24 * 1024 * 1024,
  imagePixels: 16 * 1024 * 1024, totalImagePixels: 128 * 1024 * 1024,
})

type RecordValue = Record<string, unknown>
export type DecisionQuestion =
  | { type: 'predicate'; name: string; instructions: string }
  | { type: 'choice'; name: string; instructions: string; choices: { value: string; description?: string }[] }
  | { type: 'score'; name: string; instructions: string; levels: { label: string }[] }
export interface DecisionsBody {
  model: string
  input: RecordValue[]
  questions: DecisionQuestion[]
  prompt_cache_key?: string
}
export interface DecisionsUsage {
  input_tokens: number
  output_tokens: 0
  input_tokens_details?: { cached_tokens: number }
  total_tokens?: number
}
export type DecisionsPrices = { input: number; output: number; cacheRead: number }
const record = (value: unknown): value is RecordValue => value !== null && typeof value === 'object' && !Array.isArray(value)
function fail(): never { throw new GatewayError(400, 'invalid_decisions_request') }
const keys = (value: RecordValue, allowed: string[]) => { if (Object.keys(value).some(key => !allowed.includes(key))) fail() }
const text = (value: unknown, max = 8192): value is string => typeof value === 'string' && value.length > 0 && value.length <= max
const name = (value: unknown): value is string => typeof value === 'string' && /^[\w.-]{1,200}$/.test(value)

// Only application-visible Responses input items are accepted. No reasoning,
// encrypted content, external image fetches, arbitrary tools, or client headers.
export function validateDecisionsBody(value: unknown, session?: string): { body: DecisionsBody; images: number } {
  if (!record(value)) fail()
  keys(value, ['model', 'input', 'questions', 'prompt_cache_key'])
  if (value.model !== DECISIONS_SELECTOR && value.model !== DECISIONS_MODEL) fail()
  if (!Array.isArray(value.input) || !value.input.length || value.input.length > DECISIONS_LIMITS.messages) fail()
  if (!Array.isArray(value.questions) || !value.questions.length || value.questions.length > DECISIONS_LIMITS.questions) fail()
  if (value.prompt_cache_key !== undefined && !text(value.prompt_cache_key, 256)) fail()
  let chars = 0, images = 0, imageBytes = 0, pixels = 0
  const addText = (value: unknown, empty = false) => {
    if (typeof value !== 'string' || (!empty && value.length === 0)) fail()
    chars += value.length
    if (chars > DECISIONS_LIMITS.textChars) fail()
  }
  const content = (value: unknown, assistant = false) => {
    if (typeof value === 'string') { addText(value, true); return }
    if (!Array.isArray(value) || !value.length || value.length > 1024) fail()
    for (const block of value) {
      if (!record(block)) fail()
      if (block.type === 'input_text' || (assistant && block.type === 'output_text')) {
        keys(block, ['type', 'text', ...(block.type === 'output_text' ? ['annotations'] : [])])
        if (block.annotations !== undefined && (!Array.isArray(block.annotations) || block.annotations.length)) fail()
        addText(block.text, true)
      } else if (block.type === 'input_image') {
        keys(block, ['type', 'image_url', 'detail'])
        if (block.detail !== undefined && !['auto', 'low', 'high', 'original'].includes(String(block.detail))) fail()
        if (typeof block.image_url !== 'string') fail()
        const match = /^data:(image\/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/]+={0,2})$/.exec(block.image_url)
        if (!match || match[2].length % 4 !== 0 || ++images > DECISIONS_LIMITS.images) fail()
        const byteLength = match[2].length / 4 * 3 - (match[2].endsWith('==') ? 2 : match[2].endsWith('=') ? 1 : 0)
        imageBytes += byteLength
        if (byteLength > DECISIONS_LIMITS.imageBytes || imageBytes > DECISIONS_LIMITS.totalImageBytes) fail()
        let metadata: ImageMetadata | null = null
        try { metadata = parseImageMetadata(Buffer.from(match[2], 'base64')) } catch { fail() }
        if (!metadata?.width || !metadata.height || metadata.mimeType !== match[1]) fail()
        const count = metadata.width * metadata.height
        pixels += count
        if (count > DECISIONS_LIMITS.imagePixels || pixels > DECISIONS_LIMITS.totalImagePixels) fail()
      } else fail()
    }
  }
  const pending = new Set<string>(), seen = new Set<string>()
  for (const item of value.input) {
    if (!record(item)) fail()
    if (item.type === 'function_call') {
      keys(item, ['type', 'call_id', 'name', 'arguments', 'id', 'status'])
      if (!name(item.call_id) || !name(item.name) || seen.has(item.call_id) || typeof item.arguments !== 'string') fail()
      if (item.id !== undefined && !name(item.id)) fail()
      if (item.status !== undefined && item.status !== 'completed') fail()
      try { JSON.parse(item.arguments) } catch { fail() }
      addText(item.arguments)
      pending.add(item.call_id); seen.add(item.call_id)
    } else if (item.type === 'function_call_output') {
      keys(item, ['type', 'call_id', 'output', 'id', 'status'])
      if (!name(item.call_id) || !pending.delete(item.call_id)) fail()
      if (item.id !== undefined && !name(item.id)) fail()
      if (item.status !== undefined && item.status !== 'completed') fail()
      content(item.output)
    } else {
      keys(item, ['type', 'role', 'content', 'id', 'status'])
      if ((item.type !== undefined && item.type !== 'message') || !['system', 'developer', 'user', 'assistant'].includes(String(item.role))) fail()
      if (item.id !== undefined && !name(item.id)) fail()
      if (item.status !== undefined && item.status !== 'completed') fail()
      // New user evidence cannot precede the outputs of a committed tool batch.
      if (pending.size && item.role !== 'assistant') fail()
      content(item.content, item.role === 'assistant')
    }
  }
  if (pending.size) fail()
  const questionNames = new Set<string>()
  for (const question of value.questions) {
    if (!record(question) || !name(question.name) || questionNames.has(question.name) || !text(question.instructions)) fail()
    questionNames.add(question.name)
    if (question.type === 'predicate') keys(question, ['type', 'name', 'instructions'])
    else if (question.type === 'choice') {
      keys(question, ['type', 'name', 'instructions', 'choices'])
      if (!Array.isArray(question.choices) || question.choices.length < 2 || question.choices.length > DECISIONS_LIMITS.options) fail()
      const values = new Set<string>()
      for (const option of question.choices) {
        if (!record(option)) fail()
        keys(option, ['value', 'description'])
        if (!text(option.value, 256) || values.has(option.value) || (option.description !== undefined && !text(option.description))) fail()
        values.add(option.value)
      }
    } else if (question.type === 'score') {
      keys(question, ['type', 'name', 'instructions', 'levels'])
      if (!Array.isArray(question.levels) || question.levels.length < 2 || question.levels.length > DECISIONS_LIMITS.options) fail()
      for (const level of question.levels) {
        if (!record(level)) fail()
        keys(level, ['label'])
        if (!text(level.label)) fail()
      }
    } else fail()
  }
  return {
    body: {
      model: DECISIONS_MODEL, input: value.input as RecordValue[], questions: value.questions as DecisionQuestion[],
      ...(value.prompt_cache_key !== undefined ? { prompt_cache_key: value.prompt_cache_key as string }
        : session ? { prompt_cache_key: sessionCacheKey(session) } : {}),
    }, images,
  }
}

const counter = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 0
export function decisionsUsage(value: unknown): DecisionsUsage | null {
  if (!record(value)) return null
  const input = value.input_tokens ?? value.prompt_tokens
  const output = value.output_tokens ?? value.completion_tokens
  if (!counter(input) || input === 0 || (output !== undefined && output !== 0)) return null
  const details = value.input_tokens_details ?? value.prompt_tokens_details
  const cached = record(details) ? details.cached_tokens : undefined
  if (cached !== undefined && (!counter(cached) || cached > input)) return null
  if (value.total_tokens !== undefined && value.total_tokens !== input) return null
  return { input_tokens: input, output_tokens: 0,
    ...(cached !== undefined ? { input_tokens_details: { cached_tokens: cached as number } } : {}),
    ...(value.total_tokens !== undefined ? { total_tokens: input } : {}),
  }
}

export function decisionsCost(usage: DecisionsUsage | null, prices: DecisionsPrices): number | null {
  const cached = usage?.input_tokens_details?.cached_tokens
  if (!usage || cached === undefined || ![prices.input, prices.output, prices.cacheRead].every(rate => Number.isFinite(rate) && rate >= 0)) return null
  // The pinned Decisions catalog supplies cacheRead=0 without a documented cache
  // tariff. Do not turn cached input into free input on the strength of that zero.
  if (cached > 0 && prices.cacheRead === 0) return null
  return ((usage.input_tokens - cached) * prices.input + cached * prices.cacheRead) / 1e6
}

const probability = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1
export function decisionsResponse(payload: unknown, questions: DecisionQuestion[], prices: DecisionsPrices) {
  function invalid(): never { throw new GatewayError(502, 'invalid_decisions_response') }
  if (!record(payload) || !Array.isArray(payload.answers) || payload.answers.length !== questions.length) invalid()
  const byName = new Map(questions.map(question => [question.name, question]))
  const answers: RecordValue[] = []
  for (const entry of payload.answers) {
    if (!record(entry) || typeof entry.name !== 'string') invalid()
    const question = byName.get(entry.name)
    if (!question) invalid()
    byName.delete(entry.name)
    if (entry.type === 'refusal') { answers.push({ type: 'refusal', name: entry.name }); continue }
    if (entry.type !== question.type) invalid()
    if (question.type === 'predicate') {
      if (!probability(entry.probability)) invalid()
      answers.push({ name: entry.name, type: entry.type, probability: entry.probability })
      continue
    }
    if (!probability(entry.confidence) || !Array.isArray(entry.probabilities)) invalid()
    const expected = new Set(question.type === 'choice' ? question.choices.map(choice => choice.value) : question.levels.map((_, index) => String(index)))
    const probabilities: { value: string | number | boolean; probability: number }[] = []
    let sum = 0, maximum = 0, chosen: number | undefined
    for (const item of entry.probabilities) {
      if (!record(item) || !['string', 'number', 'boolean'].includes(typeof item.value) || !expected.delete(String(item.value)) || !probability(item.probability)) invalid()
      probabilities.push({ value: item.value as string | number | boolean, probability: item.probability })
      sum += item.probability; maximum = Math.max(maximum, item.probability)
      if (String(item.value) === String(entry.choice)) chosen = item.probability
    }
    if (expected.size || Math.abs(sum - 1) > .02) invalid()
    if (question.type === 'choice') {
      if ((typeof entry.choice !== 'string' && typeof entry.choice !== 'boolean') || chosen === undefined || chosen + .000001 < maximum) invalid()
      answers.push({ name: entry.name, type: entry.type, choice: entry.choice, confidence: entry.confidence, probabilities })
    } else {
      if (typeof entry.score !== 'number' || !Number.isFinite(entry.score) || entry.score < 0 || entry.score > question.levels.length - 1) invalid()
      answers.push({ name: entry.name, type: entry.type, score: entry.score, confidence: entry.confidence, probabilities })
    }
  }
  const usage = decisionsUsage(payload.usage)
  const amount = decisionsCost(usage, prices)
  return {
    ...(name(payload.id) ? { id: payload.id } : {}), model: DECISIONS_MODEL, answers, usage,
    usage_source: usage === null ? null : 'openai-platform-response',
    api_equivalent_usd: amount, cost: amount === null ? null : { amount, currency: 'USD' },
    actual_charge_usd: null, billing_mode: DECISIONS_BILLING_MODE,
  }
}
