import type { ToolSchema } from '@deepseek-ai/dsh-llm'
import { validateJsonSchemaValue, type ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { HASHLINE_ALPHABET, type HashlineEdit, type HashlineEditOp } from './hashline.js'

/** Dedicated shared tool name registered in both Main Agent and Code-Evo Subagent schemas for KV-cache isomorphism. */
export const SUBMIT_MODULE_CODE_TOOL = 'submit_module_code'

/**
 * Pure-DFA Lark CFG grammar for OpenAI custom tools (`type: "custom"`, `syntax: "lark"`).
 * Guarantees a single-line `SUMMARY: ...` header followed by either:
 * - `---SOURCE---` and raw, unescaped full module source code, OR
 * - `---EDITS---` and one or more atomic `hashline` edit blocks (`@@replace`, `@@insert_after`,
 *   `@@insert_before`, terminated by `@@end`) for surgical `@improve` patches.
 * Forbids triple-backtick markdown fences at decode time (single/double backticks for template literals remain allowed).
 */
export const SUBMIT_MODULE_CODE_LARK_GRAMMAR = String.raw`start: "SUMMARY: " SUMMARY_LINE ("\n---SOURCE---\n" source_body | "\n---EDITS---\n" edit_block ("\n" edit_block)*)
source_body: SOURCE_LINE ("\n" SOURCE_LINE)*
edit_block: EDIT_HEADER ("\n" EDIT_LINE)* "\n@@end"
SUMMARY_LINE: /[^\r\n]+/
EDIT_HEADER: /@@(replace [1-9][0-9]*#[` + HASHLINE_ALPHABET + String.raw`]{2}( [1-9][0-9]*#[` + HASHLINE_ALPHABET + String.raw`]{2})?|insert_after (0#BOF|[1-9][0-9]*#[` + HASHLINE_ALPHABET + String.raw`]{2})|insert_before [1-9][0-9]*#[` + HASHLINE_ALPHABET + String.raw`]{2})/
EDIT_LINE: /([^` + '`' + String.raw`@\r\n][^\r\n]*|@([^@\r\n][^\r\n]*)?|` + '`' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?|` + '``' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?)?/
SOURCE_LINE: /([^` + '`' + String.raw`\r\n][^\r\n]*|` + '`' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?|` + '``' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?)?/`

/** Model-facing tool schema advertised on both Main Agent (guarded) and Code-Evo Subagent (forced via tool_choice). */
export const SUBMIT_MODULE_CODE_TOOL_SCHEMA: ToolSchema = {
  name: SUBMIT_MODULE_CODE_TOOL,
  description:
    'Reserved exclusively for read-only code-evolution compiler subagents to submit a module implementation or hashline edit patch. '
    + 'The main agent and speculative prewriter must NEVER call this tool; use run_code instead.',
  parameters: {
    type: 'object',
    properties: {
      input: {
        type: 'string',
        description:
          'Module submission formatted as full source:\n'
          + 'SUMMARY: <one-sentence engineering summary>\n'
          + '---SOURCE---\n'
          + '<complete raw unescaped module source code>\n'
          + 'or (preferred for @improve) atomic hashline edits:\n'
          + 'SUMMARY: <one-sentence engineering summary>\n'
          + '---EDITS---\n'
          + '@@replace <start_ref> [<end_ref>]\n<replacement lines>\n@@end',
      },
    },
    required: ['input'],
    additionalProperties: false,
  },
}

const EDIT_BLOCK_HEADER_RE = /^@@(replace|insert_after|insert_before)\s+(\S+)(?:\s+(\S+))?$/

/** Parse `---EDITS---` CFG block payload into `HashlineEdit[]`. */
export function parseHashlineEditBlocks(body: string): HashlineEdit[] | undefined {
  const lines = body.replace(/\r\n/g, '\n').split('\n')
  const edits: HashlineEdit[] = []
  let i = 0
  while (i < lines.length) {
    if (lines[i]!.trim() === '') {
      i++
      continue
    }
    const headerMatch = EDIT_BLOCK_HEADER_RE.exec(lines[i]!.trim())
    if (!headerMatch) return undefined
    const op = headerMatch[1]! as HashlineEditOp
    const start_ref = headerMatch[2]!
    const end_ref = headerMatch[3] ?? null
    if (op !== 'replace' && end_ref !== null) return undefined
    i++
    const contentLines: string[] = []
    let closed = false
    while (i < lines.length) {
      if (lines[i]! === '@@end') {
        closed = true
        i++
        break
      }
      contentLines.push(lines[i]!)
      i++
    }
    if (!closed) return undefined
    edits.push({ op, start_ref, end_ref, lines: contentLines })
  }
  return edits.length > 0 ? edits : undefined
}

interface ParsedRawSubmission {
  readonly summary: string
  readonly source: string | null
  readonly edits: readonly HashlineEdit[] | null
}

function normalizeJsonObjectSubmission(parsed: Record<string, unknown>): ParsedRawSubmission | undefined {
  if (typeof parsed.summary !== 'string' || !parsed.summary.trim()) return undefined
  const summary = parsed.summary.trim()
  const rawSource = parsed.source !== undefined ? parsed.source : parsed.code
  const hasSourceKey = rawSource !== undefined && rawSource !== null
  const hasEditsKey = parsed.edits !== undefined && parsed.edits !== null

  if (hasSourceKey && typeof rawSource !== 'string') return undefined
  if (hasEditsKey && !Array.isArray(parsed.edits)) return undefined

  const source = typeof rawSource === 'string' && rawSource.trim() ? rawSource : null
  const edits = Array.isArray(parsed.edits) && parsed.edits.length > 0
    ? (parsed.edits as HashlineEdit[])
    : null

  // Enforce strict mutual exclusion: exactly one of non-empty source or non-empty edits.
  if ((source !== null && edits !== null) || (source === null && edits === null)) return undefined
  return { summary, source, edits }
}

function parseFormattedModuleText(raw: string): ParsedRawSubmission | undefined {
  const normalized = raw.replace(/\r\n/g, '\n')
  const sourceMatch = /^\s*SUMMARY:\s*([^\n]+)\n---SOURCE---\n([\s\S]+)$/.exec(normalized)
  if (sourceMatch) {
    const summary = sourceMatch[1]!.trim()
    const source = sourceMatch[2]!.replace(/^\n+/, '')
    if (summary && source.trim()) return { summary, source, edits: null }
    return undefined
  }
  const editsMatch = /^\s*SUMMARY:\s*([^\n]+)\n---EDITS---\n([\s\S]+)$/.exec(normalized)
  if (editsMatch) {
    const summary = editsMatch[1]!.trim()
    const edits = parseHashlineEditBlocks(editsMatch[2]!)
    if (summary && edits) return { summary, source: null, edits }
    return undefined
  }
  // Also tolerate JSON object string in case a non-CFG fallback passes JSON inside input.
  const trimmed = normalized.trim()
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const parsed = JSON.parse(trimmed) as unknown
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return normalizeJsonObjectSubmission(parsed as Record<string, unknown>)
      }
    } catch {
      /* Not a JSON object. */
    }
  }
  return undefined
}

/** Detect whether raw tool arguments attempt to submit incremental hashline edits. */
export function submissionContainsEdits(args: unknown): boolean {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return false
  const record = args as Record<string, unknown>
  if (Array.isArray(record.edits) && record.edits.length > 0) return true
  if (typeof record.input === 'string') {
    const normalized = record.input.replace(/\r\n/g, '\n')
    if (/^\s*SUMMARY:\s*[^\n]+\n---EDITS---\n/.test(normalized)) return true
    const trimmed = normalized.trim()
    if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
      try {
        const parsed = JSON.parse(trimmed) as Record<string, unknown>
        if (Array.isArray(parsed.edits) && parsed.edits.length > 0) return true
      } catch {
        /* Ignore invalid JSON. */
      }
    }
  }
  return false
}

function schemaSupportsEdits(schema: ObjectJsonSchema): boolean {
  return Boolean(schema.properties && Object.hasOwn(schema.properties, 'edits'))
}

/**
 * Parse and schema-validate arguments passed to `submit_module_code`.
 * Accepts CFG-bridged `{ input: "SUMMARY: ...\n---SOURCE---\n..." }`,
 * `{ input: "SUMMARY: ...\n---EDITS---\n@@replace ...@@end" }`,
 * JSON-in-`input`, and direct `{ source, summary }` / `{ summary, edits, source }` objects.
 */
export function parseModuleCodeSubmission(args: unknown, schema: ObjectJsonSchema): unknown | undefined {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return undefined
  const record = args as Record<string, unknown>
  let parsed: ParsedRawSubmission | undefined
  if (typeof record.input === 'string') {
    parsed = parseFormattedModuleText(record.input)
  } else {
    parsed = normalizeJsonObjectSubmission(record)
  }
  if (!parsed) return undefined

  let candidate: unknown
  if (schemaSupportsEdits(schema)) {
    candidate = { summary: parsed.summary, source: parsed.source, edits: parsed.edits }
  } else {
    // Brand-new @module schemas forbid edits; require non-empty full source.
    if (parsed.edits !== null || parsed.source === null) return undefined
    candidate = { source: parsed.source, summary: parsed.summary }
  }
  return validateJsonSchemaValue(schema, candidate).length === 0 ? candidate : undefined
}
