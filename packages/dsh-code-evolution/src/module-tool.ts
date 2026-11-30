import type { ToolSchema } from '@deepseek-ai/dsh-llm'
import { validateJsonSchemaValue, type ObjectJsonSchema } from '@deepseek-ai/dsh-tools'

/** Dedicated shared tool name registered in both Main Agent and Code-Evo Subagent schemas for KV-cache isomorphism. */
export const SUBMIT_MODULE_CODE_TOOL = 'submit_module_code'

/**
 * Pure-DFA Lark CFG grammar for OpenAI custom tools (`type: "custom"`, `syntax: "lark"`).
 * Guarantees a single-line `SUMMARY: ...` header followed by `---SOURCE---` and raw,
 * unescaped module source code while forbidding triple-backtick markdown fences at decode time
 * (single/double backticks for TypeScript template literals remain allowed).
 */
export const SUBMIT_MODULE_CODE_LARK_GRAMMAR = String.raw`start: "SUMMARY: " SUMMARY_LINE "\n---SOURCE---\n" SOURCE_LINE ("\n" SOURCE_LINE)*
SUMMARY_LINE: /[^\r\n]+/
SOURCE_LINE: /([^` + '`' + String.raw`\r\n][^\r\n]*|` + '`' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?|` + '``' + String.raw`([^` + '`' + String.raw`\r\n][^\r\n]*)?)?/`

/** Model-facing tool schema advertised on both Main Agent (guarded) and Code-Evo Subagent (forced via tool_choice). */
export const SUBMIT_MODULE_CODE_TOOL_SCHEMA: ToolSchema = {
  name: SUBMIT_MODULE_CODE_TOOL,
  description:
    'Reserved exclusively for read-only code-evolution compiler subagents to submit a module implementation. '
    + 'The main agent and speculative prewriter must NEVER call this tool; use run_code instead.',
  parameters: {
    type: 'object',
    properties: {
      input: {
        type: 'string',
        description:
          'Module submission formatted as:\n'
          + 'SUMMARY: <one-sentence engineering summary>\n'
          + '---SOURCE---\n'
          + '<complete raw unescaped module source code>',
      },
    },
    required: ['input'],
    additionalProperties: false,
  },
}

function parseFormattedModuleText(raw: string): { source: string; summary: string } | undefined {
  const normalized = raw.replace(/\r\n/g, '\n')
  const match = /^\s*SUMMARY:\s*([^\n]+)\n---SOURCE---\n([\s\S]+)$/.exec(normalized)
  if (match) {
    const summary = match[1]!.trim()
    const source = match[2]!.replace(/^\n+/, '')
    if (summary && source.trim()) return { source, summary }
  }
  // Also tolerate JSON object string in case a non-CFG fallback passes {"source","summary"} inside input.
  const trimmed = normalized.trim()
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const parsed = JSON.parse(trimmed) as Record<string, unknown>
      if (typeof parsed.source === 'string' && typeof parsed.summary === 'string' && parsed.source.trim() && parsed.summary.trim()) {
        return { source: parsed.source, summary: parsed.summary.trim() }
      }
    } catch {
      /* Not a JSON object. */
    }
  }
  return undefined
}

/**
 * Parse and schema-validate arguments passed to `submit_module_code`.
 * Accepts both CFG-bridged `{ input: "SUMMARY: ...\n---SOURCE---\n..." }` and direct `{ source, summary }`.
 */
export function parseModuleCodeSubmission(args: unknown, schema: ObjectJsonSchema): unknown | undefined {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return undefined
  const record = args as Record<string, unknown>
  let candidate: unknown
  if (typeof record.input === 'string') {
    candidate = parseFormattedModuleText(record.input)
  } else if (typeof record.source === 'string' && typeof record.summary === 'string') {
    candidate = { source: record.source, summary: record.summary.trim() }
  }
  if (!candidate) return undefined
  return validateJsonSchemaValue(schema, candidate).length === 0 ? candidate : undefined
}
