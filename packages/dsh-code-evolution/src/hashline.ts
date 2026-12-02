/**
 * Deterministic line-hash anchored incremental editing (`hashline`) for Code Evolution `@improve`.
 * Zero external dependencies. All validations run upfront so application is strictly atomic.
 */

export const HASHLINE_ALPHABET = 'ZPMQVRWSNKTXJBYH'
export const HASHLINE_BOF_REF = '0#BOF'

const FNV_OFFSET_BASIS = 0x811c9dc5
const FNV_PRIME = 0x01000193

const BOF_REF_RE = /^0#BOF(?:\|[\s\S]*)?$/i
const LINE_REF_RE = /^([1-9]\d*)#([A-Za-z]{2})(?:\|[\s\S]*)?$/
const HASHLINE_PREFIX_RE = /^\d+#[A-Z]{2}\|/

export type HashlineEditOp = 'replace' | 'insert_after' | 'insert_before'

export interface HashlineEdit {
  /**
   * - `replace`: replaces `start_ref..end_ref` (or single line `start_ref` when `end_ref` is `null`)
   *   with `lines` (empty `lines: []` deletes the range).
   * - `insert_after`: inserts `lines` immediately after `start_ref` (or at top of file with `"0#BOF"`).
   * - `insert_before`: inserts `lines` immediately before `start_ref` (e.g., `"1#<hash>"` prepends).
   */
  readonly op: HashlineEditOp
  readonly start_ref: string
  readonly end_ref: string | null
  readonly lines: readonly string[]
}

export interface ParsedLineRef {
  readonly line: number
  readonly hash: string
  readonly isBof?: boolean
}

export interface HashlineMismatchDetail {
  readonly editIndex: number
  readonly field: 'start_ref' | 'end_ref'
  readonly ref: string
  readonly line: number
  readonly expectedHash: string
  readonly actualHash: string | null
  readonly actualLine: string | null
}

export type HashlineEditErrorCode =
  | 'invalid_edit'
  | 'invalid_ref'
  | 'out_of_range'
  | 'hash_mismatch'
  | 'overlap'

export class HashlineEditError extends Error {
  readonly code: HashlineEditErrorCode
  readonly mismatches: readonly HashlineMismatchDetail[]

  constructor(
    message: string,
    code: HashlineEditErrorCode,
    mismatches: readonly HashlineMismatchDetail[] = [],
  ) {
    super(message)
    this.name = 'HashlineEditError'
    this.code = code
    this.mismatches = mismatches
  }
}

interface SplitSource {
  readonly lines: string[]
  readonly eol: '\n' | '\r\n'
  readonly hasTrailingNewline: boolean
}

function splitSourceLines(content: string): SplitSource {
  if (content.length === 0) {
    return { lines: [], eol: '\n', hasTrailingNewline: false }
  }
  const eol: '\n' | '\r\n' = content.includes('\r\n') ? '\r\n' : '\n'
  const normalized = eol === '\r\n' ? content.replace(/\r\n/g, '\n') : content
  const hasTrailingNewline = normalized.endsWith('\n')
  const body = hasTrailingNewline ? normalized.slice(0, -1) : normalized
  return { lines: body.split('\n'), eol, hasTrailingNewline }
}

function fnv1a32(text: string): number {
  let hash = FNV_OFFSET_BASIS
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, FNV_PRIME) >>> 0
  }
  return hash
}

/**
 * Deterministic 2-char tag in `HASHLINE_ALPHABET` (256 buckets) derived from FNV-1a 32-bit
 * over whitespace-stripped line content so minor indentation drift does not cause false misses
 * while empty lines still receive a stable hash.
 */
export function computeLineHash(line: string): string {
  const normalized = line.replace(/\r$/, '').replace(/\s+/g, '')
  const hash = fnv1a32(normalized)
  const folded = ((hash >>> 16) ^ (hash >>> 8) ^ hash) & 0xff
  return HASHLINE_ALPHABET[(folded >>> 4) & 0x0f]! + HASHLINE_ALPHABET[folded & 0x0f]!
}

/** Short 4-hex file fingerprint over normalized line endings for snapshot identification. */
export function computeFileTag(content: string): string {
  const normalized = content.replace(/\r\n/g, '\n')
  const hash = fnv1a32(normalized)
  const folded = ((hash >>> 16) ^ hash) & 0xffff
  return folded.toString(16).padStart(4, '0')
}

/** Formats 1-indexed lines as `${lineNum}#${tag}|${line}`. */
export function formatHashlines(content: string): string {
  const { lines } = splitSourceLines(content)
  if (lines.length === 0) return ''
  return lines.map((line, index) => `${index + 1}#${computeLineHash(line)}|${line}`).join('\n')
}

/**
 * Parses a `"LINE#HASH"` reference (tolerantly stripping surrounding whitespace or an echoed `"|..."` suffix).
 * Also accepts `"0#BOF"` for `insert_after` prepends.
 */
export function parseLineRef(ref: string): ParsedLineRef {
  if (typeof ref !== 'string') {
    throw new HashlineEditError(`Invalid hashline reference: expected string, got ${typeof ref}`, 'invalid_ref')
  }
  const trimmed = ref.trim()
  if (BOF_REF_RE.test(trimmed)) {
    return { line: 0, hash: 'BOF', isBof: true }
  }
  const match = LINE_REF_RE.exec(trimmed)
  if (!match) {
    throw new HashlineEditError(
      `Invalid hashline reference ${JSON.stringify(ref)}; expected "<line>#<2-char-hash>" (e.g. "12#ZP") or "0#BOF".`,
      'invalid_ref',
    )
  }
  const line = Number(match[1])
  if (!Number.isSafeInteger(line) || line < 1) {
    throw new HashlineEditError(`Invalid line number in hashline reference ${JSON.stringify(ref)}.`, 'invalid_ref')
  }
  return { line, hash: match[2]!.toUpperCase() }
}

function sanitizeEditLines(rawLines: readonly string[]): string[] {
  const expanded = rawLines.flatMap(line => line.split(/\r?\n/))
  const nonEmpty = expanded.filter(line => line.length > 0)
  if (nonEmpty.length > 0 && nonEmpty.every(line => HASHLINE_PREFIX_RE.test(line))) {
    return expanded.map(line => line.replace(HASHLINE_PREFIX_RE, ''))
  }
  return expanded
}

interface ResolvedEdit {
  readonly index: number
  readonly op: HashlineEditOp
  /** 0-indexed splice position in original lines array. */
  readonly spliceStart: number
  /** Number of original lines removed (0 for insertions). */
  readonly deleteCount: number
  /** 1-indexed inclusive start line (0 for 0#BOF). */
  readonly startLine: number
  /** 1-indexed inclusive end line (0 for 0#BOF). */
  readonly endLine: number
  readonly lines: readonly string[]
}

/**
 * Atomically validates and applies `HashlineEdit[]` against `original` in bottom-to-top order.
 * Throws `HashlineEditError` without partial mutations if any ref, hash, bound, or overlap check fails.
 */
export function applyHashlineEdits(original: string, edits: readonly HashlineEdit[]): string {
  if (!Array.isArray(edits) || edits.length === 0) {
    throw new HashlineEditError('At least one hashline edit is required.', 'invalid_edit')
  }

  const { lines: origLines, eol, hasTrailingNewline } = splitSourceLines(original)
  const resolved: ResolvedEdit[] = []
  const mismatches: HashlineMismatchDetail[] = []

  const checkAnchor = (
    editIndex: number,
    field: 'start_ref' | 'end_ref',
    rawRef: string,
    parsed: ParsedLineRef,
  ): void => {
    if (parsed.line < 1 || parsed.line > origLines.length) {
      throw new HashlineEditError(
        `edit[${editIndex}] ${field} "${rawRef}" is out of range (file has ${origLines.length} lines).`,
        'out_of_range',
      )
    }
    const actualLine = origLines[parsed.line - 1]!
    const actualHash = computeLineHash(actualLine)
    if (actualHash !== parsed.hash) {
      mismatches.push({
        editIndex,
        field,
        ref: rawRef,
        line: parsed.line,
        expectedHash: parsed.hash,
        actualHash,
        actualLine,
      })
    }
  }

  for (let i = 0; i < edits.length; i++) {
    const edit = edits[i]
    if (!edit || typeof edit !== 'object' || Array.isArray(edit)) {
      throw new HashlineEditError(`edit[${i}] must be a plain object.`, 'invalid_edit')
    }
    if (edit.op !== 'replace' && edit.op !== 'insert_after' && edit.op !== 'insert_before') {
      throw new HashlineEditError(
        `edit[${i}] has invalid op ${JSON.stringify(edit.op)}; expected "replace", "insert_after", or "insert_before".`,
        'invalid_edit',
      )
    }
    if (typeof edit.start_ref !== 'string') {
      throw new HashlineEditError(`edit[${i}].start_ref must be a string.`, 'invalid_edit')
    }
    if (edit.end_ref !== null && edit.end_ref !== undefined && typeof edit.end_ref !== 'string') {
      throw new HashlineEditError(`edit[${i}].end_ref must be a string or null.`, 'invalid_edit')
    }
    if (!Array.isArray(edit.lines) || edit.lines.some((line: unknown) => typeof line !== 'string')) {
      throw new HashlineEditError(`edit[${i}].lines must be an array of strings.`, 'invalid_edit')
    }

    const endRef = edit.end_ref ?? null
    const start = parseLineRef(edit.start_ref)

    if (edit.op === 'insert_after') {
      if (endRef !== null) {
        throw new HashlineEditError(`edit[${i}] insert_after must have end_ref: null.`, 'invalid_edit')
      }
      if (edit.lines.length === 0) {
        throw new HashlineEditError(`edit[${i}] insert_after requires at least one line in lines[].`, 'invalid_edit')
      }
      if (start.isBof) {
        resolved.push({
          index: i,
          op: 'insert_after',
          spliceStart: 0,
          deleteCount: 0,
          startLine: 0,
          endLine: 0,
          lines: sanitizeEditLines(edit.lines),
        })
      } else {
        checkAnchor(i, 'start_ref', edit.start_ref, start)
        resolved.push({
          index: i,
          op: 'insert_after',
          spliceStart: start.line,
          deleteCount: 0,
          startLine: start.line,
          endLine: start.line,
          lines: sanitizeEditLines(edit.lines),
        })
      }
    } else if (edit.op === 'insert_before') {
      if (endRef !== null) {
        throw new HashlineEditError(`edit[${i}] insert_before must have end_ref: null.`, 'invalid_edit')
      }
      if (start.isBof) {
        throw new HashlineEditError(
          `edit[${i}] cannot use "0#BOF" with insert_before; use "insert_after" with "0#BOF" or "insert_before" with "1#<hash>".`,
          'invalid_edit',
        )
      }
      if (edit.lines.length === 0) {
        throw new HashlineEditError(`edit[${i}] insert_before requires at least one line in lines[].`, 'invalid_edit')
      }
      checkAnchor(i, 'start_ref', edit.start_ref, start)
      resolved.push({
        index: i,
        op: 'insert_before',
        spliceStart: start.line - 1,
        deleteCount: 0,
        startLine: start.line,
        endLine: start.line,
        lines: sanitizeEditLines(edit.lines),
      })
    } else {
      if (start.isBof) {
        throw new HashlineEditError(`edit[${i}] cannot use "0#BOF" with replace.`, 'invalid_edit')
      }
      checkAnchor(i, 'start_ref', edit.start_ref, start)
      let endLine = start.line
      if (endRef !== null) {
        const end = parseLineRef(endRef)
        if (end.isBof) {
          throw new HashlineEditError(`edit[${i}] cannot use "0#BOF" as end_ref.`, 'invalid_edit')
        }
        if (end.line < start.line) {
          throw new HashlineEditError(
            `edit[${i}] end_ref "${endRef}" (line ${end.line}) precedes start_ref "${edit.start_ref}" (line ${start.line}).`,
            'invalid_edit',
          )
        }
        checkAnchor(i, 'end_ref', endRef, end)
        endLine = end.line
      }
      resolved.push({
        index: i,
        op: 'replace',
        spliceStart: start.line - 1,
        deleteCount: endLine - start.line + 1,
        startLine: start.line,
        endLine,
        lines: sanitizeEditLines(edit.lines),
      })
    }
  }

  if (mismatches.length > 0) {
    const details = mismatches.map(m =>
      `- edit[${m.editIndex}] ${m.field} "${m.ref}" does not match current line: ${m.line}#${m.actualHash}|${m.actualLine}`,
    )
    throw new HashlineEditError(
      `Hashline mismatch (atomic rejection — no edits applied; tag=${computeFileTag(original)}):\n${details.join('\n')}`,
      'hash_mismatch',
      mismatches,
    )
  }

  // Reject overlapping ranges or duplicate/conflicting edit targets upfront.
  for (let i = 0; i < resolved.length; i++) {
    const a = resolved[i]!
    for (let j = i + 1; j < resolved.length; j++) {
      const b = resolved[j]!
      if (a.op === 'replace' && b.op === 'replace') {
        if (a.startLine <= b.endLine && b.startLine <= a.endLine) {
          throw new HashlineEditError(
            `Overlapping replace ranges: edit[${a.index}] (lines ${a.startLine}..${a.endLine}) overlaps edit[${b.index}] (lines ${b.startLine}..${b.endLine}).`,
            'overlap',
          )
        }
      } else if (a.op !== 'replace' && b.op !== 'replace') {
        if (a.spliceStart === b.spliceStart) {
          throw new HashlineEditError(
            `Conflicting insertions targeting the same position: edit[${a.index}] (${a.op} line ${a.startLine}) and edit[${b.index}] (${b.op} line ${b.startLine}).`,
            'overlap',
          )
        }
      } else {
        const rep = a.op === 'replace' ? a : b
        const ins = a.op === 'replace' ? b : a
        if (ins.startLine >= rep.startLine && ins.startLine <= rep.endLine) {
          throw new HashlineEditError(
            `Conflicting edit target: edit[${ins.index}] (${ins.op} line ${ins.startLine}) targets a line inside edit[${rep.index}] replace range (${rep.startLine}..${rep.endLine}).`,
            'overlap',
          )
        }
      }
    }
  }

  // Apply bottom-to-top so earlier line indices never shift.
  // For identical spliceStart (e.g., insert_after line 4 + replace lines 5..6), apply replace first so
  // the subsequent insert_after line 4 lands immediately before the replaced block.
  const ordered = [...resolved].sort((a, b) => {
    if (b.spliceStart !== a.spliceStart) return b.spliceStart - a.spliceStart
    return b.deleteCount - a.deleteCount
  })

  const nextLines = [...origLines]
  for (const edit of ordered) {
    nextLines.splice(edit.spliceStart, edit.deleteCount, ...edit.lines)
  }

  if (nextLines.length === 0) return ''
  return nextLines.join(eol) + (hasTrailingNewline ? eol : '')
}
