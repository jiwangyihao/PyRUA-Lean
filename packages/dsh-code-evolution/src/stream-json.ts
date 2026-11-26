import type { DeclareFunctionRequest, ImproveFunctionRequest } from './types.js'

export interface StreamingArgumentCallbacks {
  code(text: string): void
  codeEnd(): void
  declaration(value: DeclareFunctionRequest): void
  improvement(value: ImproveFunctionRequest): void
}

export interface DecodedEvolutionArguments {
  readonly code?: string
  readonly declare?: readonly DeclareFunctionRequest[]
  readonly improve?: readonly ImproveFunctionRequest[]
}

const JSON_ESCAPES: Readonly<Record<string, string>> = { '"': '"', '\\': '\\', '/': '/', b: '\b', f: '\f', n: '\n', r: '\r', t: '\t' }

type Field = 'code' | 'declare' | 'improve'
type ObjectFrame = { kind: 'object'; state: 'key-or-end' | 'key' | 'colon' | 'value' | 'comma-or-end'; key?: string }
type ArrayFrame = { kind: 'array'; state: 'value-or-end' | 'value' | 'comma-or-end'; field?: 'declare' | 'improve' }
type Frame = ObjectFrame | ArrayFrame

/**
 * A bounded, single-pass JSON lexer. Only root code strings and complete objects
 * in root declaration/improvement arrays are published; nested lookalikes are
 * ordinary JSON. JSON.parse remains the authority at object and document closure.
 */
export class StreamingArgumentDecoder {
  private readonly parts: string[] = []
  private readonly stack: Frame[] = []
  private readonly fields = new Set<Field>()
  private size = 0
  private started = false
  private ended = false
  private stringKind: 'key' | 'code' | 'other' | undefined
  private stringValue = ''
  private escaped = false
  private unicode: string | undefined
  private highSurrogate = ''
  private primitive = ''
  private capture: { field: 'declare' | 'improve'; depth: number; text: string } | undefined
  private result: DecodedEvolutionArguments | undefined

  constructor(
    private readonly callbacks: StreamingArgumentCallbacks,
    private readonly maxChars = 2 * 1024 * 1024,
    private readonly maxDepth = 64,
  ) {}

  push(delta: string): void {
    if (!delta) return
    if (this.result) throw new Error('Tool arguments already finalized')
    this.size += delta.length
    if (this.size > this.maxChars) throw new Error('Streaming tool arguments exceed the character limit')
    this.parts.push(delta)
    for (let index = 0; index < delta.length; index++) this.character(delta[index]!)
  }

  finish(finalSource?: string): DecodedEvolutionArguments {
    const source = this.parts.join('')
    if (finalSource !== undefined && finalSource !== source) {
      if (!this.result && !this.ended && finalSource.startsWith(source)) {
        this.push(finalSource.slice(source.length))
      } else {
        if (finalSource.length > this.maxChars) throw new Error('Streaming tool arguments exceed the character limit')
        // Adapters may remove insignificant JSON whitespace at block closure.
        // Compare complete token streams, never normalize source/metadata strings
        // or replay callbacks from a replacement or incomplete argument document.
        if (!this.ended || !sameJsonTokens(source, finalSource)) throw new Error('Final tool arguments differ from the streamed JSON')
        if (!this.result) JSON.parse(source)
        const value = JSON.parse(finalSource) as DecodedEvolutionArguments
        this.result ??= value
      }
    }
    if (this.result) return this.result
    if (!this.ended || this.stack.length || this.stringKind || this.primitive) {
      throw new Error('Incomplete streaming tool arguments')
    }
    // The lexer has already required an object root and checked relevant values.
    const value = JSON.parse(finalSource ?? source) as DecodedEvolutionArguments
    this.result = value
    return value
  }

  private character(character: string): void {
    if (this.capture) this.capture.text += character
    if (this.stringKind) {
      this.stringCharacter(character)
      return
    }
    if (this.primitive) {
      if (!/[\s,\]}]/.test(character)) {
        this.primitive += character
        return
      }
      JSON.parse(this.primitive)
      this.primitive = ''
    }
    if (/\s/.test(character)) return
    if (this.ended) throw new Error('Unexpected data after tool arguments')
    if (!this.started) {
      if (character !== '{') throw new Error('Tool arguments must start with an object')
      this.started = true
      this.stack.push({ kind: 'object', state: 'key-or-end' })
      return
    }
    const top = this.stack.at(-1)!
    if (top.kind === 'object' && (top.state === 'key-or-end' || top.state === 'key')) {
      if (character === '}' && top.state === 'key-or-end') return this.close('object')
      if (character !== '"') throw new Error('Expected a JSON object key')
      this.stringKind = 'key'
      this.stringValue = ''
      return
    }
    if (top.kind === 'object' && top.state === 'colon') {
      if (character !== ':') throw new Error('Expected a JSON key separator')
      top.state = 'value'
      return
    }
    if (top.state === 'comma-or-end') {
      if (character === (top.kind === 'object' ? '}' : ']')) return this.close(top.kind)
      if (character !== ',') throw new Error('Expected a JSON value separator')
      top.state = top.kind === 'object' ? 'key' : 'value'
      return
    }
    if (top.kind === 'array' && top.state === 'value-or-end' && character === ']') return this.close('array')

    const field = this.stack.length === 1 && top.kind === 'object' ? relevantField(top.key) : undefined
    if (field) {
      if (this.fields.has(field)) throw new Error(`Duplicate streaming field: ${field}`)
      this.fields.add(field)
      if (field === 'code' ? character !== '"' : character !== '[') {
        throw new Error(`Invalid streaming field: ${field}`)
      }
    }
    if (top.kind === 'array' && top.field && character !== '{') {
      throw new Error(`Every ${top.field} item must be an object`)
    }
    top.state = 'comma-or-end'
    if (character === '{' || character === '[') {
      if (this.stack.length >= this.maxDepth) throw new Error('Streaming JSON nesting limit exceeded')
      if (top.kind === 'array' && top.field) {
        this.capture = { field: top.field, depth: this.stack.length + 1, text: character }
      }
      this.stack.push(character === '{'
        ? { kind: 'object', state: 'key-or-end' }
        : { kind: 'array', state: 'value-or-end', ...(field && field !== 'code' ? { field } : {}) })
    } else if (character === '"') {
      this.stringKind = field === 'code' ? 'code' : 'other'
      this.stringValue = ''
    } else if (/[-0-9tfn]/.test(character)) {
      this.primitive = character
    } else {
      throw new Error('Invalid JSON value')
    }
  }

  private close(kind: Frame['kind']): void {
    const frame = this.stack.pop()
    if (frame?.kind !== kind) throw new Error('Mismatched JSON delimiter')
    if (this.capture && this.stack.length + 1 === this.capture.depth) {
      const { field, text } = this.capture
      this.capture = undefined
      const value = JSON.parse(text) as Partial<DeclareFunctionRequest & ImproveFunctionRequest>
      if (field === 'declare') {
        if (typeof value.name !== 'string' || typeof value.signature !== 'string' || typeof value.spec !== 'string') {
          throw new Error('A declaration requires name, signature and spec strings')
        }
        this.callbacks.declaration(value as unknown as DeclareFunctionRequest)
      } else {
        if (typeof value.target !== 'string' || typeof value.guidance !== 'string') {
          throw new Error('An improvement requires target and guidance strings')
        }
        this.callbacks.improvement(value as unknown as ImproveFunctionRequest)
      }
    }
    if (!this.stack.length) this.ended = true
  }

  private stringCharacter(character: string): void {
    if (this.unicode !== undefined) {
      if (!/^[0-9a-f]$/i.test(character)) throw new Error('Invalid JSON Unicode escape')
      this.unicode += character
      if (this.unicode.length === 4) {
        this.decoded(String.fromCharCode(Number.parseInt(this.unicode, 16)))
        this.unicode = undefined
      }
      return
    }
    if (this.escaped) {
      this.escaped = false
      if (character === 'u') {
        this.unicode = ''
        return
      }
      const decoded = JSON_ESCAPES[character]
      if (decoded === undefined) throw new Error('Invalid JSON string escape')
      this.decoded(decoded)
      return
    }
    if (character === '\\') {
      this.escaped = true
      return
    }
    if (character === '"') {
      if (this.highSurrogate) {
        this.callbacks.code(this.highSurrogate)
        this.highSurrogate = ''
      }
      const kind = this.stringKind
      this.stringKind = undefined
      if (kind === 'key') {
        const top = this.stack.at(-1) as ObjectFrame
        top.key = this.stringValue
        top.state = 'colon'
      } else if (kind === 'code') {
        this.callbacks.codeEnd()
      }
      this.stringValue = ''
      return
    }
    if (character.charCodeAt(0) < 0x20) throw new Error('Unescaped control character in JSON string')
    this.decoded(character)
  }

  private decoded(character: string): void {
    if (this.stringKind === 'key') {
      this.stringValue += character
    } else if (this.stringKind === 'code') {
      const code = character.charCodeAt(0)
      if (this.highSurrogate) {
        if (code >= 0xdc00 && code <= 0xdfff) {
          this.callbacks.code(this.highSurrogate + character)
          this.highSurrogate = ''
          return
        }
        this.callbacks.code(this.highSurrogate)
        this.highSurrogate = ''
      }
      if (code >= 0xd800 && code <= 0xdbff) this.highSurrogate = character
      else this.callbacks.code(character)
    }
  }
}

function relevantField(key: string | undefined): Field | undefined {
  return key === 'code' || key === 'declare' || key === 'improve' ? key : undefined
}

/** Match JSON tokens without collapsing duplicate decoded member names. */
function sameJsonTokens(left: string, right: string): boolean {
  let a = 0, b = 0
  let quoted = false, escaped = false
  let stringStart = 0, stringEnd = 0
  const members: Set<string>[] = []
  for (;;) {
    if (!quoted) {
      while (/[ \t\r\n]/.test(left[a] ?? '')) a++
      while (/[ \t\r\n]/.test(right[b] ?? '')) b++
    }
    const character = left[a++]
    if (character !== right[b++]) return false
    if (character === undefined) return true
    if (escaped) escaped = false
    else if (quoted && character === '\\') escaped = true
    else if (character === '"') {
      if (quoted) stringEnd = a
      else stringStart = a - 1
      quoted = !quoted
    } else if (!quoted) {
      if (character === '{') members.push(new Set())
      else if (character === '}') members.pop()
      else if (character === ':') {
        const names = members.at(-1)
        const name = JSON.parse(left.slice(stringStart, stringEnd)) as string
        if (!names || names.has(name)) return false
        names.add(name)
      }
    }
  }
}
