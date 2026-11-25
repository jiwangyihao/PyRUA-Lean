import { declarationBoundary, parseDeclarativeCodeBlock } from './parser.js'
import type { DeclareFunctionRequest, ImproveFunctionRequest, RepoLanguage } from './types.js'

export interface StreamingDeclarationCallbacks {
  declarations(items: readonly DeclareFunctionRequest[]): void
  improvements(items: readonly ImproveFunctionRequest[]): void
}

/**
 * Detects safe lexical boundaries, not a second declaration language. Every
 * closed snippet goes through the same parser as the final executor call.
 * Only the current declaration/directive and its annotations are retained.
 */
export class StreamingDeclarationParser {
  private line = ''
  private body = ''
  private layer = ''
  private module = ''
  private depends = ''
  private doc = ''
  private mode: 'python' | 'typescript' | 'improve' | 'doc' | undefined
  private pythonSignatureEnded = false
  private pythonQuote = ''
  private pythonDepth = 0
  private readonly tsBalance = new TypeScriptBalance()
  private readonly outerTypeScript = new TypeScriptBalance()
  private finished = false

  constructor(
    private readonly language: RepoLanguage,
    private readonly callbacks: StreamingDeclarationCallbacks,
    private readonly strictImproveContract = false,
    private readonly maxSnippetChars = 256 * 1024,
  ) {}

  push(text: string): void {
    if (this.finished) throw new Error('Code string already ended')
    for (let index = 0; index < text.length; index++) {
      const character = text[index]!
      // A new top-level token closes a Python suite before that next line has
      // finished decoding. Unindented text inside a triple-quoted docstring does not.
      if (this.mode === 'python' && !this.line && character !== '\n' && character !== '\r'
        && !/\s/.test(character) && this.pythonSignatureEnded && !this.pythonQuote && !this.pythonDepth) {
        this.emit()
      }
      this.line += character
      if (this.line.length + this.body.length + this.doc.length > this.maxSnippetChars) {
        throw new Error('Streaming declaration exceeds the character limit')
      }
      if (this.language === 'typescript' && character === ';') this.typescriptBoundary(false)
      if (character === '\n') {
        const line = this.line.replace(/\r?\n$/, '')
        this.line = ''
        this.completeLine(line)
      }
    }
  }

  finish(): void {
    if (this.finished) return
    this.finished = true
    if (this.line) {
      const line = this.line
      this.line = ''
      this.completeLine(line)
    }
    if (this.mode === 'python' || this.mode === 'improve') this.emit()
    else if (this.mode === 'typescript') this.typescriptBoundary(true)
  }

  private completeLine(line: string): void {
    if (this.mode === 'improve') {
      if (this.language === 'python' && /^\s*#\s{2,}(?!\s*@)\S/.test(line)) {
        this.body += `${line}\n`
        return
      }
      this.emit()
    }
    if (this.mode === 'python') {
      this.body += `${line}\n`
      this.scanPython(line)
      return
    }
    if (this.mode === 'typescript') {
      this.body += `${line}\n`
      this.typescriptBoundary(false)
      return
    }
    if (this.mode === 'doc') {
      const end = line.indexOf('*/')
      if (end < 0) this.doc += `${line}\n`
      else {
        this.doc += `${line.slice(0, end + 2)}\n`
        this.mode = undefined
        if (line.slice(end + 2).trim()) this.completeLine(line.slice(end + 2))
      }
      return
    }
    if (this.language === 'python' && (this.pythonQuote || this.pythonDepth)) {
      this.scanPython(line)
      return
    }
    if (this.language === 'typescript' && !this.outerTypeScript.closed('')) {
      this.outerTypeScript.consumeLine(line)
      return
    }
    const comment = this.language === 'python' ? '#' : '\\/\\/'
    if (new RegExp(`^\\s*${comment}\\s*@layer\\s+`).test(line)) {
      this.layer = `${line}\n`
      return
    }
    if (new RegExp(`^\\s*${comment}\\s*@module\\s+`).test(line)) {
      this.module = `${line}\n`
      return
    }
    if (new RegExp(`^\\s*${comment}\\s*@depends\\s+`).test(line)) {
      this.depends += `${line}\n`
      return
    }
    if (new RegExp(`^\\s*${comment}\\s*@improve\\s+`).test(line)) {
      this.body = `${line}\n`
      this.mode = 'improve'
      if (this.language === 'typescript') this.emit()
      return
    }
    if (this.language === 'python' && /^(?:async\s+)?def\s+/.test(line)) {
      this.mode = 'python'
      this.body = `${line}\n`
      this.pythonSignatureEnded = false
      this.scanPython(line)
      return
    }
    if (this.language === 'typescript' && /^\s*\/\*\*/.test(line)) {
      const end = line.indexOf('*/')
      if (end < 0) {
        this.doc = `${line}\n`
        this.mode = 'doc'
      } else {
        this.doc = `${line.slice(0, end + 2)}\n`
        if (line.slice(end + 2).trim()) this.completeLine(line.slice(end + 2))
      }
      return
    }
    if (this.language === 'typescript' && /^\s*declare\s+(?:async\s+)?function\b/.test(line)) {
      this.mode = 'typescript'
      this.body = `${line}\n`
      this.typescriptBoundary(false)
      return
    }
    // Blank lines and ordinary line comments preserve pending annotations in
    // the full parser; a real composition statement consumes their ownership.
    if (line.trim() && !new RegExp(`^\\s*${comment}`).test(line)) this.clearAnnotations()
    if (this.language === 'python') this.scanPython(line)
    else this.outerTypeScript.consumeLine(line)
  }

  private typescriptBoundary(atEnd: boolean): void {
    if (!this.mode && !this.outerTypeScript.closed('')) return
    if (this.mode === 'doc' || (!this.mode && /^\s*\/\*\*/.test(this.line))) {
      const end = this.line.indexOf('*/')
      if (end < 0) return
      this.doc += `${this.line.slice(0, end + 2)}\n`
      this.line = this.line.slice(end + 2)
      this.mode = undefined
    }
    if (this.mode && this.mode !== 'typescript') return
    if (!this.mode) {
      if (!/^\s*declare\s+(?:async\s+)?function\b/.test(this.line)) return
      this.mode = 'typescript'
    }
    const source = this.body + this.line
    if (!this.tsBalance.closed(source)) return
    const boundary = declarationBoundary('typescript', source + (atEnd ? '\n' : ''))
    if (!boundary) return
    // The lexer invokes this only at a semicolon, complete line, or code end.
    // Keep any suffix (e.g. composition following a declaration on one line).
    const suffix = source.slice(boundary.end)
    this.body = source.slice(0, boundary.end)
    this.line = ''
    this.emit()
    this.line = suffix.replace(/^\r?\n/, '')
  }

  private emit(): void {
    const snippet = this.layer + this.module + this.depends + this.doc + this.body
    const parsed = parseDeclarativeCodeBlock(this.language, snippet, {}, { strictImproveContract: this.strictImproveContract })
    if (parsed.declarations.length) this.callbacks.declarations(parsed.declarations)
    if (parsed.improvements.length) this.callbacks.improvements(parsed.improvements)
    this.body = ''
    this.mode = undefined
    this.pythonSignatureEnded = false
    this.pythonQuote = ''
    this.pythonDepth = 0
    this.tsBalance.reset()
    this.clearAnnotations()
  }

  private clearAnnotations(): void {
    this.layer = ''
    this.module = ''
    this.depends = ''
    this.doc = ''
  }

  private scanPython(line: string): void {
    let escaped = false
    for (let index = 0; index < line.length; index++) {
      const character = line[index]!
      if (escaped) { escaped = false; continue }
      if (character === '\\') { escaped = true; continue }
      if (this.pythonQuote) {
        if (line.startsWith(this.pythonQuote, index)) {
          index += this.pythonQuote.length - 1
          this.pythonQuote = ''
        }
        continue
      }
      if (character === '#') break
      if (character === '"' || character === "'") {
        this.pythonQuote = line.startsWith(character.repeat(3), index) ? character.repeat(3) : character
        index += this.pythonQuote.length - 1
      } else if ('([{'.includes(character)) this.pythonDepth++
      else if (')]}'.includes(character)) this.pythonDepth--
      else if (character === ':' && !this.pythonDepth) this.pythonSignatureEnded = true
    }
  }
}

/** Incrementally screens out semicolons/newlines inside strings and type bodies. */
class TypeScriptBalance {
  private cursor = 0
  private depth = 0
  private quote = ''
  private escaped = false
  private blockComment = false
  private lineComment = false

  reset(): void {
    this.cursor = 0
    this.depth = 0
    this.quote = ''
    this.escaped = false
    this.blockComment = false
    this.lineComment = false
  }

  consumeLine(line: string): void {
    this.cursor = 0
    this.closed(`${line}\n`)
  }

  closed(source: string): boolean {
    while (this.cursor < source.length) {
      const character = source[this.cursor]!
      const next = source[this.cursor + 1]
      if ((character === '/' || character === '*') && next === undefined) return false
      this.cursor++
      if (this.lineComment) { if (character === '\n') this.lineComment = false; continue }
      if (this.blockComment) {
        if (character === '*' && next === '/') { this.blockComment = false; this.cursor++ }
        continue
      }
      if (this.escaped) { this.escaped = false; continue }
      if (this.quote) {
        if (character === '\\') this.escaped = true
        else if (character === this.quote) this.quote = ''
        continue
      }
      if (character === '/' && next === '*') { this.blockComment = true; this.cursor++; continue }
      if (character === '/' && next === '/') { this.lineComment = true; this.cursor++; continue }
      if ('\'"`'.includes(character)) this.quote = character
      else if ('([{'.includes(character)) this.depth++
      else if (')]}'.includes(character)) this.depth--
    }
    return !this.depth && !this.quote && !this.blockComment
  }
}
