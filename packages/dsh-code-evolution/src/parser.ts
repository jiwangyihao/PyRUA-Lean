import type { DeclareFunctionRequest, ImproveFunctionRequest, ParsedCodeBlock, RepoLanguage } from './types.js'
import { parseFunctionSignature, validateImproveContract } from './contract.js'
import { inspectPythonSource, inspectTypeScriptFunctions, parseTypeScript, pythonHeaderEnd, ts, typeScriptSyntaxErrors } from './source-analysis.js'
import type { SourceFunction } from './source-analysis.js'

export interface ParseDeclarationOptions {
  readonly strictImproveContract?: boolean
}

function signatureAndGuidance(language: RepoLanguage, text: string): { targetSignature: string; guidance: string } {
  if (language === 'python') {
    const colon = pythonHeaderEnd(text)
    if (colon !== undefined) return { targetSignature: text.slice(0, colon).trim(), guidance: text.slice(colon + 1).trim() || 'Implement the declared generalization or parameterization.' }
  }
  // Try the complete signature first; then a trailing ': guidance', '; guidance', or '-- guidance'.
  const candidates = [text.length]
  for (const match of text.matchAll(/:\s+|;\s+|\s+--\s+/g)) candidates.push(match.index)
  candidates.sort((left, right) => right - left)
  for (const end of candidates) {
    const signature = text.slice(0, end).trim()
    try {
      parseFunctionSignature(language, signature)
      return { targetSignature: signature.replace(/;$/, ''), guidance: text.slice(end).replace(/^(?::|;|\s*--)\s*/, '').trim() || 'Implement the declared generalization or parameterization.' }
    } catch { /* A colon inside a type is not a protocol delimiter. */ }
  }
  throw new Error(`Invalid @improve target signature: ${text}`)
}

export function parseImproveDirective(language: RepoLanguage, text: string, strict = false): ImproveFunctionRequest | undefined {
  const marker = language === 'python' ? /^\s*#\s*@improve\b\s*/ : /^\s*\/\/\s*@improve\b\s*/
  if (!marker.test(text)) return undefined
  const match = text.replace(marker, '').match(/^([A-Za-z_$][A-Za-z0-9_$/.]*)(.*)$/s)
  if (!match) throw new Error('@improve requires a valid target')
  const target = match[1]!
  let remaining = match[2]!.trim()
  let direction: ImproveFunctionRequest['direction']
  if (remaining.startsWith('[')) {
    const closing = remaining.indexOf(']')
    if (closing < 0) throw new Error(`@improve ${target}: unterminated direction list`)
    const values = remaining.slice(1, closing).split(/[|,\s]+/).filter(Boolean)
    direction = values as NonNullable<ImproveFunctionRequest['direction']>
    remaining = remaining.slice(closing + 1).trim()
  }
  const contract = remaining.startsWith('->') ? signatureAndGuidance(language, remaining.slice(2).trim()) : undefined
  const request: ImproveFunctionRequest = {
    target, ...(direction === undefined ? {} : { direction }),
    ...(contract ?? { guidance: remaining.replace(/^:\s*/, '') }),
  }
  validateImproveContract(language, request, strict)
  return request
}

/** Compiler-aware boundary shared by full and incremental declaration parsers. */
export function declarationBoundary(language: RepoLanguage, source: string): { signatureEnd: number; end: number } | undefined {
  if (language === 'python') {
    const signatureEnd = pythonHeaderEnd(source)
    if (signatureEnd === undefined) return undefined
    try {
      const fn = inspectPythonSource(source).functions[0]
      return fn?.isStub ? { signatureEnd, end: fn.end } : undefined
    } catch { return undefined }
  }
  const file = parseTypeScript(source)
  const node = file.statements[0]
  if (!node || !ts.isFunctionDeclaration(node) || node.body || !node.name) return undefined
  const candidate = source.slice(0, node.end)
  if (typeScriptSyntaxErrors(parseTypeScript(candidate)).length) return undefined
  const trimmed = candidate.trimEnd()
  const semicolon = trimmed.endsWith(';')
  if (!semicolon && !source.slice(node.end).startsWith('\n') && !source.slice(node.end).startsWith('\r\n')) return undefined
  try { parseFunctionSignature('typescript', trimmed) } catch { return undefined }
  return { signatureEnd: semicolon ? trimmed.length - 1 : trimmed.length, end: node.end }
}

/** Parse real declarations and directives; permissive legacy @improve remains the default. */
export function parseDeclarativeCodeBlock(
  language: RepoLanguage,
  code: string,
  explicit: { declare?: readonly DeclareFunctionRequest[]; improve?: readonly ImproveFunctionRequest[] } = {},
  options: ParseDeclarationOptions = {},
): ParsedCodeBlock {
  const lines = code.split(/\r?\n/)
  const offsets: number[] = [0]
  for (const match of code.matchAll(/\n/g)) offsets.push(match.index + 1)
  const lineOf = (offset: number): number => {
    let low = 0, high = offsets.length
    while (low + 1 < high) { const mid = (low + high) >>> 1; if (offsets[mid]! <= offset) low = mid; else high = mid }
    return low
  }
  const functions = new Map<number, SourceFunction[]>()
  const addFunction = (fn: SourceFunction): void => {
    const row = lineOf(fn.start)
    const group = functions.get(row)
    if (group) group.push(fn)
    else functions.set(row, [fn])
  }
  const comments = new Set<number>()
  const docs = new Set<number>()
  if (language === 'python') {
    const parsed = inspectPythonSource(code)
    for (const fn of parsed.functions) addFunction(fn)
    for (const row of parsed.commentLines) comments.add(row - 1)
  } else {
    const file = parseTypeScript(code)
    const scanner = ts.createScanner(ts.ScriptTarget.Latest, false, ts.LanguageVariant.Standard, code)
    for (let token = scanner.scan(); token !== ts.SyntaxKind.EndOfFileToken; token = scanner.scan()) {
      if (token === ts.SyntaxKind.SingleLineCommentTrivia) comments.add(lineOf(scanner.getTokenPos()))
    }
    for (const fn of inspectTypeScriptFunctions(file, false)) {
      const node = file.statements.find(statement => statement.getStart(file) === fn.start)
      if (!node || !ts.isFunctionDeclaration(node) || node.body || !node.modifiers?.some(mod => mod.kind === ts.SyntaxKind.DeclareKeyword)) continue
      addFunction(fn)
      for (const doc of ts.getJSDocCommentsAndTags(node)) {
        for (let row = lineOf(doc.getStart(file)); row <= lineOf(doc.end - 1); row++) docs.add(row)
      }
    }
  }
  const declarations: DeclareFunctionRequest[] = []
  const improvements: ImproveFunctionRequest[] = []
  const requestOrder: ({ kind: 'declare'; index: number } | { kind: 'improve'; index: number })[] = []
  const kept: string[] = []
  const referencedIds = new Set<string>()
  let pendingLayer: string | undefined
  let pendingModule: string | undefined
  let pendingDepends: string[] = []
  const clear = (): void => { pendingLayer = undefined; pendingModule = undefined; pendingDepends = [] }
  const marker = language === 'python' ? /^\s*#\s*/ : /^\s*\/\/\s*/
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!
    if (comments.has(i) && marker.test(line)) {
      const directive = line.replace(marker, '')
      if (/^@improve\b/.test(directive)) {
        let text = line
        if (language === 'python') {
          while (i + 1 < lines.length && comments.has(i + 1) && /^\s*#\s{2,}(?!\s*@)\S/.test(lines[i + 1]!)) {
            text += ' ' + lines[++i]!.replace(marker, '').trim()
          }
        }
        const parsed = parseImproveDirective(language, text, options.strictImproveContract)!
        requestOrder.push({ kind: 'improve', index: improvements.length })
        improvements.push({ ...parsed, ...(pendingDepends.length ? { dependsOn: [...pendingDepends] } : {}) })
        referencedIds.add(parsed.target)
        clear()
        continue
      }
      const layer = directive.match(/^@layer\s+([A-Za-z_][A-Za-z0-9_]*)\s*$/)
      if (layer) { pendingLayer = layer[1]; continue }
      const module = directive.match(/^@module\s+([A-Za-z_][A-Za-z0-9_/]*)\s*$/)
      if (module) { pendingModule = module[1]; continue }
      const depends = directive.match(/^@depends\s+(.+)$/)
      if (depends) {
        const names = depends[1]!.split(/[\s,]+/).filter(Boolean)
        if (names.some(name => !/^[A-Za-z_$][A-Za-z0-9_$/.]*$/.test(name))) throw new Error(`Invalid @depends directive: ${depends[1]}`)
        pendingDepends.push(...names)
        continue
      }
    }
    const group = functions.get(i)
    if (docs.has(i) && !group) continue
    if (group) {
      for (const fn of group) {
        if (fn.isStub) {
          requestOrder.push({ kind: 'declare', index: declarations.length })
          declarations.push({
            name: fn.name, signature: fn.signature, spec: fn.doc || `Implement ${fn.name} cleanly and generally.`, isAsync: fn.isAsync,
            ...(pendingLayer ? { layer: pendingLayer } : {}), ...(pendingModule ? { modulePath: pendingModule } : {}),
            ...(pendingDepends.length ? { dependsOn: [...new Set(pendingDepends)] } : {}),
          })
          i = lineOf(fn.end - 1)
        } else {
          const end = lineOf(fn.end - 1)
          kept.push(...lines.slice(i, end + 1))
          i = end
        }
        clear()
      }
      const last = group[group.length - 1]!
      if (language === 'typescript' && last.isStub) {
        const trailing = code.slice(last.end, offsets[i + 1] ?? code.length).trim()
        if (trailing) kept.push(trailing)
      }
      continue
    }
    if (line.trim() && !marker.test(line)) clear()
    kept.push(line)
  }
  for (const item of explicit.declare ?? []) {
    const index = declarations.findIndex(declaration => declaration.name === item.name && declaration.modulePath === item.modulePath)
    if (index < 0) {
      requestOrder.push({ kind: 'declare', index: declarations.length })
      declarations.push(item)
    } else declarations[index] = { ...declarations[index]!, ...item }
  }
  for (const item of explicit.improve ?? []) {
    validateImproveContract(language, item, options.strictImproveContract)
    const index = improvements.findIndex(improvement => improvement.target === item.target && improvement.guidance === item.guidance)
    if (index < 0) {
      requestOrder.push({ kind: 'improve', index: improvements.length })
      improvements.push(item)
    } else improvements[index] = { ...improvements[index]!, ...item }
    referencedIds.add(item.target)
  }
  return { declarations, improvements, compositionCode: kept.join('\n').trim(), referencedIds: [...referencedIds], requestOrder }
}
