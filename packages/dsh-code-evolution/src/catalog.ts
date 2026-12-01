import { parseTypeScript, ts } from './source-analysis.js'
import type { FunctionSymbol, ModuleRecord } from './types.js'

const MAX_DOC_CHARS = 220
const MAX_CONTRACT_CHARS = 360
const VAGUE_TS_RETURN = /^(?:Promise<\s*(?:any|unknown|object|Record<[^>]+>)\s*>|any|unknown|object|Record<[^>]+>)$/

function compactWhitespace(text: string): string {
  return text.replace(/\s+/g, ' ').trim()
}

function compactTypeScriptSignature(signature: string): string {
  const scanner = ts.createScanner(ts.ScriptTarget.Latest, false, ts.LanguageVariant.Standard, signature)
  const tokens: { kind: ts.SyntaxKind; text: string }[] = []
  for (let kind = scanner.scan(); kind !== ts.SyntaxKind.EndOfFileToken; kind = scanner.scan()) {
    if (
      kind === ts.SyntaxKind.SingleLineCommentTrivia ||
      kind === ts.SyntaxKind.MultiLineCommentTrivia ||
      kind === ts.SyntaxKind.WhitespaceTrivia ||
      kind === ts.SyntaxKind.NewLineTrivia
    ) {
      if (tokens.length && tokens[tokens.length - 1]!.kind !== ts.SyntaxKind.WhitespaceTrivia) {
        tokens.push({ kind: ts.SyntaxKind.WhitespaceTrivia, text: ' ' })
      }
    } else {
      tokens.push({ kind, text: scanner.getTokenText() })
    }
  }
  let out = ''
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]!
    const prev = tokens[i - 1]
    const next = tokens[i + 1]
    const nextNonWs = next?.kind === ts.SyntaxKind.WhitespaceTrivia ? tokens[i + 2] : next
    if (token.kind === ts.SyntaxKind.CommaToken && nextNonWs?.kind === ts.SyntaxKind.CloseParenToken) continue
    if (token.kind === ts.SyntaxKind.SemicolonToken && nextNonWs?.kind === ts.SyntaxKind.CloseBraceToken) continue
    if (token.kind === ts.SyntaxKind.WhitespaceTrivia) {
      if (!next) continue
      if (prev?.kind === ts.SyntaxKind.OpenParenToken || next.kind === ts.SyntaxKind.CloseParenToken) continue
      if (next.kind === ts.SyntaxKind.CommaToken || next.kind === ts.SyntaxKind.SemicolonToken) continue
      if (prev?.kind === ts.SyntaxKind.OpenBraceToken && next.kind === ts.SyntaxKind.CloseBraceToken) continue
    }
    out += token.text
  }
  return out.trim()
}

function unwrapReturnExpr(expr: ts.Expression): ts.Expression {
  while (
    ts.isParenthesizedExpression(expr) ||
    ts.isAsExpression(expr) ||
    ts.isSatisfiesExpression(expr) ||
    ts.isNonNullExpression(expr)
  ) {
    expr = expr.expression
  }
  return expr
}

function formatTypeSummary(file: ts.SourceFile): {
  readonly types: ReadonlyMap<string, string>
  readonly delegates: ReadonlyMap<string, string>
  readonly returnShapes: ReadonlyMap<string, string>
} {
  const types = new Map<string, string>()
  const delegates = new Map<string, string>()
  const returnShapes = new Map<string, string>()
  const printer = ts.createPrinter({ removeComments: true })
  const print = (node: ts.Node): string => compactTypeScriptSignature(printer.printNode(ts.EmitHint.Unspecified, node, file))

  const inspectBody = (name: string, fnNode: ts.FunctionLikeDeclaration, body: ts.Block): void => {
    const stmts = body.statements
    if (stmts.length === 1 && ts.isReturnStatement(stmts[0]!) && stmts[0]!.expression) {
      const raw = unwrapReturnExpr(stmts[0]!.expression)
      const expr = ts.isAwaitExpression(raw) ? unwrapReturnExpr(raw.expression) : raw
      if (ts.isCallExpression(expr) && ts.isIdentifier(expr.expression)) {
        delegates.set(name, expr.expression.text)
      }
    }
    const objectKeys = new Set<string>()
    const visitReturns = (node: ts.Node): void => {
      if (ts.isFunctionLike(node) && node !== fnNode) return
      if (ts.isReturnStatement(node) && node.expression) {
        const returned = unwrapReturnExpr(node.expression)
        if (ts.isObjectLiteralExpression(returned)) {
          for (const prop of returned.properties) {
            if ((ts.isPropertyAssignment(prop) || ts.isShorthandPropertyAssignment(prop)) && prop.name) {
              objectKeys.add(compactWhitespace(prop.name.getText(file)))
            }
          }
        }
      }
      ts.forEachChild(node, visitReturns)
    }
    visitReturns(body)
    if (objectKeys.size) returnShapes.set(name, `{ ${[...objectKeys].join(', ')} }`)
  }

  for (const statement of file.statements) {
    if (ts.isInterfaceDeclaration(statement)) {
      const members = statement.members.map(member => {
        if (ts.isPropertySignature(member) && member.name) {
          const name = compactWhitespace(member.name.getText(file))
          const opt = member.questionToken ? '?' : ''
          const type = member.type ? `: ${print(member.type)}` : ''
          return `${name}${opt}${type}`
        }
        return print(member).replace(/;$/, '')
      })
      const extendsTypes = statement.heritageClauses
        ?.filter(clause => clause.token === ts.SyntaxKind.ExtendsKeyword)
        .flatMap(clause => clause.types.map(t => print(t))) ?? []
      const body = `{ ${members.join('; ')} }`
      types.set(statement.name.text, extendsTypes.length ? `${extendsTypes.join(' & ')} & ${body}` : body)
    } else if (ts.isTypeAliasDeclaration(statement)) {
      types.set(statement.name.text, print(statement.type))
    } else if (ts.isFunctionDeclaration(statement) && statement.name && statement.body) {
      inspectBody(statement.name.text, statement, statement.body)
    } else if (ts.isVariableStatement(statement)) {
      for (const declaration of statement.declarationList.declarations) {
        if (!ts.isIdentifier(declaration.name) || !declaration.initializer) continue
        if ((ts.isArrowFunction(declaration.initializer) || ts.isFunctionExpression(declaration.initializer)) && ts.isBlock(declaration.initializer.body)) {
          inspectBody(declaration.name.text, declaration.initializer, declaration.initializer.body)
        }
      }
    }
  }
  return { types, delegates, returnShapes }
}

function summarizeTypeScriptContract(
  mod: ModuleRecord,
  fn: FunctionSymbol,
  cleanSignature: string,
  parsed: ReturnType<typeof formatTypeSummary>,
): string {
  const parts: string[] = []
  const seen = new Set<string>()
  const addType = (name: string): string | undefined => {
    if (seen.has(name)) return undefined
    const summary = parsed.types.get(name)
    if (!summary) return undefined
    seen.add(name)
    parts.push(`${name}=${summary}`)
    return summary
  }

  // Expand local interface/type names directly referenced in the function's signature.
  const directSummaries: string[] = []
  const identifiers = cleanSignature.match(/\b[A-Z][A-Za-z0-9_]*\b/g) ?? []
  for (const id of identifiers) {
    const summary = addType(id)
    if (summary) directSummaries.push(summary)
  }

  // When a function returns a vague type (any/unknown/object/Record), surface its delegated return type or literal return keys.
  const returnMatch = cleanSignature.match(/\)\s*:\s*(.+)$/)?.[1]?.trim()
  if (returnMatch && VAGUE_TS_RETURN.test(returnMatch)) {
    const delegateName = parsed.delegates.get(fn.name)
    const delegate = delegateName ? mod.functions.find(candidate => candidate.name === delegateName) : undefined
    const delegateReturn = delegate ? compactTypeScriptSignature(delegate.signature).match(/\)\s*:\s*(.+)$/)?.[1]?.trim() : undefined
    if (delegateReturn && !VAGUE_TS_RETURN.test(delegateReturn)) {
      const unwrapped = delegateReturn.replace(/^Promise<(.+)>$/, '$1').trim()
      const expanded = parsed.types.get(unwrapped)
      parts.push(`returns ${expanded ? expanded : delegateReturn}`)
    } else {
      const shape = parsed.returnShapes.get(fn.name) ?? (delegateName ? parsed.returnShapes.get(delegateName) : undefined)
      if (shape) parts.push(`returns ${shape}`)
    }
  }

  // Expand 1-hop nested local types referenced by expanded contracts when they fit cleanly within budget.
  let currentLength = parts.join('; ').length
  for (const summary of directSummaries) {
    const nested = summary.match(/\b[A-Z][A-Za-z0-9_]*\b/g) ?? []
    for (const id of nested) {
      if (seen.has(id)) continue
      const nestedSummary = parsed.types.get(id)
      if (!nestedSummary) continue
      const entry = `${id}=${nestedSummary}`
      const delta = (parts.length ? 2 : 0) + entry.length
      if (currentLength + delta > MAX_CONTRACT_CHARS) continue
      seen.add(id)
      parts.push(entry)
      currentLength += delta
    }
  }

  if (!parts.length) return ''
  const joined = parts.join('; ')
  const bounded = joined.length <= MAX_CONTRACT_CHARS ? joined : `${joined.slice(0, MAX_CONTRACT_CHARS - 3)}...`
  return ` [${bounded}]`
}

export function formatCatalogSummary(
  modules: readonly ModuleRecord[],
  layers: readonly string[],
  maxChars = Number.MAX_SAFE_INTEGER,
  header = `Layered Code Repository (${layers.join(' -> ')}):`,
): string {
  if (!Number.isSafeInteger(maxChars) || maxChars < 0) throw new RangeError('Catalog character budget must be a non-negative integer')
  if (!maxChars) return ''
  if (!modules.length) return `Repository is empty (layers: ${layers.join(' -> ')}). Declare reusable helpers for multi-step tasks to seed lower layers first.`.slice(0, maxChars)
  let summary = ''
  const append = (line: string): boolean => {
    const entry = (summary ? '\n' : '') + line
    if (summary.length + entry.length <= maxChars) {
      summary += entry
      return true
    }
    const marker = '\n[Catalog truncated; use code_repo_search/code_repo_read for more.]'
    summary = summary.slice(0, Math.max(0, maxChars - marker.length)) + marker.slice(0, maxChars)
    return false
  }
  if (!append(header)) return summary
  for (const layer of layers) {
    let listed = false
    for (const mod of modules) {
      if (mod.layer !== layer) continue
      if (!listed && !append(`## Layer: ${layer}`)) return summary
      listed = true
      const tsMeta = mod.language === 'typescript' && typeof mod.source === 'string' && mod.source.trim()
        ? formatTypeSummary(parseTypeScript(mod.source))
        : undefined
      for (const fn of mod.functions) {
        const rawFirstLine = fn.doc ? (fn.doc.split('\n').map(line => line.trim()).find(Boolean) ?? '') : ''
        const firstLine = rawFirstLine.length <= MAX_DOC_CHARS ? rawFirstLine : `${rawFirstLine.slice(0, MAX_DOC_CHARS - 3)}...`
        const doc = firstLine ? ` — ${firstLine}` : ''
        const cleanSignature = mod.language === 'typescript' ? compactTypeScriptSignature(fn.signature) : compactWhitespace(fn.signature)
        const contract = tsMeta ? summarizeTypeScriptContract(mod, fn, cleanSignature, tsMeta) : ''
        if (!append(`- ${fn.id}: ${cleanSignature}${contract}${doc}`)) return summary
      }
    }
  }
  return summary
}
