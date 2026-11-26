import { parseTypeScript, ts } from './source-analysis.js'
import type { FunctionSymbol, ModuleRecord } from './types.js'

const MAX_DOC_CHARS = 160
const MAX_CONTRACT_CHARS = 220

function compactWhitespace(text: string): string {
  return text.replace(/\s+/g, ' ').trim()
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
  const print = (node: ts.Node): string => compactWhitespace(printer.printNode(ts.EmitHint.Unspecified, node, file))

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
      types.set(statement.name.text, `{ ${members.join('; ')} }`)
    } else if (ts.isTypeAliasDeclaration(statement)) {
      types.set(statement.name.text, print(statement.type))
    } else if (ts.isFunctionDeclaration(statement) && statement.name && statement.body) {
      const name = statement.name.text
      const stmts = statement.body.statements
      if (stmts.length === 1 && ts.isReturnStatement(stmts[0]!) && stmts[0]!.expression) {
        const expr = ts.isAwaitExpression(stmts[0]!.expression) ? stmts[0]!.expression.expression : stmts[0]!.expression
        if (ts.isCallExpression(expr) && ts.isIdentifier(expr.expression)) {
          delegates.set(name, expr.expression.text)
        }
      }
      const objectKeys = new Set<string>()
      const visitReturns = (node: ts.Node): void => {
        if (ts.isFunctionLike(node) && node !== statement) return
        if (ts.isReturnStatement(node) && node.expression && ts.isObjectLiteralExpression(node.expression)) {
          for (const prop of node.expression.properties) {
            if ((ts.isPropertyAssignment(prop) || ts.isShorthandPropertyAssignment(prop)) && prop.name) {
              objectKeys.add(compactWhitespace(prop.name.getText(file)))
            }
          }
        }
        ts.forEachChild(node, visitReturns)
      }
      visitReturns(statement.body)
      if (objectKeys.size) returnShapes.set(name, `{ ${[...objectKeys].join(', ')} }`)
    }
  }
  return { types, delegates, returnShapes }
}

function summarizeTypeScriptContract(mod: ModuleRecord, fn: FunctionSymbol, parsed: ReturnType<typeof formatTypeSummary>): string {
  const parts: string[] = []
  const seen = new Set<string>()
  const addType = (name: string): void => {
    if (seen.has(name)) return
    const summary = parsed.types.get(name)
    if (!summary) return
    seen.add(name)
    parts.push(`${name}=${summary}`)
  }

  // Expand local interface/type names directly referenced in the function's signature.
  const identifiers = fn.signature.match(/\b[A-Z][A-Za-z0-9_]*\b/g) ?? []
  for (const id of identifiers) addType(id)

  // When a wrapper returns Promise<any>/any, surface its delegated helper's return type or literal return keys.
  const vagueReturn = /:\s*(?:Promise<\s*any\s*>|any)\s*$/.test(fn.signature)
  if (vagueReturn) {
    const delegateName = parsed.delegates.get(fn.name)
    const delegate = delegateName ? mod.functions.find(candidate => candidate.name === delegateName) : undefined
    const delegateReturn = delegate?.signature.match(/\)\s*:\s*(.+)$/)?.[1]?.trim()
    if (delegateReturn && !/^(?:Promise<\s*any\s*>|any)$/.test(delegateReturn)) {
      const unwrapped = delegateReturn.replace(/^Promise<(.+)>$/, '$1').trim()
      const expanded = parsed.types.get(unwrapped)
      parts.push(`returns ${expanded ? expanded : delegateReturn}`)
    } else {
      const shape = parsed.returnShapes.get(fn.name) ?? (delegateName ? parsed.returnShapes.get(delegateName) : undefined)
      if (shape) parts.push(`returns ${shape}`)
    }
  }

  if (!parts.length) return ''
  const joined = parts.join('; ')
  const bounded = joined.length <= MAX_CONTRACT_CHARS ? joined : `${joined.slice(0, MAX_CONTRACT_CHARS - 3)}...`
  return ` [${bounded}]`
}

export function formatCatalogSummary(modules: readonly ModuleRecord[], layers: readonly string[], maxChars = Number.MAX_SAFE_INTEGER): string {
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
  if (!append(`Layered Code Repository (${layers.join(' -> ')}):`)) return summary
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
        const firstLine = fn.doc ? fn.doc.split('\n')[0]!.trim().slice(0, MAX_DOC_CHARS) : ''
        const doc = firstLine ? ` — ${firstLine}` : ''
        const contract = tsMeta ? summarizeTypeScriptContract(mod, fn, tsMeta) : ''
        if (!append(`- ${fn.id}: ${fn.signature}${contract}${doc}`)) return summary
      }
    }
  }
  return summary
}
