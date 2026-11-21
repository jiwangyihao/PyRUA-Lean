import type { DeclareFunctionRequest, ImproveFunctionRequest, ParsedCodeBlock, RepoLanguage } from './types.js'

/**
 * Parse a Main Agent code block containing:
 *   (a) Reuse of existing repository functions (imports or calls),
 *   (c) Inline `# @improve <target>: <guidance>` / `// @improve <target>: <guidance>` directives,
 *   (d) Stub function declarations (`def foo(...): """spec""" ...` or `declare function foo(...): ...`),
 * merged cleanly with optional structured `declare` / `improve` arguments.
 */
export function parseDeclarativeCodeBlock(
  language: RepoLanguage,
  code: string,
  explicit: {
    declare?: readonly DeclareFunctionRequest[]
    improve?: readonly ImproveFunctionRequest[]
  } = {},
): ParsedCodeBlock {
  const lines = code.split(/\r?\n/)
  const declarations: DeclareFunctionRequest[] = []
  const improvements: ImproveFunctionRequest[] = []
  const kept: string[] = []
  const referencedIds = new Set<string>()

  if (language === 'python') {
    let pendingLayer: string | undefined
    let pendingModule: string | undefined
    let i = 0
    while (i < lines.length) {
      const line = lines[i] ?? ''
      const improveMatch = line.match(/^\s*#\s*@improve\s+([A-Za-z_][A-Za-z0-9_/.]*)(?:\s*:\s*|\s+)(.+)$/) 
      if (improveMatch?.[1] && improveMatch[2]) {
        const target = improveMatch[1].trim()
        const guidanceLines = [improveMatch[2].trim()]
        while (i + 1 < lines.length && /^\s*#\s{2,}(?!@)(.+)$/.test(lines[i + 1] ?? '')) {
          i++
          guidanceLines.push((lines[i] ?? '').replace(/^\s*#\s*/, '').trim())
        }
        improvements.push({ target, guidance: guidanceLines.join(' ') })
        referencedIds.add(target)
        i++
        continue
      }
      const layerMatch = line.match(/^\s*#\s*@layer\s+([A-Za-z_][A-Za-z0-9_]*)\s*$/)
      if (layerMatch?.[1]) { pendingLayer = layerMatch[1]; i++; continue }
      const modMatch = line.match(/^\s*#\s*@module\s+([A-Za-z_][A-Za-z0-9_/]*)\s*$/)
      if (modMatch?.[1]) { pendingModule = modMatch[1]; i++; continue }

      const defMatch = line.match(/^(async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/)
      if (defMatch) {
        const isAsync = Boolean(defMatch[1])
        const name = defMatch[2]!
        let sigEnd = i
        let sigBuf = line.trim()
        while (!/:\s*(#.*)?$/.test(sigBuf) && sigEnd + 1 < lines.length) {
          sigEnd++
          sigBuf += ' ' + (lines[sigEnd] ?? '').trim()
        }
        // Gather indented body lines.
        let bodyEnd = sigEnd
        const bodyLines: string[] = []
        while (bodyEnd + 1 < lines.length) {
          const candidate = lines[bodyEnd + 1] ?? ''
          if (candidate.trim() === '' || /^\s+/.test(candidate)) {
            bodyEnd++
            bodyLines.push(candidate)
          } else {
            break
          }
        }
        // Detect stub body: optional docstring followed solely by `...`, `pass`, or `raise NotImplementedError(...)`.
        const nonEmpty = bodyLines.map(l => l.trim()).filter(l => l && !l.startsWith('#'))
        const parsedStub = extractPythonStub(nonEmpty)
        if (parsedStub.isStub) {
          declarations.push({
            name,
            ...(pendingLayer ? { layer: pendingLayer } : {}),
            ...(pendingModule ? { modulePath: pendingModule } : {}),
            signature: sigBuf.replace(/:\s*(#.*)?$/, '').trim(),
            spec: parsedStub.doc || `Implement ${name} cleanly and generally.`,
            isAsync,
          })
          pendingLayer = undefined
          pendingModule = undefined
          i = bodyEnd + 1
          continue
        }
        pendingLayer = undefined
        pendingModule = undefined
      }
      kept.push(line)
      i++
    }
  } else {
    let pendingLayer: string | undefined
    let pendingModule: string | undefined
    let pendingDoc = ''
    let i = 0
    while (i < lines.length) {
      const line = lines[i] ?? ''
      const improveMatch = line.match(/^\s*\/\/\s*@improve\s+([A-Za-z_][A-Za-z0-9_/.]*)(?:\s*:\s*|\s+)(.+)$/) 
      if (improveMatch?.[1] && improveMatch[2]) {
        const target = improveMatch[1].trim()
        improvements.push({ target, guidance: improveMatch[2].trim() })
        referencedIds.add(target)
        i++
        continue
      }
      const layerMatch = line.match(/^\s*\/\/\s*@layer\s+([A-Za-z_][A-Za-z0-9_]*)\s*$/)
      if (layerMatch?.[1]) { pendingLayer = layerMatch[1]; i++; continue }
      const modMatch = line.match(/^\s*\/\/\s*@module\s+([A-Za-z_][A-Za-z0-9_/]*)\s*$/)
      if (modMatch?.[1]) { pendingModule = modMatch[1]; i++; continue }
      if (/^\s*\/\*\*/.test(line)) {
        const docLines = [line]
        let j = i
        while (!docLines[docLines.length - 1]!.includes('*/') && j + 1 < lines.length) {
          j++
          docLines.push(lines[j] ?? '')
        }
        // Only consume JSDoc if immediately followed by `declare [async] function`.
        const nextNonBlank = (lines[j + 1] ?? '').trim()
        if (/^declare\s+(?:async\s+)?function\s+/.test(nextNonBlank)) {
          pendingDoc = docLines.join('\n').replace(/^\s*\/\*\*/, '').replace(/\*\/\s*$/, '')
            .split('\n').map(l => l.replace(/^\s*\*\s?/, '').trim()).filter(Boolean).join(' ')
          i = j + 1
          continue
        }
      }
      const declMatch = line.match(/^\s*declare\s+(async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(/)
      if (declMatch) {
        const isAsync = Boolean(declMatch[1])
        const name = declMatch[2]!
        let sigBuf = line.trim()
        while (!sigBuf.endsWith(';') && !sigBuf.endsWith(')') && i + 1 < lines.length) {
          i++
          sigBuf += ' ' + (lines[i] ?? '').trim()
        }
        declarations.push({
          name,
          ...(pendingLayer ? { layer: pendingLayer } : {}),
          ...(pendingModule ? { modulePath: pendingModule } : {}),
          signature: sigBuf.replace(/^declare\s+/, '').replace(/;\s*$/, '').trim(),
          spec: pendingDoc || `Implement ${name} cleanly and generally.`,
          isAsync,
        })
        pendingLayer = undefined
        pendingModule = undefined
        pendingDoc = ''
        i++
        continue
      }
      pendingLayer = undefined
      pendingModule = undefined
      pendingDoc = ''
      kept.push(line)
      i++
    }
  }

  // Merge optional structured declare / improve fields cleanly (deduplicating identical targets).
  for (const item of explicit.declare ?? []) {
    if (!declarations.some(d => d.name === item.name && d.modulePath === item.modulePath)) {
      declarations.push(item)
    }
  }
  for (const item of explicit.improve ?? []) {
    if (!improvements.some(imp => imp.target === item.target && imp.guidance === item.guidance)) {
      improvements.push(item)
      referencedIds.add(item.target)
    }
  }

  return {
    declarations,
    improvements,
    compositionCode: kept.join('\n').trim(),
    referencedIds: [...referencedIds],
  }
}

function extractPythonStub(nonEmptyLines: readonly string[]): { isStub: boolean; doc: string } {
  if (!nonEmptyLines.length) return { isStub: false, doc: '' }
  const isPlaceholder = (line: string): boolean =>
    line === '...' || line === 'pass' || /^raise\s+NotImplementedError\b/.test(line)
  if (nonEmptyLines.length === 1 && isPlaceholder(nonEmptyLines[0]!)) {
    return { isStub: true, doc: '' }
  }
  const first = nonEmptyLines[0]!
  const triple = first.match(/^(?:[rRuUfF]{0,2})("""|''')(.*)/)
  if (!triple) return { isStub: false, doc: '' }
  const quote = triple[1]!
  const rest = triple[2]!
  let docEnd = 0
  let doc = ''
  const sameLineClose = rest.indexOf(quote)
  if (sameLineClose !== -1) {
    doc = rest.slice(0, sameLineClose).trim()
    docEnd = 0
  } else {
    const parts = [rest]
    let closed = false
    for (let j = 1; j < nonEmptyLines.length; j++) {
      const row = nonEmptyLines[j]!
      const idx = row.indexOf(quote)
      if (idx !== -1) {
        parts.push(row.slice(0, idx))
        docEnd = j
        closed = true
        break
      }
      parts.push(row)
    }
    if (!closed) return { isStub: false, doc: '' }
    doc = parts.join(' ').trim()
  }
  const remaining = nonEmptyLines.slice(docEnd + 1)
  if (remaining.length === 1 && isPlaceholder(remaining[0]!)) {
    return { isStub: true, doc }
  }
  return { isStub: false, doc: '' }
}
