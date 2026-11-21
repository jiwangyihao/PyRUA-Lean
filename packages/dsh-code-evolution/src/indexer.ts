import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { createRequire } from 'node:module'
import type { FunctionSymbol, RepoLanguage } from './types.js'

export function sha256(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

export interface IndexedModuleInfo {
  readonly imports: readonly string[]
  readonly functions: readonly Omit<FunctionSymbol, 'filePath' | 'digest'>[]
}

/** Extract top-level Python functions, docstrings, signatures, and intra-repo imports. */
export function indexPythonModule(
  layer: string,
  modulePath: string,
  source: string,
  knownLayers: readonly string[],
): IndexedModuleInfo {
  const lines = source.split(/\r?\n/)
  const layerSet = new Set(knownLayers)
  const imports = new Set<string>()
  const functions: Omit<FunctionSymbol, 'filePath' | 'digest'>[] = []

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i] ?? ''
    // Intra-repo imports: `from skills.pick import ...` or `import skills.pick`
    const fromMatch = line.match(/^from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\b/)
    if (fromMatch?.[1]) {
      const parts = fromMatch[1].split('.')
      if (parts.length >= 2 && layerSet.has(parts[0]!)) {
        imports.add(`${parts[0]}/${parts.slice(1).join('/')}`)
      }
    }
    const importMatch = line.match(/^import\s+([A-Za-z_][A-Za-z0-9_.]*)/)
    if (importMatch?.[1]) {
      const parts = importMatch[1].split('.')
      if (parts.length >= 2 && layerSet.has(parts[0]!)) {
        imports.add(`${parts[0]}/${parts.slice(1).join('/')}`)
      }
    }
    const defMatch = line.match(/^(async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/)
    if (!defMatch) continue
    const isAsync = Boolean(defMatch[1])
    const fnName = defMatch[2]!
    // Collect full signature spanning lines until closing `):` or `) -> ...:`
    let sigBuf = line.trim()
    let endLine = i
    while (!/:\s*(#.*)?$/.test(sigBuf) && endLine + 1 < lines.length) {
      endLine++
      sigBuf += ' ' + (lines[endLine] ?? '').trim()
    }
    const signature = sigBuf.replace(/:\s*(#.*)?$/, '').trim()
    // Extract docstring immediately following the def line if present.
    let doc = ''
    for (let j = endLine + 1; j < lines.length; j++) {
      const next = (lines[j] ?? '').trim()
      if (!next || next.startsWith('#')) continue
      const triple = next.match(/^(?:[rRuUfF]{0,2})("""|''')(.*)/)
      if (triple) {
        const quote = triple[1]!
        const rest = triple[2]!
        const closeIdx = rest.indexOf(quote)
        if (closeIdx !== -1) {
          doc = rest.slice(0, closeIdx).trim()
        } else {
          const parts = [rest]
          for (let k = j + 1; k < lines.length; k++) {
            const row = lines[k] ?? ''
            const idx = row.indexOf(quote)
            if (idx !== -1) { parts.push(row.slice(0, idx)); break }
            parts.push(row)
          }
          doc = parts.join('\n').trim()
        }
      }
      break
    }
    functions.push({
      id: `${modulePath}.${fnName}`,
      layer,
      modulePath,
      name: fnName,
      isAsync,
      signature,
      doc,
    })
  }
  return { imports: [...imports].sort(), functions }
}

/** Extract exported TypeScript functions, JSDoc, signatures, and intra-repo relative imports. */
export function indexTypeScriptModule(
  layer: string,
  modulePath: string,
  source: string,
  knownLayers: readonly string[],
): IndexedModuleInfo {
  const lines = source.split(/\r?\n/)
  const layerSet = new Set(knownLayers)
  const imports = new Set<string>()
  const functions: Omit<FunctionSymbol, 'filePath' | 'digest'>[] = []

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i] ?? ''
    const impMatch = line.match(/^import\s+.*?from\s+['"]([^'"]+)['"]/) ?? line.match(/^export\s+.*?from\s+['"]([^'"]+)['"]/) 
    if (impMatch?.[1]) {
      const spec = impMatch[1].replace(/\.(js|ts|mjs)$/, '')
      const cleaned = spec.replace(/^(?:\.\.?\/)+/, '')
      const parts = cleaned.split('/')
      if (parts.length >= 2 && layerSet.has(parts[0]!)) {
        imports.add(parts.join('/'))
      }
    }
    const fnMatch = line.match(/^export\s+(async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(/)
    if (!fnMatch) continue
    const isAsync = Boolean(fnMatch[1])
    const fnName = fnMatch[2]!
    let sigBuf = line.trim()
    let endLine = i
    while (!sigBuf.includes('{') && endLine + 1 < lines.length) {
      endLine++
      sigBuf += ' ' + (lines[endLine] ?? '').trim()
    }
    const signature = sigBuf.replace(/\{.*$/, '').replace(/^export\s+/, '').trim()
    // Look backwards for contiguous /** ... */ JSDoc comment.
    let doc = ''
    let j = i - 1
    while (j >= 0 && !(lines[j] ?? '').trim()) j--
    if (j >= 0 && (lines[j] ?? '').trim().endsWith('*/')) {
      const docLines: string[] = []
      for (let k = j; k >= 0; k--) {
        const raw = (lines[k] ?? '').trim()
        docLines.unshift(raw)
        if (raw.startsWith('/**') || raw.startsWith('/*')) break
      }
      doc = docLines
        .join('\n')
        .replace(/^\/\*\*?/, '')
        .replace(/\*\/$/, '')
        .split('\n')
        .map(l => l.replace(/^\s*\*\s?/, '').trim())
        .filter(Boolean)
        .join(' ')
    }
    functions.push({
      id: `${modulePath}.${fnName}`,
      layer,
      modulePath,
      name: fnName,
      isAsync,
      signature,
      doc,
    })
  }
  return { imports: [...imports].sort(), functions }
}

export function indexModule(
  language: RepoLanguage,
  layer: string,
  modulePath: string,
  source: string,
  knownLayers: readonly string[],
): IndexedModuleInfo {
  return language === 'python'
    ? indexPythonModule(layer, modulePath, source, knownLayers)
    : indexTypeScriptModule(layer, modulePath, source, knownLayers)
}

/** Verify concrete syntax before persisting any module to disk. */
export function validateModuleSyntax(language: RepoLanguage, source: string, filename: string): void {
  if (source.includes('\0')) throw new Error('Module source must not contain NUL bytes')
  if (language === 'python') {
    try {
      execFileSync('python3', ['-c', 'import ast, sys; ast.parse(sys.stdin.read(), filename=sys.argv[1])', filename], {
        input: source,
        encoding: 'utf8',
        stdio: ['pipe', 'pipe', 'pipe'],
        timeout: 10_000,
      })
    } catch (error) {
      const stderr = (error as { stderr?: string }).stderr?.trim() || (error instanceof Error ? error.message : String(error))
      throw new Error(`Python syntax error in ${filename}: ${stderr}`)
    }
    return
  }
  // TypeScript: prefer real TypeScript compiler syntax diagnostics when installed, else Node stripTypeScriptTypes.
  try {
    const req = createRequire(import.meta.url)
    const ts = req('typescript') as {
      ScriptTarget: { Latest: number }
      DiagnosticCategory: { Error: number }
      transpileModule(input: string, opts: Record<string, unknown>): { diagnostics?: Array<{ category: number; messageText: unknown }> }
    }
    const out = ts.transpileModule(source, {
      fileName: filename,
      reportDiagnostics: true,
      compilerOptions: { target: ts.ScriptTarget.Latest },
    })
    const err = out.diagnostics?.find(d => d.category === ts.DiagnosticCategory.Error)
    if (err) {
      const msg = typeof err.messageText === 'string' ? err.messageText : JSON.stringify(err.messageText)
      throw new Error(`TypeScript syntax error in ${filename}: ${msg}`)
    }
    return
  } catch (error) {
    if (error instanceof Error && error.message.startsWith('TypeScript syntax error')) throw error
  }
  const strip = (process.getBuiltinModule?.('node:module') as { stripTypeScriptTypes?: (code: string) => string } | undefined)?.stripTypeScriptTypes
  if (typeof strip === 'function') {
    let stripped: string
    try {
      stripped = strip(source)
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error)
      if (msg.includes('not compiled with TypeScript support')) return
      throw new Error(`TypeScript syntax error in ${filename}: ${msg}`)
    }
    try {
      const runnable = stripped
        .replace(/^\s*import\s+[^;\n]+;?$/gm, '')
        .replace(/^\s*export\s+(?=(?:async\s+)?function|const|let|var|class)/gm, '')
      // eslint-disable-next-line no-new-func
      new Function(runnable)
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error)
      throw new Error(`TypeScript syntax error in ${filename}: ${msg}`)
    }
  }
}
