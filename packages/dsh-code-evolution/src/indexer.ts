import { createHash } from 'node:crypto'
import { posix } from 'node:path'
import { inspectPythonSource, inspectTypeScriptFunctions, parseTypeScript, ts, typeScriptSyntaxErrors } from './source-analysis.js'
import type { FunctionSymbol, RepoLanguage } from './types.js'

export function sha256(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

export interface IndexedModuleInfo {
  readonly imports: readonly string[]
  readonly functions: readonly Omit<FunctionSymbol, 'filePath' | 'digest'>[]
  readonly importAlternatives?: readonly { modulePath: string; alternatives: readonly string[] }[]
}

/** Extract top-level Python functions, docstrings, signatures, and intra-repo imports. */
export function indexPythonModule(
  layer: string,
  modulePath: string,
  source: string,
  knownLayers: readonly string[],
): IndexedModuleInfo {
  const parsed = inspectPythonSource(source)
  const imports = new Set<string>()
  const importAlternatives: { modulePath: string; alternatives: readonly string[] }[] = []
  for (const item of parsed.imports) {
    const base = item.level
      ? [...modulePath.split('/').slice(0, -item.level), ...item.module.split('.').filter(Boolean)]
      : item.module.split('.')
    if (!knownLayers.includes(base[0] ?? '')) continue
    if (base.length >= 2 && (item.module || !item.names.length)) {
      const path = base.join('/')
      imports.add(path)
      if (item.names.length && !item.names.includes('*')) {
        importAlternatives.push({ modulePath: path, alternatives: item.names.map(name => `${path}/${name}`) })
      }
    } else for (const name of item.names) if (name !== '*') imports.add([...base, name].join('/'))
  }
  return {
    imports: [...imports].sort(),
    ...(importAlternatives.length ? { importAlternatives } : {}),
    functions: [...new Map(parsed.functions.map(({ name, isAsync, signature, doc }) => [name, {
      id: `${modulePath}.${name}`, layer, modulePath, name, isAsync, signature, doc,
    }])).values()],
  }
}

/** Extract exported TypeScript functions, JSDoc, signatures, and intra-repo relative imports. */
export function indexTypeScriptModule(
  layer: string,
  modulePath: string,
  source: string,
  knownLayers: readonly string[],
): IndexedModuleInfo {
  const file = parseTypeScript(source)
  const imports = new Set<string>()
  const addImport = (value: string): void => {
    const raw = value.replace(/\.(?:js|ts|mjs|mts)$/, '')
    const resolved = raw.startsWith('.') ? posix.normalize(posix.join(posix.dirname(modulePath), raw)) : raw
    const parts = resolved.split('/')
    if (parts.length >= 2 && knownLayers.includes(parts[0]!)) imports.add(resolved)
  }
  const visit = (node: import('typescript').Node): void => {
    if ((ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
      addImport(node.moduleSpecifier.text)
    } else if (ts.isCallExpression(node) && node.arguments.length === 1 && ts.isStringLiteral(node.arguments[0]!) &&
      (node.expression.kind === ts.SyntaxKind.ImportKeyword || (ts.isIdentifier(node.expression) && node.expression.text === 'require'))) {
      addImport((node.arguments[0] as import('typescript').StringLiteral).text)
    }
    ts.forEachChild(node, visit)
  }
  visit(file)
  const functions = new Map<string, Omit<FunctionSymbol, 'filePath' | 'digest'>>()
  const described = inspectTypeScriptFunctions(file)
  for (const fn of described) {
    if (!fn.implemented) continue
    const overload = described.find(candidate => candidate.name === fn.name && !candidate.implemented)
    functions.set(fn.name, {
      id: `${modulePath}.${fn.name}`, layer, modulePath, name: fn.name,
      isAsync: fn.isAsync, signature: overload ? `${fn.isAsync ? 'async ' : ''}${overload.signature.replace(/^async\s+/, '')}` : fn.signature, doc: overload?.doc || fn.doc,
    })
  }
  return { imports: [...imports].sort(), functions: [...functions.values()] }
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
    try { inspectPythonSource(source) } catch (error) {
      throw new Error(`Python syntax error in ${filename}: ${error instanceof Error ? error.message : String(error)}`)
    }
    return
  }
  const error = typeScriptSyntaxErrors(parseTypeScript(source))[0]
  if (error) throw new Error(`TypeScript syntax error in ${filename}: ${ts.flattenDiagnosticMessageText(error.messageText, '\n')}`)
}
