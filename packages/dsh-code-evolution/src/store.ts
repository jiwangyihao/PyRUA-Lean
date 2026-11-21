import { randomUUID } from 'node:crypto'
import { lstat, mkdir, open, readdir, readFile, realpath, rename } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { indexModule, sha256, validateModuleSyntax } from './indexer.js'
import { DEFAULT_LAYERS } from './types.js'
import type { FunctionSymbol, ModuleRecord, RepoLanguage } from './types.js'

const IDENT = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/
const AUDIT_DIR = '.evolution-audit'

export interface WriteModuleOptions {
  readonly modulePath: string
  readonly source: string
  readonly expectedDigest: string | null
  readonly operation: 'implement' | 'improve'
  readonly reason: string
  readonly actor?: string
}

/**
 * Hardened, layered on-disk repository for evolving reusable functions.
 * Enforces: ordered layer direction (higher layers may import lower/same layers,
 * never upward), global acyclic import DAG, syntax checks, CAS digest guards,
 * symlink/traversal refusal, atomic fsync+rename publication, and audit records.
 */
export class LayeredCodeStore {
  readonly rootDir: string
  readonly language: RepoLanguage
  readonly layers: readonly string[]
  private readonly ext: '.py' | '.ts'

  constructor(rootDir: string, language: RepoLanguage, layers: readonly string[] = DEFAULT_LAYERS) {
    if (!rootDir || !rootDir.trim()) throw new Error('repoDir must be non-empty')
    if (!layers.length || new Set(layers).size !== layers.length || layers.some(l => !IDENT.test(l))) {
      throw new Error('layers must be a non-empty list of unique identifiers')
    }
    this.rootDir = resolve(rootDir)
    this.language = language
    this.layers = [...layers]
    this.ext = language === 'python' ? '.py' : '.ts'
  }

  async init(): Promise<void> {
    await mkdir(this.rootDir, { recursive: true, mode: 0o700 })
    const stat = await lstat(this.rootDir)
    if (stat.isSymbolicLink() || !stat.isDirectory()) {
      throw new Error('Code evolution repoDir must be a real directory, not a symlink')
    }
    for (const layer of this.layers) {
      const layerDir = join(this.rootDir, layer)
      await mkdir(layerDir, { recursive: true, mode: 0o700 })
      if (this.language === 'python') {
        const initFile = join(layerDir, '__init__.py')
        try {
          await lstat(initFile)
        } catch {
          await this.atomicWrite(initFile, '')
        }
      }
    }
    await mkdir(join(this.rootDir, AUDIT_DIR), { recursive: true, mode: 0o700 })
  }

  validateModulePath(modulePath: string): { layer: string; modulePath: string; filePath: string } {
    const normalized = modulePath.trim().replace(/\\/g, '/').replace(/\.(py|ts|js)$/, '')
    const parts = normalized.split('/')
    if (parts.length < 2 || parts.some(p => !IDENT.test(p))) {
      throw new Error(`Invalid modulePath ${JSON.stringify(modulePath)}: expected <layer>/<name> using ASCII identifiers`)
    }
    const layer = parts[0]!
    if (!this.layers.includes(layer)) {
      throw new Error(`Unknown layer ${JSON.stringify(layer)}; allowed layers: ${this.layers.join(', ')}`)
    }
    const filePath = resolve(this.rootDir, ...parts) + this.ext
    const rel = relative(this.rootDir, filePath)
    if (isAbsolute(rel) || rel.startsWith(`..${sep}`) || rel === '..') {
      throw new Error('Module path escapes repository root')
    }
    return { layer, modulePath: parts.join('/'), filePath }
  }

  private async ensureNoSymlinks(targetFile: string): Promise<void> {
    const realRoot = await realpath(this.rootDir)
    let current = this.rootDir
    const rel = relative(this.rootDir, targetFile)
    for (const part of rel.split(sep)) {
      current = join(current, part)
      try {
        const st = await lstat(current)
        if (st.isSymbolicLink()) throw new Error(`Symlink forbidden inside code repository: ${current}`)
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT') break
        throw error
      }
    }
    const parentDir = dirname(targetFile)
    try {
      const realParent = await realpath(parentDir)
      const parentRel = relative(realRoot, realParent)
      if (isAbsolute(parentRel) || parentRel.startsWith(`..${sep}`) || parentRel === '..') {
        throw new Error('Target directory escapes repository root')
      }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
    }
  }

  private async atomicWrite(filePath: string, content: string): Promise<void> {
    await mkdir(dirname(filePath), { recursive: true, mode: 0o700 })
    const tmp = `${filePath}.${randomUUID()}.tmp`
    const handle = await open(tmp, 'wx', 0o600)
    try {
      await handle.writeFile(content, 'utf8')
      await handle.sync()
    } finally {
      await handle.close()
    }
    await rename(tmp, filePath)
  }

  async readModule(modulePath: string): Promise<ModuleRecord> {
    const { layer, modulePath: canonical, filePath } = this.validateModulePath(modulePath)
    await this.ensureNoSymlinks(filePath)
    const source = await readFile(filePath, 'utf8')
    const digest = sha256(source)
    const indexed = indexModule(this.language, layer, canonical, source, this.layers)
    return {
      layer,
      modulePath: canonical,
      filePath,
      language: this.language,
      source,
      digest,
      imports: indexed.imports,
      functions: indexed.functions.map(fn => ({ ...fn, filePath, digest })),
    }
  }

  async listModules(): Promise<ModuleRecord[]> {
    await this.init()
    const records: ModuleRecord[] = []
    const walk = async (layer: string, dir: string, prefix: string[]): Promise<void> => {
      const entries = await readdir(dir, { withFileTypes: true })
      for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
        if (entry.isSymbolicLink()) continue
        if (entry.name.startsWith('.') || entry.name === '__pycache__' || entry.name === '__init__.py') continue
        const full = join(dir, entry.name)
        if (entry.isDirectory()) {
          if (IDENT.test(entry.name)) await walk(layer, full, [...prefix, entry.name])
        } else if (entry.isFile() && entry.name.endsWith(this.ext)) {
          const stem = entry.name.slice(0, -this.ext.length)
          if (!IDENT.test(stem)) continue
          const modPath = [layer, ...prefix, stem].join('/')
          records.push(await this.readModule(modPath))
        }
      }
    }
    for (const layer of this.layers) {
      await walk(layer, join(this.rootDir, layer), [])
    }
    return records
  }

  async searchFunctions(query = '', limit = 20): Promise<FunctionSymbol[]> {
    const modules = await this.listModules()
    const terms = query.toLowerCase().split(/\s+/).filter(Boolean)
    const matches: FunctionSymbol[] = []
    for (const mod of modules) {
      for (const fn of mod.functions) {
        const haystack = `${fn.id} ${fn.signature} ${fn.doc}`.toLowerCase()
        if (terms.every(t => haystack.includes(t))) matches.push(fn)
      }
    }
    return matches.slice(0, Math.max(1, Math.min(100, limit)))
  }

  async findFunction(refOrName: string): Promise<{ record: ModuleRecord; symbol: FunctionSymbol } | undefined> {
    const query = refOrName.trim()
    const modules = await this.listModules()
    // Exact `layer/module.fn` match first.
    for (const record of modules) {
      for (const symbol of record.functions) {
        if (symbol.id === query) return { record, symbol }
      }
    }
    // Bare function name match (prefer highest-level match only if unique across repo).
    const bareMatches: Array<{ record: ModuleRecord; symbol: FunctionSymbol }> = []
    for (const record of modules) {
      for (const symbol of record.functions) {
        if (symbol.name === query) bareMatches.push({ record, symbol })
      }
    }
    if (bareMatches.length === 1) return bareMatches[0]
    if (bareMatches.length > 1) {
      throw new Error(`Ambiguous function name ${JSON.stringify(query)}; qualify as one of: ${bareMatches.map(m => m.symbol.id).join(', ')}`)
    }
    return undefined
  }

  /** Verify layer ordering and global acyclic import graph before committing any write. */
  private validateDependencyGraph(
    candidatePath: string,
    candidateLayer: string,
    candidateImports: readonly string[],
    existingModules: readonly ModuleRecord[],
  ): void {
    const layerRank = (l: string): number => this.layers.indexOf(l)
    const rank = layerRank(candidateLayer)
    for (const dep of candidateImports) {
      const depLayer = dep.split('/')[0]!
      if (layerRank(depLayer) > rank) {
        throw new Error(`Layer violation: ${candidatePath} (layer ${candidateLayer}) cannot import higher layer ${dep} (${depLayer})`)
      }
      const exists = dep === candidatePath || existingModules.some(m => m.modulePath === dep)
      if (!exists) {
        throw new Error(`Unresolved repository import: ${candidatePath} imports missing module ${dep}`)
      }
    }
    // Cycle detection over full repo graph with candidate replaced.
    const graph = new Map<string, readonly string[]>()
    for (const mod of existingModules) graph.set(mod.modulePath, mod.imports)
    graph.set(candidatePath, candidateImports)
    const visiting = new Set<string>()
    const visited = new Set<string>()
    const dfs = (node: string, trail: string[]): void => {
      if (visiting.has(node)) {
        throw new Error(`Circular dependency detected in code repository: ${[...trail, node].join(' -> ')}`)
      }
      if (visited.has(node)) return
      visiting.add(node)
      for (const next of graph.get(node) ?? []) dfs(next, [...trail, node])
      visiting.delete(node)
      visited.add(node)
    }
    dfs(candidatePath, [])
  }

  async writeModule(options: WriteModuleOptions): Promise<{ record: ModuleRecord; previousDigest: string | null }> {
    await this.init()
    const { layer, modulePath, filePath } = this.validateModulePath(options.modulePath)
    await this.ensureNoSymlinks(filePath)
    validateModuleSyntax(this.language, options.source, filePath)
    const indexed = indexModule(this.language, layer, modulePath, options.source, this.layers)
    if (!indexed.functions.length) {
      throw new Error(`Module ${modulePath} must export/define at least one top-level function`)
    }
    const existingModules = await this.listModules()
    const existing = existingModules.find(m => m.modulePath === modulePath) ?? null
    if (existing === null) {
      if (options.expectedDigest !== null) {
        throw new Error(`CAS conflict: module ${modulePath} does not exist on disk`)
      }
    } else if (options.expectedDigest !== existing.digest) {
      throw new Error(`CAS conflict on ${modulePath}: expected ${options.expectedDigest}, actual ${existing.digest}`)
    }
    this.validateDependencyGraph(modulePath, layer, indexed.imports, existingModules)

    // Write Python __init__.py for any nested subpackages before publishing.
    if (this.language === 'python') {
      const parts = modulePath.split('/')
      for (let depth = 1; depth < parts.length; depth++) {
        const initFile = join(this.rootDir, ...parts.slice(0, depth), '__init__.py')
        try { await lstat(initFile) } catch { await this.atomicWrite(initFile, '') }
      }
    }
    const nextDigest = sha256(options.source)
    const auditRecord = {
      txId: randomUUID(),
      timestamp: new Date().toISOString(),
      operation: options.operation,
      actor: options.actor ?? 'code-evolution',
      reason: options.reason,
      modulePath,
      layer,
      previousDigest: existing?.digest ?? null,
      nextDigest,
      before: existing?.source ?? null,
      after: options.source,
    }
    await this.atomicWrite(join(this.rootDir, AUDIT_DIR, `${auditRecord.txId}.json`), JSON.stringify(auditRecord, null, 2) + '\n')
    await this.atomicWrite(filePath, options.source)
    const record = await this.readModule(modulePath)
    return { record, previousDigest: existing?.digest ?? null }
  }

  /** Return modules in topological dependency order (lower layers and dependencies first). */
  async topologicalModules(targetModulePaths?: readonly string[]): Promise<ModuleRecord[]> {
    const all = await this.listModules()
    const byPath = new Map(all.map(m => [m.modulePath, m]))
    const roots = targetModulePaths ? [...targetModulePaths] : all.map(m => m.modulePath)
    const ordered: ModuleRecord[] = []
    const visited = new Set<string>()
    const visiting = new Set<string>()
    const visit = (modPath: string): void => {
      if (visited.has(modPath)) return
      if (visiting.has(modPath)) throw new Error(`Cycle while assembling module ${modPath}`)
      const rec = byPath.get(modPath)
      if (!rec) return
      visiting.add(modPath)
      for (const dep of rec.imports) visit(dep)
      visiting.delete(modPath)
      visited.add(modPath)
      ordered.push(rec)
    }
    for (const r of roots) visit(r)
    return ordered
  }
}
