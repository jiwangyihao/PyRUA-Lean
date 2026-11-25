import { randomUUID } from 'node:crypto'
import { lstat, mkdir, readdir, readFile, realpath, unlink } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { indexModule, sha256, validateModuleSyntax } from './indexer.js'
import { durableWrite, syncDirectory, withRepositoryLock } from './store-transaction.js'
import { DEFAULT_LAYERS } from './types.js'
import type { FunctionSymbol, ModuleRecord, RepoLanguage } from './types.js'

const IDENT = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/
const AUDIT_DIR = '.evolution-audit'
const JOURNAL = '.evolution-transaction.json'

export interface WriteModuleOptions {
  readonly modulePath: string
  readonly source: string
  readonly expectedDigest: string | null
  readonly operation: 'implement' | 'improve' | 'governance'
  readonly reason: string
  readonly actor?: string
}

export interface WriteBatchOptions {
  readonly signal?: AbortSignal
  readonly expectedDigests?: Readonly<Record<string, string | null>>
}

export interface WriteModuleResult {
  readonly record: ModuleRecord
  readonly previousDigest: string | null
}

/** Identifies the exact candidate that must be repaired, without parsing error text. */
export class ModuleValidationError extends Error {
  constructor(readonly modulePath: string, message: string) {
    super(message)
    this.name = 'ModuleValidationError'
  }
}

interface Journal {
  readonly version: 1
  readonly files: readonly { path: string; source: string }[]
}

function resolveSnapshotImports(modules: readonly ModuleRecord[]): ModuleRecord[] {
  const paths = new Set(modules.map(mod => mod.modulePath))
  return modules.map(mod => {
    if (!mod.importAlternatives?.length) return mod
    const declaredImports = mod.declaredImports ?? mod.imports
    const imports = new Set(declaredImports)
    for (const reference of mod.importAlternatives) {
      if (paths.has(reference.modulePath)) continue
      imports.delete(reference.modulePath)
      for (const alternative of reference.alternatives) imports.add(alternative)
    }
    return { ...mod, declaredImports, imports: [...imports].sort() }
  })
}

export function orderModules(modules: readonly ModuleRecord[], targetModulePaths?: readonly string[]): ModuleRecord[] {
  const byPath = new Map(resolveSnapshotImports(modules).map(mod => [mod.modulePath, mod]))
  const ordered: ModuleRecord[] = []
  const visited = new Set<string>()
  const visiting = new Set<string>()
  const visit = (path: string): void => {
    if (visited.has(path)) return
    if (visiting.has(path)) throw new ModuleValidationError(path, `Circular dependency detected in code repository: ${[...visiting, path].join(' -> ')}`)
    const record = byPath.get(path)
    if (!record) throw new ModuleValidationError(path, `Unresolved repository import: missing module ${path}`)
    visiting.add(path)
    for (const dependency of record.imports) visit(dependency)
    visiting.delete(path)
    visited.add(path)
    ordered.push(record)
  }
  for (const path of targetModulePaths ?? modules.map(mod => mod.modulePath)) visit(path)
  return ordered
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

  private async rootExists(): Promise<boolean> {
    try {
      const stat = await lstat(this.rootDir)
      if (stat.isSymbolicLink() || !stat.isDirectory()) throw new Error('Code evolution repoDir must be a real directory, not a symlink')
      return true
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return false
      throw error
    }
  }

  private async createRoot(signal?: AbortSignal): Promise<void> {
    signal?.throwIfAborted()
    if (await this.rootExists()) return
    signal?.throwIfAborted()
    const created = await mkdir(this.rootDir, { recursive: true, mode: 0o700 })
    await this.rootExists()
    if (created) {
      let current = this.rootDir
      for (;;) {
        await syncDirectory(current)
        if (current === dirname(created)) break
        current = dirname(current)
      }
    }
  }

  async init(): Promise<void> {
    await this.createRoot()
    await withRepositoryLock(this.rootDir, undefined, async () => {
      await this.recoverTransaction()
      for (const layer of this.layers) {
        const layerDir = join(this.rootDir, layer)
        await this.ensureNoSymlinks(join(layerDir, '__init__.py'))
        await mkdir(layerDir, { recursive: true, mode: 0o700 })
        if (this.language === 'python') {
          const initFile = join(layerDir, '__init__.py')
          try { await lstat(initFile) } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
            await durableWrite(initFile, '')
          }
        }
      }
      await this.ensureNoSymlinks(join(this.rootDir, AUDIT_DIR, 'audit.json'))
      await mkdir(join(this.rootDir, AUDIT_DIR), { recursive: true, mode: 0o700 })
      await syncDirectory(this.rootDir)
    })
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

  private journalPath(path: string): string {
    const parts = path.split('/')
    if (parts.length < 2 || parts.some(part => !part || part === '.' || part === '..' || part.includes('\\'))) throw new Error('Invalid code evolution transaction path')
    if (parts[0] === AUDIT_DIR) {
      if (parts.length !== 2 || !/^[a-f0-9-]+\.json$/.test(parts[1]!)) throw new Error('Invalid transaction audit path')
    } else {
      const file = parts.at(-1)!
      if (this.language === 'python' && file === '__init__.py') {
        if (!this.layers.includes(parts[0]!) || parts.slice(0, -1).some(part => !IDENT.test(part))) throw new Error('Invalid transaction package path')
      } else {
        if (!path.endsWith(this.ext)) throw new Error('Invalid transaction module extension')
        this.validateModulePath(path)
      }
    }
    return join(this.rootDir, ...parts)
  }

  private async readTransactionJournal(): Promise<Journal | undefined> {
    const path = join(this.rootDir, JOURNAL)
    await this.ensureNoSymlinks(path)
    let raw: string
    try { raw = await readFile(path, 'utf8') } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return
      throw error
    }
    const journal = JSON.parse(raw) as Journal
    if (journal.version !== 1 || !Array.isArray(journal.files) || journal.files.some(file => typeof file.path !== 'string' || typeof file.source !== 'string')) throw new Error('Invalid code evolution transaction journal')
    // A durable journal is the commit decision. Readers validate and overlay its
    // bytes in memory; only explicit initialization/publication replays it.
    for (const file of journal.files) await this.ensureNoSymlinks(this.journalPath(file.path))
    return journal
  }

  private async recoverTransaction(): Promise<void> {
    const journal = await this.readTransactionJournal()
    if (!journal) return
    for (const file of journal.files) await durableWrite(this.journalPath(file.path), file.source)
    await unlink(join(this.rootDir, JOURNAL))
    await syncDirectory(this.rootDir)
  }

  /** Index and validate generated bytes without creating the repository or any files. */
  prepareModule(modulePath: string, source: string): ModuleRecord {
    const { layer, modulePath: canonical, filePath } = this.validateModulePath(modulePath)
    try {
      validateModuleSyntax(this.language, source, filePath)
      const record = this.indexRecord(layer, canonical, filePath, source)
      if (!record.functions.length) throw new Error(`Module ${canonical} must export/define at least one top-level function`)
      return record
    } catch (error) {
      throw new ModuleValidationError(canonical, error instanceof Error ? error.message : String(error))
    }
  }

  private indexRecord(layer: string, modulePath: string, filePath: string, source: string): ModuleRecord {
    const digest = sha256(source)
    const indexed = indexModule(this.language, layer, modulePath, source, this.layers)
    return { layer, modulePath, filePath, language: this.language, source, digest, imports: indexed.imports,
      ...(indexed.importAlternatives?.length ? { importAlternatives: indexed.importAlternatives, declaredImports: indexed.imports } : {}),
      functions: indexed.functions.map(fn => ({ ...fn, filePath, digest })) }
  }

  private indexJournalModules(journal: Journal | undefined): Map<string, ModuleRecord> | undefined {
    if (!journal) return undefined
    const modules = new Map<string, ModuleRecord>()
    for (const file of journal.files) {
      if (!file.path.endsWith(this.ext) || file.path.endsWith('/__init__.py')) continue
      const { layer, modulePath, filePath } = this.validateModulePath(file.path)
      modules.set(modulePath, this.indexRecord(layer, modulePath, filePath, file.source))
    }
    return modules
  }

  private async readModuleUnlocked(modulePath: string): Promise<ModuleRecord> {
    const { layer, modulePath: canonical, filePath } = this.validateModulePath(modulePath)
    await this.ensureNoSymlinks(filePath)
    return this.indexRecord(layer, canonical, filePath, await readFile(filePath, 'utf8'))
  }

  async readModule(modulePath: string): Promise<ModuleRecord> {
    const { layer, modulePath: canonical, filePath } = this.validateModulePath(modulePath)
    if (!await this.rootExists()) throw Object.assign(new Error(`Module ${modulePath} does not exist`), { code: 'ENOENT' })
    return withRepositoryLock(this.rootDir, undefined, async () => {
      const journal = await this.readTransactionJournal()
      const replacement = journal?.files.findLast(file => file.path === `${canonical}${this.ext}`)
      const record = replacement
        ? this.indexRecord(layer, canonical, filePath, replacement.source)
        : await this.readModuleUnlocked(canonical)
      if (!record.importAlternatives?.length) return record
      return (await this.listModulesUnlocked(this.indexJournalModules(journal))).find(candidate => candidate.modulePath === record.modulePath)!
    })
  }

  private async listModulesUnlocked(overlay?: ReadonlyMap<string, ModuleRecord>): Promise<ModuleRecord[]> {
    const records: ModuleRecord[] = []
    const remaining = overlay ? new Map(overlay) : undefined
    const walk = async (layer: string, dir: string, prefix: string[]): Promise<void> => {
      await this.ensureNoSymlinks(join(dir, '__init__.py'))
      let entries
      try { entries = await readdir(dir, { withFileTypes: true }) } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT') return
        throw error
      }
      for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
        if (entry.isSymbolicLink()) throw new Error(`Symlink forbidden inside code repository: ${join(dir, entry.name)}`)
        if (entry.name.startsWith('.') || entry.name === '__pycache__' || entry.name === '__init__.py') continue
        if (entry.isDirectory()) {
          if (IDENT.test(entry.name)) await walk(layer, join(dir, entry.name), [...prefix, entry.name])
        } else if (entry.isFile() && entry.name.endsWith(this.ext)) {
          const stem = entry.name.slice(0, -this.ext.length)
          if (IDENT.test(stem)) {
            const modulePath = [layer, ...prefix, stem].join('/')
            records.push(remaining?.get(modulePath) ?? await this.readModuleUnlocked(modulePath))
            remaining?.delete(modulePath)
          }
        }
      }
    }
    for (const layer of this.layers) await walk(layer, join(this.rootDir, layer), [])
    if (remaining?.size) {
      for (const record of remaining.values()) records.push(record)
      records.sort((a, b) => this.layers.indexOf(a.layer) - this.layers.indexOf(b.layer) || a.modulePath.localeCompare(b.modulePath))
    }
    return resolveSnapshotImports(records)
  }

  /** Reads neither initialize repositories nor replay committed module/audit writes. */
  async listModules(signal?: AbortSignal): Promise<ModuleRecord[]> {
    signal?.throwIfAborted()
    if (!await this.rootExists()) return []
    return withRepositoryLock(this.rootDir, signal, async () => {
      return this.listModulesUnlocked(this.indexJournalModules(await this.readTransactionJournal()))
    })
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

  /** Validate the entire prospective snapshot, including unchanged dependents. */
  validateSnapshot(modules: readonly ModuleRecord[]): void {
    const resolved = resolveSnapshotImports(modules)
    const byPath = new Map(resolved.map(mod => [mod.modulePath, mod]))
    if (byPath.size !== resolved.length) throw new Error('Duplicate modules in repository snapshot')
    for (const mod of resolved) {
      for (const dependency of mod.imports) {
        if (this.layers.indexOf(dependency.split('/')[0]!) > this.layers.indexOf(mod.layer)) {
          throw new ModuleValidationError(mod.modulePath, `Layer violation: ${mod.modulePath} (layer ${mod.layer}) cannot import higher layer ${dependency}`)
        }
        if (!byPath.has(dependency)) throw new ModuleValidationError(mod.modulePath, `Unresolved repository import: ${mod.modulePath} imports missing module ${dependency}`)
      }
    }
    orderModules(resolved)
  }

  async writeModule(options: WriteModuleOptions): Promise<WriteModuleResult> {
    return (await this.writeBatch([options]))[0]!
  }

  /**
   * One cross-process critical section covers read-set CAS, full DAG validation,
   * the durable commit decision, module publication, and matching audit records.
   * Readers take the same lock and overlay any committed journal in memory.
   * Only initialization or a verified publication replays its durable writes.
   */
  async writeBatch(writes: readonly WriteModuleOptions[], options: WriteBatchOptions = {}): Promise<WriteModuleResult[]> {
    options.signal?.throwIfAborted()
    if (!writes.length && !options.expectedDigests) return []
    const candidates = writes.map(write => this.prepareModule(write.modulePath, write.source))
    if (new Set(candidates.map(record => record.modulePath)).size !== candidates.length) throw new Error('A transaction may write each module only once')
    options.signal?.throwIfAborted()
    await this.createRoot(options.signal)
    return withRepositoryLock(this.rootDir, options.signal, async () => {
      await this.recoverTransaction()
      const existing = await this.listModulesUnlocked()
      const byPath = new Map(existing.map(record => [record.modulePath, record]))
      const checkDigest = (path: string, expected: string | null): void => {
        const canonical = this.validateModulePath(path).modulePath
        const actual = byPath.get(canonical)?.digest ?? null
        if (actual !== expected) throw new ModuleValidationError(canonical, `CAS conflict on ${canonical}: expected ${expected}, actual ${actual}`)
      }
      for (const [path, digest] of Object.entries(options.expectedDigests ?? {})) checkDigest(path, digest)
      for (let i = 0; i < writes.length; i++) checkDigest(candidates[i]!.modulePath, writes[i]!.expectedDigest)
      const next = new Map(byPath)
      for (const record of candidates) next.set(record.modulePath, record)
      this.validateSnapshot([...next.values()])
      const resolved = new Map(resolveSnapshotImports([...next.values()]).map(record => [record.modulePath, record]))
      const txId = randomUUID()
      const files: { path: string; source: string }[] = []
      const packages = new Set<string>()
      const results = candidates.map((record, index) => {
        const write = writes[index]!
        const before = byPath.get(record.modulePath)
        if (this.language === 'python') {
          const parts = record.modulePath.split('/')
          for (let depth = 1; depth < parts.length; depth++) packages.add(`${parts.slice(0, depth).join('/')}/__init__.py`)
        }
        files.push({ path: `${record.modulePath}${this.ext}`, source: record.source })
        files.push({ path: `${AUDIT_DIR}/${txId}-${index}.json`, source: JSON.stringify({
          txId, timestamp: new Date().toISOString(), operation: write.operation,
          actor: write.actor ?? 'code-evolution', reason: write.reason,
          modulePath: record.modulePath, layer: record.layer,
          previousDigest: before?.digest ?? null, nextDigest: record.digest,
          before: before?.source ?? null, after: record.source,
        }, null, 2) + '\n' })
        return { record: resolved.get(record.modulePath)!, previousDigest: before?.digest ?? null }
      })
      for (const path of packages) {
        try { await lstat(this.journalPath(path)) } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
          files.unshift({ path, source: '' })
        }
      }
      for (const file of files) await this.ensureNoSymlinks(this.journalPath(file.path))
      await this.ensureNoSymlinks(join(this.rootDir, JOURNAL))
      options.signal?.throwIfAborted()
      if (!files.length) return results
      // Cancellation before this point leaves module/audit bytes untouched. Past
      // the commit decision, finish the atomic transaction even if cancelled.
      await durableWrite(join(this.rootDir, JOURNAL), JSON.stringify({ version: 1, files } satisfies Journal), options.signal)
      await this.recoverTransaction()
      return results
    })
  }

  /** Return modules in topological dependency order (lower layers and dependencies first). */
  async topologicalModules(targetModulePaths?: readonly string[]): Promise<ModuleRecord[]> {
    return orderModules(await this.listModules(), targetModulePaths)
  }
}
