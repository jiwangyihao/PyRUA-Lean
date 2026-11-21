import type { Agent } from '@deepseek-ai/dsh-agent'
import { parseDeclarativeCodeBlock } from './parser.js'
import type { LayeredCodeStore } from './store.js'
import type {
  CodeEvolutionDispatcher,
  DeclareFunctionRequest,
  ImproveFunctionRequest,
  ModuleRecord,
  PrimitiveContract,
  ResolveResult,
} from './types.js'

export interface ResolveOptions {
  readonly store: LayeredCodeStore
  readonly dispatcher: CodeEvolutionDispatcher
  readonly primitiveContract: PrimitiveContract | null
  readonly agent: Agent
  readonly signal: AbortSignal
  readonly declare?: readonly DeclareFunctionRequest[]
  readonly improve?: readonly ImproveFunctionRequest[]
  readonly maxRepairAttempts?: number
}

export function formatCatalogSummary(modules: readonly ModuleRecord[], layers: readonly string[]): string {
  if (!modules.length) {
    return `Repository is empty (layers: ${layers.join(' -> ')}). Declare new functions to seed lower layers first.`
  }
  const byLayer = new Map<string, ModuleRecord[]>()
  for (const layer of layers) byLayer.set(layer, [])
  for (const mod of modules) byLayer.get(mod.layer)?.push(mod)
  const lines: string[] = [`Layered Code Repository (${layers.join(' -> ')}):`]
  for (const layer of layers) {
    const group = byLayer.get(layer) ?? []
    if (!group.length) continue
    lines.push(`## Layer: ${layer}`)
    for (const mod of group) {
      for (const fn of mod.functions) {
        const docOneLine = fn.doc ? ` — ${fn.doc.split('\n')[0]!.slice(0, 120)}` : ''
        lines.push(`- ${fn.id}: ${fn.signature}${docOneLine}`)
      }
    }
  }
  return lines.join('\n')
}

/**
 * Assemble the final executable code block for PtcExecutor by binding resolved
 * layered modules in topological order so functions can call both lower-layer
 * repo functions AND host execution primitives (e.g. `robo` / `tools`) inside
 * sandboxed Python or Node PTC runtimes.
 */
export function assembleExecutableCode(
  store: LayeredCodeStore,
  orderedModules: readonly ModuleRecord[],
  compositionCode: string,
  primitiveContract: PrimitiveContract | null,
): string {
  if (!orderedModules.length) return compositionCode
  if (store.language === 'python') {
    const globalName = primitiveContract?.globalName ?? 'tools'
    const header = [
      'import builtins as __evo_builtins, sys as __evo_sys', `if ${JSON.stringify(store.rootDir)} not in __evo_sys.path: __evo_sys.path.insert(0, ${JSON.stringify(store.rootDir)})`,
      `if ${JSON.stringify(globalName)} in globals(): setattr(__evo_builtins, ${JSON.stringify(globalName)}, globals()[${JSON.stringify(globalName)}])`,
      `if 'tools' in globals(): setattr(__evo_builtins, 'tools', globals()['tools'])`,
      ...orderedModules.flatMap(mod => {
        const pyMod = mod.modulePath.replace(/\//g, '.')
        const names = mod.functions.map(f => f.name)
        return names.length ? [`from ${pyMod} import ${names.join(', ')}`] : []
      }),
    ]
    return `${header.join('\n')}\n\n${compositionCode}`
  }
  // TypeScript: inline modules in topological DAG order (stripping intra-repo imports & export keywords)
  // so sandboxed NodePtcRuntime worker threads execute layered calls directly against live host primitives.
  const chunks = orderedModules.map(mod => {
    const body = mod.source
      .replace(/^\s*import\s+[^;\n]+;?$/gm, '')
      .replace(/^\s*export\s+(?=(?:async\s+)?function|const|let|var|class)/gm, '')
      .trim()
    return `// --- repo module: ${mod.modulePath} (layer: ${mod.layer}) ---\n${body}`
  })
  return `${chunks.join('\n\n')}\n\n// --- main composition ---\n${compositionCode}`
}

function defaultModuleForDeclaration(decl: DeclareFunctionRequest, layers: readonly string[]): { layer: string; modulePath: string } {
  if (decl.modulePath) {
    const normalized = decl.modulePath.replace(/\\/g, '/').replace(/\.(py|ts|js)$/, '')
    const parts = normalized.split('/')
    if (parts.length >= 2) return { layer: parts[0]!, modulePath: parts.join('/') }
    const layer = decl.layer ?? (layers[1] ?? layers[0]!)
    return { layer, modulePath: `${layer}/${parts[0]}` }
  }
  const layer = decl.layer ?? (layers[1] ?? layers[0]!)
  return { layer, modulePath: `${layer}/${decl.name}` }
}

/**
 * Resolve a Main Agent declarative code block against the on-disk layered repository:
 *   (b) Existing functions with no improvement request -> reused directly.
 *   (c) Existing functions with `@improve` guidance -> parallel Improver sub-agent + CAS commit.
 *   (d) Missing declared functions -> parallel Implementer sub-agent + atomic persist.
 */
export async function resolveAndEvolveCode(code: string, options: ResolveOptions): Promise<ResolveResult> {
  const { store, dispatcher, primitiveContract, agent, signal } = options
  const maxRepairs = options.maxRepairAttempts ?? 2
  await store.init()
  const parsed = parseDeclarativeCodeBlock(store.language, code, {
    declare: options.declare,
    improve: options.improve,
  })
  const initialModules = await store.listModules()
  const catalogSummary = formatCatalogSummary(initialModules, store.layers)

  const reused: string[] = []
  const implemented: Array<{ id: string; digest: string; summary: string }> = []
  const improved: Array<{ id: string; previousDigest: string; digest: string; summary: string }> = []

  // Partition declarations into already-on-disk reuse (b) vs missing implementations (d).
  const toImplement: Array<{ decl: DeclareFunctionRequest; layer: string; modulePath: string }> = []
  const improveTargetSet = new Set(parsed.improvements.map(item => item.target))
  for (const decl of parsed.declarations) {
    const lookupKey = decl.modulePath ? `${decl.modulePath}.${decl.name}` : decl.name
    let existing: { record: ModuleRecord; symbol: { id: string } } | undefined
    try {
      existing = await store.findFunction(lookupKey)
    } catch {
      existing = undefined
    }
    if (existing && !improveTargetSet.has(existing.symbol.id) && !improveTargetSet.has(decl.name)) {
      reused.push(existing.symbol.id)
      continue
    }
    const { layer, modulePath } = defaultModuleForDeclaration(decl, store.layers)
    toImplement.push({ decl, layer, modulePath })
  }

  // Validate every @improve target exists on disk before dispatching.
  const toImprove: Array<{ req: ImproveFunctionRequest; record: ModuleRecord; symbol: ModuleRecord['functions'][number] }> = []
  for (const req of parsed.improvements) {
    const found = await store.findFunction(req.target)
    if (!found) throw new Error(`Cannot improve unknown function ${JSON.stringify(req.target)}: not found in repository`)
    toImprove.push({ req, record: found.record, symbol: found.symbol })
  }

  // Group tasks per modulePath so writes to different modules run in parallel while writes to the same module serialize cleanly.
  const runWithRetry = async <T>(fn: (attempt: number, lastError: string | null) => Promise<T>): Promise<T> => {
    let lastError: string | null = null
    for (let attempt = 0; attempt <= maxRepairs; attempt++) {
      signal.throwIfAborted()
      try {
        return await fn(attempt, lastError)
      } catch (error) {
        lastError = error instanceof Error ? error.message : String(error)
        if (attempt === maxRepairs) throw error
      }
    }
    throw new Error(lastError ?? 'Evolution task failed')
  }

  // Run improvements first (or in parallel across distinct modules), then implementations in layer order so higher layers see newly created lower layers.
  await Promise.all(
    toImprove.map(async ({ req, record, symbol }) => {
      await runWithRetry(async (_attempt, lastError) => {
        const latest = await store.readModule(record.modulePath)
        const latestSym = latest.functions.find(f => f.name === symbol.name) ?? symbol
        const guidance = lastError ? `${req.guidance}\nPrevious validation error to fix: ${lastError}` : req.guidance
        const out = await dispatcher.improve({
          language: store.language,
          record: latest,
          targetSymbol: latestSym,
          guidance,
          primitiveContract,
          catalogSummary,
          agent,
          signal,
        })
        const written = await store.writeModule({
          modulePath: latest.modulePath,
          source: out.source,
          expectedDigest: latest.digest,
          operation: 'improve',
          reason: req.guidance,
          actor: dispatcher.name,
        })
        improved.push({
          id: latestSym.id,
          previousDigest: written.previousDigest ?? latest.digest,
          digest: written.record.digest,
          summary: out.summary,
        })
      })
    }),
  )

  // Group implementations by layer rank so lower layers persist before higher layers that may import them.
  const implByRank = new Map<number, typeof toImplement>()
  for (const item of toImplement) {
    const rank = store.layers.indexOf(item.layer)
    const bucket = implByRank.get(rank) ?? []
    bucket.push(item)
    implByRank.set(rank, bucket)
  }
  for (const rank of [...implByRank.keys()].sort((a, b) => a - b)) {
    const batch = implByRank.get(rank) ?? []
    const currentCatalog = formatCatalogSummary(await store.listModules(), store.layers)
    // Group same-module declarations sequentially, different modules in parallel.
    const byModule = new Map<string, typeof batch>()
    for (const item of batch) {
      const list = byModule.get(item.modulePath) ?? []
      list.push(item)
      byModule.set(item.modulePath, list)
    }
    await Promise.all(
      [...byModule.values()].map(async modTasks => {
        for (const item of modTasks) {
          await runWithRetry(async (_attempt, lastError) => {
            let existing: ModuleRecord | null = null
            try { existing = await store.readModule(item.modulePath) } catch { existing = null }
            const decl = lastError
              ? { ...item.decl, spec: `${item.decl.spec}\nPrevious validation error to fix: ${lastError}` }
              : item.decl
            const out = await dispatcher.implement({
              language: store.language,
              layer: item.layer,
              modulePath: item.modulePath,
              declaration: decl,
              existingModuleSource: existing?.source ?? null,
              primitiveContract,
              catalogSummary: currentCatalog,
              agent,
              signal,
            })
            const written = await store.writeModule({
              modulePath: item.modulePath,
              source: out.source,
              expectedDigest: existing?.digest ?? null,
              operation: 'implement',
              reason: item.decl.spec,
              actor: dispatcher.name,
            })
            implemented.push({
              id: `${item.modulePath}.${item.decl.name}`,
              digest: written.record.digest,
              summary: out.summary,
            })
          })
        }
      }),
    )
  }

  // Record any existing modules referenced in compositionCode that were reused directly.
  const finalModules = await store.topologicalModules()
  for (const mod of finalModules) {
    for (const fn of mod.functions) {
      const wasMutated = implemented.some(x => x.id === fn.id) || improved.some(x => x.id === fn.id)
      if (!wasMutated && !reused.includes(fn.id) && new RegExp(`\\b${fn.name}\\b`).test(parsed.compositionCode)) {
        reused.push(fn.id)
      }
    }
  }
  const executableCode = assembleExecutableCode(store, finalModules, parsed.compositionCode, primitiveContract)
  return {
    executableCode,
    summary: { reused, implemented, improved },
  }
}
