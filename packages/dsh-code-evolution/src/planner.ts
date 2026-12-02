import { randomUUID } from 'node:crypto'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { appendPluginRecord } from '@deepseek-ai/dsh-session'
import { original } from './identity.js'
import { formatCatalogSummary } from './catalog.js'
import { PrimitiveContractValidationError, validateFunctionContract, validateImproveContract, validatePrimitiveContract } from './contract.js'
import { HashlineEditError } from './hashline.js'
import { parseDeclarativeCodeBlock } from './parser.js'
import { ModuleValidationError, orderModules } from './store.js'
import type { LayeredCodeStore, WriteModuleOptions } from './store.js'
import type {
  CodeEvolutionDispatcher, DeclareFunctionRequest, EvolutionActionSummary,
  FunctionSymbol, ImproveFunctionRequest, ModuleRecord, ParsedCodeBlock,
  PrimitiveContract, SubagentWorkResult,
} from './types.js'

export type EvolutionRepairCategory = 'dependency_changed' | 'primitive_contract' | 'signature' | 'cas_conflict' | 'source_validation' | 'unknown'

export interface EvolutionTaskRepairEvent {
  readonly flightId: string
  readonly taskId: string
  readonly symbolId: string
  readonly modulePath: string
  readonly operation: 'implement' | 'improve'
  readonly label: string
  readonly attempt: number
  readonly decision: 'relaunch' | 'exhausted'
  readonly category: EvolutionRepairCategory
  readonly truncated: boolean
}

declare module '@deepseek-ai/dsh-session' {
  interface PluginRecordMap {
    'plugin:dsh-code-evolution/task-repair': EvolutionTaskRepairEvent
  }
}

class CandidateValidationError extends ModuleValidationError {
  constructor(modulePath: string, detail: string, readonly category: EvolutionRepairCategory) {
    super(modulePath, detail)
  }
}

export interface EvolutionFlightOptions {
  readonly store: LayeredCodeStore
  readonly dispatcher: CodeEvolutionDispatcher
  readonly primitiveContract: PrimitiveContract | null
  readonly agent: Agent
  readonly signal: AbortSignal
  readonly maxRepairAttempts?: number
  readonly maxConcurrentSubagents?: number
  readonly strictImproveContract?: boolean
  /** Benchmark-only reproduction of the former improve/layer barriers. */
  readonly legacyBatchScheduling?: boolean
}

export interface EvolutionFlightResult {
  readonly modules: ModuleRecord[]
  readonly parsed: ParsedCodeBlock
  readonly summary: EvolutionActionSummary
}

interface Intent {
  readonly key: string
  readonly order: number
  readonly declaration?: DeclareFunctionRequest
  readonly improvement?: ImproveFunctionRequest
  node?: TaskNode
}

interface TaskNode {
  readonly id: string
  readonly kind: 'implement' | 'improve'
  readonly order: number
  readonly layer: string
  readonly modulePath: string
  readonly targetName: string
  readonly symbolId: string
  readonly declaration?: DeclareFunctionRequest
  readonly improvement?: ImproveFunctionRequest
  readonly reuse: boolean
  dependencies: Set<string>
  /** Parsed imports and the source digest visible to the child when it was dispatched. */
  sourceDependencies: Map<string, string | undefined>
  unresolved: string[]
  state: 'pending' | 'running' | 'complete'
  attempts: number
  version: number
  lastError: string | null
  lastCategory: EvolutionRepairCategory | null
  controller?: AbortController
  output?: { record: ModuleRecord; summary: string; previousDigest: string | null }
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function declarationKey(request: DeclareFunctionRequest): string {
  return JSON.stringify(['declare', request.name, request.layer ?? null, request.modulePath ?? null,
    request.signature.trim(), request.spec.trim(), Boolean(request.isAsync), [...(request.dependsOn ?? [])].sort()])
}

function improvementKey(request: ImproveFunctionRequest): string {
  return JSON.stringify(['improve', request.target, request.guidance.trim(), request.targetSignature?.trim() ?? null,
    typeof request.direction === 'string' ? [request.direction] : [...(request.direction ?? [])].sort(), [...(request.dependsOn ?? [])].sort()])
}


function findFunction(modules: Iterable<ModuleRecord>, reference: string): { record: ModuleRecord; symbol: FunctionSymbol } | undefined {
  const matches: { record: ModuleRecord; symbol: FunctionSymbol }[] = []
  for (const record of modules) {
    for (const symbol of record.functions) {
      if (symbol.id === reference) return { record, symbol }
      if (symbol.name === reference) matches.push({ record, symbol })
    }
  }
  if (matches.length > 1) throw new Error(`Ambiguous function name ${JSON.stringify(reference)}; qualify as one of: ${matches.map(found => found.symbol.id).join(', ')}`)
  return matches[0]
}

/**
 * A flight owns only in-memory candidates until finalize verifies the complete call.
 * Discovery adds edges, never layer/improvement barriers; late edges invalidate only
 * the affected task and its descendants. Every activation consumes its repair budget.
 */
export class EvolutionFlight {
  private readonly flightId = randomUUID()
  private readonly controller = new AbortController()
  private readonly signal: AbortSignal
  private readonly concurrency: number
  private readonly maxRepairs: number
  private readonly intents: Intent[] = []
  private readonly keys = new Set<string>()
  private readonly nodes = new Map<string, TaskNode>()
  private readonly active = new Map<string, Promise<void>>()
  private readonly waiters = new Set<() => void>()
  private readonly validatedPrimitiveSources = new Map<string, string>()
  private readonly ready: Promise<void>
  private base = new Map<string, ModuleRecord>()
  private initialized = false
  private sealed = false
  private scheduled = false
  private failure: Error | undefined
  private streamingContext = ''
  private finalKey: string | undefined
  private finalResult: Promise<EvolutionFlightResult> | undefined

  constructor(private readonly options: EvolutionFlightOptions) {
    this.concurrency = options.maxConcurrentSubagents ?? 8
    this.maxRepairs = options.maxRepairAttempts ?? 2
    if (!Number.isSafeInteger(this.concurrency) || this.concurrency < 1) throw new Error('maxConcurrentSubagents must be a positive integer')
    if (!Number.isSafeInteger(this.maxRepairs) || this.maxRepairs < 0) throw new Error('maxRepairAttempts must be a nonnegative integer')
    const signal = AbortSignal.any([options.signal, this.controller.signal])
    this.signal = signal
    signal.addEventListener('abort', () => this.changed(), { once: true })
    this.ready = (async () => {
      signal.throwIfAborted()
      this.base = new Map((await options.store.listModules(signal)).map(record => [record.modulePath, record]))
      this.initialized = true
      this.schedule()
    })().catch(error => this.fail(error))
  }

  updateContext(streamingContext: string): void {
    this.streamingContext = streamingContext
  }

  addDeclarations(items: readonly DeclareFunctionRequest[], streamingContext?: string): void {
    this.assertAccepting()
    if (streamingContext !== undefined) this.updateContext(streamingContext)
    for (const declaration of items) this.addIntent({ declaration, key: declarationKey(declaration) })
    this.schedule()
  }

  addImprovements(items: readonly ImproveFunctionRequest[], streamingContext?: string): void {
    this.assertAccepting()
    if (streamingContext !== undefined) this.updateContext(streamingContext)
    for (const improvement of items) {
      validateImproveContract(this.options.store.language, improvement, this.options.strictImproveContract)
      this.addIntent({ improvement, key: improvementKey(improvement) })
    }
    this.schedule()
  }

  abort(reason?: unknown): void {
    this.controller.abort(reason)
    this.changed()
  }

  /** Drain children without committing and without rejecting during cancellation cleanup. */
  async drain(): Promise<void> {
    await this.ready
    this.pumpSafely()
    while (this.active.size) await Promise.all([...this.active.values()])
  }

  finalize(code: string, overrides: { declare?: readonly DeclareFunctionRequest[]; improve?: readonly ImproveFunctionRequest[] } = {}): Promise<EvolutionFlightResult> {
    const key = JSON.stringify([code, overrides.declare ?? [], overrides.improve ?? []])
    if (this.finalResult) {
      if (this.finalKey !== key) return Promise.reject(new Error('Evolution flight was already handed off to a different final call'))
      return this.finalResult
    }
    this.finalKey = key
    this.sealed = true
    this.finalResult = this.finish(code, overrides).catch(async error => {
      this.fail(error)
      await this.drain()
      throw error
    })
    return this.finalResult
  }

  private assertAccepting(): void {
    this.check()
    if (this.sealed) throw new Error('Cannot add declarations to a finalized evolution flight')
    if (this.options.legacyBatchScheduling) throw new Error('legacyBatchScheduling supports nonstream finalization only; incremental discovery is disabled')
  }

  private check(): void {
    if (this.failure) throw this.failure
    this.signal.throwIfAborted()
  }

  private addIntent(input: Omit<Intent, 'order'>): void {
    if (this.keys.has(input.key)) return
    this.keys.add(input.key)
    this.intents.push({ ...input, order: this.intents.length })
  }

  private changed(): void {
    for (const wake of this.waiters) wake()
    this.waiters.clear()
  }

  private fail(error: unknown): void {
    this.failure ??= error instanceof Error ? error : new Error(String(error))
    this.abort(this.failure)
  }

  private schedule(): void {
    if (this.scheduled || this.signal.aborted) return
    this.scheduled = true
    queueMicrotask(() => {
      this.scheduled = false
      this.pumpSafely()
    })
  }

  private pumpSafely(): void {
    if (!this.initialized || this.signal.aborted || this.failure) return
    if (this.options.legacyBatchScheduling && !this.sealed) return
    try { this.pump() } catch (error) { this.fail(error) }
    this.changed()
  }

  private declarationLocation(declaration: DeclareFunctionRequest): { layer: string; modulePath: string } {
    const { store } = this.options
    const layer = declaration.layer ?? store.layers[1] ?? store.layers[0]!
    const requested = declaration.modulePath?.replace(/\\/g, '/').replace(/\.(py|ts|js)$/, '')
    const path = requested ? (requested.includes('/') ? requested : `${layer}/${requested}`) : `${layer}/${declaration.name}`
    const location = store.validateModulePath(path)
    if (declaration.layer && declaration.layer !== location.layer) throw new Error(`Declaration ${declaration.name} layer ${declaration.layer} disagrees with module ${location.modulePath}`)
    return location
  }

  private materialize(): void {
    // Declarations can resolve an earlier forward-referenced improvement in this pass.
    for (const intent of this.intents) {
      if (intent.node || !intent.declaration) continue
      const declaration = intent.declaration
      const location = this.declarationLocation(declaration)
      const found = findFunction(this.base.values(), declaration.modulePath ? `${location.modulePath}.${declaration.name}` : declaration.name)
      const modulePath = found?.record.modulePath ?? location.modulePath
      const symbolId = `${modulePath}.${declaration.name}`
      const duplicate = [...this.nodes.values()].find(node => node.declaration && node.symbolId === symbolId)
      if (duplicate) {
        const canonical = (request: DeclareFunctionRequest): string => declarationKey({ ...request, layer: duplicate.layer, modulePath })
        if (canonical(duplicate.declaration!) !== canonical(declaration)) throw new Error(`Conflicting declarations for ${symbolId}`)
        intent.node = duplicate
        continue
      }
      let reuseError: string | null = null
      let reuseCategory: EvolutionRepairCategory | null = null
      if (found) {
        try { this.validatePrimitiveModule(found.record.modulePath, found.record.source) } catch (error) {
          reuseError = message(error)
          reuseCategory = error instanceof CandidateValidationError ? error.category : 'unknown'
        }
      }
      const reuse = Boolean(found) && reuseError === null
      const node: TaskNode = {
        id: `${intent.order}:implement:${symbolId}`, kind: 'implement', order: intent.order,
        layer: found?.record.layer ?? location.layer, modulePath, targetName: declaration.name, symbolId,
        declaration, reuse, dependencies: new Set(), sourceDependencies: new Map(), unresolved: [],
        state: reuse ? 'complete' : 'pending', attempts: 0, version: 0, lastError: reuseError, lastCategory: reuseCategory,
      }
      intent.node = node
      this.nodes.set(node.id, node)
    }
    for (const intent of this.intents) {
      if (intent.node || !intent.improvement) continue
      const improvement = intent.improvement
      const found = findFunction(this.base.values(), improvement.target)
      const planned = this.resolveNodeReference(improvement.target).filter(node => node.symbolId === improvement.target || node.targetName === improvement.target)
      if (!found && !planned.length) continue
      const modulePath = found?.record.modulePath ?? planned[0]!.modulePath
      const targetName = found?.symbol.name ?? planned[0]!.targetName
      const symbolId = `${modulePath}.${targetName}`
      const node: TaskNode = {
        id: `${intent.order}:improve:${symbolId}`, kind: 'improve', order: intent.order,
        layer: found?.record.layer ?? planned[0]!.layer, modulePath, targetName, symbolId,
        improvement, reuse: false, dependencies: new Set(), sourceDependencies: new Map(), unresolved: [], state: 'pending',
        attempts: 0, version: 0, lastError: null, lastCategory: null,
      }
      intent.node = node
      this.nodes.set(node.id, node)
    }
  }

  private resolveNodeReference(reference: string): TaskNode[] {
    const exact = [...this.nodes.values()].filter(node => node.symbolId === reference || node.modulePath === reference)
    if (exact.length) return exact.sort((a, b) => a.order - b.order)
    const bare = [...this.nodes.values()].filter(node => node.targetName === reference)
    if (new Set(bare.map(node => node.symbolId)).size > 1) throw new Error(`Ambiguous dependency ${JSON.stringify(reference)}; qualify its module and function`)
    return bare.sort((a, b) => a.order - b.order)
  }

  private legacyPhase(node: TaskNode): number {
    return node.kind === 'improve' ? 0 : this.options.store.layers.indexOf(node.layer) + 1
  }

  private rebuildGraph(): void {
    const nodes = [...this.nodes.values()].sort((a, b) => a.order - b.order)
    const previousByModule = new Map<string, TaskNode>()
    const invalid = new Set<string>()
    for (const node of nodes) {
      const dependencies = new Set<string>()
      const unresolved: string[] = []
      if (!node.reuse) {
        const previous = previousByModule.get(node.modulePath)
        if (previous) dependencies.add(previous.id)
        previousByModule.set(node.modulePath, node)
      }
      const request = node.declaration ?? node.improvement!
      const explicit = new Set(request.dependsOn ?? [])
      for (const reference of explicit) {
        const matches = this.resolveNodeReference(reference)
        const dependency = matches.filter(candidate => !candidate.reuse).at(-1) ?? matches.at(-1)
        const stored = findFunction(this.base.values(), reference)?.record ?? this.base.get(reference)
        const layer = dependency?.layer ?? stored?.layer
        if (layer && this.options.store.layers.indexOf(layer) > this.options.store.layers.indexOf(node.layer)) {
          throw new Error(`Layer violation: ${node.symbolId} cannot depend on higher layer ${reference}`)
        }
        if (dependency) dependencies.add(dependency.id)
        else if (!stored) unresolved.push(reference)
      }
      if (!node.reuse && node.state !== 'pending' && [...dependencies].some(id => !node.dependencies.has(id))) invalid.add(node.id)
      // Prose is not a dependency declaration (e.g. "Do not call helper"). Only
      // explicit dependsOn and imports parsed from an actual candidate create edges.
      for (const [reference, seenDigest] of node.sourceDependencies) {
        const matches = this.resolveNodeReference(reference)
        const dependency = matches.filter(candidate => !candidate.reuse).at(-1) ?? matches.at(-1)
        if (!dependency) continue // Missing imports still fail snapshot validation and enter repair.
        if (this.options.store.layers.indexOf(dependency.layer) > this.options.store.layers.indexOf(node.layer)) continue
        dependencies.add(dependency.id)
        const currentDigest = dependency.output?.record.digest ?? (dependency.reuse ? this.base.get(dependency.modulePath)?.digest : undefined)
        if (!node.reuse && node.state !== 'pending' && (dependency.state !== 'complete' || currentDigest !== seenDigest)) invalid.add(node.id)
      }
      node.dependencies = dependencies
      node.unresolved = unresolved
    }
    if (this.options.legacyBatchScheduling) {
      for (const node of nodes) {
        if (node.reuse) continue
        for (const id of node.dependencies) {
          const dependency = this.nodes.get(id)!
          if (!dependency.reuse && this.legacyPhase(dependency) > this.legacyPhase(node)) {
            throw new Error(`Legacy batch scheduling cannot satisfy reverse dependency: ${node.symbolId} (${node.kind}, ${node.layer}) depends on later phase ${dependency.symbolId} (${dependency.kind}, ${dependency.layer})`)
          }
        }
      }
    }
    const visiting = new Set<string>()
    const visited = new Set<string>()
    const visit = (node: TaskNode): void => {
      if (visiting.has(node.id)) throw new Error(`Circular evolution task dependency: ${[...visiting, node.id].map(id => this.nodes.get(id)!.symbolId).join(' -> ')}`)
      if (visited.has(node.id)) return
      visiting.add(node.id)
      for (const id of node.dependencies) visit(this.nodes.get(id)!)
      visiting.delete(node.id)
      visited.add(node.id)
    }
    for (const node of nodes) visit(node)
    if (invalid.size) {
      const edges = [...invalid].map(id => {
        const node = this.nodes.get(id)!
        return `${node.symbolId} now waits for ${[...node.dependencies].map(dependency => this.nodes.get(dependency)!.symbolId).join(', ')}`
      })
      this.invalidate(invalid, `Dependency graph changed after dispatch: ${edges.join('; ')}. Regenerate using those in-memory dependency results.`, 'dependency_changed')
    }
    if (this.sealed) {
      const unknown = this.intents.find(intent => !intent.node)
      if (unknown) throw new Error(`Cannot improve unknown function ${JSON.stringify(unknown.improvement!.target)}: not found in repository or final declarations`)
      const blocked = nodes.find(node => node.unresolved.length)
      if (blocked) throw new Error(`Unresolved dependency for ${blocked.symbolId}: ${blocked.unresolved.join(', ')}`)
    }
  }

  private invalidate(seeds: Set<string>, error: string, category: EvolutionRepairCategory): void {
    for (;;) {
      const before = seeds.size
      for (const node of this.nodes.values()) if ([...node.dependencies].some(id => seeds.has(id))) seeds.add(node.id)
      if (seeds.size === before) break
    }
    for (const id of seeds) {
      const node = this.nodes.get(id)!
      if (node.reuse) continue
      node.version++
      node.controller?.abort(new Error(error))
      node.output = undefined
      node.lastError = error
      node.lastCategory = category
      node.state = 'pending'
    }
  }

  private recordRepair(node: TaskNode, decision: EvolutionTaskRepairEvent['decision']): void {
    const session = this.options.agent.session
    if (!session) return // Library-only callers can supply an agent without a persisted session.
    const label = `${node.kind}: ${node.symbolId}`
    appendPluginRecord(original(session), 'plugin:dsh-code-evolution/task-repair', {
      flightId: this.flightId, taskId: node.id.slice(0, 1024), symbolId: node.symbolId.slice(0, 1024),
      modulePath: node.modulePath.slice(0, 1024), operation: node.kind, label: label.slice(0, 1024),
      attempt: node.attempts, decision, category: node.lastCategory ?? 'unknown',
      truncated: [node.id, node.symbolId, node.modulePath, label].some(value => value.length > 1024),
    })
  }

  private pump(): void {
    this.materialize()
    this.rebuildGraph()
    let phase: number | undefined
    if (this.options.legacyBatchScheduling) {
      phase = Infinity
      for (const node of this.nodes.values()) {
        if (!node.reuse && node.state !== 'complete') phase = Math.min(phase, this.legacyPhase(node))
      }
    }
    for (const node of [...this.nodes.values()].sort((a, b) => a.order - b.order)) {
      if (this.active.size >= this.concurrency) break
      if (node.state !== 'pending' || this.active.has(node.id) || node.unresolved.length) continue
      if (phase !== undefined && this.legacyPhase(node) !== phase) continue
      if ([...node.dependencies].some(id => this.nodes.get(id)!.state !== 'complete')) continue
      if (node.attempts > this.maxRepairs) {
        this.recordRepair(node, 'exhausted')
        throw new Error(`${node.symbolId} exhausted ${this.maxRepairs} repair attempts: ${node.lastError}`)
      }
      node.state = 'running'
      node.attempts++
      if (node.lastError !== null) this.recordRepair(node, 'relaunch')
      node.controller = new AbortController()
      const version = node.version
      const signal = AbortSignal.any([this.signal, node.controller.signal])
      const promise = this.runNode(node, signal).then(output => {
        if (version !== node.version || this.signal.aborted) return
        node.output = output
        node.state = 'complete'
      }).catch(error => {
        if (version !== node.version || this.signal.aborted) return
        node.lastError = message(error)
        node.lastCategory = error instanceof CandidateValidationError ? error.category
          : (error instanceof ModuleValidationError || error instanceof HashlineEditError) ? 'source_validation'
          : 'unknown'
        if (node.attempts > this.maxRepairs) {
          this.recordRepair(node, 'exhausted')
          this.fail(error)
        } else node.state = 'pending'
      }).finally(() => {
        this.active.delete(node.id)
        this.pumpSafely()
      })
      this.active.set(node.id, promise)
    }
  }

  private snapshot(): Map<string, ModuleRecord> {
    const result = new Map(this.base)
    for (const node of [...this.nodes.values()].sort((a, b) => a.order - b.order)) {
      if (node.output) result.set(node.modulePath, node.output.record)
    }
    return result
  }

  private async runNode(node: TaskNode, signal: AbortSignal): Promise<NonNullable<TaskNode['output']>> {
    signal.throwIfAborted()
    const { store, dispatcher, agent, primitiveContract } = this.options
    const snapshot = this.snapshot()
    const existing = snapshot.get(node.modulePath)
    const signatures = [...this.nodes.values()].filter(item => item.declaration).map(item => `${item.symbolId}: ${item.declaration!.signature}`)
    const streamingContext = [this.streamingContext, signatures.length ? `Declarations discovered in the current call:\n${signatures.join('\n')}` : ''].filter(Boolean).join('\n\n')
    const dependencyPaths = new Set([...node.dependencies].map(id => this.nodes.get(id)!.modulePath))
    for (const ref of (node.declaration ?? node.improvement!).dependsOn ?? []) {
      const found = findFunction(snapshot.values(), ref)?.record ?? snapshot.get(ref)
      if (found) dependencyPaths.add(found.modulePath)
    }
    const dependencyModules = [...dependencyPaths].flatMap(path => snapshot.get(path) ? [snapshot.get(path)!] : [])
    for (const dependency of dependencyModules) this.validatePrimitiveModule(dependency.modulePath, dependency.source)
    const common = {
      language: store.language, primitiveContract, agent, signal, streamingContext,
      dependencyModules, lastError: node.lastError,
      catalogSummary: `${formatCatalogSummary([...snapshot.values()], store.layers)}\n\nCURRENT CALL DECLARATIONS:\n${signatures.join('\n')}`,
    }
    let out: SubagentWorkResult
    if (node.declaration) {
      const declaration = node.lastError ? { ...node.declaration, spec: `${node.declaration.spec}\nPrevious validation error to fix: ${node.lastError}` } : node.declaration
      out = await dispatcher.implement({ ...common, layer: node.layer, modulePath: node.modulePath, declaration, existingModuleSource: existing?.source ?? null })
    } else {
      const request = node.improvement!
      const targetSymbol = existing?.functions.find(symbol => symbol.name === node.targetName)
      if (!existing || !targetSymbol) throw new Error(`Cannot improve unknown function ${node.symbolId}`)
      out = await dispatcher.improve({
        ...common, record: existing, targetSymbol, request,
        guidance: node.lastError ? `${request.guidance}\nPrevious validation error to fix: ${node.lastError}` : request.guidance,
      })
    }
    signal.throwIfAborted()
    this.validatePrimitiveModule(node.modulePath, out.source)
    const record = store.prepareModule(node.modulePath, out.source)
    this.validateTarget(node, record)
    try {
      for (const symbol of existing?.functions ?? []) {
        if (symbol.name !== node.targetName) validateFunctionContract(store.language, record.source, { name: symbol.name, signature: symbol.signature, isAsync: symbol.isAsync })
      }
    } catch (error) {
      throw new CandidateValidationError(node.modulePath, message(error), 'signature')
    }
    node.sourceDependencies = new Map(record.imports.map(path => [path, snapshot.get(path)?.digest]))
    return { record, summary: out.summary, previousDigest: existing?.digest ?? null }
  }

  private validatePrimitiveModule(modulePath: string, source: string): void {
    if (this.options.primitiveContract?.callConvention !== 'named-object' || this.validatedPrimitiveSources.get(modulePath) === source) return
    try {
      validatePrimitiveContract(this.options.store.language, source, this.options.primitiveContract, modulePath)
      this.validatedPrimitiveSources.set(modulePath, source)
    } catch (error) {
      throw new CandidateValidationError(modulePath, message(error), error instanceof PrimitiveContractValidationError ? 'primitive_contract' : 'source_validation')
    }
  }

  private validateTarget(node: TaskNode, record: ModuleRecord): void {
    try {
      validateFunctionContract(this.options.store.language, record.source, {
        name: node.targetName, signature: node.declaration?.signature ?? node.improvement?.targetSignature,
        isAsync: node.declaration?.isAsync,
      })
    } catch (error) {
      throw new CandidateValidationError(record.modulePath, message(error), 'signature')
    }
  }

  private async completeTasks(): Promise<void> {
    await this.ready
    for (;;) {
      this.check()
      this.pumpSafely()
      this.check()
      if ([...this.nodes.values()].every(node => node.state === 'complete') && !this.active.size) return
      if (!this.active.size) throw new Error('Evolution task graph has no runnable task')
      const { promise, resolve } = Promise.withResolvers<void>()
      this.waiters.add(resolve)
      await promise
    }
  }

  private async repairPublication(error: unknown, publicationAttempt: number): Promise<void> {
    if (!(error instanceof ModuleValidationError)) throw error
    const reason = message(error)
    const affected = new Set<string>()
    let category: EvolutionRepairCategory = error instanceof CandidateValidationError ? error.category : 'source_validation'
    if (reason.startsWith('CAS conflict')) {
      category = 'cas_conflict'
      if (publicationAttempt >= this.maxRepairs) throw error
      const prior = new Map(orderModules([...this.snapshot().values()]).map(record => [record.modulePath, record]))
      const latest = new Map((await this.options.store.listModules(this.signal)).map(record => [record.modulePath, record]))
      const changed = new Set([...this.base.keys(), ...latest.keys()].filter(path => this.base.get(path)?.digest !== latest.get(path)?.digest))
      for (const node of this.nodes.values()) {
        if (changed.has(node.modulePath) || prior.get(node.modulePath)?.imports.some(path => changed.has(path))) affected.add(node.id)
        for (const ref of (node.declaration ?? node.improvement!).dependsOn ?? []) {
          const found = findFunction(this.base.values(), ref)?.record ?? this.base.get(ref)
          if (found && changed.has(found.modulePath)) affected.add(node.id)
        }
      }
      this.base = latest
    } else {
      const candidates = [...this.nodes.values()].filter(node => !node.reuse && node.modulePath === error.modulePath).sort((a, b) => a.order - b.order)
      const node = candidates.at(-1) ?? [...this.nodes.values()].find(node => !node.reuse && node.output?.record.imports.includes(error.modulePath))
      if (!node) throw error
      affected.add(node.id)
    }
    this.invalidate(affected, reason, category)
    this.schedule()
  }

  private async finish(code: string, overrides: { declare?: readonly DeclareFunctionRequest[]; improve?: readonly ImproveFunctionRequest[] }): Promise<EvolutionFlightResult> {
    this.check()
    const { store } = this.options
    const parsed = parseDeclarativeCodeBlock(store.language, code, overrides, { strictImproveContract: this.options.strictImproveContract })
    const finalKeys = new Set([...parsed.declarations.map(declarationKey), ...parsed.improvements.map(improvementKey)])
    for (const intent of this.intents) {
      if (!finalKeys.has(intent.key)) throw new Error('Final tool call does not match a streamed evolution declaration or improvement')
    }
    const requestOrder = this.options.legacyBatchScheduling ? [
      ...parsed.improvements.map((_, index) => ({ kind: 'improve' as const, index })),
      ...parsed.declarations.map((_, index) => ({ kind: 'declare' as const, index })),
    ] : parsed.requestOrder ?? [
      ...parsed.declarations.map((_, index) => ({ kind: 'declare' as const, index })),
      ...parsed.improvements.map((_, index) => ({ kind: 'improve' as const, index })),
    ]
    const finalOrderKeys: string[] = []
    for (const request of requestOrder) {
      if (request.kind === 'declare') {
        const declaration = parsed.declarations[request.index]!
        const key = declarationKey(declaration)
        finalOrderKeys.push(key)
        this.addIntent({ declaration, key })
      } else {
        const improvement = parsed.improvements[request.index]!
        validateImproveContract(store.language, improvement, this.options.strictImproveContract)
        const key = improvementKey(improvement)
        finalOrderKeys.push(key)
        this.addIntent({ improvement, key })
      }
    }
    await this.ready
    this.check()
    this.materialize()
    const intentsByKey = new Map(this.intents.map(intent => [intent.key, intent]))
    const finalPositions = new Map<string, number>()
    for (let position = 0; position < finalOrderKeys.length; position++) {
      const node = intentsByKey.get(finalOrderKeys[position]!)?.node
      if (node && !node.reuse && !finalPositions.has(node.id)) finalPositions.set(node.id, position)
    }
    const previousPosition = new Map<string, number>()
    for (const node of [...this.nodes.values()].sort((a, b) => a.order - b.order)) {
      if (node.reuse) continue
      const position = finalPositions.get(node.id)
      if (position === undefined || position < (previousPosition.get(node.modulePath) ?? -1)) {
        throw new Error(`Final tool call reorders streamed mutations for ${node.modulePath}; the final request order must match the discovered same-module chain`)
      }
      previousPosition.set(node.modulePath, position)
    }
    let publicationAttempt = 0
    for (;;) {
      await this.completeTasks()
      this.check()
      const snapshot = this.snapshot()
      const mutations = [...this.nodes.values()].filter(node => !node.reuse).sort((a, b) => a.order - b.order)
      const lastByModule = new Map(mutations.map(node => [node.modulePath, node]))
      const lastBySymbol = new Map(mutations.map(node => [node.symbolId, node]))
      try {
        for (const node of this.nodes.values()) {
          const record = snapshot.get(node.modulePath)
          if (!record) throw new ModuleValidationError(node.modulePath, `Missing final module for ${node.symbolId}`)
          // Implementations were checked when generated; the last mutation of a
          // symbol owns its final contract, including a parameterizing improvement.
          if (!lastBySymbol.has(node.symbolId) || lastBySymbol.get(node.symbolId) === node) this.validateTarget(node, record)
        }
        for (const record of snapshot.values()) this.validatePrimitiveModule(record.modulePath, record.source)
        store.validateSnapshot([...snapshot.values()])
        const modules = orderModules([...snapshot.values()])
        const writes: WriteModuleOptions[] = modules.flatMap(record => {
          const node = lastByModule.get(record.modulePath)
          return node ? [{ modulePath: record.modulePath, source: record.source,
            expectedDigest: this.base.get(record.modulePath)?.digest ?? null, operation: node.kind,
            reason: mutations.filter(item => item.modulePath === record.modulePath).map(item => `${item.symbolId}: ${item.declaration?.spec ?? item.improvement!.guidance}`).join('\n'),
            actor: this.options.dispatcher.name }] : []
        })
        this.check()
        if (writes.length) await store.writeBatch(writes, { signal: this.signal, expectedDigests: Object.fromEntries([...this.base].map(([path, record]) => [path, record.digest])) })
        const changedIds = new Set(mutations.map(node => node.symbolId))
        const reused = new Set([...this.nodes.values()].filter(node => node.reuse && !changedIds.has(node.symbolId)).map(node => node.symbolId))
        return { modules, parsed, summary: {
          reused: [...reused],
          implemented: mutations.filter(node => node.kind === 'implement').map(node => ({ id: node.symbolId, digest: snapshot.get(node.modulePath)!.digest, summary: node.output!.summary })),
          improved: mutations.filter(node => node.kind === 'improve').map(node => ({ id: node.symbolId, previousDigest: node.output!.previousDigest!, digest: snapshot.get(node.modulePath)!.digest, summary: node.output!.summary })),
        } }
      } catch (error) {
        this.check()
        await this.repairPublication(error, publicationAttempt++)
      }
    }
  }
}
