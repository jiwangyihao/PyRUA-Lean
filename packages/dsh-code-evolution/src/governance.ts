import { randomUUID } from 'node:crypto'
import { constants } from 'node:fs'
import { link, lstat, mkdir, open, readdir, unlink } from 'node:fs/promises'
import { join } from 'node:path'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { Context } from '@deepseek-ai/cordis'
import { validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import type { CodeEvolutionConfig, ModuleRecord } from './types.js'
import { LayeredCodeStore } from './store.js'
import { sha256 } from './indexer.js'
import { validateFunctionContract } from './contract.js'
import { inspectPythonSource, inspectTypeScriptFunctions, parseTypeScript } from './source-analysis.js'
import { runReadOnlyFork } from './subagent.js'
import type { RuntimeUsage } from './metering.js'

const AUDIT_DIR = '.evolution-audit'
const MAX_RECORD_BYTES = 16 * 1024 * 1024
const MAX_AUDIT_RECORDS = 20_000
const MAX_MODULES = 500
const MAX_FUNCTIONS = 2_000
const MAX_SOURCE_BYTES = 2 * 1024 * 1024
const MAX_PLAN_MODULES = 20
const MAX_PLAN_BYTES = 1024 * 1024
const MAX_SIMILAR_PAIRS = 1_000

export interface GovernanceUsageInput extends RuntimeUsage {
  readonly runId: string
  readonly outcome: 'succeeded' | 'failed' | 'aborted'
}

interface UsageRecord extends GovernanceUsageInput {
  readonly kind: 'runtime-usage'
  readonly version: 2
  readonly timestamp: string
}

export interface GovernanceAnalysis {
  readonly id: string
  readonly language: LayeredCodeStore['language']
  readonly layers: readonly string[]
  readonly modules: readonly ModuleRecord[]
  readonly audit: {
    readonly mutationCount: number
    readonly changesByModule: Readonly<Record<string, number>>
    readonly ignoredRecords: readonly string[]
  }
  readonly usage: {
    readonly recordedRuns: number
    readonly measuredRuns: number
    readonly successfulRuns: number
    readonly failedRuns: number
    readonly completeRuns: number
    readonly partialRuns: number
    readonly unknownRuns: number
    readonly legacyRuns: number
    readonly completionMeasuredRuns: number
    readonly completionUnknownRuns: number
    readonly counts: Readonly<Record<string, number>>
    /** Measured normal completions across all outcomes, or null if never measured.
     * Partial coverage means these are lower bounds, not historical totals. */
    readonly completedCounts: Readonly<Record<string, number>> | null
    readonly completionCoverage: 'unknown' | 'partial' | 'measured-runs-only'
  }
  readonly unobservedFunctions: readonly string[]
  readonly usageCoverage: 'unknown' | 'measured-runs-only'
  readonly similarModules: readonly {
    left: string; right: string; metric: 'body-token-jaccard'; similarity: number; identicalBodies: boolean
  }[]
  readonly abstractionCandidates: readonly {
    modules: readonly string[]; suggestedLayer: string; evidence: string
  }[]
}

export interface GovernanceProposal {
  readonly kind: 'refactor' | 'downlayer' | 'deduplicate' | 'review-unused'
  readonly modulePaths: readonly string[]
  readonly symbolIds: readonly string[]
  readonly rationale: string
}

export interface GovernanceChange {
  readonly modulePath: string
  readonly expectedDigest: string | null
  readonly source: string
  readonly reason: string
}

export interface GovernancePlan {
  readonly id: string
  readonly analysisId: string
  readonly summary: string
  readonly proposals: readonly GovernanceProposal[]
  readonly changes: readonly GovernanceChange[]
}

export interface GovernanceDispatcher {
  propose(input: { analysis: GovernanceAnalysis; agent: Agent; signal: AbortSignal }): Promise<GovernancePlan>
}

export interface GovernanceAnalyzeOptions {
  readonly similarityThreshold?: number
  readonly signal?: AbortSignal
}

function object(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function validateUsage(input: GovernanceUsageInput, store: LayeredCodeStore): void {
  if (typeof input.runId !== 'string' || !input.runId.trim() || input.runId.length > 1024) throw new Error('Runtime usage requires a bounded nonempty runId')
  if (!['succeeded', 'failed', 'aborted'].includes(input.outcome)) throw new Error('Runtime usage outcome is invalid')
  if (!object(input.counts) || Object.keys(input.counts).length > 10_000) throw new Error('Runtime usage counts are invalid or excessive')
  for (const [id, count] of Object.entries(input.counts)) {
    const dot = id.lastIndexOf('.')
    if (dot < 0 || !/^[A-Za-z_$][A-Za-z0-9_$]*$/.test(id.slice(dot + 1))) throw new Error(`Invalid measured function id: ${id}`)
    store.validateModulePath(id.slice(0, dot))
    if (!Number.isSafeInteger(count) || count < 0) throw new Error(`Invalid measured count for ${id}`)
  }
  if (!['complete', 'partial', 'unknown'].includes(input.coverage)) throw new Error('Runtime usage coverage is invalid')
  if (input.completedCounts !== null) {
    if (!object(input.completedCounts)) throw new Error('Runtime completed counts are invalid')
    for (const [id, count] of Object.entries(input.completedCounts)) {
      if (!Object.hasOwn(input.counts, id) || !Number.isSafeInteger(count) || count < 0 || count > input.counts[id]!) throw new Error(`Invalid measured completed count for ${id}`)
    }
  }
  if (input.coverage === 'complete' && (input.completedCounts === null || Object.keys(input.completedCounts).length !== Object.keys(input.counts).length)) throw new Error('Complete runtime coverage requires both counters for every measured function')
  if (input.coverage === 'unknown' && (Object.keys(input.counts).length || input.completedCounts !== null)) throw new Error('Unknown runtime usage cannot invent counts')
}

/** V1 measured entries only. A successful enclosing program is not evidence
 * that every entered function returned normally (it may catch failures). */
function auditUsage(raw: Record<string, unknown>): GovernanceUsageInput {
  if (raw.version === 1) return { runId: raw.runId as string, outcome: raw.outcome as GovernanceUsageInput['outcome'], counts: raw.counts as Record<string, number>, completedCounts: null, coverage: 'partial' }
  if (raw.version !== 2) throw new Error('Unsupported runtime usage version')
  return raw as unknown as UsageRecord
}

async function auditDirectory(store: LayeredCodeStore, create: boolean): Promise<string | undefined> {
  const root = await lstat(store.rootDir).catch((error: NodeJS.ErrnoException) => { if (error.code === 'ENOENT' && !create) return undefined; throw error })
  if (!root) return undefined
  if (root.isSymbolicLink() || !root.isDirectory()) throw new Error('Governance repository root must be a real directory')
  const path = join(store.rootDir, AUDIT_DIR)
  if (create) await mkdir(path, { recursive: true })
  const stat = await lstat(path).catch((error: NodeJS.ErrnoException) => { if (error.code === 'ENOENT') return undefined; throw error })
  if (!stat) return undefined
  if (stat.isSymbolicLink() || !stat.isDirectory()) throw new Error('Governance audit directory must not be a symlink')
  return path
}

async function readAuditRecord(path: string): Promise<unknown> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW)
  try {
    const stat = await file.stat()
    if (!stat.isFile() || stat.size > MAX_RECORD_BYTES) throw new Error('Audit record is not a bounded regular file')
    return JSON.parse(await file.readFile('utf8')) as unknown
  } finally { await file.close() }
}

/** Persist only measured runtime evidence; retries with the same runId cannot inflate counts. */
export async function recordGovernanceUsage(store: LayeredCodeStore, input: GovernanceUsageInput): Promise<boolean> {
  validateUsage(input, store)
  const counts = Object.fromEntries(Object.entries(input.counts).sort(([left], [right]) => left.localeCompare(right)))
  const completedCounts = input.completedCounts === null ? null : Object.fromEntries(Object.entries(input.completedCounts).sort(([left], [right]) => left.localeCompare(right)))
  const directory = await auditDirectory(store, true)
  if (!directory) throw new Error('Runtime usage repository is missing')
  const record: UsageRecord = { kind: 'runtime-usage', version: 2, timestamp: new Date().toISOString(), runId: input.runId, outcome: input.outcome, coverage: input.coverage, counts, completedCounts }
  const path = join(directory, `usage-${sha256(input.runId)}.json`)
  const temp = join(directory, `.usage-${randomUUID()}.tmp`)
  const file = await open(temp, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | constants.O_NOFOLLOW, 0o600)
  try {
    try { await file.writeFile(JSON.stringify(record) + '\n'); await file.sync() } finally { await file.close() }
    try { await link(temp, path) } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error
      const previous = await readAuditRecord(path)
      if (!object(previous)) throw new Error(`Conflicting runtime usage record for ${input.runId}`)
      const prior = auditUsage(previous)
      if (prior.runId !== input.runId || prior.outcome !== input.outcome || prior.coverage !== input.coverage || JSON.stringify(prior.counts) !== JSON.stringify(counts) || JSON.stringify(prior.completedCounts) !== JSON.stringify(completedCounts)) throw new Error(`Conflicting runtime usage record for ${input.runId}`)
      return false
    }
    const dir = await open(directory, constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW)
    try { await dir.sync() } finally { await dir.close() }
    return true
  } finally { await unlink(temp) }
}

function addCount(counts: Record<string, number>, id: string, value: number): void {
  const total = (counts[id] ?? 0) + value
  if (!Number.isSafeInteger(total)) throw new Error(`Measured usage overflow for ${id}`)
  counts[id] = total
}

function fingerprint(record: ModuleRecord): { text: string; tokens: Set<string> } {
  const functions = record.language === 'python' ? inspectPythonSource(record.source).functions : inspectTypeScriptFunctions(parseTypeScript(record.source))
  const text = functions.filter(fn => fn.implemented).map(fn => fn.bodyFingerprint).sort().join('\n')
  return { text, tokens: new Set(text.match(/[A-Za-z_$][A-Za-z0-9_$]*|\d+(?:\.\d+)?|[^\s\w]/g) ?? []) }
}

/** Read-only evidence collection. Absence of observed calls is not proof a function is dead. */
export async function analyzeGovernance(store: LayeredCodeStore, options: GovernanceAnalyzeOptions = {}): Promise<GovernanceAnalysis> {
  options.signal?.throwIfAborted()
  const threshold = options.similarityThreshold ?? 0.85
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) throw new Error('similarityThreshold must be between zero and one')
  const modules = (await store.listModules()).sort((a, b) => a.modulePath.localeCompare(b.modulePath))
  if (modules.length > MAX_MODULES || modules.reduce((sum, module) => sum + module.functions.length, 0) > MAX_FUNCTIONS || modules.reduce((sum, module) => sum + Buffer.byteLength(module.source), 0) > MAX_SOURCE_BYTES) throw new Error('Governance snapshot exceeds bounded analysis capacity')
  const counts: Record<string, number> = Object.create(null)
  const completedCounts: Record<string, number> = Object.create(null)
  const changesByModule: Record<string, number> = Object.create(null)
  const ignoredRecords: string[] = []
  const usageIds = new Set<string>()
  const mutationIds = new Set<string>()
  const evidence: string[] = []
  let recordedRuns = 0, measuredRuns = 0, successfulRuns = 0, failedRuns = 0, mutationCount = 0
  let completeRuns = 0, partialRuns = 0, unknownRuns = 0, legacyRuns = 0, completionMeasuredRuns = 0, completionUnknownRuns = 0
  const directory = await auditDirectory(store, false)
  if (directory) {
    const names = (await readdir(directory)).filter(name => name.endsWith('.json')).sort()
    if (names.length > MAX_AUDIT_RECORDS) throw new Error('Governance audit exceeds bounded record capacity')
    for (const name of names) {
      options.signal?.throwIfAborted()
      let raw: unknown
      try { raw = await readAuditRecord(join(directory, name)) } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ELOOP') throw new Error(`Symlink audit record refused: ${name}`)
        ignoredRecords.push(name)
        continue
      }
      if (!object(raw)) { ignoredRecords.push(name); continue }
      if (raw.kind === 'runtime-usage') {
        let input: GovernanceUsageInput
        try {
          input = auditUsage(raw)
          validateUsage(input, store)
          if (name !== `usage-${sha256(input.runId)}.json`) throw new Error('Invalid usage provenance')
        } catch { ignoredRecords.push(name); continue }
        if (usageIds.has(input.runId)) continue
        usageIds.add(input.runId)
        evidence.push(`${name}:${sha256(JSON.stringify(raw))}`)
        recordedRuns++
        if (input.coverage === 'unknown') unknownRuns++
        else { measuredRuns++; if (input.coverage === 'complete') completeRuns++; else partialRuns++ }
        if (raw.version === 1) legacyRuns++
        if (input.outcome === 'succeeded') successfulRuns++; else failedRuns++
        for (const [id, value] of Object.entries(input.counts)) addCount(counts, id, value)
        if (input.completedCounts !== null) {
          completionMeasuredRuns++
          for (const [id, value] of Object.entries(input.completedCounts)) addCount(completedCounts, id, value)
        }
        if (input.completedCounts === null || Object.keys(input.completedCounts).length !== Object.keys(input.counts).length) completionUnknownRuns++
      } else if (typeof raw.txId === 'string' && typeof raw.modulePath === 'string' && typeof raw.nextDigest === 'string' && typeof raw.after === 'string') {
        try { store.validateModulePath(raw.modulePath) } catch { ignoredRecords.push(name); continue }
        if (raw.nextDigest !== sha256(raw.after)) { ignoredRecords.push(name); continue }
        const id = `${raw.txId}:${raw.modulePath}`
        if (mutationIds.has(id)) continue
        mutationIds.add(id)
        evidence.push(`${name}:${sha256(JSON.stringify(raw))}`)
        mutationCount++
        addCount(changesByModule, raw.modulePath, 1)
      } else ignoredRecords.push(name)
    }
  }
  const fingerprints = modules.map(fingerprint)
  const similarModules: GovernanceAnalysis['similarModules'][number][] = []
  const abstractionCandidates: GovernanceAnalysis['abstractionCandidates'][number][] = []
  for (let i = 0; i < modules.length; i++) for (let j = i + 1; j < modules.length; j++) {
    options.signal?.throwIfAborted()
    const left = fingerprints[i]!, right = fingerprints[j]!
    if (!left.tokens.size || !right.tokens.size) continue
    let intersection = 0
    for (const token of left.tokens) if (right.tokens.has(token)) intersection++
    const similarity = intersection / (left.tokens.size + right.tokens.size - intersection)
    if (similarity < threshold) continue
    const first = modules[i]!, second = modules[j]!
    similarModules.push({ left: first.modulePath, right: second.modulePath, metric: 'body-token-jaccard', similarity, identicalBodies: left.text === right.text })
    if (similarModules.length > MAX_SIMILAR_PAIRS) throw new Error('Governance similarity evidence exceeds bounded output capacity; increase the explicit similarity threshold')
    const dependencyRanks = [...first.imports, ...second.imports].map(path => store.layers.indexOf(path.split('/')[0]!))
    const lowestRank = Math.max(0, ...dependencyRanks)
    const suggestedLayer = store.layers[lowestRank]!
    abstractionCandidates.push({ modules: [first.modulePath, second.modulePath], suggestedLayer, evidence: `Shared implementation structure; ${suggestedLayer} is the lowest layer allowed by current imports. Requires semantic review, not automatic relocation.` })
  }
  const id = sha256(JSON.stringify({ modules: modules.map(module => [module.modulePath, module.digest]), evidence, threshold }))
  return {
    id, language: store.language, layers: [...store.layers], modules,
    audit: { mutationCount, changesByModule, ignoredRecords },
    usage: { recordedRuns, measuredRuns, successfulRuns, failedRuns, completeRuns, partialRuns, unknownRuns, legacyRuns, completionMeasuredRuns, completionUnknownRuns, counts,
      completedCounts: completionMeasuredRuns ? completedCounts : null,
      completionCoverage: !completionMeasuredRuns ? 'unknown' : completionUnknownRuns || partialRuns || unknownRuns ? 'partial' : 'measured-runs-only' },
    usageCoverage: measuredRuns ? 'measured-runs-only' : 'unknown',
    unobservedFunctions: modules.flatMap(module => module.functions.filter(fn => Object.hasOwn(counts, fn.id) && counts[fn.id] === 0).map(fn => fn.id)),
    similarModules, abstractionCandidates,
  }
}

const STRING_ARRAY = { type: 'array', items: { type: 'string' } } as const
export const GOVERNANCE_PLAN_SCHEMA: ObjectJsonSchema = {
  type: 'object', additionalProperties: false,
  properties: {
    summary: { type: 'string' },
    proposals: {
      type: 'array', items: { type: 'object', additionalProperties: false,
        properties: { kind: { type: 'string', enum: ['refactor', 'downlayer', 'deduplicate', 'review-unused'] }, modulePaths: STRING_ARRAY, symbolIds: STRING_ARRAY, rationale: { type: 'string' } },
        required: ['kind', 'modulePaths', 'symbolIds', 'rationale'],
      },
    },
    changes: {
      type: 'array', items: { type: 'object', additionalProperties: false,
        properties: { modulePath: { type: 'string' }, expectedDigest: { oneOf: [{ type: 'string' }, { type: 'null' }] }, source: { type: 'string' }, reason: { type: 'string' } },
        required: ['modulePath', 'expectedDigest', 'source', 'reason'],
      },
    },
  },
  required: ['summary', 'proposals', 'changes'],
}

type PlanContent = Pick<GovernancePlan, 'summary' | 'proposals' | 'changes'>

/** Bind the human-approved plan to the exact analyzed source and measured evidence. */
export function createGovernancePlan(analysis: GovernanceAnalysis, content: PlanContent): GovernancePlan {
  if (validateJsonSchemaValue(GOVERNANCE_PLAN_SCHEMA, content).length) throw new Error('Governance plan is malformed')
  const boundedText = (value: string, maximum: number): boolean => value.trim().length > 0 && value.length <= maximum
  if (!boundedText(content.summary, 8192) || content.proposals.length > 50 || content.changes.length > MAX_PLAN_MODULES ||
    content.proposals.some(proposal => !boundedText(proposal.rationale, 8192) || proposal.modulePaths.length > 100 || proposal.symbolIds.length > 100 || [...proposal.modulePaths, ...proposal.symbolIds].some(value => !boundedText(value, 1024))) ||
    content.changes.some(change => !boundedText(change.modulePath, 1024) || !boundedText(change.reason, 8192) || !boundedText(change.source, MAX_PLAN_BYTES) || (change.expectedDigest !== null && !/^[a-f0-9]{64}$/.test(change.expectedDigest))) ||
    Buffer.byteLength(JSON.stringify(content)) > MAX_PLAN_BYTES) throw new Error('Governance plan is malformed or exceeds bounded output capacity')
  const copy = JSON.parse(JSON.stringify(content)) as PlanContent
  const analysisId = analysis.id
  const id = sha256(JSON.stringify({ analysisId, summary: copy.summary, proposals: copy.proposals, changes: copy.changes }))
  return { id, analysisId, ...copy }
}

export class GovernanceForkDispatcher implements GovernanceDispatcher {
  constructor(private readonly ctx: Context, private readonly config: CodeEvolutionConfig = {}, private readonly timeoutMs = 120_000) {
    if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 600_000) throw new Error('Governance timeout must be between 1 and 600000 ms')
  }

  async propose(input: { analysis: GovernanceAnalysis; agent: Agent; signal: AbortSignal }): Promise<GovernancePlan> {
    input.signal.throwIfAborted()
    const controller = new AbortController()
    const onAbort = (): void => controller.abort(input.signal.reason)
    const prompt = [
      'You are the dedicated read-only codebase governance reviewer. Return an evidence-backed refactoring plan, never mutate files or run code.',
      'Measured invocation counts are only evidence from recorded actual runs. Unobserved functions are NOT automatically dead. Do not invent usage, success, scores, or test results. Never prune/delete modules or public functions.',
      'Inspect duplicate implementations and cross-module abstractions. Propose downlayering to primitives or abstraction into skills when justified. Supply complete replacement/new module source for actionable changes, retain every existing public function signature, and preserve behavior.',
      'All module edits need exact expectedDigest from this snapshot (null only for new modules), rationale, and must preserve downward imports and acyclic dependencies. Output no change when evidence is insufficient. Changes require separate explicit approval and atomic CAS publication.',
      JSON.stringify(input.analysis),
    ].join('\n\n')
    if (Buffer.byteLength(prompt) > MAX_SOURCE_BYTES * 3) throw new Error('Governance prompt exceeds bounded input capacity')
    input.signal.addEventListener('abort', onAbort, { once: true })
    if (input.signal.aborted) onAbort()
    const timer = setTimeout(() => controller.abort(new Error('Governance analysis deadline exceeded')), this.timeoutMs)
    timer.unref()
    try {
      const content = await runReadOnlyFork(this.ctx, this.config, { agent: input.agent, signal: controller.signal, label: 'code-evolution governance', prompt, schema: GOVERNANCE_PLAN_SCHEMA, role: 'governance' })
      controller.signal.throwIfAborted()
      return createGovernancePlan(input.analysis, content as PlanContent)
    } finally {
      clearTimeout(timer)
      input.signal.removeEventListener('abort', onAbort)
    }
  }
}

/** Explicit application only: no deletes, no API pruning, no partial publication. */
export async function applyGovernancePlan(
  store: LayeredCodeStore,
  analysis: GovernanceAnalysis,
  plan: GovernancePlan,
  options: { approvedPlanId: string; actor: string; signal?: AbortSignal },
): Promise<readonly ModuleRecord[]> {
  const { actor, signal, approvedPlanId } = options
  signal?.throwIfAborted()
  const canonical = createGovernancePlan(analysis, { summary: plan.summary, proposals: plan.proposals, changes: plan.changes })
  if (plan.analysisId !== canonical.analysisId || plan.id !== canonical.id || approvedPlanId !== canonical.id) throw new Error('Governance application requires explicit approval of this exact snapshot-bound plan')
  if (!actor.trim()) throw new Error('Governance application requires an identified approving actor')
  if (store.language !== analysis.language || JSON.stringify(store.layers) !== JSON.stringify(analysis.layers)) throw new Error('Governance snapshot belongs to a different repository contract')
  const expectedDigests = Object.fromEntries(analysis.modules.map(module => [module.modulePath, module.digest]))
  const expectedModuleCount = analysis.modules.length
  const seen = new Set<string>()
  const current = await store.listModules()
  const snapshot = new Map(current.map(module => [module.modulePath, module]))
  if (snapshot.size !== expectedModuleCount || Object.entries(expectedDigests).some(([path, digest]) => snapshot.get(path)?.digest !== digest)) throw new Error('CAS conflict: governance analysis snapshot is stale')
  for (const change of canonical.changes) {
    store.validateModulePath(change.modulePath)
    if (seen.has(change.modulePath)) throw new Error(`Duplicate governance module change: ${change.modulePath}`)
    seen.add(change.modulePath)
    const previous = snapshot.get(change.modulePath)
    if (change.expectedDigest !== (previous?.digest ?? null)) throw new Error(`Governance expectedDigest does not match analysis: ${change.modulePath}`)
    for (const fn of previous?.functions ?? []) validateFunctionContract(store.language, change.source, { name: fn.name, signature: fn.signature, isAsync: fn.isAsync })
    if (previous && store.language === 'typescript') {
      for (const overload of inspectTypeScriptFunctions(parseTypeScript(previous.source)).filter(fn => !fn.implemented)) {
        const isAsync = previous.functions.find(fn => fn.name === overload.name)?.isAsync ?? false
        const signature = `${isAsync ? 'async ' : ''}${overload.signature.replace(/^async\s+/, '')}`
        validateFunctionContract(store.language, change.source, { name: overload.name, signature, isAsync })
      }
    }
  }
  const writes = canonical.changes.map(change => ({ ...change, operation: 'governance' as const, actor, reason: `Approved plan ${canonical.id}: ${change.reason}` }))
  if (!writes.length) return []
  const results = await store.writeBatch(writes, { signal, expectedDigests })
  return results.map(result => result.record)
}

export interface GovernanceService {
  analyze(options?: GovernanceAnalyzeOptions): Promise<GovernanceAnalysis>
  propose(input: { analysis: GovernanceAnalysis; agent: Agent; signal: AbortSignal }): Promise<GovernancePlan>
  apply(analysis: GovernanceAnalysis, plan: GovernancePlan, options: { approvedPlanId: string; actor: string; signal?: AbortSignal }): Promise<readonly ModuleRecord[]>
  recordUsage(input: GovernanceUsageInput): Promise<boolean>
}

export function createGovernanceService(store: LayeredCodeStore, dispatcher: GovernanceDispatcher): GovernanceService {
  return {
    analyze: (options?: GovernanceAnalyzeOptions) => analyzeGovernance(store, options),
    propose: (input: { analysis: GovernanceAnalysis; agent: Agent; signal: AbortSignal }) => dispatcher.propose(input),
    apply: (analysis: GovernanceAnalysis, plan: GovernancePlan, options: { approvedPlanId: string; actor: string; signal?: AbortSignal }) => applyGovernancePlan(store, analysis, plan, options),
    recordUsage: (input: GovernanceUsageInput) => recordGovernanceUsage(store, input),
  }
}
