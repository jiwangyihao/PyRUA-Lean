import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-attachment'
import { delegationDepthOf } from '@deepseek-ai/dsh-subagent'
import type {} from '@deepseek-ai/dsh-tools'
import { SubagentForkSystem1Evaluator } from './evaluator.js'
import { installSystem1Hooks } from './monitor.js'
import { MonitoredActionRegistry } from './registry.js'
import { System1AdmissionCoordinator } from './admission.js'
import type {
  MonitoredActionSpec,
  PtcSystem1Service,
  System1Config,
  System1Evaluator,
  System1RunSummary,
  System1Observation,
} from './types.js'

export const name = 'ptc-system1'
export const inject = ['tools', 'llm', 'attachments', 'agents']

// A union keeps absent pricing absent; Schemastery object schemas otherwise default to {}.
const TokenPricing = z.union([z.object({
  inputPerMillion: z.number().required(), outputPerMillion: z.number().required(),
  cacheReadPerMillion: z.number(), cacheWritePerMillion: z.number(), currency: z.string().required(),
})])

export const Config: z<System1Config> = z.object({
  provider: z.string(),
  model: z.string(),
  reasoningEffort: z.string() as z<System1Config['reasoningEffort']>,
  maxTokens: z.number(),
  agentPreset: z.string(),
  failClosed: z.boolean().default(true),
  policy: z.string().default(''),
  maxInFlight: z.number().default(8),
  evaluateTimeoutMs: z.number().default(60_000),
  rootToolName: z.string().default('run_code'),
  observation: z.object({
    mode: z.union(['text', 'vision']).default('vision'),
    cameras: z.union([z.array(z.string())]),
    resolution: z.union(['low', 'medium', 'high']).default('low'),
    format: z.union(['image/png', 'image/jpeg', 'image/webp']).default('image/jpeg'),
    jpegQuality: z.number().default(75),
    maxImages: z.number().default(2),
    maxImageBytes: z.number().default(2 * 1024 * 1024),
    captureTimeoutMs: z.number().default(2000),
  }),
  pricing: TokenPricing,
  admission: z.object({
    enabled: z.boolean().default(false),
    prewriteTimeoutMs: z.number().default(15_000),
    candidateWaitMs: z.number().default(200),
    evaluateTimeoutMs: z.number().default(2000),
    maxCandidateChars: z.number().default(16_384),
    maxContextChars: z.number().default(32_768),
    maxChainedPrograms: z.number().default(1),
    maxTokens: z.number().default(4096),
    pricing: TokenPricing,
  }),
})

export function createPtcSystem1Service(ctx: Context, rawConfig: System1Config = {}): PtcSystem1Service {
  if (rawConfig.agentPreset) throw new Error('Read-only System 1 inference cannot mount agentPreset; configure provider/model instead')
  for (const [key, value, maximum] of [
    ['maxInFlight', rawConfig.maxInFlight, 1024], ['evaluateTimeoutMs', rawConfig.evaluateTimeoutMs, 2_147_483_647],
    ['admission.prewriteTimeoutMs', rawConfig.admission?.prewriteTimeoutMs, 2_147_483_647],
    ['admission.candidateWaitMs', rawConfig.admission?.candidateWaitMs, 60_000],
    ['admission.evaluateTimeoutMs', rawConfig.admission?.evaluateTimeoutMs, 2_147_483_647],
    ['admission.maxCandidateChars', rawConfig.admission?.maxCandidateChars, 1_048_576],
    ['admission.maxContextChars', rawConfig.admission?.maxContextChars, 1_048_576],
    ['admission.maxChainedPrograms', rawConfig.admission?.maxChainedPrograms, 32],
    ['admission.maxTokens', rawConfig.admission?.maxTokens, 65_536],
    ['observation.captureTimeoutMs', rawConfig.observation?.captureTimeoutMs, 10_000],
    ['observation.maxImages', rawConfig.observation?.maxImages, 3],
    ['observation.maxImageBytes', rawConfig.observation?.maxImageBytes, 2 * 1024 * 1024],
  ] as const) {
    if (value !== undefined && (!Number.isSafeInteger(value) || value < 1 || value > maximum)) throw new Error(`Invalid System 1 ${key}`)
  }
  for (const pricing of [rawConfig.pricing, rawConfig.admission?.pricing]) {
    if (!pricing) continue
    if (typeof pricing.currency !== 'string' || !pricing.currency.trim()) throw new Error('System 1 pricing requires a currency')
    if (typeof pricing.inputPerMillion !== 'number' || typeof pricing.outputPerMillion !== 'number') throw new Error('System 1 pricing requires input/output tariffs')
    for (const rate of [pricing.inputPerMillion, pricing.outputPerMillion, pricing.cacheReadPerMillion, pricing.cacheWritePerMillion]) {
      if (rate !== undefined && (!Number.isFinite(rate) || rate < 0)) throw new Error('Invalid System 1 token tariff')
    }
  }
  const config = {
    ...rawConfig,
    failClosed: rawConfig.failClosed ?? true,
    policy: rawConfig.policy ?? '',
    maxInFlight: rawConfig.maxInFlight ?? 8,
    evaluateTimeoutMs: rawConfig.evaluateTimeoutMs ?? 60_000,
    rootToolName: rawConfig.rootToolName ?? 'run_code',
  }
  const registry = new MonitoredActionRegistry()
  let evaluator: System1Evaluator = new SubagentForkSystem1Evaluator(ctx, config)
  const summaries = new Map<string, System1RunSummary>()
  let observationProvider: { owner: string; capture: (signal: AbortSignal) => Promise<System1Observation | undefined> } | undefined
  let admission: System1AdmissionCoordinator

  const service: PtcSystem1Service = {
    config,
    registerMonitoredAction(spec: MonitoredActionSpec) {
      return registry.register(spec)
    },
    registerMonitoredActions(owner: string, specs) {
      return registry.registerMany(owner, specs)
    },
    listMonitoredActions() {
      return registry.list()
    },
    matchAction(toolName: string, args: Record<string, unknown>) {
      return registry.match(toolName, args)
    },
    setEvaluator(next: System1Evaluator) {
      evaluator = next
    },
    getEvaluator() {
      return evaluator
    },
    attachScope(scope: Context) {
      return installSystem1Hooks(scope, service)
    },
    lastRunSummary(agentId: string) {
      return summaries.get(agentId)
    },
    recordRunSummary(agentId: string, summary: System1RunSummary) {
      summaries.set(agentId, summary)
    },
    registerObservationProvider(owner, capture) {
      if (observationProvider) throw new Error(`System 1 observation provider is already registered by ${observationProvider.owner}`)
      const provider = { owner, capture }
      observationProvider = provider
      return () => { if (observationProvider === provider) observationProvider = undefined }
    },
    capturePostObservation(signal) {
      signal.throwIfAborted()
      return observationProvider?.capture(signal) ?? Promise.resolve(undefined)
    },
    setPrewriter(prewriter) { admission.setPrewriter(prewriter) },
    wrapExecutor(executor, host) { return admission.wrapExecutor(executor, host) },
    cancelAdmission(agentId, reason) { admission.cancel(agentId, reason) },
    disposeAdmissions() { admission.dispose() },
  }
  admission = new System1AdmissionCoordinator(ctx, service)
  return service
}

export function apply(ctx: Context, config: System1Config = {}): void {
  const service = createPtcSystem1Service(ctx, config)
  ctx.provide('ptcSystem1', service)
  const disposers = new Map<string, () => void>()
  const isRootAgent = (agent: unknown): boolean => {
    const candidate = agent as { session?: { header?: unknown } }
    if (candidate?.session?.header !== undefined) {
      return delegationDepthOf(agent as never) === 0
    }
    return true
  }
  ctx.on('agent/created', ({ agent }) => {
    if (!isRootAgent(agent)) return undefined
    if (disposers.has(agent.id)) return undefined
    disposers.set(agent.id, service.attachScope(agent.ctx))
    return undefined
  })
  ctx.on('agent/disposed', ({ agent }) => {
    service.cancelAdmission(agent.id, 'Agent disposed')
    const dispose = disposers.get(agent.id)
    if (dispose) {
      disposers.delete(agent.id)
      dispose()
    }
  })
  ctx.effect(() => () => {
    service.disposeAdmissions()
    for (const dispose of disposers.values()) dispose()
    disposers.clear()
  })
}

export { MonitoredActionRegistry } from './registry.js'
export { SYSTEM1_VERDICT_SCHEMA, SYSTEM1_ADMISSION_SCHEMA, SubagentForkSystem1Evaluator, normalizeVerdict, normalizeAdmissionVerdict } from './evaluator.js'
export { System1AdmissionCoordinator } from './admission.js'
export { ReadOnlySystem1Prewriter, SYSTEM1_PREWRITE_SCHEMA } from './prewriter.js'
export { inferSystem1Json, usageCost } from './inference.js'
export type { System1InferenceInput, System1InferenceEnd, System1InferencePurpose } from './inference.js'
export { RunMonitorScope, System1StopError, installSystem1Hooks } from './monitor.js'
export { MAX_REASON_CHARS } from './types.js'
export type {
  MonitoredActionObservationContext,
  MonitoredActionSpec,
  PtcSystem1Service,
  System1ActionStep,
  System1AdmissionInput,
  System1AdmissionVerdict,
  System1AdmissionConfig,
  System1AdmissionHost,
  System1Candidate,
  System1Prewriter,
  System1PrewriteInput,
  System1TokenPricing,
  System1ObservationConfig,
  System1Config,
  System1EvaluateInput,
  System1Evaluator,
  System1Image,
  System1Observation,
  System1RunSummary,
  System1Verdict,
} from './types.js'
