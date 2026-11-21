import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-attachment'
import { delegationDepthOf } from '@deepseek-ai/dsh-subagent'
import type {} from '@deepseek-ai/dsh-tools'
import { SubagentForkSystem1Evaluator } from './evaluator.js'
import { installSystem1Hooks } from './monitor.js'
import { MonitoredActionRegistry } from './registry.js'
import type {
  MonitoredActionSpec,
  PtcSystem1Service,
  System1Config,
  System1Evaluator,
  System1RunSummary,
} from './types.js'

export const name = 'ptc-system1'
export const inject = ['tools', 'subagents', 'attachments', 'agents']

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
})

export function createPtcSystem1Service(ctx: Context, rawConfig: System1Config = {}): PtcSystem1Service {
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
  }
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
    const dispose = disposers.get(agent.id)
    if (dispose) {
      disposers.delete(agent.id)
      dispose()
    }
  })
  ctx.effect(() => () => {
    for (const dispose of disposers.values()) dispose()
    disposers.clear()
  })
}

export { MonitoredActionRegistry } from './registry.js'
export { SYSTEM1_VERDICT_SCHEMA, SubagentForkSystem1Evaluator, normalizeVerdict } from './evaluator.js'
export { RunMonitorScope, System1StopError, installSystem1Hooks } from './monitor.js'
export { MAX_REASON_CHARS } from './types.js'
export type {
  MonitoredActionObservationContext,
  MonitoredActionSpec,
  PtcSystem1Service,
  System1ActionStep,
  System1Config,
  System1EvaluateInput,
  System1Evaluator,
  System1Image,
  System1Observation,
  System1RunSummary,
  System1Verdict,
} from './types.js'
