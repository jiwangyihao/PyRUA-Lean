import type { Context } from '@deepseek-ai/cordis'
import type { Agent, AgentOptions } from '@deepseek-ai/dsh-agent'
import type { ToolExecutionResult, ToolRunContext } from '@deepseek-ai/dsh-tools'

export const MAX_REASON_CHARS = 4000

export interface System1Image {
  readonly mimeType: 'image/png' | 'image/jpeg' | 'image/webp' | 'image/gif'
  readonly data: string
  readonly name?: string
}

export interface System1Observation {
  readonly state?: unknown
  readonly images?: readonly System1Image[]
  readonly note?: string
}

export interface MonitoredActionObservationContext {
  readonly exec: ToolRunContext
  readonly toolName: string
  readonly args: Record<string, unknown>
  readonly result: Readonly<ToolExecutionResult>
  readonly signal: AbortSignal
}

/**
 * Declaration submitted by a domain/host plugin (e.g. dsh-pyrualean) telling
 * the System 1 monitor which PTC sub-calls represent monitored primitives.
 */
export interface MonitoredActionSpec {
  readonly owner: string
  readonly toolName: string
  readonly actionKind?: string
  readonly description?: string
  readonly match?: (args: Record<string, unknown>) => boolean
  readonly captureObservation?: (ctx: MonitoredActionObservationContext) => Promise<System1Observation | undefined>
}

export interface System1ActionStep {
  readonly stepIndex: number
  readonly toolName: string
  readonly actionKind: string
  readonly owner: string
  readonly args: Record<string, unknown>
  readonly resultText: string
  readonly isError: boolean
  readonly observation?: System1Observation
  readonly completedAtMs: number
}

export interface System1Verdict {
  readonly stepIndex: number
  readonly toolName: string
  readonly stop: boolean
  readonly replan: boolean
  readonly reason: string
  readonly actualJudgment: boolean
  readonly evaluator: string
  readonly model?: string
}

export interface System1EvaluateInput {
  readonly runId: string
  readonly step: System1ActionStep
  readonly previousSteps: readonly System1ActionStep[]
  readonly monitoredSpec: MonitoredActionSpec
  readonly agent: Agent
  readonly signal: AbortSignal
  readonly policy: string
}

/** Pluggable System 1 backend: JEV, another fast VLM/LLM via fork, or custom evaluator. */
export interface System1Evaluator {
  readonly name: string
  evaluate(input: System1EvaluateInput): Promise<Omit<System1Verdict, 'stepIndex' | 'toolName' | 'evaluator'>>
}

export interface System1RunSummary {
  readonly runId: string
  readonly stoppedEarly: boolean
  readonly stopReason: string | null
  readonly actualJudgment: boolean
  readonly steps: readonly System1ActionStep[]
  readonly verdicts: readonly System1Verdict[]
  readonly errors: readonly string[]
}

export interface System1Config {
  readonly provider?: string
  readonly model?: string
  readonly reasoningEffort?: AgentOptions['reasoningEffort']
  readonly maxTokens?: number
  readonly agentPreset?: string
  readonly failClosed?: boolean
  readonly policy?: string
  readonly maxInFlight?: number
  readonly evaluateTimeoutMs?: number
  readonly rootToolName?: string
}

export interface PtcSystem1Service {
  readonly config: Required<Pick<System1Config, 'failClosed' | 'policy' | 'maxInFlight' | 'evaluateTimeoutMs' | 'rootToolName'>> & System1Config
  registerMonitoredAction(spec: MonitoredActionSpec): () => void
  registerMonitoredActions(owner: string, specs: readonly Omit<MonitoredActionSpec, 'owner'>[]): () => void
  listMonitoredActions(): readonly MonitoredActionSpec[]
  matchAction(toolName: string, args: Record<string, unknown>): MonitoredActionSpec | undefined
  setEvaluator(evaluator: System1Evaluator): void
  getEvaluator(): System1Evaluator
  attachScope(scope: Context): () => void
  lastRunSummary(agentId: string): System1RunSummary | undefined
  recordRunSummary(agentId: string, summary: System1RunSummary): void
}

declare module '@deepseek-ai/cordis' {
  interface Context {
    ptcSystem1: PtcSystem1Service
  }
}
