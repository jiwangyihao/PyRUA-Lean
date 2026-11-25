import type { Context } from '@deepseek-ai/cordis'
import type { Agent, AgentOptions } from '@deepseek-ai/dsh-agent'
import type { ToolBatchInput, ToolExecutionResult, ToolExecutor, ToolRunContext } from '@deepseek-ai/dsh-tools'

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
  readonly captureError?: string
  readonly terminal?: boolean
  readonly program?: number
  readonly sequence?: number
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
  readonly isAction?: (ctx: MonitoredActionObservationContext) => boolean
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
  evaluateAdmission?(input: System1AdmissionInput): Promise<System1AdmissionVerdict>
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

export interface System1AdmissionInput {
  readonly candidateCode: string
  readonly assumedContextSummary: string
  readonly actualPostState: System1Observation
  readonly previousRunSummary: System1RunSummary
  readonly policy: string
  readonly signal: AbortSignal
  readonly agent: Agent
  readonly runId: string
}

export interface System1AdmissionVerdict {
  readonly admit: boolean
  readonly reason: string
  readonly actualJudgment: boolean
  readonly evaluator: string
  readonly latencyMs: number
}

export interface System1Candidate {
  readonly candidateCode: string
  readonly assumedContextSummary: string
  readonly description: string
}

export interface System1PrewriteInput {
  readonly runId: string
  readonly currentCode: string
  readonly context: string
  readonly agent: Agent
  readonly signal: AbortSignal
}

/** Authoring has no executor capability. Only the host can dispatch admitted code. */
export interface System1Prewriter {
  prewrite(input: System1PrewriteInput): Promise<System1Candidate | undefined>
}

export interface System1TokenPricing {
  readonly inputPerMillion: number
  readonly outputPerMillion: number
  readonly cacheReadPerMillion?: number
  readonly cacheWritePerMillion?: number
  readonly currency: string
}

export interface System1AdmissionConfig {
  readonly enabled?: boolean
  readonly prewriteTimeoutMs?: number
  readonly candidateWaitMs?: number
  readonly evaluateTimeoutMs?: number
  readonly maxCandidateChars?: number
  readonly maxContextChars?: number
  readonly maxChainedPrograms?: number
  readonly maxTokens?: number
  readonly pricing?: System1TokenPricing
}

export interface System1ObservationConfig {
  readonly mode?: 'text' | 'vision'
  readonly cameras?: string[]
  readonly resolution?: 'low' | 'medium' | 'high'
  readonly format?: 'image/png' | 'image/jpeg' | 'image/webp'
  readonly jpegQuality?: number
  readonly maxImages?: number
  readonly maxImageBytes?: number
  readonly captureTimeoutMs?: number
}

export interface System1AdmissionHost {
  /** Must recheck terminal, finish, budget and deadline immediately before dispatch. */
  readonly canExecute: () => boolean
  readonly prewriteContext?: string
  readonly shouldPrewrite?: (input: ToolBatchInput, code: string) => boolean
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
  readonly admission?: System1AdmissionConfig
  readonly observation?: System1ObservationConfig
  readonly pricing?: System1TokenPricing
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
  registerObservationProvider(owner: string, capture: (signal: AbortSignal) => Promise<System1Observation | undefined>): () => void
  capturePostObservation(signal: AbortSignal): Promise<System1Observation | undefined>
  setPrewriter(prewriter: System1Prewriter): void
  wrapExecutor(executor: ToolExecutor, host: System1AdmissionHost): ToolExecutor
  cancelAdmission(agentId: string, reason: string): void
  disposeAdmissions(): void
}

declare module '@deepseek-ai/cordis' {
  interface Context {
    ptcSystem1: PtcSystem1Service
  }
}
