import type { Context } from '@deepseek-ai/cordis'
import type { Agent, AgentOptions } from '@deepseek-ai/dsh-agent'
import type { GenerateOptions, ToolSchema } from '@deepseek-ai/dsh-llm'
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
  readonly rawDecision?: System1RawDecision
}

/** Validated public Decisions outputs; never contains request images or credentials. */
export interface System1RawDecision {
  readonly answers: readonly System1DecisionAnswer[]
}

export type System1DecisionAnswer =
  | { readonly type: 'predicate'; readonly name: string; readonly probability: number }
  | { readonly type: 'choice'; readonly name: string; readonly choice: string; readonly confidence: number;
      readonly probabilities: readonly { readonly value: string; readonly probability: number }[] }

/** Episode-scoped judged evidence, held in memory only and ordered by action completion. */
export interface System1JudgeHistoryEntry extends System1ActionStep {
  readonly runId: string
  readonly verdict: System1Verdict
  readonly rawDecision?: System1RawDecision
}

export interface System1EvaluateInput {
  readonly runId: string
  readonly step: System1ActionStep
  readonly previousSteps: readonly System1ActionStep[]
  readonly monitoredSpec: MonitoredActionSpec
  readonly agent: Agent
  readonly signal: AbortSignal
  readonly policy: string
  readonly recentJudgments?: readonly System1JudgeHistoryEntry[]
  /** Quoted canonical root program, only while a real host-admitted dispatch is active. */
  readonly executorProgram?: {
    readonly origin: 'system1-admission'
    readonly callId: string
    readonly name: string
    readonly arguments: string
  }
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
  readonly recentJudgments?: readonly System1JudgeHistoryEntry[]
}

export interface System1AdmissionVerdict {
  readonly admit: boolean
  readonly reason: string
  readonly actualJudgment: boolean
  readonly evaluator: string
  readonly latencyMs: number
  readonly rawDecision?: System1RawDecision
}

export interface System1Candidate {
  readonly candidateCode: string
  readonly assumedContextSummary: string
  readonly description: string
}

export interface MainRequestTemplate {
  readonly sessionId: string
  readonly provider: string
  readonly model: string
  readonly reasoningEffort?: AgentOptions['reasoningEffort']
  readonly system?: string
  readonly tools: readonly ToolSchema[]
  readonly toolHistory?: GenerateOptions['toolHistory']
  readonly maxTokens?: number
}

export interface System1MaterializedSkillModule {
  readonly modulePath: string
  readonly source: string
}

export interface System1MaterializedSkillContext {
  readonly implementedCount: number
  readonly improvedCount: number
  readonly catalogDelta?: string
  readonly materializedModules?: readonly System1MaterializedSkillModule[]
}

export interface System1PrewriteInput {
  readonly runId: string
  readonly currentCode: string
  /** Additional host contract; the built-in author also snapshots the complete visible main prefix. */
  readonly context: string
  readonly agent: Agent
  readonly signal: AbortSignal
  /** Live Main-Agent llm/stream envelope captured for isomorphic prewriting, when available. */
  readonly mainRequest?: MainRequestTemplate
  /** Newly materialized code-evolution skills compiled in this turn before physical execution began. */
  readonly materializedSkills?: System1MaterializedSkillContext
  /** Internal progress only: non-whitespace public text character counts, never text or reasoning. */
  readonly onVisibleText?: (characters: number) => void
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
  /** Optional reasoning effort override for speculative prewriting (preserves main KV prefix while cutting latency). */
  readonly prewriteReasoningEffort?: AgentOptions['reasoningEffort']
  /** Hard maximum post-program wait; defaults to 2000 ms, never renewed by progress. */
  readonly candidateWaitMs?: number
  readonly evaluateTimeoutMs?: number
  readonly maxCandidateChars?: number
  /** Maximum submitted code or host-only supplement size; the full prefix uses contextMax* limits. */
  readonly maxContextChars?: number
  readonly maxChainedPrograms?: number
  readonly maxTokens?: number
  /** Race in-flight prewrites against the next Main Agent llm/stream turn instead of aborting on program end. */
  readonly raceWithMainAgent?: boolean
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
  /** Synchronous liveness check; speculative work never spends main-model turns. */
  readonly canExecute: () => boolean
  /** Refresh authoritative clock/surface and recheck all gates at the dispatch edge. */
  readonly beforeSpeculativeExecute?: (signal: AbortSignal, callId: string) => boolean | Promise<boolean>
  /** Remaining episode time; bounds auxiliary waits, never physical execution. */
  readonly remainingTimeMs?: () => number
  /** Candidate code eligibility, without reserving another future prewrite execution. */
  readonly isActionProgram?: (code: string) => boolean
  readonly prewriteContext?: string
  readonly shouldPrewrite?: (input: ToolBatchInput, code: string) => boolean
}

export interface System1Config {
  readonly backend?: 'chat' | 'openai-decisions'
  /** Exact loopback /v1/decisions URL. Bearer is read only from the local environment at dispatch. */
  readonly decisionsEndpoint?: string
  readonly decisionsModel?: 'gpt-6-luna' | 'openai/gpt-6-luna-decisions'
  readonly stopThreshold?: number
  readonly admitThreshold?: number
  readonly recentJudgmentsWindow?: number
  readonly historyMaxBytes?: number
  readonly historyMaxImages?: number
  readonly contextMaxBytes?: number
  readonly contextMaxImages?: number
  readonly contextMaxPixels?: number
  /** Maximum un-offloaded images kept from the shared main-session prefix for System 1 judges. Undefined keeps all. */
  readonly prefixMaxImages?: number
  readonly provider?: string
  readonly model?: string
  readonly reasoningEffort?: AgentOptions['reasoningEffort']
  readonly maxTokens?: number
  readonly agentPreset?: string
  readonly failClosed?: boolean
  readonly policy?: string
  readonly maxInFlight?: number
  readonly evaluateTimeoutMs?: number
  /** Bounded synchronous monitor settle grace (ms) after clean program body end in live race mode. */
  readonly postBodySettleMs?: number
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
  recentJudgments(agentId: string): readonly System1JudgeHistoryEntry[]
  recordJudgment(agentId: string, entry: System1JudgeHistoryEntry): void
  clearAgentHistory(agentId: string): void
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
