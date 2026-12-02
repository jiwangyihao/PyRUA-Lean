import type { ToolExecutor, ToolDefinition } from '@deepseek-ai/dsh-tools'
import type { GovernanceService } from './governance.js'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent, AgentOptions } from '@deepseek-ai/dsh-agent'
import type { StreamChunk } from '@deepseek-ai/dsh-llm/types'

export type RepoLanguage = 'python' | 'typescript'
export const DEFAULT_LAYERS = ['primitives', 'skills', 'workflows'] as const

export interface FunctionSymbol {
  readonly id: string
  readonly layer: string
  readonly modulePath: string
  readonly name: string
  readonly isAsync: boolean
  readonly signature: string
  readonly doc: string
  readonly filePath: string
  readonly digest: string
}

export interface ModuleRecord {
  readonly layer: string
  readonly modulePath: string
  readonly filePath: string
  readonly language: RepoLanguage
  readonly source: string
  readonly importAlternatives?: readonly {modulePath:string; alternatives:readonly string[]}[]
  readonly declaredImports?: readonly string[]
  readonly digest: string
  readonly imports: readonly string[]
  readonly functions: readonly FunctionSymbol[]
}

export interface PrimitiveContract {
  readonly owner: string
  readonly language: RepoLanguage
  readonly globalName: string
  readonly declarationText: string
  readonly apiReference?: string
  readonly toolNames: readonly string[]
  /** Registered tools take exactly one positional object/dict of named arguments. */
  readonly callConvention?: 'named-object' | 'positional' | 'any'
}

export interface DeclareFunctionRequest {
  readonly name: string
  readonly layer?: string
  readonly modulePath?: string
  readonly signature: string
  readonly spec: string
  readonly isAsync?: boolean
  readonly dependsOn?: readonly string[]
}

export type ImproveDirection = 'generalize' | 'parameterize'

export interface ImproveFunctionRequest {
  readonly target: string
  readonly guidance: string
  readonly direction?: ImproveDirection | readonly ImproveDirection[]
  readonly targetSignature?: string
  readonly dependsOn?: readonly string[]
}

export interface ParsedCodeBlock {
  readonly declarations: readonly DeclareFunctionRequest[]
  readonly improvements: readonly ImproveFunctionRequest[]
  readonly compositionCode: string
  readonly referencedIds: readonly string[]
  readonly requestOrder?: readonly {kind:'declare'|'improve'; index:number}[]
}

export interface SubagentWorkResult {
  readonly source: string
  readonly summary: string
}

export interface GenerationContext {
  readonly streamingContext?: string
  readonly dependencyModules?: readonly ModuleRecord[]
  readonly lastError?: string | null
}

export interface ImplementTaskInput extends GenerationContext {
  readonly language: RepoLanguage
  readonly layer: string
  readonly modulePath: string
  readonly declaration: DeclareFunctionRequest
  readonly existingModuleSource: string | null
  readonly primitiveContract: PrimitiveContract | null
  readonly catalogSummary: string
  readonly agent: Agent
  readonly signal: AbortSignal
}

export interface ImproveTaskInput extends GenerationContext {
  readonly language: RepoLanguage
  readonly record: ModuleRecord
  readonly targetSymbol: FunctionSymbol
  readonly guidance: string
  readonly request?: ImproveFunctionRequest
  readonly primitiveContract: PrimitiveContract | null
  readonly catalogSummary: string
  readonly agent: Agent
  readonly signal: AbortSignal
}

export interface CodeEvolutionDispatcher {
  readonly name: string
  implement(input: ImplementTaskInput): Promise<SubagentWorkResult>
  improve(input: ImproveTaskInput): Promise<SubagentWorkResult>
}

export interface EvolutionActionSummary {
  readonly reused: readonly string[]
  readonly implemented: readonly { id: string; digest: string; summary: string }[]
  readonly improved: readonly { id: string; previousDigest: string; digest: string; summary: string }[]
}

export interface ResolveResult {
  readonly executableCode: string
  readonly summary: EvolutionActionSummary
}

export interface CodeEvolutionConfig {
  readonly repoDir?: string
  readonly language?: RepoLanguage
  readonly layers?: string[]
  readonly registerRepoTools?: boolean
  readonly subagentProvider?: string
  readonly subagentModel?: string
  readonly subagentReasoning?: AgentOptions['reasoningEffort']
  readonly subagentPreset?: string
  readonly maxRepairAttempts?: number
  readonly streaming?: boolean
  readonly legacyBatchScheduling?: boolean
  readonly maxConcurrentSubagents?: number
  readonly strictImproveContract?: boolean
  /** Maximum live catalog characters in each main-agent prompt; zero disables it. */
  readonly maxCatalogPromptChars?: number
  /** Maximum visible text/declaration intent characters supplied to streaming forks. */
  readonly maxPublicIntentChars?: number
  readonly rootToolName?: string
}

export interface SpeculativeEvolutionStream {
  push(chunk: StreamChunk): void
  complete(args: unknown): void
  abort(reason?: unknown): void
}

export interface MaterializedModuleSnapshot {
  readonly modulePath: string
  readonly source: string
}

export interface CallMaterializedEvent {
  readonly implementedCount: number
  readonly improvedCount: number
  readonly catalogDelta?: string
  readonly materializedModules?: readonly MaterializedModuleSnapshot[]
}

export interface CodeEvolutionService {
  readonly language: RepoLanguage
  readonly repoDir: string
  readonly layers: readonly string[]
  registerPrimitiveContract(contract: PrimitiveContract): () => void
  getPrimitiveContract(): PrimitiveContract | null
  setDispatcher(dispatcher: CodeEvolutionDispatcher): void
  getDispatcher(): CodeEvolutionDispatcher
  listModules(): Promise<readonly ModuleRecord[]>
  searchFunctions(query?: string, limit?: number): Promise<readonly FunctionSymbol[]>
  readModule(modulePath: string): Promise<ModuleRecord>
  findFunction(refOrName: string): Promise<{ record: ModuleRecord; symbol: FunctionSymbol } | undefined>
  formatCatalogSummary(): Promise<string>
  resolveAndEvolve(
    code: string,
    options: {
      agent: Agent
      signal: AbortSignal
      declare?: readonly DeclareFunctionRequest[]
      improve?: readonly ImproveFunctionRequest[]
    },
  ): Promise<ResolveResult>
  wrapExecutor(executor: ToolExecutor, scope: Context): ToolExecutor
  executionScope(scope: Context): Context
  repositoryTools(): readonly ToolDefinition[]
  ownsChild(sessionId: string): boolean
  readonly governance: GovernanceService
  attachScope(scope: Context): () => void
  beginSpeculativeStream?(agent: Agent, callId: string): SpeculativeEvolutionStream | undefined
  abortSpeculativeStream?(callId: string, reason?: unknown): void
  /** Register a one-shot listener fired right after module materialization completes and before physical execution starts. */
  onCallMaterialized?(
    callId: string,
    listener: (event: CallMaterializedEvent) => void,
  ): () => void
}

declare module '@deepseek-ai/cordis' {
  interface Context {
    codeEvolution: CodeEvolutionService
  }
}
