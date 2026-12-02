import { homedir } from 'node:os'
import { join } from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { delegationDepthOf } from '@deepseek-ai/dsh-subagent'
import type {} from '@deepseek-ai/dsh-system-prompt'
import { ToolArgsError } from '@deepseek-ai/dsh-tools'
import { formatCatalogSummary, resolveAndEvolveCode } from './resolver.js'
import { LayeredCodeStore } from './store.js'
import {
  formatHashlineRetryError,
  HASHLINE_EDIT_ITEM_SCHEMA,
  MODULE_EDIT_SCHEMA,
  MODULE_IMPROVE_SCHEMA,
  resolveImproveSubmission,
  SubagentForkDispatcher,
} from './subagent.js'
import { HashlineEditError } from './hashline.js'
import { NativeToolExecutor } from '@deepseek-ai/dsh-tool-executor-native'
import { EvolutionFlight } from './planner.js'
import { StreamingCodeEvolutionSession } from './stream.js'
import { EvolutionExecution } from './execution.js'
import { createGovernanceService, GovernanceForkDispatcher } from './governance.js'
import { repositoryTools } from './repository-tools.js'
import {
  clearMainRequestTemplate,
  getReadOnlyForkEditContext,
  getReadOnlyForkSchema,
  isIsomorphicReadOnlyFork,
  ownsReadOnlyFork,
  recordCapturedModuleSubmission,
  recordCapturedModuleSubmissionError,
  recordMainRequestTemplate,
} from './fork.js'
import {
  parseHashlineEditBlocks,
  parseModuleCodeSubmission,
  submissionContainsEdits,
  SUBMIT_MODULE_CODE_LARK_GRAMMAR,
  SUBMIT_MODULE_CODE_TOOL,
  SUBMIT_MODULE_CODE_TOOL_SCHEMA,
} from './module-tool.js'
import { DEFAULT_LAYERS } from './types.js'
import type {
  CallMaterializedEvent,
  CodeEvolutionConfig,
  CodeEvolutionDispatcher,
  CodeEvolutionService,
  MaterializedModuleSnapshot,
  PrimitiveContract,
  RepoLanguage,
} from './types.js'

export const name = 'code-evolution'
export const inject = ['tools', 'subagents', 'agents']

export const Config: z<CodeEvolutionConfig> = z.object({
  repoDir: z.string(),
  language: z.union([z.const('python'), z.const('typescript')]).default('python'),
  layers: z.array(z.string()).default([...DEFAULT_LAYERS]),
  registerRepoTools: z.boolean().default(true),
  subagentProvider: z.string(),
  subagentModel: z.string(),
  subagentReasoning: z.string() as z<CodeEvolutionConfig['subagentReasoning']>,
  subagentPreset: z.string(),
  maxRepairAttempts: z.number().default(2),
  streaming: z.boolean().default(true),
  legacyBatchScheduling: z.boolean().default(false),
  strictImproveContract: z.boolean().default(false),
  maxConcurrentSubagents: z.number().default(8),
  maxCatalogPromptChars: z.number().default(4000),
  maxPublicIntentChars: z.number().default(2000),
  rootToolName: z.string().default('run_code'),
})

function defaultRepoDir(): string {
  const xdg = process.env.XDG_STATE_HOME || join(homedir(), '.local', 'state')
  return join(xdg, 'dsh-code-evolution', 'repo')
}

export function createCodeEvolutionService(ctx: Context, rawConfig: CodeEvolutionConfig = {}): CodeEvolutionService {
  const language: RepoLanguage = rawConfig.language ?? 'python'
  const repoDir = rawConfig.repoDir?.trim() || defaultRepoDir()
  const layers = rawConfig.layers?.length ? [...rawConfig.layers] : [...DEFAULT_LAYERS]
  const rootToolName = rawConfig.rootToolName ?? 'run_code'
  const maxRepairAttempts = rawConfig.maxRepairAttempts ?? 2
  const maxCatalogPromptChars = rawConfig.maxCatalogPromptChars ?? 4000
  const maxPublicIntentChars = rawConfig.maxPublicIntentChars ?? 2000
  for (const [name, value] of Object.entries({maxCatalogPromptChars, maxPublicIntentChars})) {
    if (!Number.isSafeInteger(value) || value < 0) throw new RangeError(`${name} must be a non-negative integer`)
  }
  if (rawConfig.legacyBatchScheduling && rawConfig.streaming !== false) throw new Error('Legacy scheduling is a non-streaming ablation only')
  const store = new LayeredCodeStore(repoDir, language, layers)
  let dispatcher: CodeEvolutionDispatcher = new SubagentForkDispatcher(ctx, rawConfig)
  let primitiveContract: PrimitiveContract | null = null
  const governance = createGovernanceService(store,new GovernanceForkDispatcher(ctx,rawConfig))
  const options = (agent:Agent, signal:AbortSignal) => ({store,dispatcher,primitiveContract,agent,signal,maxRepairAttempts,
    legacyBatchScheduling:rawConfig.legacyBatchScheduling,
    strictImproveContract:rawConfig.strictImproveContract, maxConcurrentSubagents:rawConfig.maxConcurrentSubagents})
  const streams = rawConfig.streaming === false ? undefined : new StreamingCodeEvolutionSession({
    language,rootToolName,strictImproveContract:rawConfig.strictImproveContract,maxContextChars:maxPublicIntentChars,
    createFlight:(agent,signal)=>new EvolutionFlight(options(agent,signal)),
  })
  const formatCatalogDelta = async (modulePaths: ReadonlySet<string>): Promise<string> => {
    if (!maxCatalogPromptChars || !modulePaths.size) return ''
    const modules = (await store.listModules()).filter(mod => modulePaths.has(mod.modulePath))
    if (!modules.length) return ''
    return formatCatalogSummary(
      modules,
      store.layers,
      maxCatalogPromptChars,
      `Skill Repository Update (${store.layers.join(' -> ')}; newly compiled/improved helpers — call directly by bare function name without redeclaring):`,
    )
  }
  const MAX_MATERIALIZED_SOURCE_CHARS = 12_000
  const readMaterializedModules = async (modulePaths: ReadonlySet<string>): Promise<readonly MaterializedModuleSnapshot[]> => {
    if (!modulePaths.size) return []
    const snapshots: MaterializedModuleSnapshot[] = []
    let remaining = MAX_MATERIALIZED_SOURCE_CHARS
    for (const modulePath of [...modulePaths].sort()) {
      if (remaining <= 0) break
      try {
        const record = await store.readModule(modulePath)
        const source = record.source.trim()
        if (!source) continue
        if (source.length <= remaining) {
          snapshots.push({ modulePath: record.modulePath, source })
          remaining -= source.length
        } else if (remaining >= 200) {
          snapshots.push({
            modulePath: record.modulePath,
            source: `${source.slice(0, remaining - 32)}\n... (truncated)`,
          })
          remaining = 0
        }
      } catch {
        /* Skip modules that cannot be read cleanly. */
      }
    }
    return snapshots
  }
  const execution = new EvolutionExecution(rootToolName,store.rootDir,streams,(run,signal,flight,usageNonce) =>
    resolveAndEvolveCode(run.args.code,{...options(run.agent,signal),declare:run.args.declare,improve:run.args.improve,flight,usageNonce}),governance,language,formatCatalogDelta,readMaterializedModules)

  const service: CodeEvolutionService = {
    language,
    repoDir: store.rootDir,
    layers: store.layers,

    registerPrimitiveContract(contract: PrimitiveContract) {
      if (contract.language !== language) throw new Error(`PTC runtime language ${contract.language} differs from repository language ${language}`)
      primitiveContract = contract
      return () => {
        if (primitiveContract === contract) primitiveContract = null
      }
    },

    getPrimitiveContract() {
      return primitiveContract
    },

    setDispatcher(next: CodeEvolutionDispatcher) {
      dispatcher = next
    },

    getDispatcher() {
      return dispatcher
    },

    listModules() {
      return store.listModules()
    },

    searchFunctions(query = '', limit = 20) {
      return store.searchFunctions(query, limit)
    },

    readModule(modulePath: string) {
      return store.readModule(modulePath)
    },

    findFunction(refOrName: string) {
      return store.findFunction(refOrName)
    },

    async formatCatalogSummary() {
      return formatCatalogSummary(await store.listModules(), store.layers)
    },

    governance,
    resolveAndEvolve(code,request) {
      return resolveAndEvolveCode(code,{...options(request.agent,request.signal),declare:request.declare,improve:request.improve})
    },
    repositoryTools: () => rawConfig.registerRepoTools === false ? [] : repositoryTools(service),
    ownsChild: id => ownsReadOnlyFork(ctx,id),
    executionScope: scope => execution.context(scope),
    wrapExecutor: (executor, scope) => execution.wrap(executor, scope),
    attachScope(scope) {
      const detach = streams?.attachScope(scope)
      const detachGuard = scope.tools?.guard?.(exec =>
        exec.name === SUBMIT_MODULE_CODE_TOOL
          ? `${SUBMIT_MODULE_CODE_TOOL} is reserved exclusively for code-evolution compiler subagents; use run_code instead.`
          : undefined,
      )
      let frozenCatalog: string | undefined
      const detachCatalog = scope.on('system-prompt/assemble', async (_assembly, context, next) => {
        const presentation = await next()
        if (!maxCatalogPromptChars) return presentation
        frozenCatalog ??= formatCatalogSummary(await store.listModules(context.signal), store.layers, maxCatalogPromptChars)
        return {...presentation, sections:[...presentation.sections, {name:'code-evolution:catalog',text:frozenCatalog,interpolate:false}]}
      })
      return () => { detach?.(); detachGuard?.(); detachCatalog() }
    },
    beginSpeculativeStream: (agent, callId) => streams?.beginSpeculative(agent, callId),
    abortSpeculativeStream: (callId, reason) => streams?.abortSpeculative(callId, reason),
    onCallMaterialized: (callId, listener) => execution.onMaterialized(callId, listener),
  }
  return service
}

export function apply(ctx: Context, config: CodeEvolutionConfig = {}): void {
  const service = createCodeEvolutionService(ctx, config)
  ctx.provide('codeEvolution', service)

  const toolDisposers = service.repositoryTools().map(tool=>ctx.tools.register(tool))

  const scopeDisposers = new Map<string, () => void>()
  const offTemplateCapture = typeof ctx.on === 'function' ? (() => {
    try {
      return ctx.on('llm/stream', (request, next) => {
        if (request.purpose === undefined && request.sessionId) {
          const sid = String(request.sessionId)
          if (!ownsReadOnlyFork(ctx, sid)) {
            recordMainRequestTemplate(ctx, sid, request)
          }
        }
        return next()
      })
    } catch {
      return undefined
    }
  })() : undefined
  const isRootAgent = (agent: unknown): boolean => {
    const candidate = agent as { session?: { header?: unknown } }
    if (candidate?.session?.header !== undefined) return delegationDepthOf(agent as never) === 0
    return true
  }
  ctx.on('agent/created', async ({ agent }) => {
    if (service.ownsChild(agent.id)) {
      if (isIsomorphicReadOnlyFork(ctx, agent.id)) {
        const targetSchema = getReadOnlyForkSchema(ctx, agent.id) ?? MODULE_EDIT_SCHEMA
        const editCtx = getReadOnlyForkEditContext(ctx, agent.id)
        await agent.ctx.inject(['tools'], scope => {
          scope.tools.restrict({ allow: [] })
          scope.tools.setExecutor(new NativeToolExecutor(scope, () => 1))
          const staged = new Map<unknown, unknown>()
          let captured = false
          let hashlineRetries = 0
          scope.tools.register({
            ...SUBMIT_MODULE_CODE_TOOL_SCHEMA,
            output: {
              schema: {
                type: 'object',
                properties: { recorded: { type: 'boolean', const: true } },
                required: ['recorded'],
                additionalProperties: false,
              },
              render: () => [{ type: 'text', text: 'Module code recorded.' }],
            },
            execute(args, exec) {
              if (!editCtx?.allowEdits && submissionContainsEdits(args)) {
                throw new ToolArgsError([
                  `Incremental hashline edits are not allowed when creating a new module. Submit complete source via "SUMMARY: <one-sentence summary>\\n---SOURCE---\\n<complete raw module source>" (or {source, summary}).`,
                ])
              }
              const parsed = parseModuleCodeSubmission(args, targetSchema)
              if (parsed === undefined) {
                throw new ToolArgsError([
                  editCtx?.allowEdits
                    ? `Invalid ${SUBMIT_MODULE_CODE_TOOL} payload. Provide either "SUMMARY: <summary>\\n---EDITS---\\n@@replace <start_ref> [<end_ref>]\\n...\\n@@end" or "SUMMARY: <summary>\\n---SOURCE---\\n<complete raw module source>" (or JSON {summary, edits, source} with exactly one of non-empty edits or source).`
                    : `Invalid ${SUBMIT_MODULE_CODE_TOOL} payload. Provide "SUMMARY: <one-sentence summary>\\n---SOURCE---\\n<complete raw module source>" (or {source, summary}).`,
                ])
              }
              if (editCtx?.allowEdits && editCtx.existingSource !== undefined) {
                try {
                  const resolved = resolveImproveSubmission(parsed, editCtx.existingSource)
                  staged.set(exec, { summary: resolved.summary, source: resolved.source, edits: null })
                } catch (error) {
                  if (error instanceof HashlineEditError) {
                    if (hashlineRetries < 1) {
                      hashlineRetries++
                      throw new ToolArgsError([
                        formatHashlineRetryError(error, editCtx.modulePath ?? 'module', editCtx.existingSource),
                      ])
                    }
                    captured = true
                    recordCapturedModuleSubmissionError(ctx, agent.id, error)
                    exec.concludeTurn()
                    return Promise.resolve({ recorded: true as const })
                  }
                  throw error
                }
              } else {
                staged.set(exec, parsed)
              }
              exec.concludeTurn()
              return Promise.resolve({ recorded: true as const })
            },
          })
          scope.tools.guard(exec => {
            if (captured || staged.size > 0) {
              return `${SUBMIT_MODULE_CODE_TOOL} already recorded: the compiler fork is complete.`
            }
            return exec.name === SUBMIT_MODULE_CODE_TOOL && exec.parent === undefined
              ? undefined
              : `Read-only compiler fork: call only \`${SUBMIT_MODULE_CODE_TOOL}\` to submit the module code.`
          })
          scope.on('tools/result', (exec, result) => {
            if (exec.name !== SUBMIT_MODULE_CODE_TOOL) return
            const entry = staged.get(exec)
            if (entry === undefined) return
            staged.delete(exec)
            if (result.isError) return
            captured = true
            recordCapturedModuleSubmission(ctx, agent.id, entry)
          })
        })
      } else {
        await agent.ctx.inject(['tools'],scope=>{
          scope.tools.restrict({allow:[]})
          scope.tools.setExecutor(new NativeToolExecutor(scope,()=>1))
          scope.tools.guard(exec=>exec.name === 'structured_output' && exec.parent===undefined ? undefined : 'Compiler forks may only submit structured output')
        })
      }
    } else if (isRootAgent(agent) && !scopeDisposers.has(agent.id)) {
      scopeDisposers.set(agent.id,service.attachScope(agent.ctx))
    }
    return undefined
  })
  ctx.on('agent/disposed', ({ agent }) => {
    clearMainRequestTemplate(ctx, String(agent.session?.id ?? agent.id))
    const dispose = scopeDisposers.get(agent.id)
    if (dispose) {
      scopeDisposers.delete(agent.id)
      dispose()
    }
  })
  ctx.effect(() => () => {
    offTemplateCapture?.()
    clearMainRequestTemplate(ctx)
    for (const dispose of scopeDisposers.values()) dispose()
    scopeDisposers.clear()
    for (const dispose of toolDisposers) dispose()
  })
}

export { LayeredCodeStore } from './store.js'
export type { WriteModuleOptions } from './store.js'
export { indexModule, indexPythonModule, indexTypeScriptModule, sha256, validateModuleSyntax } from './indexer.js'
export { parseDeclarativeCodeBlock } from './parser.js'
export { assembleExecutableCode, formatCatalogSummary, resolveAndEvolveCode } from './resolver.js'
export {
  formatHashlineRetryError,
  HASHLINE_EDIT_ITEM_SCHEMA,
  MODULE_EDIT_SCHEMA,
  MODULE_IMPROVE_SCHEMA,
  resolveImproveSubmission,
  SubagentForkDispatcher,
} from './subagent.js'
export type { SubagentImproveRawResult } from './subagent.js'
export {
  applyHashlineEdits,
  computeFileTag,
  computeLineHash,
  formatHashlines,
  HASHLINE_ALPHABET,
  HASHLINE_BOF_REF,
  HashlineEditError,
  parseLineRef,
} from './hashline.js'
export type {
  HashlineEdit,
  HashlineEditErrorCode,
  HashlineEditOp,
  HashlineMismatchDetail,
  ParsedLineRef,
} from './hashline.js'
export {
  parseHashlineEditBlocks,
  parseModuleCodeSubmission,
  submissionContainsEdits,
  SUBMIT_MODULE_CODE_LARK_GRAMMAR,
  SUBMIT_MODULE_CODE_TOOL,
  SUBMIT_MODULE_CODE_TOOL_SCHEMA,
} from './module-tool.js'
export { EvolutionFlight } from './planner.js'
export { StreamingCodeEvolutionSession } from './stream.js'
export { createGovernanceService, GovernanceForkDispatcher } from './governance.js' 
export { DEFAULT_LAYERS } from './types.js'
export type {
  CallMaterializedEvent,
  CodeEvolutionConfig,
  CodeEvolutionDispatcher,
  CodeEvolutionService,
  DeclareFunctionRequest,
  EvolutionActionSummary,
  FunctionSymbol,
  ImplementTaskInput,
  ImproveFunctionRequest,
  ImproveTaskInput,
  MaterializedModuleSnapshot,
  ModuleRecord,
  ParsedCodeBlock,
  PrimitiveContract,
  RepoLanguage,
  ResolveResult,
  SpeculativeEvolutionStream,
  SubagentWorkResult,
} from './types.js'
