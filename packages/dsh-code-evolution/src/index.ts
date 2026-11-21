import { homedir } from 'node:os'
import { join } from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type {} from '@deepseek-ai/dsh-agent'
import { delegationDepthOf } from '@deepseek-ai/dsh-subagent'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/dsh-tools'
import { formatCatalogSummary, resolveAndEvolveCode } from './resolver.js'
import { LayeredCodeStore } from './store.js'
import { SubagentForkDispatcher } from './subagent.js'
import { DEFAULT_LAYERS } from './types.js'
import type {
  CodeEvolutionConfig,
  CodeEvolutionDispatcher,
  CodeEvolutionService,
  DeclareFunctionRequest,
  ImproveFunctionRequest,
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
  const store = new LayeredCodeStore(repoDir, language, layers)
  let dispatcher: CodeEvolutionDispatcher = new SubagentForkDispatcher(ctx, rawConfig)
  let primitiveContract: PrimitiveContract | null = null

  const service: CodeEvolutionService = {
    language,
    repoDir: store.rootDir,
    layers: store.layers,

    registerPrimitiveContract(contract: PrimitiveContract) {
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

    resolveAndEvolve(code, options) {
      return resolveAndEvolveCode(code, {
        store,
        dispatcher,
        primitiveContract,
        agent: options.agent,
        signal: options.signal,
        declare: options.declare,
        improve: options.improve,
        maxRepairAttempts,
      })
    },

    attachScope(scope: Context) {
      const disposers: Array<() => void> = []
      const lastEvolutionByToken = new WeakMap<symbol, string>()

      // Intercept root `run_code`: resolve stubs & @improve directives into on-disk layered modules before PTC runs.
      disposers.push(
        scope.on('tools/execute', async (exec, next) => {
          if (exec.name !== rootToolName || exec.parent !== undefined || !exec.agent) return next()
          const args = (exec.arguments && typeof exec.arguments === 'object' ? exec.arguments : {}) as Record<string, unknown>
          if (typeof args.code !== 'string') return next()
          const declareList = Array.isArray(args.declare) ? (args.declare as DeclareFunctionRequest[]) : undefined
          const improveList = Array.isArray(args.improve) ? (args.improve as ImproveFunctionRequest[]) : undefined
          const resolved = await service.resolveAndEvolve(args.code, {
            agent: exec.agent,
            signal: exec.signal,
            declare: declareList,
            improve: improveList,
          })
          args.code = resolved.executableCode
          if (resolved.summary.implemented.length || resolved.summary.improved.length || resolved.summary.reused.length) {
            const lines = ['[Code Evolution]']
            if (resolved.summary.reused.length) lines.push(`reused: ${resolved.summary.reused.join(', ')}`)
            for (const item of resolved.summary.implemented) lines.push(`implemented: ${item.id} (${item.digest.slice(0, 12)}) — ${item.summary}`)
            for (const item of resolved.summary.improved) lines.push(`improved: ${item.id} (${item.previousDigest.slice(0, 12)} -> ${item.digest.slice(0, 12)}) — ${item.summary}`)
            lastEvolutionByToken.set(exec.token, lines.join('\n'))
          }
          return next()
        }),
      )

      disposers.push(
        scope.on('tools/post-execute', async (exec, result, next) => {
          if (exec.name !== rootToolName || exec.parent !== undefined) return next()
          const decision = await next()
          const note = lastEvolutionByToken.get(exec.token)
          if (!note || decision.kind !== 'accept') return decision
          lastEvolutionByToken.delete(exec.token)
          const baseContent = decision.content ?? result.content
          return {
            kind: 'accept',
            content: [...baseContent, { type: 'text', text: note }],
            ...(decision.additionalContexts ? { additionalContexts: decision.additionalContexts } : {}),
          }
        }),
      )

      return () => {
        for (const dispose of disposers) dispose()
      }
    },
  }
  return service
}

export function apply(ctx: Context, config: CodeEvolutionConfig = {}): void {
  const service = createCodeEvolutionService(ctx, config)
  ctx.provide('codeEvolution', service)

  const toolDisposers: Array<() => void> = []
  if (config.registerRepoTools !== false) {
    toolDisposers.push(
      ctx.tools.register({
        name: 'code_repo_tree',
        description: 'List the layered evolving code repository catalog (layers, function IDs, signatures, and docstrings).',
        parameters: { type: 'object', properties: {}, additionalProperties: false },
        output: { schema: {}, render: (_a, value) => [{ type: 'text', text: String(value) }] },
        async execute() { return service.formatCatalogSummary() },
      }),
      ctx.tools.register({
        name: 'code_repo_search',
        description: 'Search functions in the layered code repository by name, signature, or docstring.',
        parameters: {
          type: 'object',
          properties: { query: { type: 'string' }, limit: { type: 'integer', minimum: 1, maximum: 50 } },
          required: ['query'],
          additionalProperties: false,
        },
        output: { schema: {}, render: (_a, value) => [{ type: 'text', text: JSON.stringify(value, null, 2) }] },
        async execute(args) {
          const a = (args ?? {}) as { query?: string; limit?: number }
          return service.searchFunctions(a.query ?? '', a.limit ?? 20)
        },
      }),
      ctx.tools.register({
        name: 'code_repo_read',
        description: 'Read the full source and metadata of a module in the layered code repository (e.g. skills/pick).',
        parameters: {
          type: 'object',
          properties: { module_path: { type: 'string' } },
          required: ['module_path'],
          additionalProperties: false,
        },
        output: { schema: {}, render: (_a, value) => [{ type: 'text', text: JSON.stringify(value, null, 2) }] },
        async execute(args) {
          const a = (args ?? {}) as { module_path: string }
          return service.readModule(a.module_path)
        },
      }),
    )
  }

  const scopeDisposers = new Map<string, () => void>()
  const isRootAgent = (agent: unknown): boolean => {
    const candidate = agent as { session?: { header?: unknown } }
    if (candidate?.session?.header !== undefined) return delegationDepthOf(agent as never) === 0
    return true
  }
  ctx.on('agent/created', ({ agent }) => {
    if (!isRootAgent(agent)) return undefined
    if (scopeDisposers.has(agent.id)) return undefined
    scopeDisposers.set(agent.id, service.attachScope(agent.ctx))
    return undefined
  })
  ctx.on('agent/disposed', ({ agent }) => {
    const dispose = scopeDisposers.get(agent.id)
    if (dispose) {
      scopeDisposers.delete(agent.id)
      dispose()
    }
  })
  ctx.effect(() => () => {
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
export { MODULE_EDIT_SCHEMA, SubagentForkDispatcher } from './subagent.js'
export { DEFAULT_LAYERS } from './types.js'
export type {
  CodeEvolutionConfig,
  CodeEvolutionDispatcher,
  CodeEvolutionService,
  DeclareFunctionRequest,
  EvolutionActionSummary,
  FunctionSymbol,
  ImplementTaskInput,
  ImproveFunctionRequest,
  ImproveTaskInput,
  ModuleRecord,
  ParsedCodeBlock,
  PrimitiveContract,
  RepoLanguage,
  ResolveResult,
  SubagentWorkResult,
} from './types.js'
