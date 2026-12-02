import { AsyncLocalStorage } from 'node:async_hooks'
import { createHash, randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { createDeveloperMessage } from '@deepseek-ai/dsh-llm'
import type { PtcRuntime, PtcRunSpec, PtcRunResult } from '@deepseek-ai/dsh-ptc-runtime'
import type { ToolExecutor } from '@deepseek-ai/dsh-tools'
import { appendPluginRecord } from '@deepseek-ai/dsh-session'
import type { GovernanceService } from './governance.js'
import type { StreamingCodeEvolutionSession } from './stream.js'
import type { EvolutionFlight } from './planner.js'
import type { CallMaterializedEvent, DeclareFunctionRequest, ImproveFunctionRequest, MaterializedModuleSnapshot, RepoLanguage, ResolveResult } from './types.js'
import { original } from './identity.js'
import { requirePrivateRepo } from './isolation.js'
import { usagePrefix } from './assembly.js'
import { parseRuntimeUsage } from './metering.js'
import { SUBMIT_MODULE_CODE_TOOL, SUBMIT_MODULE_CODE_TOOL_SCHEMA } from './module-tool.js'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'code-evolution': { readonly kind: 'code-evolution'; readonly form: 'catalog' }
  }
}

const hash = (s:string) => createHash('sha256').update(s).digest('hex')
interface CallArgs { code:string; declare?:DeclareFunctionRequest[]; improve?:ImproveFunctionRequest[] }
interface Run { agent:Agent; id:string; args:CallArgs; changedModules:Set<string> }
function authoring(language: RepoLanguage): string {
  const example = language === 'python' ? [
    '```python',
    '# @module skills/offset_height',
    'async def offset_height(z_m: float, clearance_m: float) -> float:',
    '    """World-frame height and clearance in meters; return their sum.',
    '    Reject non-finite inputs with ValueError.',
    '    """',
    '    ...',
    '# === COMPOSITION ===',
    'height_m = await offset_height(0.10, 0.05)',
    '```',
    'Once this helper is in the catalog, reuse it in a later call without a declaration or import:',
    '```python',
    'height_m = await offset_height(0.20, 0.03)',
    '```',
    'To parameterize that existing helper on a later call:',
    '```python',
    '# @improve skills/offset_height.offset_height [parameterize] -> async def offset_height(z_m: float, clearance_m: float = 0.05) -> float: Default clearance to 0.05 meters; keep validation and return semantics.',
    '# === COMPOSITION ===',
    'height_m = await offset_height(0.10)',
    '```',
  ] : [
    '```typescript',
    '// @module skills/offset_height',
    '/** World-frame height and clearance in meters; return their sum.',
    ' * Reject non-finite inputs with RangeError. */',
    'declare async function offsetHeight(zM: number, clearanceM: number): Promise<number>;',
    '// === COMPOSITION ===',
    'const heightM = await offsetHeight(0.10, 0.05);',
    '```',
    'Once this helper is in the catalog, reuse it in a later call without a declaration or import:',
    '```typescript',
    'const heightM = await offsetHeight(0.20, 0.03);',
    '```',
    'To parameterize that existing helper on a later call:',
    '```typescript',
    '// @improve skills/offset_height.offsetHeight [parameterize] -> async function offsetHeight(zM: number, clearanceM?: number): Promise<number> -- Default clearance to 0.05 meters; keep validation and return semantics.',
    '// === COMPOSITION ===',
    'const heightM = await offsetHeight(0.10);',
    '```',
  ]
  return [
    'Code Evolution authoring:',
    'When a task has two or more reusable subprocedures or calls for a cohesive multi-stage procedure, actively use concise `@module` declarations first and write short composition calls after the COMPOSITION separator—delegating detailed implementation, stage checks, and runtime guards to streaming parallel subagents so you emit lean declarative specs instead of long hand-written inline loops. Only invoke native primitives directly for trivial single-primitive or one-off alignment/recovery actions rather than wrapping one-off adjustments in mid-episode `@module` skills. When a multi-phase task decomposes naturally into 2–3 orthogonal reusable skills (such as distinct acquisition, operation, or transport/placement phases), declare those 2–3 independent `@module` skills TOGETHER in the same `run_code` turn—avoiding serial `@depends` chains between sibling declarations in the same turn and avoiding extra throwaway `@module` helpers later—so multiple streaming subagents compile them concurrently in parallel (one shared wall-clock wait instead of N serial compile waits across N turns), then compose them directly in the COMPOSITION block and reuse them across later turns.',
    'With streaming enabled, completed declarations start parallel read-only implementer forks while you continue generating composition code. Validated helpers persist for reuse in later turns and tasks; non-streaming mode resolves the same declarations at execution.',
    '@module selects the repository destination for a declaration; it does not save a handwritten function body. Ordinary inline helper definitions and local variables remain local to one run_code call.',
    language === 'python'
      ? 'For a missing Python helper, use def or async def with only its docstring and ... (or pass), not an implementation body. Use async def when the helper awaits host tools.'
      : 'For a missing TypeScript helper, use declare function, or declare async function for an async helper. A Promise return type alone does not declare the helper async; the implementation and @improve target must match the declared async modifier.',
    'Before invoking a cataloged function for the first time in the current session, check its catalog signature, defaults, and guards against the currently observed state and task requirements. Reuse a semantically matching function from the current catalog directly—passing tuned parameters or options when the existing signature already covers what you need—rather than wasting turns on unnecessary `code_repo_read` calls or mid-episode `@improve` rewrites. Because every `@improve` spawns a blocking compiler subagent, NEVER invoke `@improve` in response to a physical slip, missed target, alignment retry, external disturbance, or minor parameter tweak—simply retry the existing skill with adjusted arguments/options (or run a brief direct primitive adjustment). Reserve `@improve` strictly for an unmistakable, repeatable code/API defect or genuine contract gap that cannot be passed via existing parameters (at most once per skill per episode, never speculatively). When a genuine contract or logic mismatch is confirmed: Use @improve with an explicit generalize or parameterize direction (or generalize|parameterize), a target signature, and guidance instead of duplicating helpers or abandoning skills for repeated raw primitive turns.',
    'The resolver supplies referenced repository functions to each new program. Call an unambiguous catalog function by its bare function name without redeclaring or copying its body; it is not a tools.<name> robot binding.',
    'Call existing catalog functions directly using the signature and contract shown in the catalog; do NOT call code_repo_read just to inspect a helper whose catalog entry is already sufficient. Use code_repo_read/code_repo_search only when debugging a failure or inspecting details before an @improve.',
    language === 'python'
      ? 'If function names collide, use a static from package.module import function as alias with the repository module path translated to dots.'
      : 'If function names collide, use a static named import from the repository module path. Dynamic import() does not load repository helpers.',
    `True helper dependencies must be explicit: put "${language === 'python' ? '#' : '//'} @depends primitives/base.base" before the dependent declaration or @improve, replacing the example with an actual repository/current-call function ID. Concrete imports also establish dependencies. Prose mentions, including negative guidance, do not declare dependencies.`,
    language === 'python'
      ? 'Design reusable skills with cleanly parameterized signatures: keep core required targets positional and expose tunable execution parameters as optional keyword parameters (or a trailing opts dict) with sensible defaults (e.g., step clip/speed, tolerance, clearance/retreat height, retry count, hold/opening bounds) so callers can adapt across layouts or targets in one call without rewriting raw primitives.'
      : 'Design reusable skills with cleanly parameterized signatures: keep core required targets first and add an optional trailing opts object with sensible defaults for tunable execution parameters (e.g., step clip/speed, tolerance, clearance/retreat height, retry count, hold/opening bounds) so callers can adapt across layouts or targets in one call without rewriting raw primitives.',
    'Specify crisp rule-based runtime guards and structured outcomes on stateful or multi-stage skills: for an initial `@module` declaration, request a clean, lean, cohesive baseline (~20–50 lines) with essential live state (`tools.state()`) entry/exit, postcondition, and failure checks (non-arrival, stall, lost contact/hold, premature termination, or partial progress) for what is actually observed in the current scene—do NOT bloat initial skills with speculative retry loops for unseen edge cases. Let cross-scene generalization evolve organically through surgical `@improve` edits when real scene differences or repeatable failure modes occur, adding bounded local recovery rules only where observed evidence justifies them, and return structured diagnostic fields (e.g., ok/reached, failedStage, reason, and key final state) on failure.',
    'Compose cohesive multi-stage, rule-guarded action phases per run_code turn once targets are localized (such as invoking a multi-stage evolved skill or chaining sequential stages whose target parameters are already known), avoiding fragmented `< 3s` micro-actions, isolated 1-step probes, or redundant micro-adjustments; never request multi-iteration micro-segment `move_to` loops with ultra-tight tolerances (e.g., `0.002 m`)—use direct full-segment motion primitives in free space and practical contact tolerances (`>= 0.01–0.02 m` or bounded single continuous sweep passes) during intentional surface or fixture contact so normal contact progress does not repeatedly trigger `reached=false` stalls; maximize continuous physical execution time per turn while relying on inline runtime guards and real-time System 1 monitoring to abort downstream calls mid-program if a fault occurs.',
    'State public intent in 1–3 visible lines and give each declaration a precise 1–3 line docstring/JSDoc: inputs and tunable defaults, coordinate frame/units/tolerances when relevant, concrete return/diagnostic fields, and failure/recovery rules. Keep helpers concise and preserve native primitive efficiency—never artificially slice a single smooth motion into multi-iteration micro-segment loops when native primitives already support bounded stepping. These public specs supply compiler intent even without preceding assistant text; do not include private reasoning.',
    'Put declarations and @improve directives inside the ordinary code argument. Do not add declare or improve JSON fields to run_code.',
    ...example,
  ].join('\n')
}

declare module '@deepseek-ai/dsh-session' {
  interface PluginRecordMap {
    'plugin:dsh-code-evolution/materialized': {callId:string; originalSha256:string; executableSha256:string; handoff:boolean; waitMs:number; reused:string[]; implemented:string[]; improved:string[]}
  }
}

/** Only a PTC invocation that got past the official pipeline may publish the flight.
 * The assistant's committed call is never mutated. Side fields are consumed by
 * this wrapper, while the official PTC still validates code, sandbox and budget.
 */
export class EvolutionExecution {
  private readonly batches = new AsyncLocalStorage<ReadonlyMap<string, Run>>()
  private readonly active = new AsyncLocalStorage<Run>()
  private readonly materializedListeners = new Map<string, Set<(event: CallMaterializedEvent) => void>>()
  constructor(private readonly root: string, private readonly repoDir: string, private readonly streams: StreamingCodeEvolutionSession | undefined,
    private readonly resolve: (run:Run,signal:AbortSignal,flight:EvolutionFlight|undefined,nonce:string)=>Promise<ResolveResult>,
    private readonly governance: GovernanceService, private readonly language: RepoLanguage,
    private readonly formatCatalogDelta?: (modulePaths: ReadonlySet<string>) => Promise<string>,
    private readonly readMaterializedModules?: (modulePaths: ReadonlySet<string>) => Promise<readonly MaterializedModuleSnapshot[]>) {}

  onMaterialized(
    callId: string,
    listener: (event: CallMaterializedEvent) => void,
  ): () => void {
    let set = this.materializedListeners.get(callId)
    if (!set) {
      set = new Set()
      this.materializedListeners.set(callId, set)
    }
    set.add(listener)
    return () => {
      const current = this.materializedListeners.get(callId)
      if (!current) return
      current.delete(listener)
      if (!current.size) this.materializedListeners.delete(callId)
    }
  }

  private async appendCatalogDelta(agent: Agent, changedModules: ReadonlySet<string>, log?: { turn?: number; step?: number }): Promise<void> {
    if (!changedModules.size || !this.formatCatalogDelta) return
    const session = agent.session ? original(agent.session) : undefined
    if (!session || typeof session.append !== 'function') return
    const text = await this.formatCatalogDelta(changedModules)
    if (!text) return
    session.append('developer/message', {
      turn: log?.turn ?? 1,
      step: log?.step ?? 1,
      message: createDeveloperMessage({
        source: { kind: 'code-evolution', form: 'catalog' },
        content: [{ type: 'text', text }],
      }),
    }, { surfaceOp: 'append' })
  }

  wrap(inner: ToolExecutor, scope?: Context): ToolExecutor {
    return {
      sections: [...(inner.sections ?? []), {name:'code-evolution:authoring',order:5100,text:authoring(this.language),interpolate:false}],
      describe: tools => {
        const base = inner.describe(tools)
        if (base.schemas.some(schema => schema.name === SUBMIT_MODULE_CODE_TOOL)) return base
        return {
          schemas: [...base.schemas, SUBMIT_MODULE_CODE_TOOL_SCHEMA],
          ...(base.knownNames !== undefined
            ? { knownNames: base.knownNames.includes(SUBMIT_MODULE_CODE_TOOL) ? base.knownNames : [...base.knownNames, SUBMIT_MODULE_CODE_TOOL] }
            : {}),
        }
      },
      execute: async input => {
        if (!input.agent) return inner.execute(input)
        const agent=input.agent, batch=new Map<string,Run>()
        const policySvc = (scope?.get('sandboxPolicy') ?? agent.ctx?.get('sandboxPolicy')) as { resolve?: (req: { session?: unknown }) => { mode?: string } } | undefined
        const runtime = (scope?.get('ptcRuntime') ?? agent.ctx?.get('ptcRuntime')) as PtcRuntime | undefined
        const resolvedPolicyMode = typeof policySvc?.resolve === 'function' ? policySvc.resolve({ session: agent.session })?.mode : undefined
        const activeSandboxMode = typeof resolvedPolicyMode === 'string' ? resolvedPolicyMode : (typeof runtime?.sandboxMode === 'string' ? runtime.sandboxMode : undefined)
        const calls=input.calls.map(call=>{
          if (call.name!==this.root) return call
          let a
          try { a=JSON.parse(call.arguments) } catch { return call } // PTC reports malformed JSON.
          if (!a || typeof a.code!=='string') return call
          if (batch.has(call.id)) throw new Error('Duplicate code-evolution tool identity')
          batch.set(call.id,{id:call.id,agent,args:a,changedModules:new Set()})
          const hasSideFields = 'declare' in a || 'improve' in a
          const blankJustification = typeof a.justification === 'string' && a.justification.trim().length === 0
          const noJustification = a.justification === undefined || a.justification === null || blankJustification
          const noOpSandboxDefault = activeSandboxMode !== undefined && a.sandbox_permissions === activeSandboxMode && noJustification
          const stripControls = ['timeoutMs', 'sandbox_permissions', 'justification'].filter(key => {
            if (a[key] === null) return true
            if (key === 'sandbox_permissions' && noOpSandboxDefault) return true
            if (key === 'justification' && blankJustification && (a.sandbox_permissions === undefined || a.sandbox_permissions === null || noOpSandboxDefault)) return true
            return false
          })
          if (!hasSideFields && !stripControls.length) return call
          const {declare:_declarations,improve:_improvements,...ordinary}=a
          for (const key of stripControls) delete ordinary[key]
          return {...call, arguments:JSON.stringify(ordinary)}
        })
        try {
          const result = await this.batches.run(batch,()=>inner.execute({...input,calls}))
          const changedModules = new Set<string>()
          for (const run of batch.values()) {
            for (const modulePath of run.changedModules) changedModules.add(modulePath)
          }
          await this.appendCatalogDelta(agent, changedModules, input.log)
          return result
        }
        finally {
          // If a guard blocked a call it never reached materialize(). Discard
          // its unpublished tasks rather than letting them outlive this step.
          for (const run of batch.values()) {
            this.materializedListeners.delete(run.id)
            const lease=this.streams?.take(agent,run.id,run.args,input.signal)
            if (lease) {try {lease.flight.abort(new Error('Call not executed')); await lease.flight.drain()} finally {lease.release()}}
          }
        }
      },
    }
  }

  context(scope:Context): Context {
    const runtime=scope.get('ptcRuntime') as PtcRuntime | undefined
    if (!runtime) throw new Error('Code Evolution requires an installed PTC runtime')
    const child=scope.isolate('ptcRuntime')
    const api: Pick<PtcRuntime,'language'|'isolation'|'programFormat'|'retainsState'|'executionInstructions'|'sandboxMode'|'timeout'|'release'|'resolve'|'run'>={
      language:runtime.language, isolation:runtime.isolation, programFormat:runtime.programFormat, retainsState:runtime.retainsState,
      executionInstructions:runtime.executionInstructions, sandboxMode:runtime.sandboxMode, timeout:runtime.timeout,
      release: owner=>runtime.release(owner), resolve:request=>runtime.resolve(request), run:spec=>this.materialize(runtime,spec),
    }
    child.provide('ptcRuntime',api)
    child.on('tools/execute',(exec,next)=>{
      const run=this.batches.getStore()?.get(exec.callId)
      return run && exec.agent && original(exec.agent) === original(run.agent) && exec.parent === undefined && exec.name === this.root ? this.active.run(run, next) : next()
    })
    return child
  }

  private async materialize(runtime:PtcRuntime,spec:PtcRunSpec): Promise<PtcRunResult> {
    const run=this.active.getStore()
    if (!run || spec.program!==run.args.code) throw new Error('Unbound code-evolution runtime invocation')
    const start=performance.now(), nonce=randomUUID()
    const deadline = spec.timeoutMs === null ? undefined : AbortSignal.timeout(Math.min(2_147_483_647, Math.ceil(spec.timeoutMs)))
    const signal = AbortSignal.any([...(spec.signal ? [spec.signal] : []), ...(deadline ? [deadline] : [])])
    signal.throwIfAborted()
    await requirePrivateRepo(this.repoDir, spec.sandboxPolicy)
    const lease=this.streams?.take(run.agent,run.id,run.args,signal)
    try {
      signal.throwIfAborted()
      let planned:ResolveResult
      try {planned=await this.resolve(run,signal,lease?.flight,nonce)}
      catch(error) { return {logs:[],error:{kind:spec.signal?.aborted?'abort':deadline?.aborted?'timeout':'exception',message:`Code Evolution: ${error instanceof Error?error.message:String(error)}`}} }
      signal.throwIfAborted()
      const {summary}=planned
      for (const symbol of [...summary.implemented, ...summary.improved]) {
        const dot = symbol.id.lastIndexOf('.')
        if (dot > 0) run.changedModules.add(symbol.id.slice(0, dot))
      }
      const waitMs=performance.now()-start
      appendPluginRecord(original(run.agent.session), 'plugin:dsh-code-evolution/materialized',{callId:run.id,originalSha256:hash(JSON.stringify(run.args)),executableSha256:hash(planned.executableCode),handoff:!!lease,waitMs,
        reused:[...summary.reused],implemented:summary.implemented.map(s=>s.id),improved:summary.improved.map(s=>s.id)})
      if (spec.timeoutMs!==null && waitMs>=spec.timeoutMs) return {logs:[],error:{kind:'timeout',message:'PTC deadline expired during code resolution'}}
      const listeners = this.materializedListeners.get(run.id)
      if (listeners) {
        this.materializedListeners.delete(run.id)
        let catalogDelta: string | undefined
        let materializedModules: readonly MaterializedModuleSnapshot[] | undefined
        if (run.changedModules.size > 0) {
          try {
            const delta = await this.formatCatalogDelta?.(run.changedModules)
            if (delta) catalogDelta = delta
          } catch { /* Materialized catalog snapshot must never block physical execution. */ }
          try {
            const snapshots = await this.readMaterializedModules?.(run.changedModules)
            if (snapshots?.length) materializedModules = snapshots
          } catch { /* Materialized source snapshot must never block physical execution. */ }
        }
        const event: CallMaterializedEvent = {
          implementedCount: summary.implemented.length,
          improvedCount: summary.improved.length,
          ...(catalogDelta ? { catalogDelta } : {}),
          ...(materializedModules ? { materializedModules } : {}),
        }
        for (const listener of listeners) {
          try { listener(event) } catch { /* Listener errors must never block physical execution. */ }
        }
      }
      // Python only accepts the originally resolved fixed timeout. Fuse the
      // same wall-clock deadline into the program signal; never renegotiate it.
      const prefix = usagePrefix(nonce), metered = planned.executableCode.includes(prefix)
      let result: PtcRunResult
      try { result = await runtime.run({...spec, signal, program:planned.executableCode}) }
      catch (error) {
        if (metered) await this.governance.recordUsage({runId:nonce,outcome:signal.aborted?'aborted':'failed',counts:{},completedCounts:null,coverage:'unknown'})
        throw error
      }
      const {logs, usage} = parseRuntimeUsage(result.logs, prefix)
      if (metered) await this.governance.recordUsage({runId:nonce,outcome:result.error?.kind==='abort'||result.error?.kind==='timeout'?'aborted':result.error?'failed':'succeeded',...usage})
      if (deadline?.aborted && !spec.signal?.aborted && result.error?.kind === 'abort') {
        return {...result, logs, error:{kind:'timeout', message:'PTC deadline expired during execution'}}
      }
      return {...result,logs}
    } finally { lease?.release() }
  }
}
