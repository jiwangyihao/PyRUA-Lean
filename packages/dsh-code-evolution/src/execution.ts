import { AsyncLocalStorage } from 'node:async_hooks'
import { createHash, randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { PtcRuntime, PtcRunSpec, PtcRunResult } from '@deepseek-ai/dsh-ptc-runtime'
import type { ToolExecutor } from '@deepseek-ai/dsh-tools'
import { appendPluginRecord } from '@deepseek-ai/dsh-session'
import type { GovernanceService } from './governance.js'
import type { StreamingCodeEvolutionSession } from './stream.js'
import type { EvolutionFlight } from './planner.js'
import type { DeclareFunctionRequest, ImproveFunctionRequest, ResolveResult } from './types.js'
import { original } from './identity.js'
import { requirePrivateRepo } from './isolation.js'
import { usagePrefix } from './assembly.js'

const hash = (s:string) => createHash('sha256').update(s).digest('hex')
interface CallArgs { code:string; declare?:DeclareFunctionRequest[]; improve?:ImproveFunctionRequest[] }
interface Run { agent:Agent; id:string; args:CallArgs }
const authoring = 'Write function declarations first, followed by a # === COMPOSITION === or // === COMPOSITION === line and ordinary composition code. Reuse on-disk definitions. Give @improve an explicit direction (generalize or parameterize), a target signature and guidance. See code_repo_tree, code_repo_search and code_repo_read inside tools for the current repository.'
const declaration = {type:'object',properties:{name:{type:'string'},layer:{type:'string'},modulePath:{type:'string'},signature:{type:'string'},spec:{type:'string'},isAsync:{type:'boolean'},dependsOn:{type:'array',items:{type:'string'}}},required:['name','signature','spec'],additionalProperties:false}
const improvement = {type:'object',properties:{target:{type:'string'},direction:{oneOf:[{type:'string',enum:['parameterize','generalize']},{type:'array',items:{type:'string',enum:['parameterize','generalize']}}]},targetSignature:{type:'string'},guidance:{type:'string'},dependsOn:{type:'array',items:{type:'string'}}},required:['target','guidance'],additionalProperties:false}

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
  constructor(private readonly root: string, private readonly repoDir: string, private readonly streams: StreamingCodeEvolutionSession | undefined,
    private readonly resolve: (run:Run,signal:AbortSignal,flight:EvolutionFlight|undefined,nonce:string)=>Promise<ResolveResult>,
    private readonly governance: GovernanceService) {}

  wrap(inner: ToolExecutor): ToolExecutor {
    return {
      sections: [...(inner.sections ?? []), {name:'code-evolution:authoring',order:5100,text:authoring,interpolate:false}],
      describe: tools => {
        const description=inner.describe(tools)
        return {...description, schemas:description.schemas.map(s=> s.name!==this.root ? s : {...s,parameters:{...s.parameters,properties:{
          ...(s.parameters.properties as Record<string, unknown>), declare:{type:'array',items:declaration},improve:{type:'array',items:improvement},
        }}})}
      },
      execute: async input => {
        if (!input.agent) return inner.execute(input)
        const agent=input.agent, batch=new Map<string,Run>()
        const calls=input.calls.map(call=>{
          if (call.name!==this.root) return call
          let a
          try { a=JSON.parse(call.arguments) } catch { return call } // PTC reports malformed JSON.
          if (!a || typeof a.code!=='string') return call
          if (batch.has(call.id)) throw new Error('Duplicate code-evolution tool identity')
          batch.set(call.id,{id:call.id,agent,args:a})
          if (!('declare' in a || 'improve' in a)) return call
          const {declare:_declarations,improve:_improvements,...ordinary}=a
          return {...call, arguments:JSON.stringify(ordinary)}
        })
        try { return await this.batches.run(batch,()=>inner.execute({...input,calls})) }
        finally {
          // If a guard blocked a call it never reached materialize(). Discard
          // its unpublished tasks rather than letting them outlive this step.
          for (const run of batch.values()) {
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
      const waitMs=performance.now()-start
      appendPluginRecord(original(run.agent.session), 'plugin:dsh-code-evolution/materialized',{callId:run.id,originalSha256:hash(JSON.stringify(run.args)),executableSha256:hash(planned.executableCode),handoff:!!lease,waitMs,
        reused:[...summary.reused],implemented:summary.implemented.map(s=>s.id),improved:summary.improved.map(s=>s.id)})
      if (spec.timeoutMs!==null && waitMs>=spec.timeoutMs) return {logs:[],error:{kind:'timeout',message:'PTC deadline expired during code resolution'}}
      // Python only accepts the originally resolved fixed timeout. Fuse the
      // same wall-clock deadline into the program signal; never renegotiate it.
      const result = await runtime.run({...spec, signal, program:planned.executableCode})
      const prefix=usagePrefix(nonce), logs:string[]=[]
      let counts: Record<string,number> | undefined
      for (const entry of result.logs) {
        if (entry.startsWith(prefix)) counts=JSON.parse(entry.slice(prefix.length)) as Record<string,number>
        else logs.push(entry)
      }
      if (counts) await this.governance.recordUsage({runId:nonce,outcome:result.error?.kind==='abort'?'aborted':result.error?'failed':'succeeded',counts})
      if (deadline?.aborted && !spec.signal?.aborted && result.error?.kind === 'abort') {
        return {...result, logs, error:{kind:'timeout', message:'PTC deadline expired during execution'}}
      }
      return {...result,logs}
    } finally { lease?.release() }
  }
}
