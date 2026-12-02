import assert from 'node:assert/strict'
import { mkdtemp, readFile, readdir, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { ToolCallId } from '@deepseek-ai/dsh-llm'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import { pluginRecordOf, Session, SessionId } from '@deepseek-ai/dsh-session'
import { ToolsService } from '@deepseek-ai/dsh-tools'
import { createCodeEvolutionService } from '../lib/index.js'

// Use the official Cordis services, PTC pipeline and session. Only the language
// runner and the deterministic model reply are test fixtures. The benchmark
// script exercises real language processes, real models, and a real simulator.
test('canonical admission owns publication; materialization uses immutable inputs and records actual calls', async t => {
  const dir = await mkdtemp(join(tmpdir(),'ptc-handoff-'))
  t.after(()=>rm(dir,{recursive:true,force:true}))
  const ctx = new Context(), repository = join(dir,'repository')
  ctx.provide('systemPrompt',{tools(){},getSectionOrder(){return 0}})
  ctx.provide('workingDirectory',{async ensure(){return dir}})
  const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor
  ctx.provide('ptcRuntime',{
    language:'typescript',programFormat:'function-body',retainsState:false,isolation:'test',
    resolve:r=>({...r,timeoutMs:10000,sandboxPolicy:{mode:'read-only',workspaceRoot:dir}}),release:async()=>{},async run(spec){
      assert.equal(spec.timeoutMs,10000,'do not change fixed-timeout Python-compatible runtime contracts')
      const logs=[]
      const value=await new AsyncFunction('tools','console',spec.program)(spec.bindings[0].functions,{log:text=>logs.push(text)})
      return {logs,value}
    },
  })
  const tools = await ctx.plugin(ToolsService); t.after(()=>tools.dispose())
  ctx.tools.register({name:'sample',description:'Pass a value through an ordinary guarded binding',parameters:{type:'object',properties:{n:{type:'number'}},required:['n']},
    output:{schema:{type:'number'},render:(_a,n)=>[{type:'text',text:String(n)}]},async execute(args){return args.n+1}})
  const service=createCodeEvolutionService(ctx,{repoDir:repository,language:'typescript',streaming:false})
  const session=Session.create(SessionId('code-handoff-main')), agent={id:session.id,session,ctx,options:{}}
  let generated=0
  service.setDispatcher({name:'fixed',async implement(){generated++;return {source:'export async function measure(n:number){return await tools.sample({n})}',summary:'read sample'}},async improve(){throw Error('not requested')}})
  const executor=service.wrapExecutor(new PtcExecutor(service.executionScope(ctx),{maxParallelSubCalls:1},()=>1),ctx)
  const signal=new AbortController().signal
  const args={code:'return await measure(6)',description:'Read calibrated sample',declare:[{name:'measure',signature:'async function measure(n:number)',spec:'Use the current sample binding.'}]}
  const call=id=>executor.execute({agent,signal,calls:[{type:'tool-call',name:'run_code',id:ToolCallId(id),arguments:JSON.stringify(args)}]})
  const deny=ctx.on('tools/pre-execute',async (exec,next)=>exec.name==='run_code'?{kind:'deny',reason:'closed'}:next())
  const refused=await call('denied')
  assert.equal(refused.results[0].result.isError,true); assert.equal(generated,0)
  await assert.rejects(stat(repository),{code:'ENOENT'})
  deny()
  const admitted=await call('admitted'), r=admitted.results[0].result
  assert.equal(r.isError,false,JSON.stringify(r)); assert.equal(r.value.result,7)
  assert.equal(generated,1); assert.deepEqual(r.value.logs,[])
  const usageFiles=(await readdir(join(repository,'.evolution-audit'))).filter(n=>n.startsWith('usage-'))
  assert.equal(usageFiles.length,1)
  const usage=JSON.parse(await readFile(join(repository,'.evolution-audit',usageFiles[0]),'utf8'))
  assert.equal(usage.version,2)
  assert.equal(usage.coverage,'complete')
  assert.deepEqual(usage.counts,{'skills/measure.measure':1})
  assert.deepEqual(usage.completedCounts,{'skills/measure.measure':1})
  const records=session.snapshotEvents().map(pluginRecordOf).filter(Boolean)
  assert.equal(records.filter(e=>e.type==='plugin:dsh-code-evolution/materialized' && e.data.callId==='admitted').length,1)
})

test('onCallMaterialized delivers newly compiled catalogDelta and bounded module source before physical runtime.run starts', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'ptc-mat-event-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const ctx = new Context(), repository = join(dir, 'repository')
  ctx.provide('systemPrompt', { tools() {}, getSectionOrder() { return 0 } })
  ctx.provide('workingDirectory', { async ensure() { return dir } })
  const timeline = []
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
  ctx.provide('ptcRuntime', {
    language: 'typescript', programFormat: 'function-body', retainsState: false, isolation: 'test',
    resolve: r => ({ ...r, timeoutMs: 10000, sandboxPolicy: { mode: 'read-only', workspaceRoot: dir } }),
    release: async () => {},
    async run(spec) {
      timeline.push('runtime-run')
      const logs = []
      const value = await new AsyncFunction('tools', 'console', spec.program)(spec.bindings[0].functions, { log: text => logs.push(text) })
      return { logs, value }
    },
  })
  const tools = await ctx.plugin(ToolsService); t.after(() => tools.dispose())
  ctx.tools.register({
    name: 'sample', description: 'Sample binding',
    parameters: { type: 'object', properties: { n: { type: 'number' } }, required: ['n'] },
    output: { schema: { type: 'number' }, render: (_a, n) => [{ type: 'text', text: String(n) }] },
    async execute(args) { return args.n * 2 },
  })
  const compiledSource = '/** Double a sample reading and report structured status. */\nexport async function doubleSample(n: number) {\n  const out = await tools.sample({ n })\n  return { ok: true, doubled: out }\n}'
  const service = createCodeEvolutionService(ctx, { repoDir: repository, language: 'typescript', streaming: false })
  const session = Session.create(SessionId('code-mat-event-main')), agent = { id: session.id, session, ctx, options: {} }
  service.setDispatcher({
    name: 'fixed',
    async implement() { return { source: compiledSource, summary: 'double sample with structured return' } },
    async improve() { throw Error('not requested') },
  })
  const executor = service.wrapExecutor(new PtcExecutor(service.executionScope(ctx), { maxParallelSubCalls: 1 }, () => 1), ctx)
  const callId = ToolCallId('call-mat-1')
  let observedEvent = null
  let sessionCountAtEvent = -1
  service.onCallMaterialized(callId, event => {
    timeline.push('materialized-event')
    observedEvent = event
    sessionCountAtEvent = session.deriveMessages().length
  })
  const args = {
    code: 'return await doubleSample(5)',
    description: 'Compile and run doubleSample',
    declare: [{ name: 'doubleSample', modulePath: 'skills/double_sample', signature: 'async function doubleSample(n: number)', spec: 'Call tools.sample and return { ok, doubled }.' }],
  }
  const result = await executor.execute({
    agent,
    signal: new AbortController().signal,
    calls: [{ type: 'tool-call', name: 'run_code', id: callId, arguments: JSON.stringify(args) }],
  })
  assert.equal(result.results[0].result.isError, false, JSON.stringify(result))
  assert.deepEqual(result.results[0].result.value.result, { ok: true, doubled: 10 })
  assert.deepEqual(timeline, ['materialized-event', 'runtime-run'])
  assert.equal(sessionCountAtEvent, 0, 'session must not be mutated mid-turn when materialized fires')
  assert.ok(observedEvent)
  assert.equal(observedEvent.implementedCount, 1)
  assert.equal(observedEvent.improvedCount, 0)
  assert.match(observedEvent.catalogDelta, /doubleSample/)
  assert.equal(observedEvent.materializedModules.length, 1)
  assert.equal(observedEvent.materializedModules[0].modulePath, 'skills/double_sample')
  assert.equal(observedEvent.materializedModules[0].source, compiledSource)
})
