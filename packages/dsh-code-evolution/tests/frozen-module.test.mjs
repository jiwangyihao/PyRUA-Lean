import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtemp, rm, symlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { LayeredCodeStore } from '../lib/store.js'
import { assembleExecutableCode } from '../lib/assembly.js'
import { requirePrivateRepo } from '../lib/isolation.js'
import { unfinishedTurnContext } from '../lib/fork-context.js'

for (const language of ['typescript','python']) test(`${language}: frozen modules execute without host files, with aliases and local primitive bindings`,async t=>{
  const dir=await mkdtemp(join(tmpdir(),'evolution-freeze-'));t.after(()=>rm(dir,{recursive:true,force:true}))
  const store=new LayeredCodeStore(join(dir,'code'),language)
  const source=language==='typescript'?'export async function run(x:number){return await tools.step({x})}':'async def run(x):\n    return await tools.step(x)\n'
  await store.writeModule({modulePath:'skills/count',source,expectedDigest:null,operation:'implement',reason:'test'})
  const code=language==='typescript'?"import {run as invoke} from 'skills/count';\nreturn await invoke(2)":"from skills.count import run as invoke\nreturn await invoke(2)"
  const assembled=assembleExecutableCode(store,await store.topologicalModules(),code,{globalName:'tools'})
  await rm(store.rootDir,{recursive:true});assert.ok(!assembled.includes(store.rootDir))
  if(language==='typescript'){
    const run=new (Object.getPrototypeOf(async function(){}).constructor)('tools',assembled)
    assert.equal(await run({step:async ({x})=>x+5}),7)
  } else {
    const child=`import asyncio\nclass Tools:\n    async def step(self,x): return x+5\nasync def main(tools):\n${assembled.split('\n').map(line=>'    '+line).join('\n')}\nprint(asyncio.run(main(Tools())))`
    assert.equal(execFileSync('python3',['-I','-B','-c',child],{encoding:'utf8'}).trim(),'7')
  }
})

test('physical sandbox roots cannot overlap an absent or aliased code repository',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'evo-roots-'));t.after(()=>rm(dir,{recursive:true,force:true}))
  const alias=join(dir,'alias');await symlink(dir,alias)
  const repo=join(alias,'new','repo')
  await assert.rejects(requirePrivateRepo(repo,{mode:'workspace-write',workspaceRoot:join(dir,'new')}),/disjoint/)
  await assert.rejects(requirePrivateRepo(repo,{mode:'workspace-write',workspaceRoot:'/elsewhere',additionalWritableRoots:[dir]}),/disjoint/)
  await assert.rejects(requirePrivateRepo(repo,{mode:'danger-full-access',workspaceRoot:dir}),/confined/)
  await requirePrivateRepo(repo,{mode:'workspace-write',workspaceRoot:join(dir,'workspace')})
})

test('only visible committed evidence after the fork boundary supplements the current assignment',()=>{
  const image={type:'image',attachment:{attachmentId:'rgb',mediaType:'image/png'}}
  const session={snapshotEvents:()=>[
    {type:'user/message',msg:{role:'user',content:[{type:'text',text:'previous-turn'}]}},{type:'turn/end'},
    {type:'user/message',msg:{role:'user',content:[{type:'text',text:'current-task'},image]}},
    {type:'assistant/message',msg:{role:'assistant',content:[{type:'reasoning',text:'private-reasoning'}, {type:'text',text:'visible'}, {type:'tool-call',name:'run_code',id:'unanswered',arguments:'unused'}]}},
  ],deriveEventMessage:e=>e.msg}
  const [context,ref]=unfinishedTurnContext(session)
  assert.match(context.text,/current-task/);assert.match(context.text,/visible/)
  assert.doesNotMatch(context.text,/previous-turn|private-reasoning|unanswered/)
  assert.deepEqual(ref,image)
})

for (const language of ['typescript','python']) test(`${language}: one usage record counts actual nested entries`,async t=>{
  const dir=await mkdtemp(join(tmpdir(),'evo-counts-'));t.after(()=>rm(dir,{recursive:true,force:true}))
  const store=new LayeredCodeStore(dir,language)
  const source=language==='typescript'
    ? 'export const inc=(n:number)=>n+1; export function twice(n:number){return inc(inc(n))}'
    : 'async def inc(n):\n    return n+1\nasync def twice(n):\n    unused=inc(n)\n    unused.close()\n    return await inc(await inc(n))\n'
  await store.writeModule({modulePath:'skills/calc',source,expectedDigest:null,operation:'implement',reason:'test'})
  const assembled=assembleExecutableCode(store,await store.topologicalModules(),'return await twice(2)',null,'fixture')
  const logs=[]
  if(language==='typescript'){
    const fn=new (Object.getPrototypeOf(async function(){}).constructor)('console',assembled)
    assert.equal(await fn({log:s=>logs.push(s)}),4)
  } else {
    const program=`import asyncio\nasync def main():\n${assembled.split('\n').map(l=>'    '+l).join('\n')}\nassert asyncio.run(main())==4`
    logs.push(...execFileSync('python3',['-I','-B','-c',program],{encoding:'utf8'}).trimEnd().split('\n'))
  }
  assert.equal(logs.length,1);assert.match(logs[0],/^__code_evolution_usage_fixture:/)
  assert.deepEqual(JSON.parse(logs[0].slice('__code_evolution_usage_fixture:'.length)),{version:2,coverage:'complete',counts:{'skills/calc.twice':[1,1],'skills/calc.inc':[2,2]}})
})

for (const language of ['typescript', 'python']) test(`${language}: local names and property reads do not load ambiguous repository modules`, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'evo-scope-')); t.after(() => rm(dir, { recursive: true, force: true }))
  const store = new LayeredCodeStore(dir, language)
  for (const path of ['skills/one', 'skills/two']) await store.writeModule({ modulePath: path, expectedDigest: null, operation: 'implement', reason: 'test',
    source: language === 'typescript' ? 'export function value() {return -1}' : 'def value():\n    return -1\n' })
  const body = language === 'typescript'
    ? 'const value = () => 7; const read = () => ({value}).value(); return read()'
    : 'def value(): return 7\ndef read(): return value()\nreturn {"value": read()}["value"]'
  const assembled = assembleExecutableCode(store, await store.topologicalModules(), body, null, 'scope')
  assert.equal(assembled, body, 'no unrelated module source or usage meter is loaded')
  if (language === 'typescript') assert.equal(await new (Object.getPrototypeOf(async function() {}).constructor)(assembled)(), 7)
  else {
    const program = `import asyncio\nasync def main():\n${assembled.split('\n').map(l => '    '+l).join('\n')}\nprint(asyncio.run(main()))`
    assert.equal(execFileSync('python3', ['-I', '-B', '-c', program], { encoding: 'utf8' }).trim(), '7')
  }
})
