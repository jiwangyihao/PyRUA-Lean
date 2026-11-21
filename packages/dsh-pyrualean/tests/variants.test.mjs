import assert from 'node:assert/strict'
import { test } from 'node:test'
import { readFile, mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { NodePtcRuntime } from '@deepseek-ai/dsh-ptc-runtime-node'
import { ADAPTER_PRELUDE, AdapterPtcRuntime, INTERFACE_VARIANTS, PTC_VARIANTS, PYTHON_LIMITS, deploymentRoot, feedbackStyle, pythonExecutable, sdkVariant, verifyPtcRuntime } from '../lib/variants.js'
import { feedbackText } from '../lib/protocol.js'

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor

function nodeRuntime(variant = 'per-call') {
  const runtime = Object.create(variant === 'adapter' ? AdapterPtcRuntime.prototype : NodePtcRuntime.prototype)
  Object.defineProperties(runtime, {
    language: { value: 'typescript', configurable: true },
    retainsState: { value: variant === 'persist', configurable: true },
    programFormat: { value: variant === 'persist' ? 'repl' : 'function-body', configurable: true },
  })
  return runtime
}

test('selection is legacy-compatible; direct mode accepts only native', () => {
  assert.equal(sdkVariant('ptc', {}), 'per-call')
  assert.equal(sdkVariant('direct', {}), null)
  assert.equal(sdkVariant('direct', { PYRUALEAN_DSH_PTC_VARIANT: 'native' }), 'native')
  assert.throws(() => sdkVariant('ptc', { PYRUALEAN_DSH_PTC_VARIANT: 'native' }))
  for (const variant of PTC_VARIANTS) {
    assert.equal(sdkVariant('ptc', { PYRUALEAN_DSH_PTC_VARIANT: variant }), variant)
    assert.throws(() => sdkVariant('direct', { PYRUALEAN_DSH_PTC_VARIANT: variant }))
  }
  for (const variant of ['', 'python', 'vm-script', ' per-call']) assert.throws(() => sdkVariant('ptc', { PYRUALEAN_DSH_PTC_VARIANT: variant }))
})

test('overlay enables exactly one provider and disables all on invalid variant/mode', async () => {
  const overlay = await readFile(new URL('../cordis.patch.yml', import.meta.url), 'utf8')
  const providers = new Map()
  let id
  for (const line of overlay.split('\n')) {
    const match = line.match(/^\s*- id: (.+)$/)
    if (match) id = match[1]
    else if (id?.startsWith('ptc-runtime') && line.trim().startsWith('disabled: !!js ')) providers.set(id, line.trim().slice('disabled: !!js '.length))
  }
  for (const variant of [undefined, ...PTC_VARIANTS, 'invalid', '']) {
    for (const mode of ['ptc', 'direct', undefined]) {
      const env = { PYRUALEAN_DSH_MODE: mode, PYRUALEAN_DSH_PTC_VARIANT: variant }
      const enabled = [...providers].filter(([, expression]) => !new Function('process', `return (${expression})`)({ env })).map(([id]) => id)
      const valid = mode === 'ptc' && (variant === undefined || PTC_VARIANTS.includes(variant))
      assert.equal(enabled.length, valid ? 1 : 0)
      const python = variant?.startsWith('python-') || Object.hasOwn(INTERFACE_VARIANTS, variant ?? '') && INTERFACE_VARIANTS[variant].language === 'python'
      if (valid) assert.equal(enabled[0], python ? 'ptc-runtime-python' : variant === 'adapter' ? 'ptc-runtime-adapter'
        : Object.hasOwn(INTERFACE_VARIANTS, variant ?? '') ? 'ptc-runtime-interface' : 'ptc-runtime')
    }
  }
})

test('startup guard binds actual Node identity, retention, syntax, adapter and report', () => {
  for (const variant of ['per-call', 'persist', 'adapter']) {
    const runtime = nodeRuntime(variant)
    const report = verifyPtcRuntime(runtime, variant)
    assert.equal(report.variant, variant)
    assert.equal(report.package_version, '0.2.2-rc.1')
    assert.equal(report.retains_state, variant === 'persist')
    assert.equal(report.execution_mode, variant === 'persist' ? 'persistent-in-memory' : 'per-call')
    assert.equal(report.adapter_revision, variant === 'adapter' ? 'robot-adapter-v2' : null)
    assert.equal(report.python, null)
    for (const other of PTC_VARIANTS.filter(value => value !== variant)) assert.throws(() => verifyPtcRuntime(runtime, other))
    for (const [key, value] of [['language', 'python'], ['retainsState', !runtime.retainsState], ['programFormat', 'script']]) {
      const bad = nodeRuntime(variant)
      Object.defineProperty(bad, key, { value })
      assert.throws(() => verifyPtcRuntime(bad, variant))
    }
  }
  assert.throws(() => verifyPtcRuntime({ language: 'typescript', retainsState: false, programFormat: 'function-body' }, 'per-call'))
})

test('Python paths come only from manifested plugin ancestry and limits are fixed', async () => {
  const root = await mkdtemp(join(tmpdir(), 'pyrualean-variant-'))
  try {
    const file = join(root, 'node_modules', 'plugin', 'variants.js')
    await mkdir(join(root, 'node_modules', 'plugin'), { recursive: true })
    await writeFile(file, '')
    assert.throws(() => deploymentRoot(pathToFileURL(file).href))
    await writeFile(join(root, 'manifest.json'), JSON.stringify({ schema: 'native-atomic-deployment-v1', files: [{ path: 'node_modules/plugin/variants.js', type: 'file' }] }))
    assert.equal(deploymentRoot(pathToFileURL(file).href), root)
    assert.equal(pythonExecutable('python-stdlib', root), join(root, 'python/stdlib/bin/python3'))
    assert.equal(pythonExecutable('python-libs', root), join(root, 'python/libs/bin/python3'))
    assert.equal(pythonExecutable('reg-py-json', root), join(root, 'python/libs/bin/python3'))
    assert.equal(pythonExecutable('reg-py-numpy', root), join(root, 'python/libs/bin/python3'))
    for (const variant of ['per-call', 'reg-ts', 'inj-ts', 'reg-ts-persist']) assert.throws(() => pythonExecutable(variant, root))
  } finally { await rm(root, { recursive: true, force: true }) }
  assert.deepEqual(PYTHON_LIMITS, { maxWallMs: 600000, cpuSeconds: 3600, addressSpaceMb: 16384, maxLogBytes: 16777216, maxValueBytes: 16777216, graceMs: 3000 })
  assert.ok(Object.isFrozen(PYTHON_LIMITS))
})

test('adapter calls original guarded bindings and does not mutate canonical results', async () => {
  const episode = { id: 'episode', terminal: false, reason: null }
  const callResult = { content: [{ type: 'text', text: 'canonical' }], structuredContent: { value: { pose: [1, 2, 3] }, episode } }
  const finishResult = { structuredContent: { ok: true, status: 'success', summary: 'done', episode: { ...episode, terminal: true, reason: 'finished' } } }
  const calls = [], logs = []
  const tools = {
    mcp__pyrualean__robot_call: async args => { calls.push(['call', args]); return callResult },
    mcp__pyrualean__robot_get: async args => { calls.push(['get', args]); return callResult },
    mcp__pyrualean__finish: async args => { calls.push(['finish', args]); return finishResult },
  }
  const console = { log: text => logs.push(text) }
  const program = ADAPTER_PRELUDE + '\nprint(await robot.call("state")); console.info(await robot.get("done")); console.warn("x", [1,2]); console.error({a:1}); console.debug(true); return await robot.finish("success", "done");'
  assert.deepEqual(await new AsyncFunction('tools', 'console', program)(tools, console), { ok: true, status: 'success', summary: 'done' })
  assert.deepEqual(calls, [['call', { method: 'state', args: [], kwargs: {} }], ['get', { property: 'done' }], ['finish', { status: 'success', summary: 'done' }]])
  assert.deepEqual(logs, ['{"pose":[1,2,3]}', '{"pose":[1,2,3]}', 'x [1,2]', '{"a":1}', 'true'])
  assert.equal(callResult.structuredContent.episode, episode)
  assert.equal(finishResult.structuredContent.episode.reason, 'finished')
  const failure = Object.assign(new Error('guard denied'), { name: 'ToolCallError', toolName: 'mcp__pyrualean__robot_call' })
  tools.mcp__pyrualean__robot_call = async () => { throw failure }
  await assert.rejects(new AsyncFunction('tools', 'console', ADAPTER_PRELUDE + '\nreturn await robot.call("state");')(tools, { log() {} }), error => error === failure)
})

test('adapter rejects invalid arguments inside the program before any binding call', async () => {
  const calls = []
  const tools = Object.fromEntries(['robot_call', 'robot_get', 'finish'].map(name => [
    `mcp__pyrualean__${name}`, async args => { calls.push({ name, args }); return { structuredContent: { value: true } } },
  ]))
  for (const expression of [
    `robot.call('move_delta', [[0.17, 0, -0.10]], -1)`,
    `robot.call()`, `robot.call(null)`, `robot.call(1)`, `robot.call('')`, `robot.call('   ')`,
    `robot.call('state', null)`, `robot.call('state', {})`, `robot.call('state', 'x')`,
    `robot.call('state', [], null)`, `robot.call('state', [], [])`, `robot.call('state', [], 'x')`,
    `robot.call('state', [], new Date())`, `robot.call('state', [], new (class Options {})())`,
    `robot.get()`, `robot.get(null)`, `robot.get(1)`, `robot.get('')`, `robot.get('  ')`,
    `robot.finish()`, `robot.finish('success')`, `robot.finish(1, 'done')`, `robot.finish('success', null)`,
  ]) {
    const run = new AsyncFunction('tools', 'console', ADAPTER_PRELUDE + `\nreturn await ${expression};`)
    await assert.rejects(run(tools, { log() {} }), error => {
      assert.equal(error.constructor, TypeError)
      assert.match(error.message, /^robot\.(call|get|finish)\(/)
      if (expression.includes('move_delta')) assert.match(error.message, /inside args.*\[\[dx, dy, dz\], -1\]/)
      return true
    })
    assert.equal(calls.length, 0, expression)
  }
  const recover = new AsyncFunction('tools', 'console', ADAPTER_PRELUDE + `
try { await robot.call('move_delta', [[0.17, 0, -0.10]], -1); } catch (error) {
  if (!(error instanceof TypeError)) throw error;
}
await robot.call('move_delta', [[0.17, 0, -0.10], -1]);
await robot.call('state', undefined, Object.create(null));
await robot.get('done');
`)
  await recover(tools, { log() {} })
  assert.deepEqual(calls.map(call => call.name), ['robot_call', 'robot_call', 'robot_get'])
  assert.deepEqual(calls[0].args, { method: 'move_delta', args: [[0.17, 0, -0.10], -1], kwargs: {} })
})

test('adapter strips only exact advisory in feedback; control and raw logs are unchanged', () => {
  const advisory = 'landlock-run: partial enforcement (older Landlock ABI)'
  const result = { isError: false, value: { logs: [advisory + '\nkept', 'prefix ' + advisory, 'landlock-run: denied'], result: { x: 1 } } }
  const original = structuredClone(result)
  const legacy = feedbackText(1, result, 0.25)
  assert.equal(legacy, JSON.stringify({ cell: 1, stdout: result.value.logs.join('\n'), value: '{"x":1}', elapsed_s: 0.25 }, null, 2))
  const compact = feedbackText(1, result, 0.25, [], [], feedbackStyle('adapter'))
  assert.equal(compact, JSON.stringify({ cell: 1, stdout: 'kept\nprefix ' + advisory + '\nlandlock-run: denied', value: '{"x":1}', elapsed_s: 0.25 }))
  assert.deepEqual(result, original)
  assert.equal(JSON.parse(feedbackText(1, { isError: false, value: { logs: [advisory, 'kept'] } }, 0, [], [], feedbackStyle('adapter'))).stdout, 'kept')
  const failed = { isError: true, error: { message: 'boom\nCaptured output:\n' + advisory + '\nactual failure\nFile sandbox: workspace-write' } }
  assert.deepEqual(JSON.parse(feedbackText(1, failed, 0, [], [], feedbackStyle('adapter'))), { cell: 1, stdout: 'actual failure', exception: 'boom', elapsed_s: 0 })
})
