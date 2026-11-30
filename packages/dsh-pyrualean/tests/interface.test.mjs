import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { test } from 'node:test'
import { robotTool, injectedSdkText } from '../lib/interface.js'
import { pythonPrelude, typescriptPrelude } from '../lib/prelude.js'
import { assertSurface, digestManifest, EpisodeGate, feedbackText, normalizeException, surfaceNames, validateReady } from '../lib/protocol.js'
import { feedbackStyle } from '../lib/variants.js'
import { ready as baseReady } from './fixtures.mjs'

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
const TOOLS = [
  { name: 'done', kind: 'property', positional: [], signature: 'done', description: 'Sticky success.', input_schema: { type: 'object', properties: {}, additionalProperties: false } },
  { name: 'finish', kind: 'finish', positional: ['status', 'summary'], signature: 'finish(status, summary)', description: 'End.',
    input_schema: { type: 'object', properties: { status: { type: 'string', enum: ['success', 'failure', 'stuck'] }, summary: { type: 'string' } }, required: ['status', 'summary'], additionalProperties: false } },
  { name: 'move_to', kind: 'method', positional: ['xyz', 'gripper'], signature: "move_to(xyz, gripper='hold', *, tol=0.012)", description: 'Servo.',
    input_schema: { type: 'object', properties: { xyz: { type: 'array', items: { type: 'number' } }, gripper: { oneOf: [{ type: 'number' }, { type: 'string' }] }, tol: { type: 'number' } }, required: ['xyz'], additionalProperties: false } },
]

function interfaceReady(name = 'registered', dataMode = 'json') {
  const value = baseReady('ptc')
  value.surface_manifest.interface = { name, data_mode: dataMode, tools: TOOLS }
  value.surface_digest = digestManifest(value.surface_manifest)
  return validateReady(value)
}

test('injected robo maps positional and options arguments onto named tool calls', async () => {
  const calls = [], logs = []
  const tools = Object.fromEntries(TOOLS.map(tool => [tool.name, async args => { calls.push([tool.name, args]); return { ok: tool.name } }]))
  const run = body => new AsyncFunction('tools', 'console', `${typescriptPrelude(TOOLS, true)}\n${body}`)(tools, { log: text => logs.push(text) })
  try {
    assert.deepEqual(await run('print(await robo.move_to([1, 2, 3], -1, {tol: 0.01}), "x"); return await robo.done'), { ok: 'done' })
    await run('await robo.move_to([1, 2, 3], {gripper: 1}); await robo.finish("success", "ok")')
    assert.deepEqual(calls, [
      ['move_to', { xyz: [1, 2, 3], gripper: -1, tol: 0.01 }], ['done', {}],
      ['move_to', { xyz: [1, 2, 3], gripper: 1 }], ['finish', { status: 'success', summary: 'ok' }],
    ])
    assert.deepEqual(logs, ['{"ok":"move_to"} x'])
    await assert.rejects(run('await robo.move_to([1], 1, 2)'), /^TypeError: move_to\(\): too many positional arguments; signature: move_to\(xyz/)
    await assert.rejects(run('await robo.move_to([1], {xyz: [2]})'), /multiple values for argument 'xyz'/)
    assert.equal(calls.length, 4)
    // The registered prelude defines only print; robo is absent there.
    assert.equal(typescriptPrelude(TOOLS, false).includes('robo'), false)
    assert.ok(!typescriptPrelude(TOOLS, true).includes('\n'))
  } finally { delete globalThis.robo; delete globalThis.print; delete globalThis.__pyrualeanLog }
})

test('injected SDK section declares robo signatures instead of the tools namespace', () => {
  const text = injectedSdkText(TOOLS)
  assert.match(text, /move_to\(xyz: number\[\], gripper\?: number \| string, options\?: \{\n\s+tol\?: number;\n\s+\}\)/)
  assert.match(text, /readonly done: Promise<JsonValue>;/)
  assert.match(text, /finish\(status: "success" \| "failure" \| "stuck", summary: string\): Promise<JsonValue>;/)
  assert.doesNotMatch(text, /declare const tools/)
})

test('Python preludes convert numpy at the boundary and keep print semantics per data mode', () => {
  const script = `
import asyncio, json, numpy as np
calls = []
class Raw:
    def __getattr__(self, name):
        async def call(args):
            calls.append([name, args])
            return {"image": {"__ndarray__": "AQIDBA==", "dtype": "|u1", "shape": [2, 2]}, "pose": [1.5, 2]}
        return call
async def main(prelude):
    g = {"tools": Raw(), "__builtins__": __builtins__}
    exec(prelude, g)
    value = await g["tools"].image({"step": np.int64(3), "image": np.zeros((1, 2), dtype=np.uint8)})
    g.get("print", print)({"a": None}, "raw")
    return value
import sys
mode = sys.argv[1]
value = asyncio.run(main(sys.argv[2]))
image = value["image"]
print(json.dumps({"calls": calls, "type": type(image).__name__, "shape": list(np.shape(image)),
                  "writable": bool(getattr(image, "flags", None) and image.flags.writeable), "pose": value["pose"]}))
`
  for (const mode of ['json', 'ndarray']) {
    const out = execFileSync('python3', ['-c', script, mode, pythonPrelude(mode)], { encoding: 'utf8' }).trim().split('\n')
    const result = JSON.parse(out.at(-1))
    assert.equal(result.calls[0][0], 'image')
    assert.equal(result.calls[0][1].step, 3)
    if (mode === 'ndarray') {
      assert.deepEqual(result.calls[0][1].image, { __ndarray__: 'AAA=', dtype: '|u1', shape: [1, 2] })
      assert.equal(result.type, 'ndarray')
      assert.deepEqual(result.shape, [2, 2])
      assert.equal(result.writable, true)
      assert.equal(out[0], "{'a': None} raw")
    } else {
      assert.deepEqual(result.calls[0][1].image, [[0, 0]])
      assert.equal(result.type, 'dict')
      assert.equal(out[0], '{"a":null} raw')
    }
    assert.deepEqual(result.pose, [1.5, 2])
  }
  assert.ok(!pythonPrelude('ndarray').includes('\n'))
})

test('exception normalization keeps model frames, drops host paths and subtracts the prelude line', () => {
  const root = 'file:///pfs/node-deployments/sdk/node_modules/@deepseek-ai/dsh-ptc-runtime-node/lib/process.js'
  const ts = `ToolCallError: ValueError: a move of 0.536 m exceeds 0.3 m
    at bindingFailure (${root}:1068:22)
    at Object.value [as move_to] (${root}:1096:12)
    at process.processTicksAndRejections (node:internal/process/task_queues:103:5)
    at async c (eval at evaluate (${root}:1136:4), <anonymous>:5:66)
    at async ptc-repl:2:175 {`
  assert.equal(normalizeException(ts, 'typescript', 1), `ToolCallError: ValueError: a move of 0.536 m exceeds 0.3 m
    at async c (<anonymous>:1:66)
    at async ptc-repl:1:175 {`)
  const py = 'Traceback (most recent call last):\n  File "<model>", line 6, in __dsh_main__\n  File "<model>", line 2, in call\nToolCallError: TypeError: x'
  assert.equal(normalizeException(py, 'python', 1), 'Traceback (most recent call last):\n  File "<model>", line 5, in __dsh_main__\n  File "<model>", line 1, in call\nToolCallError: TypeError: x')
  const feedback = JSON.parse(feedbackText(2, { isError: true, error: { message: py } }, 1, [], [], feedbackStyle('reg-py-numpy')))
  assert.match(feedback.exception, /line 5, in __dsh_main__/)
})

test('interface surfaces use bare manifest names and reject mismatched discovery', () => {
  for (const name of ['registered', 'injected']) {
    const value = interfaceReady(name)
    assert.deepEqual(surfaceNames(value), ['done', 'finish', 'move_to'])
    const definitions = TOOLS.map(tool => ({ name: tool.name, description: tool.description, parameters: tool.input_schema }))
    assert.doesNotThrow(() => assertSurface(value, definitions))
    assert.throws(() => assertSurface(value, definitions.map(tool => ({ ...tool, name: `mcp__pyrualean__${tool.name}` }))))
    const gate = new EpisodeGate(value)
    assert.equal(gate.admitTool('move_to', true), undefined)
    assert.ok(gate.admitTool('move_to', false))
    assert.ok(gate.admitTool('mcp__pyrualean__robot_call', true))
  }
  const direct = baseReady('direct')
  direct.surface_manifest.interface = { name: 'registered', tools: ['finish', 'python'] }
  direct.surface_digest = digestManifest(direct.surface_manifest)
  assert.deepEqual(surfaceNames(validateReady(direct)), ['python', 'finish'])
  const bad = interfaceReady()
  bad.surface_manifest.interface.tools = TOOLS.filter(tool => tool.kind !== 'finish')
  bad.surface_digest = digestManifest(bad.surface_manifest)
  assert.throws(() => validateReady(bad))
})

test('registered tools forward named arguments, strip episode evidence and conclude on finish', async () => {
  const value = interfaceReady()
  const gate = new EpisodeGate(value)
  const wired = []
  const episode = { id: 'test-episode', terminal: false, reason: null }
  const replies = [
    { value: { reached: true }, episode },
    { error: "TypeError: move_to(): missing a required argument: 'xyz'", episode },
    { value: false, episode },
    { ok: true, status: 'success', summary: 'ok', episode: { ...episode, terminal: true, reason: 'finished' } },
  ]
  const wire = { call: async (name, args) => { wired.push([name, args]); return { structuredContent: replies.shift() } } }
  const tool = name => robotTool(TOOLS.find(item => item.name === name), gate, wire)
  let concluded = 0
  const exec = { signal: new AbortController().signal, concludeTurn() { concluded++ } }
  assert.deepEqual(await tool('move_to').execute({ xyz: [1, 2, 3], tol: 0.01 }, exec), { reached: true })
  await assert.rejects(tool('move_to').execute({}, exec), { message: "TypeError: move_to(): missing a required argument: 'xyz'" })
  assert.equal(await tool('done').execute({}, exec), false)
  await assert.rejects(tool('done').execute({ x: 1 }, exec), /takes no arguments/)
  await assert.rejects(tool('move_to').execute([1, 2, 3], exec), /pass named parameters as one object/)
  assert.deepEqual(await tool('finish').execute({ status: 'success', summary: 'ok' }, exec), { ok: true, status: 'success', summary: 'ok' })
  assert.deepEqual(wired, [
    ['robot_call', { method: 'move_to', args: [], kwargs: { xyz: [1, 2, 3], tol: 0.01 } }],
    ['robot_call', { method: 'move_to', args: [], kwargs: {} }],
    ['robot_get', { property: 'done' }],
    ['finish', { status: 'success', summary: 'ok' }],
  ])
  assert.equal(concluded, 1)
  assert.deepEqual(gate.finish, { status: 'success', summary: 'ok' })
  assert.deepEqual(gate.snapshot().counts.robot_calls, 3)
  assert.equal(gate.stopReason, 'finished')
})

test('registered tool treats a missing structured result as a transport failure', async () => {
  const gate = new EpisodeGate(interfaceReady())
  const wire = { call: async () => ({ content: [] }) }
  await assert.rejects(robotTool(TOOLS[2], gate, wire).execute({ xyz: [1] }, { signal: new AbortController().signal }), /no structured result/)
  assert.equal(gate.stopReason, 'robot_transport_error')
})

test('registered method tool physically interrupts active motion and waits for backend halt before throwing abort reason', async () => {
  const value = interfaceReady()
  const gate = new EpisodeGate(value)
  const episode = { id: 'test-episode', terminal: false, reason: null }
  const timeline = []
  let resolveWire
  const wire = {
    call: async (_name, args, signal) => {
      assert.equal(signal.aborted, false)
      timeline.push(`wire-start:${args.kwargs.xyz[0]}`)
      if (args.kwargs.xyz[0] === 1) {
        return await new Promise(resolve => { resolveWire = resolve })
      }
      return { structuredContent: { value: { reached: true }, episode } }
    },
  }
  const interruptActive = async () => {
    timeline.push('interrupt-called')
    await new Promise(resolve => setTimeout(resolve, 25))
    timeline.push('backend-halted')
    resolveWire({ structuredContent: { error: 'EpisodeFinished: cancelled', episode } })
    return { ok: true, episode_id: 'test-episode', interrupted: true }
  }
  const tool = robotTool(TOOLS[2], gate, wire, interruptActive)
  const controller = new AbortController()
  const stopError = Object.assign(new Error('Stopped by System 1 monitor at step 1 (move_to): fault_category=grasp_or_object_lost'), { name: 'System1StopError' })
  const pending = tool.execute({ xyz: [1, 2, 3] }, { signal: controller.signal, token: Symbol('t1') })
  await new Promise(resolve => setTimeout(resolve, 10))
  controller.abort(stopError)
  await assert.rejects(pending, err => err instanceof Error
    && err.name === 'System1StopError'
    && err.message === `System1StopError: ${stopError.message}`
    && err.cause === stopError)
  timeline.push('tool-rejected')
  assert.deepEqual(timeline, ['wire-start:1', 'interrupt-called', 'backend-halted', 'tool-rejected'])
  assert.equal(gate.stopReason, null)
  assert.equal(gate.embodied.terminal, false)
  // Episode stays open; next motion executes cleanly.
  assert.deepEqual(await tool.execute({ xyz: [2, 3, 4] }, { signal: new AbortController().signal, token: Symbol('t2') }), { reached: true })
})
