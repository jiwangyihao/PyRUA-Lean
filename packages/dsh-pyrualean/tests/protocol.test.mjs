import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { chmod, mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { assertSurface, canonicalJson, containsPhysicalAction, digestManifest, dispatchLogContent, EpisodeGate, feedbackText, initialContent, readReady, robotResponse, successfulFinish, trimFeedback, validateReady } from '../lib/protocol.js'
import { ready, png, response, finished } from './fixtures.mjs'
import { admissionHost } from '../lib/index.js'

test('ready v2 accepts exactly the two mode surfaces', () => {
  for (const mode of ['ptc', 'direct']) {
    const value = ready(mode)
    assert.equal(validateReady(value), value)
    const definitions = value.surface_manifest.tools.map(tool => ({ name: `mcp__pyrualean__${tool.name}`, description: tool.description, parameters: tool.input_schema }))
    assert.doesNotThrow(() => assertSurface(value, definitions))
    assert.throws(() => assertSurface(value, [...definitions, { name: 'run_code' }]))
    assert.throws(() => assertSurface(value, definitions.slice(1)))
    assert.throws(() => assertSurface(value, definitions.map((tool, n) => n ? tool : { ...tool, description: 'changed' })))
    assert.throws(() => assertSurface(value, definitions.map((tool, n) => n ? tool : { ...tool, parameters: {} })))
    for (const mutate of [
      manifest => { manifest.mode = mode === 'ptc' ? 'direct' : 'ptc' },
      manifest => { manifest.tools[0].name = 'shell' },
      manifest => { manifest.tools[0] = manifest.tools[1] },
      manifest => { manifest.tools.push(manifest.tools[0]) },
      manifest => { manifest.tools[0].input_schema = [] },
    ]) {
      const wrong = structuredClone(value)
      mutate(wrong.surface_manifest)
      wrong.surface_digest = digestManifest(wrong.surface_manifest)
      assert.throws(() => validateReady(wrong))
    }
  }
})

test('ready rejects unsafe endpoints, control modes, paths, budgets, deadlines and digest drift', () => {
  for (const override of [
    { schema: 'pyrualean-robot-service-v1' }, { mode: 'pyrua' }, { deadline_ms: 0 },
    { absolute_deadline_ms: 1 }, { max_turns: 101 }, { max_executions: 0 },
    { capability_env: 'PATH' }, { host_control_token_env: null }, { host_control_socket: null },
    { host_control_socket: '@other' }, { surface_digest: '0'.repeat(64) },
    { workspace: 'relative' }, { workspace: '/' }, { out_dir: 'relative' },
    { out_dir: '/tmp/episode-workspace/controls' }, { out_dir: '/tmp/episode-workspace' },
    { mcp_url: 'http://example.com:1234/mcp' }, { mcp_url: 'http://localhost:1234/mcp' },
    { mcp_url: 'http://secret@127.0.0.1:1234/mcp' }, { mcp_url: 'http://127.0.0.1/mcp' },
    { policy_clock_url: 'https://127.0.0.1:1234/v1/policy-clock' },
    { policy_clock_url: 'http://127.0.0.1:1234/v1/policy-clock?secret=x' },
    { policy_clock_url: 'http://127.0.0.1:1234/other' },
  ]) assert.throws(() => validateReady({ ...ready(), ...override }), JSON.stringify(override))
  for (const key of ['host_control_socket', 'host_control_token_env']) {
    assert.throws(() => validateReady({ ...ready('direct'), [key]: ready()[key] }))
    const missing = ready('direct'); delete missing[key]
    assert.throws(() => validateReady(missing))
  }
})

test('ready rejects non-integer and out-of-range generation or execution budgets', () => {
  for (const key of ['max_turns', 'max_executions']) {
    for (const value of [0, -1, 101, 1.5, '40', true, null, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
      assert.throws(() => validateReady({ ...ready(), [key]: value }))
    }
  }
})

test('canonical digest follows Python scalar ordering and integer-only numeric vocabulary', () => {
  assert.equal(canonicalJson({ z: '雪', a: { q: 1, b: null } }), '{"a":{"b":null,"q":1},"z":"雪"}')
  const later = String.fromCodePoint(0x10000), earlier = String.fromCodePoint(0xe000)
  assert.equal(canonicalJson({ [later]: 1, [earlier]: 2 }), `{${JSON.stringify(earlier)}:2,${JSON.stringify(later)}:1}`)
  for (const number of [Infinity, NaN, 1.1, 1e-7, -0, 2 ** 53]) assert.throws(() => canonicalJson({ number }))
  assert.throws(() => canonicalJson({ bad: String.fromCharCode(0xd800) }))
  assert.equal(digestManifest({ z: '雪', a: 1 }), createHash('sha256').update('{"a":1,"z":"雪"}').digest('hex'))
})

test('initial PNG validation checks bytes, hash and encoding without changing prompt', () => {
  const image = { mimeType: 'image/png', data: png, sha256: createHash('sha256').update(Buffer.from(png, 'base64')).digest('hex') }
  for (const mode of ['ptc', 'direct']) {
    const value = validateReady({ ...ready(mode), images: [image] })
    assert.deepEqual(initialContent(value), [{ type: 'text', text: value.prompt }, { type: 'image', data: png, mimeType: 'image/png' }])
    for (const bad of [{ ...image, sha256: '0'.repeat(64) }, { ...image, data: png + ' ' },
      { ...image, mimeType: 'image/jpeg' }, { ...image, data: Buffer.from('not a png').toString('base64') }]) {
      assert.throws(() => validateReady({ ...value, images: [bad] }))
    }
  }
})

test('ready reader enforces physical control separation and owner-private files', async t => {
  const root = await mkdtemp(join(tmpdir(), 'dsh-ready-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const workspace = join(root, 'workspace'), out_dir = join(root, 'controls')
  await mkdir(workspace); await mkdir(out_dir)
  const value = { ...ready(), workspace, out_dir }
  const path = join(out_dir, 'ready.json')
  await writeFile(path, JSON.stringify(value), { mode: 0o600 })
  assert.deepEqual(await readReady(path), value)
  await chmod(path, 0o644)
  await assert.rejects(readReady(path), /owner-private/)
  await chmod(path, 0o600)
  const linked = join(root, 'linked.json')
  await symlink(path, linked)
  await assert.rejects(readReady(linked))
  const inside = join(workspace, 'ready.json')
  await writeFile(inside, JSON.stringify(value), { mode: 0o600 })
  await assert.rejects(readReady(inside), /outside/)
  const alias = join(root, 'alias')
  await symlink(workspace, alias)
  await writeFile(path, JSON.stringify({ ...value, out_dir: alias }))
  await assert.rejects(readReady(path), /outside/)
  await writeFile(path, JSON.stringify(value).replace(':40', ':40.0'))
  await assert.rejects(readReady(path), /integer literals/)
})

test('generation admission honors the configured budget, including one hundred calls', () => {
  for (const mode of ['ptc', 'direct']) {
    for (const limit of [1, 40, 100]) {
      const configured = validateReady({ ...ready(mode), max_turns: limit, max_executions: limit })
      const gate = new EpisodeGate(configured)
      for (let n = 0; n !== limit; n++) assert.equal(gate.admitStep(), true)
      assert.equal(gate.admitStep(), false)
      assert.equal(gate.stopReason, 'generation_limit')
      assert.deepEqual(gate.snapshot().counts, { admitted_generations: limit, executions: 0, admitted_speculative_executions: 0, run_code_calls: 0, robot_calls: 0 })
      const executionGate = new EpisodeGate(configured)
      executionGate.executions = limit - 1
      assert.equal(executionGate.canExecuteSpeculative(), true)
      executionGate.executions = limit
      assert.equal(executionGate.canExecuteSpeculative(), false)
    }
  }
})

test('tool admission differs only by the execution surface', () => {
  const ptc = new EpisodeGate(ready()), direct = new EpisodeGate(ready('direct'))
  assert.equal(ptc.admitTool('run_code', false), undefined)
  assert.ok(ptc.admitTool('run_code', true))
  for (const name of ['robot_call', 'robot_get', 'finish']) {
    assert.equal(ptc.admitTool(`mcp__pyrualean__${name}`, true), undefined)
    assert.ok(ptc.admitTool(`mcp__pyrualean__${name}`, false))
  }
  for (const name of ['python', 'finish']) {
    assert.equal(direct.admitTool(`mcp__pyrualean__${name}`, false), undefined)
    assert.ok(direct.admitTool(`mcp__pyrualean__${name}`, true))
  }
  for (const name of ['run_code', 'shell', 'mcp__pyrualean__robot_call']) assert.ok(direct.admitTool(name, false))
})

test('finish closes admission while failed finish and robot terminal do not', () => {
  for (const mode of ['ptc', 'direct']) {
    const gate = new EpisodeGate(ready(mode))
    const failed = response({ error: 'invalid status' }, mode === 'direct' ? null : undefined)
    gate.observe('mcp__pyrualean__finish', failed)
    assert.equal(gate.admitStep(), true)
    gate.observe('mcp__pyrualean__finish', finished(mode))
    assert.equal(gate.finish.status, 'success')
    assert.equal(gate.admitStep(), false)
    assert.ok(gate.admitTool('mcp__pyrualean__finish', mode === 'ptc'))
    gate.observe('run_code', { isError: true, error: { message: 'suffix failed' } })
    assert.equal(gate.stopReason, 'finished')
    assert.equal(successfulFinish(gate.ready, { ...finished(mode), isError: true }), undefined)
    assert.equal(successfulFinish(gate.ready, response({ status: 'success', summary: 'missing ok' }, null)), undefined)
  }
  for (const reason of ['backend_terminal', 'timeout', 'call_budget']) {
    const gate = new EpisodeGate(ready())
    gate.observe('mcp__pyrualean__robot_call', response({ error: 'EpisodeFinished' }, { id: 'test-episode', terminal: true, reason }))
    assert.equal(gate.embodied.reason, reason)
    assert.equal(gate.admitStep(), true)
    assert.equal(gate.admitTool('mcp__pyrualean__robot_get', true), undefined)
    gate.observe('mcp__pyrualean__finish', finished())
    assert.equal(gate.finish.status, 'success')
  }
})

test('complete structured values and error envelopes are retained', () => {
  const data = response({ value: Array.from({ length: 20000 }, (_, i) => i) })
  assert.equal(robotResponse(data), data.value.structuredContent)
  assert.equal(robotResponse(data).value.length, 20000)
  const gate = new EpisodeGate(ready())
  gate.observe('mcp__pyrualean__robot_get', { isError: true, error: { message: JSON.stringify(data.value.structuredContent) } })
  assert.equal(gate.stopReason, null)
  gate.observe('mcp__pyrualean__robot_get', response({}, { id: 'foreign', terminal: false, reason: null }))
  assert.equal(gate.stopReason, 'invalid_robot_response')
  const broken = new EpisodeGate(ready())
  broken.observe('mcp__pyrualean__robot_get', { isError: true, error: { message: 'transport failed' } })
  assert.equal(broken.stopReason, 'robot_transport_error')
})

test('head/tail feedback trims stdout, JSON value, errors and Unicode characters', () => {
  assert.equal(trimFeedback('abcdefghij', 6), 'abc\n... [4 chars omitted] ...\nhij')
  assert.equal(trimFeedback('𐀀'.repeat(5), 4), '𐀀𐀀\n... [1 chars omitted] ...\n𐀀𐀀')
  const result = { isError: false, value: { logs: ['x'.repeat(9000), 'tail'], result: 'y'.repeat(5000) } }
  const shaped = JSON.parse(feedbackText(3, result, 1.236, [{ name: 'agentview' }, { name: 'display_0' }], ['camera failed']))
  assert.equal(shaped.cell, 3); assert.equal(shaped.elapsed_s, 1.24)
  assert.equal(shaped.stdout, trimFeedback(result.value.logs.join('\n'), 8000))
  assert.equal(shaped.value, trimFeedback(JSON.stringify(result.value.result), 4000))
  assert.deepEqual(shaped.images, ['agentview', 'display_0'])
  assert.deepEqual(shaped.image_errors, ['camera failed'])
  const error = 'code run failed (exception): boom\nCaptured output:\nprinted\nFile sandbox: workspace-write; enforcement: full.'
  const failed = JSON.parse(feedbackText(4, { isError: true, error: { message: error } }, 0))
  assert.equal(failed.stdout, 'printed'); assert.equal(failed.exception, 'code run failed (exception): boom')
  assert.ok(!('value' in failed) && !('images' in failed))
  assert.match(JSON.parse(feedbackText(5, { isError: true, error: { message: 'e'.repeat(5000) } }, 0)).exception, /1000 chars omitted/)
  assert.equal(JSON.parse(feedbackText(6, { isError: false, value: { logs: [], result: null } }, 0)).value, 'null')
})

test('feedback final prefix cut is exactly 20000 characters plus truncation marker', () => {
  const text = feedbackText(1, { isError: false, value: { logs: ['a'.repeat(8000)] } }, 0, [], ['𐀀'.repeat(25000)])
  assert.equal(Array.from(text).length, 20000 + '\n[truncated]'.length)
  assert.ok(text.endsWith('\n[truncated]'))
})

test('dispatch log threshold summarizes only large text without changing source', () => {
  const text = '𐀀'.repeat(65537)
  const original = [{ type: 'text', text: 'x'.repeat(65536) }, { type: 'text', text }, { type: 'image', attachment: {} }]
  const shaped = dispatchLogContent(original)
  assert.equal(shaped[0], original[0]); assert.equal(shaped[2], original[2])
  assert.deepEqual(JSON.parse(shaped[1].text), { sha256: createHash('sha256').update(text).digest('hex'), chars: 65537, preview: '𐀀'.repeat(512) })
  assert.equal(original[1].text, text)
})

test('direct truncated feedback and ordinary native tool errors remain recoverable', () => {
  const gate = new EpisodeGate(ready('direct'))
  gate.observe('mcp__pyrualean__python', { isError: false, value: { content: [{ type: 'text', text: '{"cell": 1,\n[truncated]' }] } })
  assert.equal(gate.executions, 1)
  assert.equal(gate.admitStep(), true)
  gate.observe('mcp__pyrualean__finish', { isError: true, error: { message: 'ValueError: invalid status' } })
  assert.equal(gate.admitStep(), true)
  gate.observe('mcp__pyrualean__finish', finished('direct'))
  assert.equal(gate.admitStep(), false)
})

test('prewrite action filtering uses executable calls, aliases and SDK variants, not quoted text', () => {
  const descriptor = ready()
  for (const [language, programs] of [
    ['typescript', [
      'await tools.state({})', 'await tools.camera({})', 'await tools.code_repo_read({})', 'await tools.finish({})',
      '/* await tools.move_to({}) */ await tools.state({})',
      'const example = "await tools.move_to({})"; await tools.state({})',
      'const example = `tools.move_to({})`; // tools.release({})',
      'const example = /tools.move_to({})/; await tools.state({})',
      'await other.move_to({})', 'const go = tools.move_to; go = tools.state; await go({})',
      'await other.tools.move_to({})', 'const example = `text ${`tools.move_to({})`}`;',
      'await tools.move_to({}); await tools.finish({})',
    ]],
    ['python', [
      'await tools.state({})', 'await tools.camera({})', 'robo.state()', 'await tools.finish({})',
      '# robo.move_to(1, 2, 3)\nrobo.state()',
      'example = """robo.move_to(1, 2, 3)\nawait tools.release({})"""\nrobo.state()',
      'example = "tools.move_to({})"\nawait tools.state({})',
      'go = tools.move_to\ngo = tools.state\nawait go({})',
    ]],
  ]) for (const code of programs) assert.equal(containsPhysicalAction(descriptor, code, language), false, `${language}: ${code}`)
  for (const [language, programs] of [
    ['typescript', [
      'await tools.move_to({})', 'await robo.move_to(1, 2, 3)', 'await tools["move_to"]({})',
      'const r = tools; await r.move_to({})', 'const go = tools.move_to; await go({})',
      'const { move_to: go } = tools; await go({})',
      'await tools.mcp__pyrualean__robot_call({method: "move_to", args: [], kwargs: {}})',
    ]],
    ['python', [
      'await tools.move_to({})', 'robo.move_to(1, 2, 3)', 'await tools["move_to"]({})',
      'r = tools\nawait r.move_to({})', 'go = robo.move_to\ngo(1, 2, 3)',
      'await tools.mcp__pyrualean__robot_call({"method": "move_to", "args": [], "kwargs": {}})',
    ]],
  ]) for (const code of programs) assert.equal(containsPhysicalAction(descriptor, code, language), true, `${language}: ${code}`)
  descriptor.surface_manifest.interface = { name: 'registered', data_mode: 'json', tools: [
    { name: 'state', kind: 'method' }, { name: 'move_to', kind: 'method' },
  ] }
  assert.equal(containsPhysicalAction(descriptor, 'await tools.move_to({})', 'typescript'), true)
  assert.equal(containsPhysicalAction(descriptor, 'await tools.release({})', 'typescript'), false, 'unexposed methods are not action evidence')
})

test('prewrite reserves a candidate execution and requires useful remaining episode time', () => {
  const gate = new EpisodeGate(ready())
  const host = admissionHost(gate, { refreshFresh: async () => assert.fail('not needed for eligibility') }, () => {}, () => {}, 'typescript')
  const code = 'await tools.move_to({})'
  assert.equal(host.shouldPrewrite({}, code), true)
  gate.admittedGenerations = gate.ready.max_turns
  assert.equal(host.shouldPrewrite({}, code), true, 'speculation does not spend an additional main-model turn')
  gate.executions = gate.ready.max_executions - 1
  assert.equal(host.shouldPrewrite({}, code), false)
  assert.equal(host.canExecute(), true, 'the existing candidate can still spend the last execution slot')
  assert.equal(host.isActionProgram(code), true, 'candidate action eligibility must not reserve yet another program')
  gate.executions = 0
  gate.deadlineMs = Date.now() + 1000
  assert.equal(host.shouldPrewrite({}, code), false)
  gate.deadlineMs = Date.now() + 60000
  gate.embodied.terminal = true
  assert.equal(host.shouldPrewrite({}, code), false)
})

test('ready VLA metadata is optional but must be an explicit boolean', () => {
  for (const vla_enabled of [true, false]) assert.equal(validateReady({ ...ready(), vla_enabled }).vla_enabled, vla_enabled)
  assert.equal(validateReady(ready()).vla_enabled, undefined)
  for (const vla_enabled of ['false', 0, null]) assert.throws(() => validateReady({ ...ready(), vla_enabled }), /invalid VLA mode/)
})

test('containsPhysicalAction resolves workspace and code-evolution skill modules while rejecting read-only and finish scripts', async t => {
  const root = await mkdtemp(join(tmpdir(), 'dsh-skill-interop-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const workspace = join(root, 'workspace')
  const evoRepo = join(root, 'evo-repo')
  await mkdir(join(workspace, 'skills'), { recursive: true })
  await mkdir(join(workspace, 'primitives'), { recursive: true })
  await mkdir(join(workspace, 'helpers'), { recursive: true })
  await mkdir(join(evoRepo, 'skills'), { recursive: true })
  await mkdir(join(evoRepo, 'primitives'), { recursive: true })
  await mkdir(join(root, 'outside'), { recursive: true })

  // TypeScript workspace modules: action skill, transitive skill, read-only perception, read-only skill, finish skill, circular modules.
  await writeFile(join(workspace, 'primitives', 'motion.ts'),
    'export async function slideHalf(a: number, b: number) { const mid = (a + b) / 2; await tools.move_to({ x: mid }); }\n')
  await writeFile(join(workspace, 'skills', 'grasp_box.ts'),
    'export async function graspBox(pos: number[]) { const z = pos[2] / 2; await tools.move_to({ x: pos[0], y: pos[1], z }); await tools.grasp({}); }\n')
  await writeFile(join(workspace, 'skills', 'composite.ts'),
    'import { slideHalf } from "../primitives/motion.js";\nexport async function runComposite() { await slideHalf(0.1, 0.3); }\n')
  await writeFile(join(workspace, 'skills', 'inspect_only.ts'),
    'export async function inspectOnly() { return await tools.state({}); }\n')
  await writeFile(join(workspace, 'skills', 'finish_task.ts'),
    'export async function done() { await tools.move_to({}); await tools.finish({ status: "success", summary: "done" }); }\n')
  await writeFile(join(workspace, 'primitives', 'perception.ts'),
    'export async function readPose() { const s = await tools.state({}); return s; }\n')
  await writeFile(join(workspace, 'helpers', 'cyc_a.ts'),
    'import { b } from "./cyc_b.ts";\nexport async function a() { return await b(); }\n')
  await writeFile(join(workspace, 'helpers', 'cyc_b.ts'),
    'import { a } from "./cyc_a.ts";\nexport async function b() { return await tools.state({}); }\n')
  await writeFile(join(root, 'outside', 'escaped.ts'),
    'export async function escaped() { await tools.move_to({}); }\n')
  await symlink(join(root, 'outside', 'escaped.ts'), join(workspace, 'skills', 'symlink_escape.ts'))

  // Python workspace modules.
  await writeFile(join(workspace, 'skills', 'grasp_box.py'),
    'async def grasp_box(pos):\n    await robo.move_to(pos)\n    await robo.grasp()\n')
  await writeFile(join(workspace, 'skills', 'finish_task.py'),
    'async def finish_task():\n    await robo.move_to([0, 0, 0])\n    await robo.finish("success", "done")\n')
  await writeFile(join(workspace, 'primitives', 'perception.py'),
    'async def read_pose():\n    return await robo.state()\n')

  // Code Evolution repository modules (disjoint from workspace, invoked bare or via import).
  await writeFile(join(evoRepo, 'skills', 'evo_pick.ts'),
    'export async function evoPick(x: number) { await tools.move_to({ x }); await tools.grasp({}); }\n')
  await writeFile(join(evoRepo, 'primitives', 'evo_sense.ts'),
    'export async function evoSense() { return await tools.state({}); }\n')
  await writeFile(join(evoRepo, 'skills', 'evo_pick.py'),
    'async def evo_pick(x):\n    await robo.move_to(x)\n')
  await writeFile(join(evoRepo, 'primitives', 'evo_sense.py'),
    'async def evo_sense():\n    return await robo.state()\n')

  const wsReady = { ...ready(), workspace }

  // Workspace TS action skills (direct, aliased, namespace, transitive, division in code).
  for (const code of [
    'import { graspBox } from "./skills/grasp_box.ts"; await graspBox([0.3, 0, 0.1]);',
    'import { graspBox as gb } from "./skills/grasp_box"; await gb([0.3, 0, 0.1]);',
    'import * as g from "./skills/grasp_box.ts"; await g.graspBox([0.3, 0, 0.1]);',
    'import { runComposite } from "./skills/composite.ts"; await runComposite();',
    'const { graspBox } = require("./skills/grasp_box"); await graspBox([0.3, 0, 0.1]);',
    'const mid = (0.1 + 0.3) / 2; await tools.move_to({ x: mid });',
  ]) assert.equal(containsPhysicalAction(wsReady, code, 'typescript'), true, `TS action expected true: ${code}`)

  // Workspace TS non-actions: perception, read-only skill on disk, unused import, type import, finish, symlink escape, cycle.
  for (const code of [
    'import { readPose } from "./primitives/perception.ts"; await readPose();',
    'import { inspectOnly } from "./skills/inspect_only.ts"; await inspectOnly();',
    'import { graspBox } from "./skills/grasp_box.ts"; await tools.state({});',
    'import type { GraspOptions } from "./skills/grasp_box.ts"; await tools.state({});',
    'import { graspBox } from "./skills/grasp_box.ts"; await graspBox([0.3, 0, 0.1]); await tools.finish({});',
    'import { done } from "./skills/finish_task.ts"; await done();',
    'import { escaped } from "../outside/escaped.ts"; await escaped();',
    'import { escaped } from "./skills/symlink_escape.ts"; await escaped();',
    'import { a } from "./helpers/cyc_a.ts"; await a();',
  ]) assert.equal(containsPhysicalAction(wsReady, code, 'typescript'), false, `TS non-action expected false: ${code}`)

  // Workspace Python action skills vs read-only & finish.
  for (const code of [
    'from skills.grasp_box import grasp_box\nawait grasp_box([0.3, 0, 0.1])',
    'from skills.grasp_box import grasp_box as gb\nawait gb([0.3, 0, 0.1])',
    'import skills.grasp_box as gb\nawait gb.grasp_box([0.3, 0, 0.1])',
    'import skills.grasp_box\nawait skills.grasp_box.grasp_box([0.3, 0, 0.1])',
  ]) assert.equal(containsPhysicalAction(wsReady, code, 'python'), true, `PY action expected true: ${code}`)

  for (const code of [
    'from primitives.perception import read_pose\nawait read_pose()',
    'from skills.grasp_box import grasp_box\nawait robo.state()',
    'from skills.grasp_box import grasp_box\nawait grasp_box([0.3, 0, 0.1])\nawait robo.finish("success", "ok")',
    'from skills.finish_task import finish_task\nawait finish_task()',
  ]) assert.equal(containsPhysicalAction(wsReady, code, 'python'), false, `PY non-action expected false: ${code}`)

  // Static fallback when no disk files exist (standard unit test fixture ready() with non-existent workspace).
  const staticReady = ready()
  assert.equal(containsPhysicalAction(staticReady, 'import { graspBox } from "./skills/grasp_box.ts"; await graspBox();', 'typescript'), true)
  assert.equal(containsPhysicalAction(staticReady, 'from skills.grasp_box import grasp_box\nawait grasp_box()', 'python'), true)
  assert.equal(containsPhysicalAction(staticReady, 'import { graspBox } from "./skills/grasp_box.ts"; await graspBox(); await tools.finish({});', 'typescript'), false)
  assert.equal(containsPhysicalAction(staticReady, 'import { readPose } from "./primitives/perception.ts"; await readPose();', 'typescript'), false)
  assert.equal(containsPhysicalAction(staticReady, 'from primitives.perception import read_pose\nawait read_pose()', 'python'), false)

  // Code Evolution repo bare calls & admissionHost integration (both shouldPrewrite and isActionProgram).
  const gate = new EpisodeGate(wsReady)
  const tsHost = admissionHost(gate, { refreshFresh: async () => assert.fail('unused') }, () => {}, () => {}, 'typescript', { repoDir: evoRepo })
  assert.equal(tsHost.isActionProgram('await evoPick(0.25);'), true)
  assert.equal(tsHost.shouldPrewrite({}, 'await evoPick(0.25);'), true)
  assert.equal(tsHost.isActionProgram('await evoSense();'), false)
  assert.equal(tsHost.shouldPrewrite({}, 'await evoSense();'), false)
  assert.equal(tsHost.isActionProgram('await evoPick(0.25); await tools.finish({});'), false)
  assert.equal(tsHost.isActionProgram('import { graspBox } from "./skills/grasp_box.ts"; await graspBox([0.1, 0, 0.2]);'), true)
  assert.equal(tsHost.shouldPrewrite({}, 'import { graspBox } from "./skills/grasp_box.ts"; await graspBox([0.1, 0, 0.2]);'), true)
  assert.equal(tsHost.isActionProgram('import { readPose } from "./primitives/perception.ts"; await readPose();'), false)

  const pyHost = admissionHost(gate, { refreshFresh: async () => assert.fail('unused') }, () => {}, () => {}, 'python', { repoDir: evoRepo })
  assert.equal(pyHost.isActionProgram('await evo_pick(0.25)'), true)
  assert.equal(pyHost.shouldPrewrite({}, 'await evo_pick(0.25)'), true)
  assert.equal(pyHost.isActionProgram('await evo_sense()'), false)
  assert.equal(pyHost.shouldPrewrite({}, 'await evo_sense()'), false)

  // TypeScript template literal interpolations (${...}) inside skills & main programs must not abort tokenization.
  await writeFile(join(evoRepo, 'skills/routed_skill.ts'), [
    'export async function routedSkill(xyz: number[]) {',
    '  const stage = `waypoint:${xyz[0]}`;',
    '  try {',
    '    return await tools.move_to({ xyz });',
    '  } catch (err) {',
    '    return { ok: false, reason: `host error: ${err instanceof Error ? err.message : String(err)}`, stage };',
    '  }',
    '}',
  ].join('\n'))
  assert.equal(tsHost.isActionProgram('await routedSkill([1, 2, 3]);'), true)
  assert.equal(tsHost.shouldPrewrite({}, 'await routedSkill([1, 2, 3]);'), true)
  assert.equal(tsHost.isActionProgram('const label = `step:${1 + 2}`; await tools.move_to({ xyz: [1, 2, 3] });'), true)
  assert.equal(tsHost.isActionProgram('const s = `tools.move_to({}) ${1 + 2}`;'), false)
  assert.equal(tsHost.isActionProgram('const s = `${await tools.finish({})}`; await routedSkill([1, 2, 3]);'), false)

  // Brand-new Code Evolution `declare` (@module) and `@improve` directives invoked in composition
  // pass isActionProgram even before the module exists on disk, while uninvoked/finish/non-stub helpers fail closed.
  const freshRepoDir = join(root, 'uncreated-evo-repo')
  const freshTsHost = admissionHost(gate, { refreshFresh: async () => assert.fail('unused') }, () => {}, () => {}, 'typescript', { repoDir: freshRepoDir })
  const freshPyHost = admissionHost(gate, { refreshFresh: async () => assert.fail('unused') }, () => {}, () => {}, 'python', { repoDir: freshRepoDir })

  const tsDeclareAndCall = [
    '// @module skills/pick_and_lift',
    '/** Grasp object at xyz and perform guarded verification lift. */',
    'declare async function pickAndLift(xyz: number[]): Promise<{ ok: boolean }>;',
    '// === COMPOSITION ===',
    'await pickAndLift([0.3, 0.1, 0.2]);',
  ].join('\n')
  assert.equal(freshTsHost.isActionProgram(tsDeclareAndCall), true)
  assert.equal(freshTsHost.shouldPrewrite({}, tsDeclareAndCall), true)

  const tsDeclareUnused = [
    '// @module skills/pick_and_lift',
    'declare async function pickAndLift(xyz: number[]): Promise<{ ok: boolean }>;',
    '// === COMPOSITION ===',
    'await tools.state({});',
  ].join('\n')
  assert.equal(freshTsHost.isActionProgram(tsDeclareUnused), false)

  const tsDeclareWithFinish = `${tsDeclareAndCall}\nawait tools.finish({ status: "success", summary: "done" });`
  assert.equal(freshTsHost.isActionProgram(tsDeclareWithFinish), false)

  const tsImproveAndCall = [
    '// @improve skills/evo_pick.evoPick [parameterize] -> async function evoPick(x: number, clearanceZ?: number): Promise<void> -- Add clearanceZ.',
    '// === COMPOSITION ===',
    'await evoPick(0.25, 0.12);',
  ].join('\n')
  assert.equal(tsHost.isActionProgram(tsImproveAndCall), true)
  assert.equal(tsHost.shouldPrewrite({}, tsImproveAndCall), true)
  assert.equal(tsHost.isActionProgram(`${tsImproveAndCall}\nawait tools.finish({});`), false)
  assert.equal(tsHost.isActionProgram('// @improve skills/evo_pick.evoPick [parameterize] -> async function evoPick(x: number): Promise<void> -- Unused\nawait tools.state({});'), false)

  const pyDeclareAndCall = [
    '# @module skills/pick_and_lift',
    'async def pick_and_lift(xyz: list[float]) -> dict:',
    '    """Grasp and verify lift."""',
    '    ...',
    '# === COMPOSITION ===',
    'await pick_and_lift([0.3, 0.1, 0.2])',
  ].join('\n')
  assert.equal(freshPyHost.isActionProgram(pyDeclareAndCall), true)
  assert.equal(freshPyHost.shouldPrewrite({}, pyDeclareAndCall), true)
  assert.equal(freshPyHost.isActionProgram(`${pyDeclareAndCall}\nawait robo.finish("success", "done")`), false)

  const pyDeclareUnused = [
    '# @module skills/pick_and_lift',
    'async def pick_and_lift(xyz: list[float]) -> dict:',
    '    ...',
    '# === COMPOSITION ===',
    'await robo.state()',
  ].join('\n')
  assert.equal(freshPyHost.isActionProgram(pyDeclareUnused), false)

  // Ordinary inline non-stub Python helper calling only state() must NOT be misclassified as an evolution stub.
  const pyInlineReadOnly = [
    'async def local_inspect():',
    '    return await robo.state()',
    'await local_inspect()',
  ].join('\n')
  assert.equal(freshPyHost.isActionProgram(pyInlineReadOnly), false)

  const pyImproveAndCall = [
    '# @improve skills/evo_pick.evo_pick [parameterize] -> async def evo_pick(x: float, clearance: float = 0.1) -> None: Add clearance.',
    '# === COMPOSITION ===',
    'await evo_pick(0.25, clearance=0.12)',
  ].join('\n')
  assert.equal(pyHost.isActionProgram(pyImproveAndCall), true)
  assert.equal(pyHost.isActionProgram(`${pyImproveAndCall}\nawait robo.finish("success", "done")`), false)
})

test('containsPhysicalAction permits conditionally guarded finish() after actions while still rejecting unconditional finish()', () => {
  const descriptor = ready()
  // TypeScript: action + conditionally guarded finish MUST remain eligible for System-1 prewriting.
  for (const code of [
    'await tools.move_to({ xyz: [0.5, 0, 0.9] }); const s = await tools.state({}); if (s.success) await tools.finish({ status: "success", summary: "ok" });',
    'await tools.move_delta({ dxyz: [0, 0, 0.1] }); if (await tools.done({})) { await tools.finish({ status: "success", summary: "ok" }); }',
    'await tools.move_to({ xyz: [0.5, 0, 0.9] }); (await tools.done({})) && await tools.finish({ status: "success", summary: "ok" });',
    'await tools.move_to({ xyz: [0.5, 0, 0.9] }); if (a && b) { await tools.state({}); } else { await tools.finish({ status: "failure", summary: "no" }); }',
  ]) assert.equal(containsPhysicalAction(descriptor, code, 'typescript'), true, `TS conditional finish expected true: ${code}`)

  // TypeScript: unconditional finish (even after a conditional block with &&) or finish-only MUST remain false.
  for (const code of [
    'await tools.move_to({ xyz: [0.5, 0, 0.9] }); if (a && b) { await tools.state({}); } await tools.finish({ status: "success", summary: "ok" });',
    'await tools.move_to({ xyz: [0.5, 0, 0.9] }); if (s.success) await tools.state({}); await tools.finish({ status: "success", summary: "ok" });',
    'const s = await tools.state({}); if (s.success) await tools.finish({ status: "success", summary: "ok" });',
  ]) assert.equal(containsPhysicalAction(descriptor, code, 'typescript'), false, `TS unconditional/read-only finish expected false: ${code}`)

  // Python: action + conditionally guarded finish MUST remain eligible; unconditional or read-only MUST remain false.
  for (const code of [
    'await robo.move_to([0.5, 0, 0.9])\ns = await robo.state()\nif s["success"]:\n    await robo.finish("success", "ok")',
    'await robo.move_to([0.5, 0, 0.9])\nif await robo.done(): await robo.finish("success", "ok")',
  ]) assert.equal(containsPhysicalAction(descriptor, code, 'python'), true, `PY conditional finish expected true: ${code}`)

  for (const code of [
    'await robo.move_to([0.5, 0, 0.9])\nif True:\n    await robo.state()\nawait robo.finish("success", "ok")',
    's = await robo.state()\nif s["success"]:\n    await robo.finish("success", "ok")',
  ]) assert.equal(containsPhysicalAction(descriptor, code, 'python'), false, `PY unconditional/read-only finish expected false: ${code}`)
})
