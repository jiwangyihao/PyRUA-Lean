import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { test } from 'node:test'
import { assertSurface, canonicalJson, digestManifest, EpisodeGate, initialContent, PROTOCOL, READY_SCHEMA, robotResponse, validateReady } from '../lib/protocol.js'

const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aOc8AAAAASUVORK5CYII='
function ready() {
  const manifest = {
    protocol: PROTOCOL, robot: 'fixture.Robot', primitives: 'no-vla', api_reference: 'Fixture only.', result_contract: 'complete JSON',
    tools: ['robot_call', 'robot_get', 'finish'].map(name => ({ name, description: name, input_schema: { type: 'object', additionalProperties: false } })),
  }
  return {
    schema: READY_SCHEMA, protocol: PROTOCOL, episode_id: 'test-episode', mcp_url: 'http://127.0.0.1:12345/mcp',
    token_env: 'PYRUALEAN_ROBOT_TOKEN', robot: 'fixture', primitives: 'no-vla', surface_manifest: manifest, surface_digest: digestManifest(manifest),
    prompt: 'A deterministic policy fixture, not a simulator.', images: [], deadline_ms: Date.now() + 60_000, max_turns: 2, out_dir: '/tmp/test-episode',
  }
}
function response(value, { terminal = false, reason = null } = {}) {
  return { isError: false, value: { content: [], structuredContent: { ...value, episode: { id: 'test-episode', terminal, reason } } } }
}

test('readiness rejects wrong protocol, expired deadlines, digest drift, unsafe endpoints and token names', () => {
  const value = ready()
  assert.equal(validateReady(value), value)
  for (const override of [
    { protocol: 'legacy' }, { schema: 'legacy' }, { deadline_ms: 0 }, { max_turns: 0 },
    { surface_digest: '0'.repeat(64) }, { mcp_url: 'http://example.com:1234/mcp' },
    { mcp_url: 'http://secret@127.0.0.1:1234/mcp' }, { token_env: 'PATH' },
  ]) assert.throws(() => validateReady({ ...value, ...override }))
})

test('canonical manifest ordering matches Python Unicode scalar ordering', () => {
  assert.equal(canonicalJson({ z: '雪', a: { q: 1, b: null } }), '{"a":{"b":null,"q":1},"z":"雪"}')
  const later = String.fromCodePoint(0x10000)
  const earlier = String.fromCodePoint(0xe000)
  assert.equal(canonicalJson({ [later]: 1, [earlier]: 2 }), `{${JSON.stringify(earlier)}:2,${JSON.stringify(later)}:1}`)
  assert.throws(() => canonicalJson({ bad: Infinity }))
})

test('initial images are validated and delivered as SDK image blocks, never base64 prompt text', () => {
  const image = { mimeType: 'image/png', data: png, sha256: createHash('sha256').update(Buffer.from(png, 'base64')).digest('hex') }
  const value = validateReady({ ...ready(), images: [image] })
  const blocks = initialContent(value)
  assert.equal(blocks[1].type, 'image')
  assert.equal(blocks[1].data, png)
  assert.ok(!blocks[0].text.includes(png))
  assert.throws(() => validateReady({ ...value, images: [{ ...image, sha256: '0'.repeat(64) }] }))
  assert.throws(() => validateReady({ ...value, images: [{ ...image, data: `${png} ` }] }))
})

test('discovery must match all three complete schemas and reject additional tools', () => {
  const value = ready()
  const definitions = value.surface_manifest.tools.map(tool => ({ name: `mcp__pyrualean__${tool.name}`, description: tool.description, parameters: tool.input_schema }))
  assert.doesNotThrow(() => assertSurface(value, definitions))
  assert.throws(() => assertSurface(value, [...definitions, { name: 'shell', description: '', parameters: {} }]))
  assert.throws(() => assertSurface(value, definitions.map((tool, index) => index ? tool : { ...tool, parameters: {} })))
})

test('complete structured arrays, dataclass fields and explicit special values pass untouched', () => {
  const data = { value: { array: Array.from({ length: 20_000 }, (_, index) => index), computed: 47, nested: { nan: 'NaN', bytes: { encoding: 'base64', data: 'AAE=' } } } }
  const result = response(data)
  assert.equal(robotResponse(result), result.value.structuredContent)
  assert.equal(robotResponse(result).value.array.length, 20_000)
  assert.deepEqual(robotResponse(result).value, data.value)
})

test('failed finish remains recoverable, successful finish is not benchmark success', () => {
  const gate = new EpisodeGate(ready())
  gate.observe('mcp__pyrualean__finish', response({ error: 'builtins.ValueError: invalid status' }))
  assert.equal(gate.embodied.terminal, false)
  assert.equal(gate.admitTool('mcp__pyrualean__robot_get', true), undefined)
  gate.observe('mcp__pyrualean__finish', response({ ok: true, status: 'success', summary: 'Declared, not scored.' }, { terminal: true, reason: 'finished' }))
  assert.equal(gate.embodied.terminal, true)
  assert.equal(gate.embodied.declaration.status, 'success')
  assert.ok(!('solved' in gate.snapshot()))
  assert.ok(!('benchmark_success' in gate.snapshot()))
  assert.equal(gate.admitStep(), false)
  assert.match(gate.admitTool('mcp__pyrualean__robot_call', true), /episode_terminal/)
})

test('bridge error text preserves failed-finish recovery without parsing exception wording', () => {
  const gate = new EpisodeGate(ready())
  const envelope = { error: 'builtins.ValueError: invalid finish', episode: { id: 'test-episode', terminal: false, reason: null } }
  gate.observe('mcp__pyrualean__finish', { isError: true, error: { message: JSON.stringify(envelope) } })
  assert.equal(gate.denial(), undefined)
  gate.observe('mcp__pyrualean__robot_call', { isError: true, error: { message: 'socket closed; effects uncertain' } })
  assert.equal(gate.stopReason, 'robot_transport_error')
  assert.equal(gate.embodied.terminal, false)
})

test('terminal latch survives failed program suffix and prevents every later admission', () => {
  const gate = new EpisodeGate(ready())
  gate.observe('mcp__pyrualean__finish', response({ ok: true, status: 'failure', summary: 'Stopped.' }, { terminal: true, reason: 'finished' }))
  gate.observe('run_code', { isError: true, error: { message: 'suffix threw' } })
  assert.equal(gate.embodied.reason, 'finished')
  assert.equal(gate.embodied.declaration.status, 'failure')
  for (const name of ['run_code', 'mcp__pyrualean__finish', 'mcp__pyrualean__robot_get']) assert.ok(gate.admitTool(name, name !== 'run_code'))
  assert.equal(gate.admitStep(), false)
})

test('direct robot calls, foreign episodes, extra capabilities and generations are refused', () => {
  const gate = new EpisodeGate(ready())
  assert.ok(gate.admitTool('mcp__pyrualean__robot_call', false))
  assert.ok(gate.admitTool('shell', true))
  assert.equal(gate.admitTool('run_code', false), undefined)
  assert.equal(gate.admitStep(), true)
  assert.equal(gate.admitStep(), true)
  assert.equal(gate.admitStep(), false)
  assert.equal(gate.stopReason, 'generation_limit')
  assert.equal(gate.programResults, 0)
  const foreign = new EpisodeGate(ready())
  foreign.observe('mcp__pyrualean__finish', { isError: false, value: { structuredContent: { episode: { id: 'other', terminal: true, reason: 'finished' } } } })
  assert.equal(foreign.embodied.terminal, false)
  assert.equal(foreign.stopReason, 'invalid_robot_response')
})

test('backend terminal metadata closes admission independently of model finish', () => {
  const gate = new EpisodeGate(ready())
  gate.observe('mcp__pyrualean__robot_call', response({ error: 'fixture.BackendTerminal' }, { terminal: true, reason: 'backend_terminal' }))
  assert.equal(gate.embodied.reason, 'backend_terminal')
  assert.equal(gate.embodied.declaration, null)
  assert.equal(gate.admitStep(), false)
})
