import assert from 'node:assert/strict'
import { test } from 'node:test'
import { attachOptionalExtensions } from '../lib/extensions.js'

const tools = [
  { name: 'state', kind: 'method', description: 'Read state', input_schema: { type: 'object', properties: {} }, positional: [], signature: 'state()' },
  { name: 'move', kind: 'method', description: 'Move arm', input_schema: { type: 'object', properties: { pose: { type: 'array' } }, required: ['pose'] }, positional: ['pose'], signature: 'move(pose)' },
]

for (const [variant, iface, language] of [
  ['reg-ts', 'registered', 'typescript'], ['reg-py-json', 'registered', 'python'],
  ['reg-py-numpy', 'registered', 'python'], ['inj-ts', 'injected', 'typescript'],
]) test(`${variant}: primitive call convention is typed only for the registered surface`, () => {
  let contract
  const ctx = { get: name => name === 'codeEvolution' ? { registerPrimitiveContract(value) { contract = value; return () => {} } } : undefined }
  const ready = {
    mode: 'ptc',
    surface_manifest: { api_reference: 'robo.state(); robo.move(pose)', tools: [], interface: { name: iface, data_mode: 'json', tools } },
  }
  attachOptionalExtensions(ctx, ctx, ready, variant, iface)()
  assert.equal(contract.language, language)
  assert.deepEqual(contract.toolNames, ['state', 'move'])
  if (iface === 'registered') {
    assert.equal(contract.callConvention, 'named-object')
    assert.equal(contract.globalName, 'tools')
    assert.equal(contract.apiReference, undefined)
    assert.match(contract.declarationText, /exactly one JSON object/)
  } else {
    assert.equal(contract.callConvention, undefined)
    assert.equal(contract.globalName, 'robo')
    assert.equal(contract.apiReference, ready.surface_manifest.api_reference)
  }
})
