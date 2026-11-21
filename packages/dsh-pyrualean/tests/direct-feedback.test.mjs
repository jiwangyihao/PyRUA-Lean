import assert from 'node:assert/strict'
import { test } from 'node:test'
import { installExecutionHooks } from '../lib/index.js'
import { EpisodeGate, robotResponse } from '../lib/protocol.js'
import { ready, finished, response } from './fixtures.mjs'

test('direct Python and finish decode text-only MCP feedback', () => {
  const gate = new EpisodeGate(ready('direct'))
  const cell = response({ cell: 1, stdout: '', elapsed_s: 0.25 }, null)
  assert.equal(cell.value.structuredContent, undefined)
  assert.equal(robotResponse(cell).cell, 1)
  gate.observe('mcp__pyrualean__python', cell)
  assert.equal(gate.executions, 1)
  const finish = finished('direct')
  assert.equal(finish.value.structuredContent, undefined)
  gate.observe('mcp__pyrualean__finish', finish)
  assert.equal(gate.finish.status, 'success')
  assert.equal(gate.admitStep(), false)
})

test('prefix-truncated successful direct finish still concludes without structuredContent', async () => {
  const gate = new EpisodeGate(ready('direct')), handlers = new Map()
  installExecutionHooks({ on: (name, handler) => handlers.set(name, handler) }, gate,
    () => assert.fail('Direct mode must not call host control'), () => {}, () => assert.fail('Unexpected policy failure'))
  const args = { status: 'success', summary: 'x'.repeat(25000) }
  const text = JSON.stringify({ ok: true, ...args }, null, 2).slice(0, 20000) + '\n[truncated]'
  const result = { isError: false, value: { content: [{ type: 'text', text }] }, content: [{ type: 'text', text }] }
  assert.equal(robotResponse(result), undefined)
  let concluded = false
  const exec = { name: 'mcp__pyrualean__finish', arguments: args, token: Symbol('finish'),
    signal: new AbortController().signal, concludeTurn: () => { concluded = true } }
  const returned = await handlers.get('tools/execute')(exec, async () => result)
  assert.equal(concluded, true)
  gate.observe(exec.name, returned, args)
  assert.deepEqual(gate.finish, args)
  assert.equal(gate.admitStep(), false)
  concluded = false
  await handlers.get('tools/execute')(exec, async () => ({ isError: true, error: { message: 'invalid finish' }, content: [] }))
  assert.equal(concluded, false)
})
