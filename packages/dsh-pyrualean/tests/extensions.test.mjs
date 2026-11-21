import assert from 'node:assert/strict'
import { test } from 'node:test'
import { attachOptionalExtensions } from '../lib/extensions.js'

const READY = {
  schema: 'pyrualean-dsh-ready-v2',
  mode: 'ptc',
  episode_id: 'ep-ext-1',
  mcp_url: 'http://127.0.0.1:9999/mcp',
  surface_digest: 'a'.repeat(64),
  surface_manifest: {
    protocol: 'pyrualean-dsh-surface-v2',
    mode: 'ptc',
    tools: [{ name: 'robot_call', description: 'call', input_schema: {} }],
    api_reference: 'robo.move_to(pose); robo.state()',
    result_contract: {},
    interface: {
      name: 'injected',
      data_mode: 'json',
      tools: [
        { name: 'move_to', kind: 'method', description: 'Move arm', input_schema: { type: 'object', properties: { pose: { type: 'array' } }, required: ['pose'] }, positional: ['pose'], signature: 'move_to(pose)' },
        { name: 'grasp', kind: 'method', description: 'Close gripper', input_schema: { type: 'object', properties: {} }, positional: [], signature: 'grasp()' },
        { name: 'state', kind: 'method', description: 'Read state', input_schema: { type: 'object', properties: {} }, positional: [], signature: 'state()' },
        { name: 'finish', kind: 'finish', description: 'Finish', input_schema: { type: 'object', properties: {} }, positional: [], signature: 'finish()' },
      ],
    },
  },
  prompt: 'pick block',
  images: [],
  deadline_ms: Date.now() + 60_000,
  absolute_deadline_ms: Date.now() + 60_000,
  policy_clock_url: 'http://127.0.0.1:9999/v1/policy-clock',
  capability_env: 'ATOMIC_RELAY_CAPABILITY',
  host_control_socket: '@sock',
  host_control_token_env: 'PYRUALEAN_HOST_CONTROL_TOKEN',
  max_turns: 40,
  max_executions: 40,
  out_dir: '/tmp/out',
  workspace: '/tmp/ws',
}

test('attachOptionalExtensions is a clean no-op when optional plugins are absent', () => {
  const empty = { get() { return undefined } }
  const dispose = attachOptionalExtensions(empty, empty, READY, 'inj-ts', 'injected')
  assert.equal(typeof dispose, 'function')
  dispose()
})

test('attachOptionalExtensions declares mutating robot actions to ptcSystem1 and robo contract to codeEvolution', () => {
  const system1Calls = []
  const evoCalls = []
  let system1Disposed = false
  let evoDisposed = false
  const ctx = {
    get(key) {
      if (key === 'ptcSystem1') {
        return {
          registerMonitoredActions(owner, specs) {
            system1Calls.push({ owner, specs })
            return () => { system1Disposed = true }
          },
        }
      }
      if (key === 'codeEvolution') {
        return {
          registerPrimitiveContract(contract) {
            evoCalls.push(contract)
            return () => { evoDisposed = true }
          },
        }
      }
      return undefined
    },
  }
  const dispose = attachOptionalExtensions(ctx, ctx, READY, 'inj-ts', 'injected')
  assert.equal(system1Calls.length, 1)
  assert.equal(system1Calls[0].owner, 'pyrualean-episode')
  // Only mutating action methods (`move_to`, `grasp`) are declared — `state` and `finish` excluded.
  assert.deepEqual(system1Calls[0].specs.map(s => s.toolName), ['move_to', 'grasp'])

  assert.equal(evoCalls.length, 1)
  assert.equal(evoCalls[0].owner, 'pyrualean-episode')
  assert.equal(evoCalls[0].language, 'typescript')
  assert.equal(evoCalls[0].globalName, 'robo')
  assert.match(evoCalls[0].declarationText, /declare const robo:/)
  assert.deepEqual(evoCalls[0].toolNames, ['move_to', 'grasp', 'state', 'finish'])

  dispose()
  assert.equal(system1Disposed, true)
  assert.equal(evoDisposed, true)
})
