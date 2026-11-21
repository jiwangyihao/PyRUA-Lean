import assert from 'node:assert/strict'
import { test } from 'node:test'
import { MonitoredActionRegistry } from '../lib/registry.js'
import { normalizeVerdict } from '../lib/evaluator.js'

test('MonitoredActionRegistry matches declared domain primitives, arg predicates, and cleans up on dispose', () => {
  const reg = new MonitoredActionRegistry()
  const dispose = reg.registerMany('pyrualean-episode', [
    { toolName: 'move_to', actionKind: 'robot_motion', description: 'Move arm to target pose' },
    { toolName: 'robot_call', actionKind: 'robot_action', match: args => args.method !== 'state' },
  ])
  assert.equal(reg.match('move_to', { pose: [0, 0, 0] })?.actionKind, 'robot_motion')
  assert.equal(reg.match('robot_call', { method: 'state' }), undefined)
  assert.equal(reg.match('robot_call', { method: 'grasp' })?.actionKind, 'robot_action')
  assert.equal(reg.match('observe', {}), undefined)
  dispose()
  assert.equal(reg.list().length, 0)
  assert.equal(reg.match('move_to', {}), undefined)
})

test('normalizeVerdict supports both stop and legacy JEV replan schemas and enforces fallback invariant', () => {
  assert.deepEqual(normalizeVerdict({ stop: true, reason: 'Gripper missed cube' }), {
    stop: true,
    replan: true,
    reason: 'Gripper missed cube',
    actualJudgment: true,
  })
  assert.deepEqual(normalizeVerdict({ replan: false, reason: 'Aligned cleanly' }, { model: 'jev-v2' }), {
    stop: false,
    replan: false,
    reason: 'Aligned cleanly',
    actualJudgment: true,
    model: 'jev-v2',
  })
  assert.throws(() => normalizeVerdict({ stop: false, reason: '   ' }), /non-empty text/)
  assert.throws(() => normalizeVerdict({ stop: false, reason: 'ignored' }, { actualJudgment: false }), /fallback/)
})
