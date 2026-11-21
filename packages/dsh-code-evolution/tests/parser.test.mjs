import assert from 'node:assert/strict'
import { test } from 'node:test'
import { parseDeclarativeCodeBlock } from '../lib/parser.js'

test('parses Python stubs, @layer/@module hints, multi-line @improve directives, and structured overrides', () => {
  const code = [
    '# @improve skills/pick.pick_at: add configurable gripper_width parameter with default 0.04',
    '#   and preserve backwards compatibility for callers omitting it',
    '# @layer workflows',
    '# @module workflows/stack',
    'def stack_blocks(src, dst, clearance=0.06):',
    '    """Pick block at src and place on dst using skills.pick."""',
    '    ...',
    '',
    'def local_helper(x):',
    '    return x + 1',
    '',
    'res = stack_blocks([0, 0, 0.1], [0.2, 0, 0.1])',
    'print(local_helper(1), res)',
  ].join('\n')

  const parsed = parseDeclarativeCodeBlock('python', code, {
    declare: [{ name: 'verify_pose', layer: 'primitives', signature: 'def verify_pose(p)', spec: 'Validate finite 3D pose' }],
  })
  assert.equal(parsed.improvements.length, 1)
  assert.equal(parsed.improvements[0].target, 'skills/pick.pick_at')
  assert.match(parsed.improvements[0].guidance, /gripper_width.*backwards compatibility/)
  assert.equal(parsed.declarations.length, 2)
  assert.equal(parsed.declarations[0].name, 'stack_blocks')
  assert.equal(parsed.declarations[0].layer, 'workflows')
  assert.equal(parsed.declarations[0].modulePath, 'workflows/stack')
  assert.match(parsed.declarations[0].spec, /Pick block at src/)
  assert.equal(parsed.declarations[1].name, 'verify_pose')
  // Real local helper & composition remain; stub & @improve stripped.
  assert.match(parsed.compositionCode, /def local_helper/)
  assert.match(parsed.compositionCode, /res = stack_blocks/)
  assert.doesNotMatch(parsed.compositionCode, /@improve|def stack_blocks/)
})

test('parses TypeScript declare function stubs and // @improve directives', () => {
  const code = [
    '// @improve skills/grasp.graspAt: accept optional forceLimit parameter',
    '// @layer workflows',
    '/** Pick and lift block using robo primitives. */',
    'declare async function pickAndLift(pose: number[], lift?: number): Promise<void>;',
    'await pickAndLift([0.1, 0.2, 0.05], 0.1)',
  ].join('\n')
  const parsed = parseDeclarativeCodeBlock('typescript', code)
  assert.equal(parsed.improvements.length, 1)
  assert.equal(parsed.declarations.length, 1)
  assert.equal(parsed.declarations[0].name, 'pickAndLift')
  assert.equal(parsed.declarations[0].layer, 'workflows')
  assert.equal(parsed.declarations[0].isAsync, true)
  assert.match(parsed.declarations[0].spec, /Pick and lift block/)
  assert.equal(parsed.compositionCode, 'await pickAndLift([0.1, 0.2, 0.05], 0.1)')
})
