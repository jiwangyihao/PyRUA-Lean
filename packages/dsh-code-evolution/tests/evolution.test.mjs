import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import * as evoPlugin from '../lib/index.js'
import { createCodeEvolutionService } from '../lib/index.js'

test('end-to-end (a)(b)(c)(d): declare new layered functions using host robo primitives, reuse directly, improve via sub-agent, and execute live', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'code-evo-e2e-'))
  try {
    const ctx = new Context()
    ctx.provide('tools', { register() { return () => {} } })
    ctx.provide('subagents', { async startActivation() { throw new Error('mock dispatcher used') } })
    ctx.provide('agents', {})

    const service = createCodeEvolutionService(ctx, {
      repoDir: join(dir, 'repo'),
      language: 'python',
      layers: ['primitives', 'skills', 'workflows'],
    })
    service.registerPrimitiveContract({
      owner: 'pyrualean-episode',
      language: 'python',
      globalName: 'robo',
      declarationText: 'robo.move_to(pose) -> dict; robo.close_gripper() -> dict',
      toolNames: ['move_to', 'close_gripper'],
    })

    const implCalls = []
    const improveCalls = []
    service.setDispatcher({
      name: 'mock-subagent',
      async implement(input) {
        implCalls.push({ id: `${input.modulePath}.${input.declaration.name}`, hasRoboContract: input.primitiveContract?.globalName === 'robo', catalog: input.catalogSummary })
        if (input.declaration.name === 'move_above') {
          return {
            summary: 'Implemented parameterized move_above using robo.move_to',
            source: 'def move_above(pose, clearance=0.05):\n    """Move above pose using robo primitives."""\n    return robo.move_to([pose[0], pose[1], pose[2] + clearance])\n',
          }
        }
        if (input.declaration.name === 'pick_object') {
          return {
            summary: 'Implemented layered pick_object reusing primitives.move_above and robo.close_gripper',
            source: 'from primitives.move_above import move_above\n\ndef pick_object(pose, clearance=0.05):\n    """Approach above pose, descend, and close gripper."""\n    a = move_above(pose, clearance=clearance)\n    b = robo.move_to(pose)\n    c = robo.close_gripper()\n    return {"approach": a, "descend": b, "grip": c}\n',
          }
        }
        throw new Error(`unexpected declare ${input.declaration.name}`)
      },
      async improve(input) {
        improveCalls.push({ id: input.targetSymbol.id, guidance: input.guidance })
        return {
          summary: 'Added lift_after parameter to pick_object',
          source: 'from primitives.move_above import move_above\n\ndef pick_object(pose, clearance=0.05, lift_after=0.08):\n    """Approach, grasp, and optionally lift."""\n    a = move_above(pose, clearance=clearance)\n    b = robo.move_to(pose)\n    c = robo.close_gripper()\n    d = move_above(pose, clearance=lift_after) if lift_after > 0 else None\n    return {"approach": a, "descend": b, "grip": c, "lift": d}\n',
        }
      },
    })

    const fakeAgent = { id: 'main-1' }
    const signal = new AbortController().signal

    // Round 1 (a + d): Main Agent declares both a primitives-layer and a skills-layer function + composition code.
    const r1 = await service.resolveAndEvolve([
      '# @layer primitives',
      'def move_above(pose, clearance=0.05):',
      '    """Move above pose."""',
      '    ...',
      '# @layer skills',
      '# @depends primitives/move_above.move_above',
      'def pick_object(pose, clearance=0.05):',
      '    """Pick object using move_above."""',
      '    ...',
      'out = pick_object([0.1, 0.2, 0.05])',
      'print(json.dumps(out))',
    ].join('\n'), { agent: fakeAgent, signal })

    assert.equal(implCalls.length, 2)
    // Lower layer `primitives` must be implemented BEFORE higher layer `skills`, so `skills` sees `move_above` in its catalog.
    assert.equal(implCalls[0].id, 'primitives/move_above.move_above')
    assert.equal(implCalls[0].hasRoboContract, true)
    assert.equal(implCalls[1].id, 'skills/pick_object.pick_object')
    assert.match(implCalls[1].catalog, /primitives\/move_above\.move_above/)
    assert.equal(r1.summary.implemented.length, 2)

    // Execute the assembled Python code against a fake `robo` primitive object!
    const pyHarness = [
      'import json',
      'class FakeRobo:',
      '    def __init__(self): self.calls = []',
      '    def move_to(self, p): self.calls.append(("move_to", p)); return {"moved": p}',
      '    def close_gripper(self): self.calls.append(("close_gripper",)); return {"closed": True}',
      'robo = FakeRobo()',
      r1.executableCode,
    ].join('\n')
    const out1 = JSON.parse(execFileSync('python3', ['-c', pyHarness], { encoding: 'utf8' }).trim())
    assert.deepEqual(out1.approach.moved, [0.1, 0.2, 0.1])
    assert.equal(out1.grip.closed, true)

    // Round 2 (b): Reusing already-on-disk function triggers ZERO sub-agent calls.
    const r2 = await service.resolveAndEvolve([
      'def pick_object(pose, clearance=0.05):',
      '    """Already on disk."""',
      '    ...',
      'out = pick_object([0.3, 0.0, 0.1])',
    ].join('\n'), { agent: fakeAgent, signal })
    assert.equal(implCalls.length, 2)
    assert.equal(improveCalls.length, 0)
    assert.ok(r2.summary.reused.includes('skills/pick_object.pick_object'))

    // Round 2b: Direct bare-identifier reuse WITHOUT redeclaring still records reused catalog symbols.
    const r2Direct = await service.resolveAndEvolve(
      'out = pick_object([0.4, 0.0, 0.1])\n',
      { agent: fakeAgent, signal },
    )
    assert.equal(implCalls.length, 2)
    assert.equal(improveCalls.length, 0)
    assert.deepEqual(r2Direct.summary.reused, ['skills/pick_object.pick_object'])

    // Round 3 (c): Main Agent writes @improve guidance -> Improver refactors function on disk -> new capability runs live.
    const r3 = await service.resolveAndEvolve([
      '# @improve skills/pick_object.pick_object: add optional lift_after=0.08 parameter to lift after grasping',
      'out = pick_object([0.1, 0.2, 0.05], lift_after=0.12)',
      'print(json.dumps(out))',
    ].join('\n'), { agent: fakeAgent, signal })
    assert.equal(improveCalls.length, 1)
    assert.equal(r3.summary.improved.length, 1)
    assert.notEqual(r3.summary.improved[0].previousDigest, r3.summary.improved[0].digest)
    const pyHarness3 = [
      'import json',
      'class FakeRobo:',
      '    def move_to(self, p): return {"moved": p}',
      '    def close_gripper(self): return {"closed": True}',
      'robo = FakeRobo()',
      r3.executableCode,
    ].join('\n')
    const out3 = JSON.parse(execFileSync('python3', ['-c', pyHarness3], { encoding: 'utf8' }).trim())
    assert.equal(out3.lift.moved[0], 0.1)
    assert.equal(out3.lift.moved[1], 0.2)
    assert.ok(Math.abs(out3.lift.moved[2] - 0.17) < 1e-9)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('real Cordis 4.1.0 plugin registers codeEvolution service and optional repo tools cleanly', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'code-evo-cordis-'))
  try {
    const registered = []
    const ctx = new Context()
    ctx.provide('tools', { register(def) { registered.push(def.name); return () => {} } })
    ctx.provide('subagents', {})
    ctx.provide('agents', {})
    const fiber = await ctx.plugin(evoPlugin, { repoDir: join(dir, 'repo'), language: 'typescript', registerRepoTools: true })
    const svc = ctx.get('codeEvolution')
    assert.ok(svc)
    assert.deepEqual(registered.sort(), ['code_repo_read', 'code_repo_search', 'code_repo_tree'])
    assert.match(await svc.formatCatalogSummary(), /primitives -> skills -> workflows/)
    await fiber.dispose()
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})
