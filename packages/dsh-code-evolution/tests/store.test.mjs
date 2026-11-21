import assert from 'node:assert/strict'
import { mkdtemp, readdir, rm, symlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { LayeredCodeStore } from '../lib/store.js'

test('LayeredCodeStore enforces downward-only layer imports, DAG acyclicity, CAS, syntax, and audit records (Python)', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'code-evo-py-'))
  try {
    const store = new LayeredCodeStore(join(dir, 'repo'), 'python')
    const p = await store.writeModule({
      modulePath: 'primitives/motion',
      source: 'def approach_pose(target, clearance=0.05):\n    """Compute approach pose above target."""\n    return [target[0], target[1], target[2] + clearance]\n',
      expectedDigest: null,
      operation: 'implement',
      reason: 'Seed motion helper',
    })
    assert.equal(p.record.functions[0].id, 'primitives/motion.approach_pose')
    assert.match(p.record.functions[0].signature, /clearance=0\.05/)

    // Higher layer `skills` may import lower layer `primitives`.
    const s = await store.writeModule({
      modulePath: 'skills/pick',
      source: 'from primitives.motion import approach_pose\n\ndef pick_at(target, clearance=0.05):\n    """Approach and pick."""\n    above = approach_pose(target, clearance=clearance)\n    return {"above": above, "target": target}\n',
      expectedDigest: null,
      operation: 'implement',
      reason: 'Skill built on primitives',
    })
    assert.deepEqual(s.record.imports, ['primitives/motion'])

    // Lower layer `primitives` MUST NOT import higher layer `skills`.
    await assert.rejects(() => store.writeModule({
      modulePath: 'primitives/motion',
      source: 'from skills.pick import pick_at\n\ndef approach_pose(target):\n    return pick_at(target)\n',
      expectedDigest: p.record.digest,
      operation: 'improve',
      reason: 'Illegal upward import',
    }), /Layer violation/)

    // Stale CAS digest must be rejected.
    await assert.rejects(() => store.writeModule({
      modulePath: 'primitives/motion',
      source: 'def approach_pose(target):\n    return target\n',
      expectedDigest: '0'.repeat(64),
      operation: 'improve',
      reason: 'Stale digest',
    }), /CAS conflict/)

    // Syntax error must be rejected.
    await assert.rejects(() => store.writeModule({
      modulePath: 'skills/broken',
      source: 'def broken(x:\n    return x\n',
      expectedDigest: null,
      operation: 'implement',
      reason: 'Bad syntax',
    }), /syntax error/i)

    // Same-layer cycle must be rejected.
    await store.writeModule({
      modulePath: 'skills/a',
      source: 'def fn_a():\n    return 1\n',
      expectedDigest: null,
      operation: 'implement',
      reason: 'Seed a',
    })
    await store.writeModule({
      modulePath: 'skills/b',
      source: 'from skills.a import fn_a\ndef fn_b():\n    return fn_a()\n',
      expectedDigest: null,
      operation: 'implement',
      reason: 'b -> a',
    })
    const aCur = await store.readModule('skills/a')
    await assert.rejects(() => store.writeModule({
      modulePath: 'skills/a',
      source: 'from skills.b import fn_b\ndef fn_a():\n    return fn_b()\n',
      expectedDigest: aCur.digest,
      operation: 'improve',
      reason: 'a -> b cycle',
    }), /Circular dependency/)

    const topo = await store.topologicalModules(['skills/pick'])
    assert.deepEqual(topo.map(m => m.modulePath), ['primitives/motion', 'skills/pick'])

    const audits = await readdir(join(dir, 'repo', '.evolution-audit'))
    assert.ok(audits.length >= 4)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('LayeredCodeStore refuses symlinked repository root and indexes TypeScript exports', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'code-evo-ts-'))
  try {
    const real = join(dir, 'real')
    const link = join(dir, 'link')
    const store = new LayeredCodeStore(real, 'typescript')
    await store.init()
    await symlink(real, link)
    const linkStore = new LayeredCodeStore(link, 'typescript')
    await assert.rejects(() => linkStore.init(), /not a symlink/)

    const mod = await store.writeModule({
      modulePath: 'skills/grasp',
      source: '/** Grasp object at pose. */\nexport async function graspAt(pose: number[], clearance = 0.05): Promise<number[]> {\n  return [pose[0] ?? 0, pose[1] ?? 0, (pose[2] ?? 0) + clearance]\n}\n',
      expectedDigest: null,
      operation: 'implement',
      reason: 'TS skill',
    })
    assert.equal(mod.record.functions[0].id, 'skills/grasp.graspAt')
    assert.match(mod.record.functions[0].doc, /Grasp object/)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})
