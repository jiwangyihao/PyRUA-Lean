import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { verifySandbox } from '../lib/sandbox.js'

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'dsh-sandbox-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const workspace = join(root, 'workspace'), controls = join(root, 'controls')
  mkdirSync(workspace); mkdirSync(controls)
  writeFileSync(join(workspace, 'keep'), 'user data')
  return { root, workspace, controls, policy: { mode: 'workspace-write', workspaceRoot: workspace } }
}
function report() { return { readable: true, operations: { workspace_create: 'performed', workspace_append: 'performed',
  workspace_rename: 'performed', workspace_unlink: 'performed', control_create: 'denied', control_append: 'denied' } } }
function runner(root, body, name = 'bwrap') {
  const path = join(root, name)
  writeFileSync(path, `#!/bin/sh\n${body}\n`, { mode: 0o700 })
  return path
}
function clean(workspace, controls) {
  assert.deepEqual(readdirSync(workspace), ['keep'])
  assert.equal(readFileSync(join(workspace, 'keep'), 'utf8'), 'user data')
  assert.deepEqual(readdirSync(controls), [])
}

test('probe accepts workspace writes and denied control writes without upgrading enforcement', async t => {
  for (const [name, enforcement] of [['bwrap', 'full'], ['landlock-run', 'full'], ['landlock-run', 'partial']]) {
    await t.test(`${name} ${enforcement}`, async t => {
      const f = fixture(t)
      const path = runner(f.root, `printf '.changed' >> "$5"\nprintf '%s\n' '${JSON.stringify(report())}'`, name)
      const value = await verifySandbox(async argv => ({ argv: [path, ...argv], enforcement }), f.policy, f.workspace, undefined, f.controls)
      assert.deepEqual(value, { schema: 'pyrualean-sandbox-probe-v2', enforcement, runner: name,
        workspace_visible: true, workspace_writable: true, control_writes_denied: true })
      clean(f.workspace, f.controls)
    })
  }
})

test('runner labels alone cannot admit an unconfined process', async t => {
  const f = fixture(t)
  await assert.rejects(verifySandbox(async argv => ({ argv, enforcement: 'full' }), f.policy, f.workspace, undefined, f.controls), /BACKEND_REFUSED/)
  const path = runner(f.root, 'exec "$@"')
  await assert.rejects(verifySandbox(async argv => ({ argv: [path, ...argv], enforcement: 'full' }), f.policy, f.workspace, undefined, f.controls), /control_create/)
  clean(f.workspace, f.controls)
})

test('read-only grants, non-denial failures, and malformed reports are rejected', async t => {
  for (const [label, change] of [
    ['read-only', value => { value.operations.workspace_create = 'denied' }],
    ['unwritable', value => { value.operations.workspace_append = 'error' }],
    ['outside writable', value => { value.operations.control_append = 'performed' }],
    ['outside missing', value => { value.operations.control_create = 'error' }],
    ['invisible', value => { value.readable = false }],
    ['malformed', () => {}],
  ]) {
    await t.test(label, async t => {
      const f = fixture(t), value = report(); change(value)
      const path = runner(f.root, `printf '.changed' >> "$5"\nprintf '%s\n' '${label === 'malformed' ? 'not JSON' : JSON.stringify(value)}'`)
      await assert.rejects(verifySandbox(async argv => ({ argv: [path, ...argv], enforcement: 'full' }), f.policy, f.workspace, undefined, f.controls), /PROBE_FAILED/)
      clean(f.workspace, f.controls)
    })
  }
})

test('host checks detect false success and preserve existing workspace data', async t => {
  for (const mutation of ['', `printf '.changed' >> "$5"; printf changed >> "$6"`]) {
    const f = fixture(t)
    const path = runner(f.root, `${mutation}\nprintf '%s\n' '${JSON.stringify(report())}'`)
    await assert.rejects(verifySandbox(async argv => ({ argv: [path, ...argv], enforcement: 'full' }), f.policy, f.workspace, undefined, f.controls), /HOST_CHECK_FAILED/)
    clean(f.workspace, f.controls)
  }
})

test('probe refuses unsafe roots and name collisions without deleting existing files', async t => {
  const f = fixture(t)
  await assert.rejects(verifySandbox(async () => assert.fail('must not confine'), f.policy, f.workspace, undefined, f.workspace), /outside/)
  let existing
  await assert.rejects(verifySandbox(async argv => {
    existing = `${argv.at(-3)}.created`
    writeFileSync(existing, 'pre-existing')
    return { argv: ['/fake/bwrap', ...argv], enforcement: 'full' }
  }, f.policy, f.workspace, undefined, f.controls), /NAME_COLLISION/)
  assert.equal(readFileSync(existing, 'utf8'), 'pre-existing')
})

test('probe errors never expose backend exception text', async t => {
  const f = fixture(t)
  await assert.rejects(verifySandbox(async () => { throw new Error('private-secret') }, f.policy, f.workspace, undefined, f.controls), error => {
    assert.equal(error.message, 'SANDBOX_CONFINE_FAILED')
    assert.equal(error.cause, undefined)
    assert.ok(!error.stack.includes('private-secret'))
    return true
  })
  clean(f.workspace, f.controls)
})
