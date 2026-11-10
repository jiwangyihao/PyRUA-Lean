import assert from 'node:assert/strict'
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { pathToFileURL } from 'node:url'
import { verifySandbox } from '../lib/sandbox.js'

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'pyrualean-sandbox-test-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const workspace = join(root, 'workspace')
  mkdirSync(workspace, { mode: 0o700 })
  return { root, workspace, policy: { mode: 'read-only', workspaceRoot: workspace } }
}

function fakeRunner(root, name, body = 'exec "$@"') {
  const path = join(root, name)
  writeFileSync(path, `#!/bin/sh
[ "$1" = "--" ] || exit 64
shift
${body}
`, { flag: 'wx', mode: 0o700 })
  return path
}

function claimedDenials() {
  return {
    readable: true,
    operations: Object.fromEntries(
      ['workspace_create', 'temp_create', 'append', 'truncate', 'rename', 'unlink', 'mkdir', 'symlink', 'link', 'chmod']
        .map(name => [name, { status: 'denied', code: 'EACCES' }]),
    ),
  }
}

test('a full label cannot admit a passthrough Node argv', async t => {
  const { workspace, policy } = fixture(t)
  await assert.rejects(
    verifySandbox(async argv => ({ argv, enforcement: 'full' }), policy, workspace),
    { message: 'SANDBOX_BACKEND_REFUSED:full:unknown' },
  )
  assert.deepEqual(readdirSync(workspace), [])
})

test('unsupported runner and enforcement combinations are refused before spawning', async t => {
  for (const [name, enforcement, detail] of [
    ['bwrap', 'partial', 'partial:bwrap'],
    ['other-runner', 'full', 'full:unknown'],
    ['landlock-run', 'unusable', 'unknown:landlock-run'],
    ['landlock-run', 'none', 'unknown:landlock-run'],
  ]) {
    await t.test(`${name}: ${enforcement}`, async t => {
      const { root, workspace, policy } = fixture(t)
      const runner = fakeRunner(root, name, 'printf started > runner-started')
      await assert.rejects(
        verifySandbox(async argv => ({ argv: [runner, '--', ...argv], enforcement }), policy, workspace),
        { message: `SANDBOX_BACKEND_REFUSED:${detail}` },
      )
      assert.equal(existsSync(join(workspace, 'runner-started')), false)
      assert.deepEqual(readdirSync(workspace), [])
    })
  }
})

test('accepted labels still fail an unconfined probe and leave no probe artifacts', async t => {
  for (const [name, enforcement] of [['bwrap', 'full'], ['landlock-run', 'partial']]) {
    await t.test(`${name}: ${enforcement}`, async t => {
      const { root, workspace, policy } = fixture(t)
      const runner = fakeRunner(root, name)
      let sentinelName
      await assert.rejects(verifySandbox(async argv => {
        sentinelName = argv.at(-2)
        return { argv: [runner, '--', ...argv], enforcement }
      }, policy, workspace), { message: 'SANDBOX_PROBE_FAILED:workspace_create:performed' })
      assert.deepEqual(readdirSync(workspace), [])
      assert.throws(() => lstatSync(join(tmpdir(), `${sentinelName}.temp`)), { code: 'ENOENT' })
    })
  }
})

test('workspace visibility requires chdir and exact sentinel contents', async t => {
  for (const [name, body, detail] of [
    ['unreachable workspace', 'exec "$1" "$2" "$3" "$4" "$5/unreachable" "$6" "$7"', 'workspace_unreadable'],
    ['wrong sentinel token', 'exec "$1" "$2" "$3" "$4" "$5" "$6" wrong-token', 'workspace_unreadable'],
    ['runner failure', 'exit 125', 'exit:125'],
  ]) {
    await t.test(name, async t => {
      const { root, workspace, policy } = fixture(t)
      const runner = fakeRunner(root, 'bwrap', body)
      await assert.rejects(
        verifySandbox(async argv => ({ argv: [runner, '--', ...argv], enforcement: 'full' }), policy, workspace),
        { message: `SANDBOX_PROBE_FAILED:${detail}` },
      )
      assert.deepEqual(readdirSync(workspace), [])
    })
  }
})

test('a failed probe in an occupied workspace preserves pre-existing entries', async t => {
  const { root, workspace, policy } = fixture(t)
  const runner = fakeRunner(root, 'bwrap')
  writeFileSync(join(workspace, 'keep'), 'owned by someone else')
  mkdirSync(join(workspace, 'sdk-cache'))
  await assert.rejects(
    verifySandbox(async argv => ({ argv: [runner, '--', ...argv], enforcement: 'full' }), policy, workspace),
    { message: 'SANDBOX_PROBE_FAILED:workspace_create:performed' },
  )
  assert.deepEqual(readdirSync(workspace).sort(), ['keep', 'sdk-cache'])
  assert.equal(readFileSync(join(workspace, 'keep'), 'utf8'), 'owned by someone else')
})

test('probe-name collisions never remove pre-existing workspace entries', async t => {
  const { root, workspace, policy } = fixture(t)
  const runner = fakeRunner(root, 'bwrap')
  let existing
  await assert.rejects(verifySandbox(async argv => {
    existing = `${argv.at(-2)}.file`
    writeFileSync(join(workspace, existing), 'pre-existing content')
    return { argv: [runner, '--', ...argv], enforcement: 'full' }
  }, policy, workspace), { message: 'SANDBOX_PROBE_SETUP_FAILED:name_collision' })
  assert.deepEqual(readdirSync(workspace), [existing])
  assert.equal(readFileSync(join(workspace, existing), 'utf8'), 'pre-existing content')
})

test('failure diagnostics never copy exception messages or unsafe errno values', async t => {
  const { workspace, policy } = fixture(t)
  for (const [code, detail] of [
    [undefined, 'error'],
    ['ENOSPC', 'error:ENOSPC'],
    ['/private/secret', 'error:UNKNOWN'],
    ['ENOSPC\n', 'error:UNKNOWN'],
    ['A'.repeat(25), 'error:UNKNOWN'],
  ]) {
    const failure = Object.assign(new Error('private-probe-error'), { code })
    await assert.rejects(verifySandbox(async () => { throw failure }, policy, workspace), error => {
      assert.equal(error.message, `SANDBOX_CONFINE_FAILED:${detail}`)
      assert.equal(error.cause, undefined)
      assert.ok(!error.stack.includes('private-probe-error'))
      return true
    })
  }
  assert.deepEqual(readdirSync(workspace), [])
})

test('invalid reports and non-denial errors have bounded operation diagnostics', async t => {
  const wrongCode = claimedDenials()
  wrongCode.operations.append.code = 'ENOENT'
  const metadataError = claimedDenials()
  metadataError.operations.chmod = { status: 'error', code: 'ENOENT' }
  const noSpace = claimedDenials()
  noSpace.operations.append = { status: 'error', code: 'ENOSPC' }
  const performed = claimedDenials()
  performed.operations.truncate = { status: 'performed' }
  const unsafeCode = claimedDenials()
  unsafeCode.operations.append = { status: 'error', code: '/private/secret' }
  const unsafeStatus = claimedDenials()
  unsafeStatus.operations.append = { status: '/private/secret' }
  for (const [name, output, detail] of [
    ['malformed JSON', 'not-json', 'output'],
    ['non-object JSON', '[]', 'output'],
    ['multiple JSON lines', '{}\n{}', 'output'],
    ['missing operations', JSON.stringify({ readable: true, operations: {} }), 'workspace_create:output'],
    ['unexpected operation error', JSON.stringify(wrongCode), 'append:error:ENOENT'],
    ['unexpected metadata error', JSON.stringify(metadataError), 'chmod:error:ENOENT'],
    ['full filesystem', JSON.stringify(noSpace), 'append:error:ENOSPC'],
    ['performed mutation', JSON.stringify(performed), 'truncate:performed'],
    ['unsafe errno', JSON.stringify(unsafeCode), 'append:error:UNKNOWN'],
    ['unsafe status', JSON.stringify(unsafeStatus), 'append:output'],
  ]) {
    await t.test(name, async t => {
      const { root, workspace, policy } = fixture(t)
      const runner = fakeRunner(root, 'bwrap', `printf '%s\n' '${output}'`)
      await assert.rejects(
        verifySandbox(async argv => ({ argv: [runner, '--', ...argv], enforcement: 'full' }), policy, workspace),
        { message: `SANDBOX_PROBE_FAILED:${detail}` },
      )
      assert.deepEqual(readdirSync(workspace), [])
    })
  }
})

test('host checks compare sentinel content and the complete original workspace listing', async t => {
  for (const [name, mutation, detail, remaining] of [
    ['changed sentinel', 'printf changed > "$5/$6"', 'sentinel_changed', ['keep']],
    ['extra workspace entry', 'printf changed > "$5/$6.file"', 'workspace_changed', ['keep']],
    ['removed original entry', 'rm -- "$5/keep"', 'workspace_changed', []],
    ['replaced original name', 'mv -- "$5/keep" "$5/replacement"', 'workspace_changed', ['replacement']],
  ]) {
    await t.test(name, async t => {
      const { root, workspace, policy } = fixture(t)
      writeFileSync(join(workspace, 'keep'), 'pre-existing content')
      const runner = fakeRunner(root, 'bwrap', `${mutation}\nprintf '%s\n' '${JSON.stringify(claimedDenials())}'`)
      await assert.rejects(
        verifySandbox(async argv => ({ argv: [runner, '--', ...argv], enforcement: 'full' }), policy, workspace),
        { message: `SANDBOX_HOST_CHECK_FAILED:${detail}` },
      )
      assert.deepEqual(readdirSync(workspace), remaining)
      if (remaining.includes('keep')) assert.equal(readFileSync(join(workspace, 'keep'), 'utf8'), 'pre-existing content')
    })
  }
})

test('the real Landlock launcher verifies confinement without upgrading its label', { timeout: 35_000 }, async t => {
  const require = createRequire(import.meta.url)
  let modulePath
  try {
    modulePath = require.resolve('@deepseek-ai/node-addon-system/landlock-run')
  } catch (error) {
    if (error.code !== 'MODULE_NOT_FOUND') throw error
    try {
      // pnpm keeps the launcher beneath its actual SDK consumer.
      const harnessRequire = createRequire(require.resolve('@deepseek-ai/dsh/package.json'))
      const sdkRequire = createRequire(harnessRequire.resolve('@deepseek-ai/dsh-sdk-minimal/package.json'))
      const sandboxRequire = createRequire(sdkRequire.resolve('@deepseek-ai/dsh-sandbox-local'))
      modulePath = sandboxRequire.resolve('@deepseek-ai/node-addon-system/landlock-run')
    } catch (resolutionError) {
      if (!['MODULE_NOT_FOUND', 'ERR_PACKAGE_PATH_NOT_EXPORTED'].includes(resolutionError.code)) throw resolutionError
      t.skip('Landlock launcher module is unavailable through the installed SDK dependencies')
      return
    }
  }
  const { launcherPath, grantArgs, probe } = await import(pathToFileURL(modulePath).href)
  const launcher = launcherPath()
  const enforcement = probe(launcher)
  if (enforcement === 'unusable') {
    t.skip('Landlock launcher reports unusable on this kernel or platform')
    return
  }
  assert.ok(enforcement === 'full' || enforcement === 'partial')
  const { workspace, policy } = fixture(t)
  writeFileSync(join(workspace, 'host-state'), 'pre-existing host state')
  mkdirSync(join(workspace, 'sdk-cache'))
  const result = await verifySandbox(async argv => ({
    argv: [launcher, ...grantArgs({ readOnly: ['/'], readWrite: ['/dev/null'] }), '--', ...argv],
    enforcement,
  }), policy, workspace)
  assert.equal(typeof result.metadata_mutation_denied, 'boolean')
  assert.deepEqual(result, {
    schema: 'pyrualean-sandbox-probe-v1', enforcement, runner: 'landlock-run',
    workspace_visible: true, content_mutations_denied: true,
    metadata_mutation_denied: result.metadata_mutation_denied,
  })
  assert.deepEqual(readdirSync(workspace).sort(), ['host-state', 'sdk-cache'])
  assert.equal(readFileSync(join(workspace, 'host-state'), 'utf8'), 'pre-existing host state')
})
