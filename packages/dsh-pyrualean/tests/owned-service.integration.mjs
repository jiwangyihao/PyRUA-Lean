import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { lstat, readFile, readdir } from 'node:fs/promises'
import { join } from 'node:path'
import { test } from 'node:test'
import { bearerAuthorization } from '../lib/credentials.js'
import { errorRecord } from '../lib/lifecycle.js'
import { validateReady } from '../lib/protocol.js'

function requiredEnv(name) {
  const value = process.env[name]
  if (!value) throw new Error(`${name} is required for the parent-owned integration fixture`)
  return value
}

const readyFile = requiredEnv('PYRUALEAN_SMOKE_READY_FILE')
const resultFile = requiredEnv('PYRUALEAN_SMOKE_RESULT_FILE')
const artifactDirectory = requiredEnv('PYRUALEAN_SMOKE_ARTIFACT_DIR')
const file = await lstat(readyFile)
assert.ok(file.isFile() && !file.isSymbolicLink(), 'Integration readiness must be a physical regular file')
assert.ok(process.platform === 'win32' || (file.mode & 0o077) === 0, 'Integration readiness must be private')
// Post-run artifact checks may run after the deadline. This validates metadata
// only; the production launcher still requires a live deadline through readReady().
const ready = validateReady(JSON.parse(await readFile(readyFile, 'utf8')), 0)
const secret = process.env[ready.token_env]
assert.ok(typeof secret === 'string' && secret.length > 0, 'The fixture robot credential must remain in the test environment')

test('owned service returns constant unauthorized responses without echoing credentials', { timeout: 15_000 }, async () => {
  const wrong = `invalid-${randomUUID()}`
  const inputs = [
    { Accept: 'application/json, text/event-stream' },
    { Accept: 'application/json, text/event-stream', Authorization: bearerAuthorization(wrong) },
  ]
  for (const headers of inputs) {
    const response = await fetch(ready.mcp_url, { headers, redirect: 'error', signal: AbortSignal.timeout(5_000) })
    const body = await response.text()
    // Boolean assertions intentionally never print a possibly reflected body.
    assert.ok(response.status === 401, 'Owned service must reject unauthenticated requests with 401')
    assert.ok(body === 'Unauthorized', 'Owned service must return the constant Unauthorized body')
    assert.ok(!body.includes(secret) && !body.includes(wrong), 'Unauthorized diagnostics must not reflect credentials')
  }
})

test('malformed token rejection does not serialize the actual fixture secret', () => {
  let failure
  try { bearerAuthorization(`${secret}\r\nInjected: value`) } catch (error) { failure = error }
  assert.ok(failure instanceof Error, 'Malformed credentials must be rejected before SDK construction')
  assert.ok(!JSON.stringify(errorRecord(failure)).includes(secret), 'Malformed credential diagnostics must not contain the secret')
})

async function* regularArtifacts(directory) {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name)
    if (entry.isDirectory()) yield* regularArtifacts(path)
    else if (entry.isFile()) yield path
    // Do not traverse dependency or external filesystem symlinks.
  }
}

test('persisted artifacts contain neither the robot secret nor its resolved header', async () => {
  const needle = Buffer.from(secret, 'utf8')
  let inspected = 0
  for await (const path of regularArtifacts(artifactDirectory)) {
    const bytes = await readFile(path)
    assert.ok(!bytes.includes(needle), 'Robot credential was found in a generated artifact')
    inspected++
  }
  assert.ok(inspected > 0, 'Artifact verification must inspect actual files')
})

test('cleanup evidence preserves unobservable transport closure and raw SDK reasons', async () => {
  const result = JSON.parse(await readFile(resultFile, 'utf8'))
  assert.ok(result.episode_id === ready.episode_id, 'Host result must match the fixture episode')
  assert.ok(result.cleanup?.mcp_transport_closure === 'unobservable', 'Published transport closure must not be invented')
  assert.ok(result.cleanup.complete === null || result.cleanup.complete === false, 'Unknown cleanup cannot be recorded as success')
  assert.ok(result.cleanup.requires_python_drain === true, 'Python drain remains parent-owned')
  if (result.run_result !== null) {
    assert.ok(result.run_result.finishReason === result.sdk_finish_reason, 'SDK ending must remain unmodified')
  }
})
