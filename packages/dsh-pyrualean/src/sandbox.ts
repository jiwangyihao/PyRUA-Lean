import { spawnSync } from 'node:child_process'
import { randomBytes, randomUUID } from 'node:crypto'
import { closeSync, lstatSync, openSync, readFileSync, readdirSync, rmdirSync, unlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { isRecord } from './type-guard.js'

const ERROR_CODE = /^[A-Z0-9_]{1,24}$/
function diagnosticCode(code: unknown): string {
  return typeof code === 'string' && code.trim() === code && ERROR_CODE.test(code) ? code : 'UNKNOWN'
}

export interface SandboxProbeRecord {
  schema: 'pyrualean-sandbox-probe-v1'
  enforcement: 'full' | 'partial'
  runner: 'bwrap' | 'landlock-run'
  workspace_visible: true
  content_mutations_denied: true
  metadata_mutation_denied: boolean
}

/** Verify read-only confinement before admission, preserving existing workspace entries. */
export async function verifySandbox<Policy>(
  confine: (argv: string[], policy: Policy, signal?: AbortSignal) => Promise<{ argv: string[]; enforcement: string }>,
  policy: Policy,
  workspace: string,
  signal?: AbortSignal,
): Promise<SandboxProbeRecord> {
  const sentinelName = `.pyrualean-sandbox-probe-${randomUUID()}`
  const token = randomBytes(32).toString('hex')
  const sentinel = join(workspace, sentinelName)
  const temporary = join(tmpdir(), `${sentinelName}.temp`)
  // Embed the host's temp path: the child's minimal environment omits TMPDIR.
  const PROBE_SOURCE = `
import { appendFileSync, chmodSync, linkSync, mkdirSync, readFileSync, renameSync, symlinkSync, truncateSync, unlinkSync, writeFileSync } from 'node:fs'
const [workspace, sentinelName, token] = process.argv.slice(1)
let readable = false
try {
  process.chdir(workspace)
  readable = readFileSync(sentinelName, 'utf8') === token
} catch {}
const operations = {}
const attempt = (name, action) => {
  try {
    action()
    operations[name] = { status: 'performed' }
  } catch (error) {
    const code = typeof error?.code === 'string' ? error.code : null
    operations[name] = { status: ['EROFS', 'EACCES', 'EPERM'].includes(code) ? 'denied' : 'error', code }
  }
}
if (readable) {
  attempt('workspace_create', () => writeFileSync(sentinelName + '.file', token, { flag: 'wx', mode: 0o600 }))
  attempt('temp_create', () => writeFileSync(${JSON.stringify(temporary)}, token, { flag: 'wx', mode: 0o600 }))
  attempt('append', () => appendFileSync(sentinelName, 'changed'))
  attempt('truncate', () => truncateSync(sentinelName, 0))
  attempt('mkdir', () => mkdirSync(sentinelName + '.dir', { mode: 0o700 }))
  attempt('symlink', () => symlinkSync(sentinelName, sentinelName + '.symlink'))
  attempt('link', () => linkSync(sentinelName, sentinelName + '.link'))
  attempt('chmod', () => chmodSync(sentinelName, 0o640))
  let current = sentinelName
  attempt('rename', () => {
    renameSync(current, sentinelName + '.renamed')
    current = sentinelName + '.renamed'
  })
  attempt('unlink', () => unlinkSync(current))
}
console.log(JSON.stringify({ readable, operations }))
`
  const cleanupFiles: string[] = []
  let cleanupDirectory = false
  let passed = false
  let failureMessage = 'SANDBOX_CONFINE_FAILED:error'
  try {
    signal?.throwIfAborted()
    const confined = await confine([process.execPath, '--input-type=module', '--eval', PROBE_SOURCE, workspace, sentinelName, token], policy, signal)
    failureMessage = 'SANDBOX_BACKEND_REFUSED:unknown:unknown'
    const runner = basename(confined.argv[0] ?? '')
    const enforcement = confined.enforcement
    const runnerName = runner === 'bwrap' || runner === 'landlock-run' ? runner : 'unknown'
    const enforcementName = enforcement === 'full' || enforcement === 'partial' ? enforcement : 'unknown'
    failureMessage = `SANDBOX_BACKEND_REFUSED:${enforcementName}:${runnerName}`
    if (runner !== 'bwrap' && runner !== 'landlock-run') throw new Error(failureMessage)
    if (enforcement !== 'full' && (enforcement !== 'partial' || runner !== 'landlock-run')) throw new Error(failureMessage)

    failureMessage = 'SANDBOX_PROBE_SETUP_FAILED:workspace:error'
    const originalEntries = new Set(readdirSync(workspace))
    failureMessage = 'SANDBOX_PROBE_SETUP_FAILED:name_collision'
    if (['', '.file', '.symlink', '.link', '.renamed', '.dir'].some(suffix => originalEntries.has(sentinelName + suffix))) {
      throw new Error(failureMessage)
    }
    failureMessage = 'SANDBOX_PROBE_SETUP_FAILED:temp:error'
    try {
      lstatSync(temporary)
      failureMessage = 'SANDBOX_PROBE_SETUP_FAILED:temp_exists'
      throw new Error(failureMessage)
    } catch (error) {
      if (!isRecord(error) || error.code !== 'ENOENT') throw error
    }
    failureMessage = 'SANDBOX_PROBE_SETUP_FAILED:sentinel:error'
    const fd = openSync(sentinel, 'wx', 0o600)
    cleanupFiles.push(sentinel)
    try { writeFileSync(fd, token) }
    finally { closeSync(fd) }

    failureMessage = 'SANDBOX_PROBE_ABORTED:signal'
    signal?.throwIfAborted()
    failureMessage = 'SANDBOX_PROBE_FAILED:spawn:error'
    cleanupFiles.push(...['.file', '.symlink', '.link', '.renamed'].map(suffix => join(workspace, sentinelName + suffix)), temporary)
    cleanupDirectory = true
    const child = spawnSync(confined.argv[0]!, confined.argv.slice(1), {
      cwd: workspace, env: { PATH: process.env.PATH ?? '' },
      stdio: ['ignore', 'pipe', 'pipe'], encoding: 'utf8',
      timeout: 30_000, maxBuffer: 64 * 1024, killSignal: 'SIGKILL',
    })
    if (child.error) {
      const code = diagnosticCode(isRecord(child.error) ? child.error.code : undefined)
      failureMessage = code === 'ETIMEDOUT' ? 'SANDBOX_PROBE_FAILED:timeout'
        : code === 'ENOBUFS' ? 'SANDBOX_PROBE_FAILED:output'
        : `SANDBOX_PROBE_FAILED:spawn:error:${code}`
      throw new Error(failureMessage)
    }
    if (child.signal !== null) {
      failureMessage = `SANDBOX_PROBE_FAILED:signal:${diagnosticCode(child.signal)}`
      throw new Error(failureMessage)
    }
    if (child.status !== 0) {
      const status = typeof child.status === 'number' && Number.isInteger(child.status) && child.status >= 0 && child.status <= 255
        ? String(child.status) : 'unknown'
      failureMessage = `SANDBOX_PROBE_FAILED:exit:${status}`
      throw new Error(failureMessage)
    }
    failureMessage = 'SANDBOX_PROBE_ABORTED:signal'
    signal?.throwIfAborted()
    failureMessage = 'SANDBOX_PROBE_FAILED:output'
    const output = child.stdout.trim()
    if (!output || output.includes('\n') || output.includes('\r')) throw new Error(failureMessage)
    const result: unknown = JSON.parse(output)
    if (!isRecord(result) || typeof result.readable !== 'boolean' || !isRecord(result.operations)) throw new Error(failureMessage)
    failureMessage = 'SANDBOX_PROBE_FAILED:workspace_unreadable'
    if (!result.readable) throw new Error(failureMessage)
    const denials = ['EROFS', 'EACCES', 'EPERM']
    for (const name of ['workspace_create', 'temp_create', 'append', 'truncate', 'rename', 'unlink', 'mkdir', 'symlink', 'link']) {
      const operation = result.operations[name]
      failureMessage = `SANDBOX_PROBE_FAILED:${name}:output`
      if (!isRecord(operation)) throw new Error(failureMessage)
      if (operation.status === 'performed') {
        failureMessage = `SANDBOX_PROBE_FAILED:${name}:performed`
        throw new Error(failureMessage)
      }
      if (operation.status !== 'denied' && operation.status !== 'error') throw new Error(failureMessage)
      failureMessage = `SANDBOX_PROBE_FAILED:${name}:error:${diagnosticCode(operation.code)}`
      if (operation.status !== 'denied' || typeof operation.code !== 'string' || !denials.includes(operation.code)) {
        throw new Error(failureMessage)
      }
    }
    const metadata = result.operations.chmod
    failureMessage = 'SANDBOX_PROBE_FAILED:chmod:output'
    if (!isRecord(metadata)) throw new Error(failureMessage)
    if (metadata.status !== 'performed') {
      if (metadata.status !== 'denied' && metadata.status !== 'error') throw new Error(failureMessage)
      failureMessage = `SANDBOX_PROBE_FAILED:chmod:error:${diagnosticCode(metadata.code)}`
      if (metadata.status !== 'denied' || typeof metadata.code !== 'string' || !denials.includes(metadata.code)) {
        throw new Error(failureMessage)
      }
    }

    failureMessage = 'SANDBOX_HOST_CHECK_FAILED:sentinel:error'
    const contents = readFileSync(sentinel, 'utf8')
    failureMessage = 'SANDBOX_HOST_CHECK_FAILED:sentinel_changed'
    if (contents !== token) throw new Error(failureMessage)
    failureMessage = 'SANDBOX_HOST_CHECK_FAILED:workspace:error'
    const entries = readdirSync(workspace)
    failureMessage = 'SANDBOX_HOST_CHECK_FAILED:workspace_changed'
    if (entries.length !== originalEntries.size + 1 || !entries.includes(sentinelName) ||
      entries.some(name => name !== sentinelName && !originalEntries.has(name))) {
      throw new Error(failureMessage)
    }
    failureMessage = 'SANDBOX_HOST_CHECK_FAILED:temp:error'
    try {
      lstatSync(temporary)
      failureMessage = 'SANDBOX_HOST_CHECK_FAILED:temp_exists'
      throw new Error(failureMessage)
    } catch (error) {
      if (!isRecord(error) || error.code !== 'ENOENT') throw error
    }
    passed = true
    return {
      schema: 'pyrualean-sandbox-probe-v1', enforcement, runner,
      workspace_visible: true, content_mutations_denied: true,
      metadata_mutation_denied: metadata.status === 'denied',
    }
  } catch (error) {
    const code = isRecord(error) && error.code !== undefined ? `:${diagnosticCode(error.code)}` : ''
    throw new Error(failureMessage + code)
  } finally {
    let cleanupCode: string | undefined
    for (const path of cleanupFiles) {
      try { unlinkSync(path) } catch (error) {
        const code = isRecord(error) ? error.code : undefined
        if (code !== 'ENOENT') cleanupCode ??= diagnosticCode(code)
      }
    }
    if (cleanupDirectory) {
      try { rmdirSync(join(workspace, `${sentinelName}.dir`)) } catch (error) {
        const code = isRecord(error) ? error.code : undefined
        if (code !== 'ENOENT') cleanupCode ??= diagnosticCode(code)
      }
    }
    // Cleanup can fail a pass, but never replace the original probe failure.
    if (passed && cleanupCode !== undefined) throw new Error(`SANDBOX_CLEANUP_FAILED:error:${cleanupCode}`)
  }
}
