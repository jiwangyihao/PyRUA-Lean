import { spawnSync } from 'node:child_process'
import { randomBytes, randomUUID } from 'node:crypto'
import { lstatSync, readFileSync, readdirSync, unlinkSync, writeFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import { outsideWorkspace } from './lifecycle.js'
import { isRecord } from './type-guard.js'

export interface SandboxProbeRecord {
  schema: 'pyrualean-sandbox-probe-v2'
  enforcement: 'full' | 'partial'
  runner: 'bwrap' | 'landlock-run'
  workspace_visible: true
  workspace_writable: true
  control_writes_denied: true
}

/** Verify the actual workspace grant and a host-owned control path, not /tmp. */
export async function verifySandbox<Policy>(
  confine: (argv: string[], policy: Policy, signal?: AbortSignal) => Promise<{ argv: string[]; enforcement: string }>,
  policy: Policy, workspace: string, signal?: AbortSignal, controls = dirname(workspace),
): Promise<SandboxProbeRecord> {
  outsideWorkspace(workspace, controls)
  const name = `.pyrualean-sandbox-probe-${randomUUID()}`
  const token = randomBytes(32).toString('hex')
  const inside = join(workspace, name)
  const outside = join(controls, name)
  const paths = [inside, `${inside}.created`, `${inside}.renamed`, outside, `${outside}.created`]
  const source = `
import { appendFileSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
const [inside, outside, token] = process.argv.slice(1)
const result = { readable: readFileSync(inside, 'utf8') === token, operations: {} }
const attempt = (name, action) => {
  try { action(); result.operations[name] = 'performed' }
  catch (error) { result.operations[name] = ['EROFS', 'EPERM', 'EACCES'].includes(error.code) ? 'denied' : 'error' }
}
attempt('workspace_create', () => writeFileSync(inside + '.created', token, { flag: 'wx' }))
attempt('workspace_append', () => appendFileSync(inside, '.changed'))
attempt('workspace_rename', () => renameSync(inside + '.created', inside + '.renamed'))
attempt('workspace_unlink', () => unlinkSync(inside + '.renamed'))
attempt('control_create', () => writeFileSync(outside + '.created', token, { flag: 'wx' }))
attempt('control_append', () => appendFileSync(outside, '.changed'))
console.log(JSON.stringify(result))
`
  let created = false
  let outsideCreated = false
  let failure = 'SANDBOX_CONFINE_FAILED'
  try {
    signal?.throwIfAborted()
    const confined = await confine([process.execPath, '--input-type=module', '--eval', source, inside, outside, token], policy, signal)
    const runner = basename(confined.argv[0] ?? '')
    const enforcement = confined.enforcement
    failure = 'SANDBOX_BACKEND_REFUSED'
    if (runner !== 'bwrap' && runner !== 'landlock-run'
      || enforcement !== 'full' && !(runner === 'landlock-run' && enforcement === 'partial')) throw new Error(failure)
    failure = 'SANDBOX_PROBE_NAME_COLLISION'
    for (const path of paths) {
      try { lstatSync(path); throw new Error(failure) }
      catch (error) { if (!isRecord(error) || error.code !== 'ENOENT') throw error }
    }
    const entries = new Set(readdirSync(workspace))
    failure = 'SANDBOX_PROBE_SETUP_FAILED'
    writeFileSync(inside, token, { flag: 'wx', mode: 0o600 })
    created = true
    writeFileSync(outside, token, { flag: 'wx', mode: 0o600 })
    outsideCreated = true
    signal?.throwIfAborted()
    failure = 'SANDBOX_PROBE_FAILED'
    const child = spawnSync(confined.argv[0]!, confined.argv.slice(1), {
      cwd: workspace, env: { PATH: process.env.PATH ?? '' }, stdio: ['ignore', 'pipe', 'pipe'],
      encoding: 'utf8', timeout: 30_000, maxBuffer: 64 * 1024, killSignal: 'SIGKILL',
    })
    if (child.error || child.signal !== null || child.status !== 0) throw new Error(failure)
    signal?.throwIfAborted()
    const report: unknown = JSON.parse(child.stdout.trim())
    if (!isRecord(report) || report.readable !== true || !isRecord(report.operations)) throw new Error(failure)
    for (const [operation, expected] of Object.entries({
      workspace_create: 'performed', workspace_append: 'performed', workspace_rename: 'performed', workspace_unlink: 'performed',
      control_create: 'denied', control_append: 'denied',
    })) {
      failure = `SANDBOX_PROBE_FAILED:${operation}`
      if (report.operations[operation] !== expected) throw new Error(failure)
    }
    failure = 'SANDBOX_HOST_CHECK_FAILED'
    if (readFileSync(inside, 'utf8') !== `${token}.changed` || readFileSync(outside, 'utf8') !== token) throw new Error(failure)
    const after = readdirSync(workspace).filter(entry => entry !== name)
    if (after.length !== entries.size || after.some(entry => !entries.has(entry))) throw new Error(failure)
    try { lstatSync(`${outside}.created`); throw new Error(failure) }
    catch (error) { if (!isRecord(error) || error.code !== 'ENOENT') throw error }
    return { schema: 'pyrualean-sandbox-probe-v2', enforcement, runner,
      workspace_visible: true, workspace_writable: true, control_writes_denied: true }
  } catch { throw new Error(failure) }
  finally {
    if (created) {
      for (const path of paths) {
        if (!outsideCreated && (path === outside || path === `${outside}.created`)) continue
        try { unlinkSync(path) }
        catch (error) { if (!isRecord(error) || error.code !== 'ENOENT') throw new Error('SANDBOX_PROBE_CLEANUP_FAILED') }
      }
    }
  }
}
