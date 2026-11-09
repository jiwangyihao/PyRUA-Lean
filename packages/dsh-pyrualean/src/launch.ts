#!/usr/bin/env node
import { randomUUID } from 'node:crypto'
import { realpathSync } from 'node:fs'
import { mkdir, mkdtemp, open, readFile, rm, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'
import { DeepSeekHarness } from '@deepseek-ai/dsh-sdk-client'
import type { DeepSeekHarnessOptions, HarnessNotification, RunResult } from '@deepseek-ai/dsh-sdk-client'
import { initialContent, PROTOCOL, readReady } from './protocol.js'
import { armDeadline, errorRecord, outsideWorkspace, writeControl } from './lifecycle.js'
import type { ErrorRecord } from './lifecycle.js'
import { isRecord } from './type-guard.js'

export interface LaunchOptions {
  readyFile: string
  provider: string
  model: string
  reasoning?: string
  home?: string
  patches: string[]
  out: string
}

export const USAGE = `Usage: pyrualean-dsh --ready-file FILE --provider PROVIDER --model MODEL --out FILE
  [--reasoning EFFORT] [--home DIRECTORY] [--patch FILE ...]

Starts one official installed DSH sdk-minimal host and one fresh robot episode.
--out is the explicit host-result JSON file, never the Python benchmark verdict.
The environment variable named by ready.token_env must contain the robot secret.
`

export function parseLaunchArgs(args: string[]): LaunchOptions {
  const { values } = parseArgs({
    args, strict: true, allowPositionals: false, options: {
      'ready-file': { type: 'string' }, provider: { type: 'string' }, model: { type: 'string' },
      reasoning: { type: 'string' }, home: { type: 'string' },
      patch: { type: 'string', multiple: true }, out: { type: 'string' },
    },
  })
  for (const name of ['ready-file', 'provider', 'model', 'out'] as const) {
    if (!values[name]?.trim()) throw new Error(`--${name} is required`)
  }
  if (values.reasoning !== undefined && !values.reasoning.trim()) throw new Error('--reasoning cannot be empty')
  return {
    readyFile: resolve(values['ready-file']!), provider: values.provider!, model: values.model!,
    reasoning: values.reasoning, home: values.home === undefined ? undefined : resolve(values.home),
    patches: (values.patch ?? []).map(path => resolve(path)), out: resolve(values.out!),
  }
}

export interface LaunchResult { out: string; exitCode: number }

/** Official SDK/profile launch only. The SDK owns all inference and process teardown. */
export async function launchEpisode(options: LaunchOptions, signal?: AbortSignal): Promise<LaunchResult> {
  if (typeof options.out !== 'string' || !options.out.trim()) throw new Error('--out is required')
  const readyFile = resolve(options.readyFile)
  const ready = await readReady(readyFile)
  const token = process.env[ready.token_env]
  if (!token?.trim()) throw new Error('Robot token environment is empty')
  const out = resolve(options.out)
  const outputDirectory = dirname(out)
  if (out === readyFile || out === resolve(ready.out_dir, 'result.json')) throw new Error('--out must be a separate host-result JSON file')
  const sessionId = `pyrualean-${randomUUID()}`
  const stateFile = join(outputDirectory, 'policy-state.json')
  const home = resolve(options.home ?? join(outputDirectory, 'dsh-home'))
  await mkdir(outputDirectory, { recursive: true, mode: 0o700 })
  await mkdir(home, { recursive: true, mode: 0o700 })

  // A failed launch is not automatically replayable: a backend effect may be uncertain.
  const claim = await open(`${readyFile}.dsh-claim`, 'wx', 0o600)
  try { await claim.writeFile(JSON.stringify({ episode_id: ready.episode_id, session_id: sessionId, out, pid: process.pid })) }
  finally { await claim.close() }
  await writeFile(out, JSON.stringify({ schema: 'pyrualean-dsh-result-v1', phase: 'starting', episode_id: ready.episode_id }), { flag: 'wx', mode: 0o600 })
  await writeFile(stateFile, JSON.stringify({ startup_verified: false, episode_id: ready.episode_id, session_id: sessionId }), { flag: 'wx', mode: 0o600 })

  const workspace = await mkdtemp(join(outputDirectory, 'workspace-'))
  outsideWorkspace(workspace, readyFile)
  outsideWorkspace(workspace, stateFile)
  outsideWorkspace(workspace, out)
  outsideWorkspace(workspace, home)
  const harness = new DeepSeekHarness({
    profile: 'sdk-minimal',
    // Operator patches may add a provider; the product overlay is last and pins execution policy.
    patches: [...options.patches, fileURLToPath(new URL('../cordis.patch.yml', import.meta.url))],
    dshHome: home, processCwd: workspace, cwd: workspace, provider: options.provider, model: options.model,
    ...options.reasoning === undefined ? {} : { reasoningEffort: options.reasoning as DeepSeekHarnessOptions['reasoningEffort'] },
    env: { ...process.env, PYRUALEAN_DSH_READY_FILE: readyFile, PYRUALEAN_DSH_SESSION_ID: sessionId, PYRUALEAN_DSH_STATE_FILE: stateFile },
  })
  let native: RunResult | null = null
  const notifications: HarnessNotification[] = []
  let failure: ErrorRecord | null = null
  const cleanupErrors: ErrorRecord[] = []
  let cancellation: string | null = null
  let closing: Promise<void> | undefined
  const close = (): Promise<void> => closing ??= harness.close()
  const stop = (reason: string): void => {
    cancellation ??= reason
    // There is no SDK per-session cancellation request: close the entire owned host.
    void close().catch(() => { /* The same rejection is retained and reported in finally. */ })
  }
  const aborted = (): void => stop('signal')
  signal?.addEventListener('abort', aborted, { once: true })
  const cancelDeadline = armDeadline(ready.deadline_ms, () => stop('deadline'))
  let hostClosed = false
  try {
    signal?.throwIfAborted()
    const session = harness.session(sessionId)
    // This public SDK operation creates the Agent but performs no model inference.
    await session.getWorkingDirectory()
    const startup: unknown = JSON.parse(await readFile(stateFile, 'utf8'))
    if (!isRecord(startup) || startup.startup_verified !== true || startup.episode_id !== ready.episode_id || startup.session_id !== sessionId) {
      throw new Error('Episode plugin did not verify startup; refusing to submit model input')
    }
    signal?.throwIfAborted()
    native = await session.run(initialContent(ready), { onNotification: notification => notifications.push(notification) })
  } catch (error) {
    failure = errorRecord(error)
  } finally {
    cancelDeadline()
    signal?.removeEventListener('abort', aborted)
    try { await close(); hostClosed = true } catch (error) { cleanupErrors.push(errorRecord(error)) }
    if (hostClosed) {
      try { await rm(workspace, { recursive: true, force: true }) } catch (error) { cleanupErrors.push(errorRecord(error)) }
    }
  }

  let policy: Record<string, unknown> | null = null
  try {
    const value: unknown = JSON.parse(await readFile(stateFile, 'utf8'))
    if (!isRecord(value) || value.episode_id !== ready.episode_id || value.session_id !== sessionId) throw new Error('Invalid episode policy record identity')
    policy = value
    if (value.startup_verified !== true && failure === null) failure = { name: 'StartupError', message: 'Episode plugin did not verify MCP startup before inference' }
    if (value.startup_verified === true && (!isRecord(value.mcp_fiber_disposal) || value.mcp_fiber_disposal.state !== 'settled' || value.mcp_fiber_disposal.error !== null)) {
      cleanupErrors.push({ name: 'McpFiberDisposalError', message: JSON.stringify(value.mcp_fiber_disposal ?? { state: 'unobserved' }) })
    }
  } catch (error) { cleanupErrors.push(errorRecord(error)) }
  const infrastructureStop = ['surface_changed', 'invalid_robot_response', 'robot_transport_error', 'mcp_scope_unavailable', 'policy_record_failed'].includes(String(policy?.stop_reason))
  const exitCode = cancellation === 'deadline' ? 124 : cancellation === 'signal' ? 130
    : failure !== null || cleanupErrors.length > 0 || native?.finishReason === 'error' || infrastructureStop ? 1 : 0
  writeControl(out, {
    schema: 'pyrualean-dsh-result-v1', protocol: PROTOCOL, episode_id: ready.episode_id, session_id: sessionId,
    requested_route: { provider: options.provider, model: options.model, reasoning: options.reasoning ?? null },
    sdk_finish_reason: native?.finishReason ?? null,
    sdk_turn_end_reason: native?.events.findLast(event => event.type === 'turn/end')?.data.reason ?? null,
    sdk_status: (native?.notifications ?? notifications).findLast(notification => notification.method === 'session.status' && notification.params.sessionId === sessionId)?.params.status ?? null,
    // No relabeling of blocked/error as completed; usage and original reasons stay in these SDK events.
    run_result: native, partial_notifications: native === null ? notifications : [],
    policy, error: failure, cancellation,
    cleanup: {
      host_closed: hostClosed,
      mcp_fiber_disposal: policy?.mcp_fiber_disposal ?? { state: 'unobserved' },
      mcp_transport_closure: 'unobservable',
      complete: hostClosed && cleanupErrors.length === 0 ? null : false,
      requires_python_drain: true,
      errors: cleanupErrors,
      retained_workspace: hostClosed ? null : workspace,
    },
    benchmark_result_owner: 'python_robot_service', exit_code: exitCode,
  })
  return { out, exitCode }
}

async function main(): Promise<void> {
  if (process.argv.slice(2).includes('--help')) { process.stdout.write(USAGE); return }
  const controller = new AbortController()
  const stop = (): void => controller.abort()
  process.once('SIGINT', stop)
  process.once('SIGTERM', stop)
  try {
    const result = await launchEpisode(parseLaunchArgs(process.argv.slice(2)), controller.signal)
    process.exitCode = result.exitCode
    process.stdout.write(`${JSON.stringify(result)}\n`)
  } catch (error) {
    process.stderr.write(`${JSON.stringify(errorRecord(error))}\n`)
    process.exitCode = 1
  } finally {
    process.removeListener('SIGINT', stop)
    process.removeListener('SIGTERM', stop)
  }
}

if (process.argv[1] && pathToFileURL(realpathSync(process.argv[1])).href === import.meta.url) await main()
