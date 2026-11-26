#!/usr/bin/env node
import { randomUUID } from 'node:crypto'
import { realpathSync } from 'node:fs'
import { mkdir, open, readFile, realpath, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'
import { DeepSeekHarness } from '@deepseek-ai/dsh-sdk-client'
import type { DeepSeekHarnessOptions, HarnessNotification, RunResult } from '@deepseek-ai/dsh-sdk-client'
import { initialContent, readReady } from './protocol.js'
import { errorRecord, outsideWorkspace, PolicyClock } from './lifecycle.js'
import type { ErrorRecord } from './lifecycle.js'
import { isRecord } from './type-guard.js'
import { sdkVariant } from './variants.js'
import { writeResult } from './result.js'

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
ATOMIC_RELAY_CAPABILITY is required; PTC also requires PYRUALEAN_HOST_CONTROL_TOKEN.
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

export type ResultStatus = 'completed' | 'call_budget' | 'timeout' | 'planner_error' | 'rate_limit_unresolved'
export function resultStatus(stop: unknown, finishReason: unknown, failed: boolean, cancellation: string | null = null): ResultStatus {
  // An authenticated unresolved clock observation survives another reader's
  // failed fetch and frozen-deadline fallback. Explicit signals still win.
  stop = stop === 'rate_limit_unresolved' && cancellation === 'deadline' ? stop : cancellation ?? stop
  if (stop === 'rate_limit_unresolved') return 'rate_limit_unresolved'
  if (stop === 'deadline') return 'timeout'
  if (failed) return 'planner_error'
  if (stop === 'generation_limit') return 'call_budget'
  if (stop === 'finished' && finishReason !== 'error') return 'completed'
  if (stop !== null && stop !== undefined || finishReason !== 'completed') return 'planner_error'
  return 'completed'
}

/** Official SDK/profile launch only. The SDK owns all inference and process teardown. */
export async function launchEpisode(options: LaunchOptions, signal?: AbortSignal): Promise<LaunchResult> {
  if (typeof options.out !== 'string' || !options.out.trim()) throw new Error('--out is required')
  const readyFile = resolve(options.readyFile)
  const ready = await readReady(readyFile)
  sdkVariant(ready.mode)
  const capability = process.env[ready.capability_env]
  if (!capability?.trim() || ready.mode === 'ptc' && !process.env[ready.host_control_token_env!]?.trim()) throw new Error('Missing episode capabilities')
  const clock = new PolicyClock(ready, capability)
  const out = resolve(options.out)
  const outputDirectory = dirname(out)
  if (out === readyFile || out === resolve(ready.out_dir, 'result.json') || out === resolve(outputDirectory, 'policy-state.json')) throw new Error('--out must be a separate host-result JSON file')
  const sessionId = `pyrualean-${randomUUID()}`
  const stateFile = join(outputDirectory, 'policy-state.json')
  const home = resolve(options.home ?? join(outputDirectory, 'dsh-home'))
  const workspace = await realpath(ready.workspace)
  const controlPaths = [readyFile, stateFile, out, home, ...options.patches]
  for (const path of controlPaths) outsideWorkspace(workspace, resolve(path))
  await mkdir(outputDirectory, { recursive: true, mode: 0o700 })
  await mkdir(home, { recursive: true, mode: 0o700 })
  for (const path of controlPaths) {
    outsideWorkspace(workspace, resolve(await realpath(dirname(path)), path.slice(dirname(path).length + 1)))
  }
  outsideWorkspace(workspace, await realpath(home))

  // A failed launch is not automatically replayable: a backend effect may be uncertain.
  const claim = await open(`${readyFile}.dsh-claim`, 'wx', 0o600)
  try { await claim.writeFile(JSON.stringify({ episode_id: ready.episode_id, session_id: sessionId, out, pid: process.pid })) }
  finally { await claim.close() }
  await writeFile(out, JSON.stringify({ schema: 'pyrualean-dsh-result-v2', mode: ready.mode,
    episode_id: ready.episode_id, session_id: sessionId, status: 'planner_error',
    finish_reason: null, errors: [], policy: null, exit_code: 1 }), { flag: 'wx', mode: 0o600 })
  await writeFile(stateFile, JSON.stringify({ startup_verified: false, mode: ready.mode, episode_id: ready.episode_id, session_id: sessionId }), { flag: 'wx', mode: 0o600 })
  const harness = new DeepSeekHarness({
    profile: 'sdk-minimal',
    // A cold shared-filesystem profile can exceed the SDK's 10 s default.
    // This wait still consumes the existing policy time; it never extends it.
    initializeTimeoutMs: Math.max(1, Math.min(60_000, clock.deadline() - Date.now())),
    // Operator patches may add a provider; the product overlay is last and pins execution policy.
    patches: [...options.patches, fileURLToPath(new URL('../cordis.patch.yml', import.meta.url))],
    dshHome: home, processCwd: workspace, cwd: workspace, provider: options.provider, model: options.model,
    ...options.reasoning === undefined ? {} : { reasoningEffort: options.reasoning as DeepSeekHarnessOptions['reasoningEffort'] },
    env: {
      ...process.env, PYRUALEAN_DSH_READY_FILE: readyFile, PYRUALEAN_DSH_SESSION_ID: sessionId, PYRUALEAN_DSH_STATE_FILE: stateFile,
      PYRUALEAN_DSH_MODE: ready.mode,
      ATOMIC_RELAY_CAPABILITY: capability,
      PYRUALEAN_HOST_CONTROL_TOKEN: ready.mode === 'ptc' ? process.env[ready.host_control_token_env!] : undefined,
    },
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
  const cancelDeadline = clock.watch(() => {}, stop)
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
    // The robot host owns the shared workspace and its artifacts; never remove it.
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
  const ending = native?.events.findLast(event => event.type === 'turn/end')?.data.reason
  const finishReason = ending?.kind ?? native?.finishReason ?? null
  const errors = [
    ...failure ? [{ phase: 'sdk', ...failure }] : [],
    ...ending?.kind === 'error' ? [{ phase: 'request', name: 'SdkRequestError', message: ending.error.message, code: ending.error.code }] : [],
    ...cleanupErrors.map(error => ({ phase: 'cleanup', ...error })),
  ]
  const status = resultStatus(policy?.stop_reason, finishReason, errors.length > 0, cancellation)
  const exitCode = cancellation === 'signal' ? 130 : status === 'timeout' ? 124
    : status === 'planner_error' || cleanupErrors.length > 0 ? 1 : 0
  writeResult(out, {
    schema: 'pyrualean-dsh-result-v2', mode: ready.mode, episode_id: ready.episode_id, session_id: sessionId,
    status, finish_reason: finishReason, errors, policy, exit_code: exitCode,
    ...policy?.ptc_runtime ? { ptc_runtime: policy.ptc_runtime } : {},
    requested_route: { provider: options.provider, model: options.model, reasoning: options.reasoning ?? null },
    run_result: native, partial_notifications: native === null ? notifications : [], cancellation,
    cleanup: { host_closed: hostClosed, mcp_fiber_disposal: policy?.mcp_fiber_disposal ?? { state: 'unobserved' },
      mcp_transport_closure: 'unobservable', complete: hostClosed && cleanupErrors.length === 0 ? null : false,
      requires_python_drain: true, errors: cleanupErrors },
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
