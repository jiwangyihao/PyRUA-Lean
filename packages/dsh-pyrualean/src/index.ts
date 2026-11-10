import type { Context, Fiber } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-attachment'
import { credentialRef } from '@deepseek-ai/dsh-credentials'
import type {} from '@deepseek-ai/dsh-llm'
import * as McpClient from '@deepseek-ai/dsh-mcp-client'
import { NodePtcRuntime } from '@deepseek-ai/dsh-ptc-runtime-node'
import type {} from '@deepseek-ai/dsh-sandbox'
import type {} from '@deepseek-ai/dsh-sandbox-policy'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import type {} from '@deepseek-ai/dsh-tools'
import { realpath } from 'node:fs/promises'
import { basename, dirname, resolve } from 'node:path'
import { assertSurface, canonicalJson, EpisodeGate, isModelOutput, readReady } from './protocol.js'
import { armDeadline, disposeMcpFiber, errorRecord, outsideWorkspace, writeControl } from './lifecycle.js'
import type { ErrorRecord } from './lifecycle.js'
import { bearerAuthorization } from './credentials.js'
import { verifySandbox } from './sandbox.js'
import type { SandboxProbeRecord } from './sandbox.js'

export const name = 'pyrualean-episode'
export const inject = ['agents', 'tools', 'ptcRuntime', 'sandbox', 'sandboxPolicy', 'credentials', 'attachments', 'llm']

export interface Config { readyFile: string; sessionId: string; stateFile: string }
export const Config: z<Config> = z.object({
  readyFile: z.string().required(),
  sessionId: z.string().required(),
  stateFile: z.string().required(),
})

/** Policy only: the host owns the AgentLoop, execution, MCP, attachment and model paths. */
export async function apply(ctx: Context, config: Config): Promise<void> {
  const ready = await readReady(config.readyFile)
  const workspace = await realpath(process.cwd())
  outsideWorkspace(workspace, await realpath(config.readyFile))
  outsideWorkspace(workspace, resolve(await realpath(dirname(config.stateFile)), basename(config.stateFile)))
  if (!config.sessionId || resolve(config.readyFile) === resolve(config.stateFile)) throw new Error('PyRUA-Lean: invalid launch identity or control paths')
  const secret = process.env[ready.token_env]
  if (!secret || secret.trim().length === 0) throw new Error('PyRUA-Lean: robot token environment is empty')
  if (canonicalJson(ready).includes(secret)) throw new Error('PyRUA-Lean: readiness document contains the robot credential')
  if (!(ctx.ptcRuntime instanceof NodePtcRuntime) || ctx.ptcRuntime.retainsState || ctx.ptcRuntime.language !== 'typescript') {
    throw new Error('PyRUA-Lean requires the official nonpersistent Node PTC runtime')
  }
  if (ctx.sandboxPolicy.defaultMode !== 'read-only') throw new Error('PyRUA-Lean requires explicit read-only sandbox policy')

  const gate = new EpisodeGate(ready)
  let startupVerified = false
  let sandbox: SandboxProbeRecord | null = null
  let claimed = false
  let mcpFiber: Fiber | undefined
  const mcpDisposal: { state: 'not_started' | 'settled' | 'failed'; error: ErrorRecord | null } = { state: 'not_started', error: null }
  const persist = (): void => writeControl(config.stateFile, {
    ...gate.snapshot(), session_id: config.sessionId, startup_verified: startupVerified,
    sandbox_policy: 'read-only', sandbox, initial_image_count: ready.images.length,
    mcp_fiber_disposal: { ...mcpDisposal }, mcp_transport_closure: 'unobservable',
    mcp_observability: 'The published MCP API exposes no transport-close result; the parent must independently verify Python drain.',
  })
  persist()

  ctx.on('agent/created', async ({ agent, source, signal }) => {
    if (claimed || source !== 'startup' || agent.session.id !== config.sessionId) {
      throw new Error('PyRUA-Lean owns exactly one fresh Agent; resume, replacement and extra Agents are refused')
    }
    claimed = true
    // Root plugin injection does not grant service access to the raw Agent context.
    let scopeInitialized = false
    await agent.ctx.inject([...inject, 'systemPrompt', 'workingDirectory'], async (scope) => {
      if (scopeInitialized) {
        gate.close('surface_changed')
        agent.cancel({ kind: 'hook', reason: 'PyRUA-Lean scoped services changed' })
        throw new Error('PyRUA-Lean refuses to replay episode setup after scoped services change')
      }
      scopeInitialized = true
    scope.tools.restrict({ allow: [] })
    // A scoped official executor pins native PTC even if a trusted patch changed the root selection.
    scope.tools.setExecutor(new PtcExecutor(scope, { maxParallelSubCalls: 1 }, () => 1))
    const verifySurface = (): void => {
      assertSurface(ready, scope.tools.definitions(agent))
      if (scope.sandboxPolicy.resolve({ session: agent.session }).mode !== 'read-only') {
        throw new Error('PyRUA-Lean sandbox policy changed during the episode')
      }
    }
    scope.tools.guard(exec => {
      const denial = gate.admitTool(exec.name, exec.parent !== undefined)
      if (denial) return denial
      try { verifySurface() } catch { gate.close('surface_changed'); return 'PyRUA-Lean robot surface or sandbox policy changed' }
      if (mcpFiber === undefined || mcpFiber.uid === null) { gate.close('mcp_scope_unavailable'); return 'PyRUA-Lean MCP scope is unavailable' }
      return undefined
    })
    scope.on('agent/pre-step', async (_payload, next) => {
      if (gate.denial()) { persist(); return { kind: 'reject' } }
      const decision = await next()
      if (decision.kind === 'reject') return decision
      verifySurface()
      if (!gate.admitStep()) { persist(); return { kind: 'reject' } }
      persist()
      return decision
    })
    let attemptHasOutput = false
    // Only known pre-output failures may be re-issued; generic retries stay disabled.
    scope.on('agent/request-error', async ({ failure, signal }) => {
      if (attemptHasOutput) return undefined
      let pause: number | undefined
      if (failure.code === 'RATE_LIMIT') pause = gate.rateLimitPause()
      else if (failure.code === 'TRANSPORT' || failure.code === 'TIMEOUT' || failure.code === 'SERVER') pause = gate.transientPause()
      else return undefined
      persist()
      if (pause === undefined || signal.aborted) return undefined
      const completed = await new Promise<boolean>(resolve => {
        const settle = (completed: boolean): void => {
          clearTimeout(timer)
          clearInterval(check)
          signal.removeEventListener('abort', abort)
          resolve(completed)
        }
        const abort = (): void => settle(false)
        const timer = setTimeout(() => settle(true), Math.max(0, Math.min(pause, ready.deadline_ms - Date.now())))
        const check = setInterval(() => { if (gate.denial()) settle(false) }, 100)
        signal.addEventListener('abort', abort, { once: true })
        if (signal.aborted || gate.denial()) settle(false)
      })
      const denied = gate.denial()
      persist()
      if (!completed || signal.aborted || denied) return undefined
      return { kind: 'retry' }
    })
    scope.on('agent/assistant-stream', ({ frame }) => {
      if (frame.type === 'start') {
        attemptHasOutput = false
        gate.providerAttempts++
        if (gate.providerAttempts - gate.rateLimitedAttempts - gate.transientFailedAttempts > ready.max_turns) {
          gate.close('generation_limit')
          agent.cancel({ kind: 'hook', reason: 'PyRUA-Lean generation limit' })
        }
        persist()
      } else if (frame.type === 'chunk' && isModelOutput(frame.chunk)) {
        attemptHasOutput = true
      }
    })
    scope.on('tools/result', (exec, result) => {
      // Emit observers run synchronously before a serialized successor can enter.
      if (exec.name === 'run_code' || exec.parent !== undefined) gate.observe(exec.name, result)
      try { persist() } catch {
        gate.close('policy_record_failed')
        agent.cancel({ kind: 'hook', reason: 'PyRUA-Lean policy record failed' })
      }
      return undefined
    })

    const policy = scope.sandboxPolicy.resolve({ session: agent.session })
    if (policy.mode !== 'read-only') throw new Error('PyRUA-Lean requires read-only confinement')
    sandbox = await verifySandbox((argv, p, s) => scope.sandbox.confine(argv, p, s), { ...policy, mode: 'read-only' as const }, workspace, signal)
    persist()
    // Resolve only here, immediately before constructing the owned MCP client.
    // No resolved header is persisted in a patch, policy record, prompt or result.
    const credential = await ctx.credentials.resolve(credentialRef(ready.token_env))
    if (!credential || credential.value !== secret) throw new Error('PyRUA-Lean: robot credential reference does not resolve to the supplied episode secret')
    const authorization = bearerAuthorization(credential.value)
    const remaining = ready.deadline_ms - Date.now()
    if (remaining <= 0) throw new Error('PyRUA-Lean episode deadline expired during startup')
    const fiber = await scope.plugin(McpClient, {
      transport: 'streamable-http', serverName: 'pyrualean', url: ready.mcp_url,
      headers: { Authorization: authorization },
      failOnStartupError: true, reconnect: { enabled: false },
      toolCallTimeoutMs: Math.min(2_147_483_647, remaining),
    })
    mcpFiber = fiber
    if (fiber.uid === null) throw new Error('PyRUA-Lean MCP scope was disposed during startup')
    verifySurface()
    scope.effect(() => armDeadline(ready.deadline_ms, () => {
      gate.close('deadline')
      agent.cancel({ kind: 'hook', reason: 'PyRUA-Lean episode deadline' })
      try { persist() } catch { gate.close('policy_record_failed') }
    }))
    scope.effect(() => () => { if (!gate.embodied.terminal) gate.close('host_disposed'); persist() })
    ctx.effect(() => async () => {
      // Agent and root teardown may overlap. Join the public Fiber lifetime,
      // without treating its completion as proof of MCP transport closure.
      if (!gate.embodied.terminal) gate.close('host_disposed')
      agent.cancel({ kind: 'disposed' })
      try {
        await agent.whenIdle()
        await disposeMcpFiber(fiber)
        mcpDisposal.state = 'settled'
      } catch (error) {
        mcpDisposal.state = 'failed'
        mcpDisposal.error = errorRecord(error)
        throw error
      } finally { persist() }
    })
    startupVerified = true
    persist()
    })
    return undefined
  })
  ctx.on('agent/disposed', ({ agent }) => { if (agent.session.id === config.sessionId) persist() })
}
