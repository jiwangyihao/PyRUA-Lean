import type { Context, Fiber } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-attachment'
import { credentialRef } from '@deepseek-ai/dsh-credentials'
import type {} from '@deepseek-ai/dsh-llm'
import * as McpClient from '@deepseek-ai/dsh-mcp-client'
import type {} from '@deepseek-ai/dsh-sandbox'
import type {} from '@deepseek-ai/dsh-sandbox-policy'
import { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import type {} from '@deepseek-ai/dsh-tools'
import { realpath } from 'node:fs/promises'
import { basename, dirname, resolve } from 'node:path'
import { Agent, getGlobalDispatcher, setGlobalDispatcher } from 'undici'
import { assertSurface, containsPhysicalAction, dispatchLogContent, EpisodeGate, feedbackText, interfaceTools, pngBytes, readReady, successfulFinish, surfaceInterface } from './protocol.js'
import type { RobotReady } from './protocol.js'
import { disposeMcpFiber, errorRecord, forgetCompletedProgram, hostControl, outsideWorkspace, PolicyClock, rememberCompletedProgram, writeControl } from './lifecycle.js'
import type { ErrorRecord } from './lifecycle.js'
import type { HostOperation, HostResponses, ProgramEnd } from './lifecycle.js'
import type { ToolExecutor, ToolRunContext } from '@deepseek-ai/dsh-tools'
import { bearerAuthorization } from './credentials.js'
import { verifySandbox } from './sandbox.js'
import type { SandboxProbeRecord } from './sandbox.js'
import { DeployedPythonPtcRuntime, DIRECT_INTERFACE_REPORT, feedbackStyle, INTERFACE_VARIANTS, InterfaceNodePtcRuntime, isInterfaceVariant, sdkVariant, verifyPtcRuntime } from './variants.js'
import type { PtcRuntimeReport, PtcVariant, SdkVariant } from './variants.js'
import { pythonPrelude, typescriptPrelude } from './prelude.js'
import { directTools, InjectedRoboExecutor, injectedSdkText, robotTool } from './interface.js'
import { attachOptionalExtensions } from './extensions.js'
import { codeEvolutionFor, system1For } from './optional-executors.js'
import { RobotWire } from './wire.js'
export const name = 'pyrualean-episode'
export const inject = ['agents', 'tools', 'sandbox', 'sandboxPolicy', 'credentials', 'attachments', 'llm']

export interface Config { readyFile: string; sessionId: string; stateFile: string }
export const Config: z<Config> = z.object({
  readyFile: z.string().required(),
  sessionId: z.string().required(),
  stateFile: z.string().required(),
})

export interface TransportState {
  dispatcher: 'undici-agent'
  headers_timeout_ms: number
  body_timeout_ms: number
  previous: {
    dispatcher: string
    headers_timeout_ms: number | null
    body_timeout_ms: number | null
  }
}

let configuredTransport: TransportState | undefined

/** Remove fetch's fixed 300-second limits; PolicyClock still owns cancellation. */
export function configureTransport(
  ready: Pick<RobotReady, 'absolute_deadline_ms'>, now = Date.now(),
): TransportState {
  if (configuredTransport) return configuredTransport
  const previous = getGlobalDispatcher()
  // Pinned undici 8 stores Agent constructor options under this private symbol.
  // Unknown dispatchers have no public timeout introspection: record null, not guesses.
  const key = Object.getOwnPropertySymbols(previous).find(key => key.description === 'options')
  const options: Agent.Options | undefined = previous instanceof Agent && key ? Reflect.get(previous, key) : undefined
  const timeout = Math.max(1, Math.min(2_147_483_647, ready.absolute_deadline_ms - now))
  setGlobalDispatcher(new Agent({ headersTimeout: timeout, bodyTimeout: timeout }))
  configuredTransport = {
    dispatcher: 'undici-agent', headers_timeout_ms: timeout, body_timeout_ms: timeout,
    previous: {
      dispatcher: previous.constructor.name,
      headers_timeout_ms: options ? options.headersTimeout ?? 300_000 : null,
      body_timeout_ms: options ? options.bodyTimeout ?? 300_000 : null,
    },
  }
  return configuredTransport
}

/** Register the official waterfalls; helpers are exported for local hook fixtures. */
export function installExecutionHooks(
  scope: Context, gate: EpisodeGate,
  control: <O extends HostOperation>(operation: O) => Promise<HostResponses[O]>,
  persist: () => void,
  fail: (reason: string) => void,
  variant: SdkVariant | null = 'per-call',
): void {
  const programs = new WeakMap<symbol, { cell: number; started: number; elapsed: number; end?: ProgramEnd }>()
  scope.on('tools/execute', async (exec, next) => {
    if (gate.ready.mode === 'ptc' && exec.name === 'run_code' && exec.parent === undefined) {
      const speculative = gate.takeSpeculative(exec.callId)
      forgetCompletedProgram(gate.ready)
      let begin
      try { begin = await control('program_begin') }
      catch (error) { fail('host_control_failed'); throw error }
      const record = { cell: ++gate.runCodeCalls, started: performance.now(), elapsed: 0, end: undefined as ProgramEnd | undefined }
      programs.set(exec.token, record)
      try {
        if (begin.program !== record.cell) { fail('host_control_failed'); throw new Error('Host program index disagrees with run_code index') }
        gate.executions = begin.executions_used
        if (speculative && (begin.budget_exhausted || !gate.canExecuteSpeculative())) throw new Error('Speculative execution gate closed before program dispatch')
        persist()
        return await next()
      } finally {
        try {
          record.end = await control('program_end')
          record.elapsed = (performance.now() - record.started) / 1000
          if (record.end.program !== begin.program) throw new Error('Host program end identity mismatch')
          rememberCompletedProgram(gate.ready, record.end)
          gate.executions = record.end.executions_used
          if (speculative && record.end.counted) gate.admittedSpeculativeExecutions++
          persist()
        } catch (error) { fail('host_control_failed'); throw error }
      }
    }
    const result = await next()
    if (!gate.selfRecording && exec.name === gate.finishName && successfulFinish(gate.ready, result, exec.arguments)) {
      // 0.2.2-rc.1 passes its registry-owned ToolRunContext to this waterfall.
      // Re-author the success so normalization samples concludeTurn's marker.
      const run = exec as ToolRunContext
      if (typeof run.concludeTurn !== 'function') throw new Error('SDK lacks tool turn conclusion')
      run.concludeTurn()
      return { ...result }
    }
    return result
  })
  scope.on('tools/post-execute', async (exec, result, next) => {
    if (gate.ready.mode !== 'ptc') return next()
    if (exec.parent !== undefined) {
      if (result.content.some(block => block.type === 'image')) {
        fail('invalid_robot_response')
        return { kind: 'block', feedback: [{ type: 'text', text: 'Nested robot images violate the program-end image contract' }] }
      }
      const decision = await next()
      if (decision.kind === 'accept' && decision.content?.some(block => block.type === 'image')) {
        fail('invalid_robot_response')
        return { kind: 'block', feedback: [{ type: 'text', text: 'Nested robot images violate the program-end image contract' }] }
      }
      return decision
    }
    if (exec.name !== 'run_code') return next()
    const decision = await next()
    if (decision.kind !== 'accept') return decision
    const record = programs.get(exec.token)
    if (!record?.end) return decision
    programs.delete(exec.token)
    const images = record.end.images
    const refs = images.length ? await scope.attachments.saveImages(images.map(image => ({
      data: pngBytes(image.data), mediaType: image.mimeType, name: image.name,
    }))) : []
    // Replace only the executor's original content; retain additions from inner waterfalls.
    const contentKey = (block: (typeof result.content)[number]): string => {
      if (block.type === 'text') return `text:${block.text}`
      if (block.type === 'image' && block.attachment?.attachmentId) return JSON.stringify(['image', block.attachment.attachmentId, block.attachment.name ?? ''])
      return JSON.stringify(block)
    }
    const original = new Set(result.content.map(contentKey))
    const extras = (decision.content ?? []).filter(block => !original.has(contentKey(block)))
    const seen = new Set<string>()
    return { kind: 'accept', content: [
      { type: 'text' as const, text: feedbackText(record.cell, result, record.elapsed, images, record.end.image_errors, feedbackStyle(variant)) },
      ...refs.map(attachment => ({ type: 'image' as const, attachment })),
      ...extras,
    ].filter(block => {
      const key = contentKey(block)
      if (seen.has(key)) return false
      seen.add(key)
      return true
    }), ...(decision.additionalContexts ? { additionalContexts: decision.additionalContexts } : {}) }
  })
  if (gate.ready.mode === 'ptc') {
    scope.on('tools/ptc-dispatch-log', async (_dispatch, next) => dispatchLogContent(await next()))
  }
}

const OPTIONAL_RUN_CODE_CONTROLS = ['timeoutMs', 'sandbox_permissions', 'justification'] as const

/** Strip explicit JSON null and strict-schema no-op default sandbox controls on optional PTC control keys. */
export function stripNullRunCodeControls(executor: ToolExecutor, activeSandboxMode?: () => string | undefined): ToolExecutor {
  return {
    ...(executor.sections ? { sections: executor.sections } : {}),
    describe: tools => executor.describe(tools),
    execute: input => {
      const currentMode = activeSandboxMode?.()
      return executor.execute({
        ...input,
        calls: input.calls.map(call => {
          if (call.name !== 'run_code') return call
          let parsed: unknown
          try { parsed = JSON.parse(call.arguments) } catch { return call }
          if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return call
          const record = parsed as Record<string, unknown>
          const blankJustification = typeof record.justification === 'string' && record.justification.trim().length === 0
          const noJustification = record.justification === undefined || record.justification === null || blankJustification
          const noOpSandboxDefault = typeof currentMode === 'string' && record.sandbox_permissions === currentMode && noJustification
          const dropKeys = new Set<string>()
          for (const key of OPTIONAL_RUN_CODE_CONTROLS) {
            if (record[key] === null) dropKeys.add(key)
          }
          if (noOpSandboxDefault) {
            dropKeys.add('sandbox_permissions')
            if (blankJustification) dropKeys.add('justification')
          } else if (blankJustification && (record.sandbox_permissions === undefined || record.sandbox_permissions === null)) {
            dropKeys.add('justification')
          }
          if (!dropKeys.size) return call
          const normalized: Record<string, unknown> = {}
          for (const [key, value] of Object.entries(record)) {
            if (dropKeys.has(key)) continue
            normalized[key] = value
          }
          return { ...call, arguments: JSON.stringify(normalized) }
        }),
      })
    },
  }
}

/** Shared by installed registered/injected/MCP hosts and their local integration fixtures. */
export function admissionHost(
  gate: EpisodeGate, clock: Pick<PolicyClock, 'refreshFresh'>, verifySurface: () => void,
  persist: () => void, language: 'typescript' | 'python',
  evolution?: { readonly repoDir?: string; readonly layers?: readonly string[] },
) {
  const actionOptions = {
    workspace: gate.ready.workspace,
    ...(evolution?.repoDir ? { evolutionRepoDir: evolution.repoDir } : {}),
    ...(evolution?.layers?.length ? { evolutionLayers: evolution.layers } : {}),
  }
  const isActionProgram = (code: string): boolean => containsPhysicalAction(gate.ready, code, language, actionOptions)
  return {
    canExecute: () => gate.canExecuteSpeculative(),
    remainingTimeMs: () => Math.max(0, gate.effectiveDeadline() - Date.now()),
    isActionProgram,
    shouldPrewrite: (_input: unknown, code: string) => gate.canExecuteSpeculative()
      // Reserve a program for the candidate and leave a useful minimum overlap window.
      && gate.executions + 1 < gate.ready.max_executions && gate.effectiveDeadline() - Date.now() >= 2000
      && isActionProgram(code),
    async beforeSpeculativeExecute(signal: AbortSignal, callId: string): Promise<boolean> {
      signal.throwIfAborted()
      try {
        gate.updateClock(await clock.refreshFresh(signal))
        signal.throwIfAborted()
        verifySurface()
      } catch {
        // Missing clock/surface evidence must never inherit a previous approval.
        persist()
        return false
      }
      persist()
      if (signal.aborted || !gate.canExecuteSpeculative()) return false
      gate.reserveSpeculative(callId)
      return true
    },
    // ready.prompt already carries the task and its API reference; do not append the reference a second time.
    prewriteContext: gate.ready.prompt,
  }
}

/** Policy only: the official host owns inference, execution and attachment admission. */
export async function apply(ctx: Context, config: Config): Promise<void> {
  const ready = await readReady(config.readyFile)
  const variant = sdkVariant(ready.mode)
  const iface = surfaceInterface(ready)
  const spec = isInterfaceVariant(variant) ? INTERFACE_VARIANTS[variant] : undefined
  const manifestDataMode = (ready.surface_manifest.interface as { data_mode?: string } | undefined)?.data_mode
  if (iface !== (variant === 'native' ? 'native' : spec ? spec.interface : 'mcp') || spec && manifestDataMode !== spec.data_mode) {
    throw new Error('Ready surface interface disagrees with the SDK variant')
  }
  const transport = configureTransport(ready)
  const workspace = await realpath(ready.workspace)
  if (await realpath(process.cwd()) !== workspace) throw new Error('PyRUA-Lean host cwd must equal ready.workspace')
  outsideWorkspace(workspace, resolve(await realpath(dirname(config.stateFile)), basename(config.stateFile)))
  if (!config.sessionId || resolve(config.readyFile) === resolve(config.stateFile)) throw new Error('Invalid launch identity or control paths')
  const capability = process.env[ready.capability_env]
  const controlToken = ready.host_control_token_env ? process.env[ready.host_control_token_env] : undefined
  const robotToken = process.env.PYRUALEAN_ROBOT_TOKEN
  if (robotToken !== undefined && (robotToken === capability || robotToken === controlToken || !robotToken.trim())) throw new Error('Robot MCP requires a distinct nonempty credential')
  if (!capability?.trim() || ready.mode === 'ptc' && !controlToken?.trim()) throw new Error('Missing episode capabilities')
  bearerAuthorization(capability)
  const readyWire = JSON.stringify(ready)
  if ([capability,controlToken,robotToken].some(secret => secret && readyWire.includes(secret))) throw new Error('Readiness contains a capability')
  if (ctx.sandboxPolicy.defaultMode !== 'workspace-write') throw new Error('PyRUA-Lean requires workspace-write sandbox policy')

  const gate = new EpisodeGate(ready)
  const clock = new PolicyClock(ready, capability)
  let startupVerified = false
  let sandbox: SandboxProbeRecord | null = null
  let runtimeReport: PtcRuntimeReport | null = null
  let claimed = false
  let mcpFiber: Fiber | undefined
  let robotWire: RobotWire | undefined
  let robotWireClosed = false
  const activity = { schema: 'pyrualean-admission-interval-v1', clock: 'process.hrtime.bigint', pid: process.pid,
    first_admission_ns: null as string | null, last_admission_ns: null as string | null }
  const mcpDisposal: { state: 'not_started' | 'settled' | 'failed'; error: ErrorRecord | null } = { state: 'not_started', error: null }
  const persist = (): void => writeControl(config.stateFile, {
    ...gate.snapshot(), session_id: config.sessionId, startup_verified: startupVerified,
    sandbox_policy: 'workspace-write', sandbox, initial_image_count: ready.images.length, activity: { ...activity },
    transport,
    ...runtimeReport ? { ptc_runtime: runtimeReport } : {},
    mcp_fiber_disposal: { ...mcpDisposal }, mcp_transport_closure: 'unobservable',
  })
  persist()

  ctx.on('agent/created', async ({ agent, source, signal }) => {
    const evolution = ready.mode === 'ptc' ? codeEvolutionFor(ctx) : undefined
    const system1 = ready.mode === 'ptc' ? system1For(ctx) : undefined
    // A compiler child has its own native structured-output-only policy. Never
    // install robot transport, credentials or a second EpisodeGate on that child.
    if (evolution?.ownsChild(agent.id)) return undefined
    if (claimed || source !== 'startup' || agent.session.id !== config.sessionId) {
      throw new Error('PyRUA-Lean owns exactly one fresh Agent')
    }
    claimed = true
    let scopeInitialized = false
    await agent.ctx.inject([...inject, 'systemPrompt', 'workingDirectory', ...ready.mode === 'ptc' ? ['ptcRuntime'] : []], async scope => {
      const fail = (reason: string): void => {
        gate.close(reason)
        agent.cancel({ kind: 'hook', reason: `PyRUA-Lean ${reason}` })
        persist()
      }
      if (scopeInitialized) { fail('surface_changed'); throw new Error('Refusing to replay scoped setup') }
      scopeInitialized = true
      scope.tools.restrict({ allow: [] })
      const repoTools = new Map<string, import('@deepseek-ai/dsh-tools').ToolDefinition>()
      for (const definition of evolution?.repositoryTools() ?? []) {
        if (gate.names.includes(definition.name)) throw new Error('Repository tool collides with robot capability')
        scope.tools.register(definition)
        repoTools.set(definition.name, scope.tools.get(definition.name, agent)!)
      }
      if (ready.mode === 'ptc') {
        const runtime = scope.ptcRuntime
        runtimeReport = verifyPtcRuntime(runtime, variant as PtcVariant)
        const executor = new PtcExecutor(evolution?.executionScope(scope) ?? scope, { maxParallelSubCalls: 1 }, () => 1)
        if (spec) {
          const slot = runtime instanceof InterfaceNodePtcRuntime || runtime instanceof DeployedPythonPtcRuntime ? runtime.prelude : null
          if (!slot) throw new Error('Interface variant runtime cannot install its prelude')
          slot.install(spec.language === 'python' ? pythonPrelude(spec.data_mode)
            : typescriptPrelude(interfaceTools(ready), spec.interface === 'injected'))
        }
        const robotExecutor = stripNullRunCodeControls(
          spec?.interface === 'injected' ? new InjectedRoboExecutor(executor, injectedSdkText(interfaceTools(ready))) : executor,
          () => scope.sandboxPolicy?.resolve({ session: agent.session })?.mode ?? runtime.sandboxMode,
        )
        const compiler = evolution?.wrapExecutor(robotExecutor, scope) ?? robotExecutor
        scope.tools.setExecutor(system1?.wrapExecutor(compiler,
          admissionHost(gate, clock, () => verifySurface(), persist, spec?.language ?? 'typescript', evolution)) ?? compiler)
      } else if (variant === 'native') {
        runtimeReport = { ...DIRECT_INTERFACE_REPORT, tools: ['finish', 'python'] }
      }
      const verifySurface = (): void => {
        const definitions = scope.tools.definitions(agent)
        for (const owned of repoTools.values()) if (!definitions.includes(owned)) throw new Error('Repository tool changed or disappeared')
        assertSurface(ready, definitions.filter(tool => repoTools.get(tool.name) !== tool))
        const policy = scope.sandboxPolicy.resolve({ session: agent.session })
        if (policy.mode !== 'workspace-write' || resolve(policy.workspaceRoot) !== workspace || policy.additionalWritableRoots?.length) {
          throw new Error('PyRUA-Lean sandbox policy changed')
        }
      }
      scope.tools.guard(exec => {
        const denial = exec.parent !== undefined && repoTools.has(exec.name) ? gate.denial() : gate.admitTool(exec.name, exec.parent !== undefined)
        if (denial) return denial
        try { verifySurface() } catch { fail('surface_changed'); return 'Episode surface or sandbox changed' }
        const transportOpen = iface === 'mcp' ? mcpFiber !== undefined && mcpFiber.uid !== null : robotWire !== undefined && !robotWireClosed
        if (!transportOpen) { fail('mcp_scope_unavailable'); return 'Robot transport unavailable' }
        return undefined
      })
      scope.on('agent/pre-step', async (_payload, next) => {
        gate.updateClock(await clock.refresh(signal))
        if (gate.denial()) { persist(); return { kind: 'reject' } }
        const decision = await next()
        if (decision.kind === 'reject') return decision
        verifySurface()
        if (!gate.admitStep()) { persist(); return { kind: 'reject' } }
        const admittedAt = process.hrtime.bigint().toString()
        activity.first_admission_ns ??= admittedAt
        activity.last_admission_ns = admittedAt
        persist()
        return decision
      })
      installExecutionHooks(scope, gate, operation => hostControl(ready, controlToken!, operation), persist, fail, variant)
      scope.on('tools/result', (exec, result) => {
        gate.observe(exec.name, result, exec.arguments)
        const denied = gate.denial() ?? (gate.embodied.terminal ? gate.embodied.reason ?? 'backend_terminal' : undefined)
        if (denied) system1?.cancelAdmission(agent.id, denied)
        try { persist() } catch { fail('policy_record_failed') }
        return undefined
      })

      const policy = scope.sandboxPolicy.resolve({ session: agent.session })
      if (policy.mode !== 'workspace-write' || resolve(policy.workspaceRoot) !== workspace || policy.additionalWritableRoots?.length) {
        throw new Error('PyRUA-Lean requires workspace-write confinement rooted at ready.workspace')
      }
      sandbox = await verifySandbox((argv, p, s) => scope.sandbox.confine(argv, p, s), { ...policy, mode: 'workspace-write' as const }, workspace, signal, ready.out_dir)
      persist()
      const credential = await ctx.credentials.resolve(credentialRef(ready.capability_env))
      if (!credential || credential.value !== capability) throw new Error('Relay capability does not resolve to supplied secret')
      if (ready.mode === 'ptc') await hostControl(ready, controlToken!, 'claim')
      gate.updateClock(await clock.refresh(signal))
      if (gate.denial()) throw new Error('Episode deadline expired during startup')
      let closeTransport: () => Promise<void>
      if (iface === 'mcp') {
        const remaining = ready.absolute_deadline_ms - Date.now()
        const fiber = await scope.plugin(McpClient, {
          transport: 'streamable-http', serverName: 'pyrualean', url: ready.mcp_url,
          ...(robotToken === undefined ? {} : {headers: {Authorization:bearerAuthorization(robotToken)}}),
          failOnStartupError: true, reconnect: { enabled: false },
          toolCallTimeoutMs: Math.min(2_147_483_647, Math.max(1, remaining)),
        })
        mcpFiber = fiber
        if (fiber.uid === null) throw new Error('MCP scope was disposed during startup')
        closeTransport = () => disposeMcpFiber(fiber)
      } else {
        // Interface v3: the host endpoint is a private transport; only bare-named tools are registered.
        const opened = await RobotWire.connect(ready.mcp_url, ready.absolute_deadline_ms, robotToken)
        robotWire = opened
        const interruptActive = ready.mode === 'ptc' && controlToken
          ? () => hostControl(ready, controlToken, 'interrupt_action')
          : undefined
        const definitions = iface === 'native' ? directTools(scope, ready, opened)
          : interfaceTools(ready).map(tool => robotTool(tool, gate, opened, interruptActive))
        for (const definition of definitions) scope.tools.register(definition)
        closeTransport = async () => { robotWireClosed = true; await opened.close() }
      }
      verifySurface()
      scope.effect(() => attachOptionalExtensions(ctx, scope, ready, variant, iface, {hostControlToken:controlToken}))
      scope.effect(() => clock.watch(state => {
        gate.updateClock(state)
        try { persist() } catch { fail('policy_record_failed') }
      }, fail))
      ctx.effect(() => async () => {
        agent.cancel({ kind: 'disposed' })
        try {
          await agent.whenIdle()
          await closeTransport()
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
