import { AsyncLocalStorage } from 'node:async_hooks'
import { symbols } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { ToolBatchInput, ToolBatchResult, ToolDispatchExecution, ToolExecutor } from '@deepseek-ai/dsh-tools'
import type { PtcSystem1Service, System1EvaluateInput } from './types.js'

type ExecutorProgram = NonNullable<System1EvaluateInput['executorProgram']>

interface ActiveProgram {
  readonly agent: Agent
  readonly session: Agent['session']
  readonly agentId: string
  readonly sessionId: string
  readonly callId: string
  readonly name: string
  readonly arguments: string
  readonly signal: AbortSignal
  active: boolean
  token?: symbol
}

export interface AdmittedExecutorDispatch {
  readonly callId: string
  /** Undefined means the granted batch was revoked or changed before submission. */
  execute(): Promise<ToolBatchResult | undefined>
  dispose(): void
}

/** Cordis may expose the same owner through a service-return proxy. */
export function executionOwner<T>(value: T): T {
  while (value && (typeof value === 'object' || typeof value === 'function')) {
    const original = (value as Record<symbol, T | undefined>)[symbols.original]
    if (original === undefined) return value
    value = original
  }
  return value
}

/** Private dispatch authority, never inferred from a call ID or the parent transcript. */
class AdmittedExecutorPrograms {
  private readonly scope = new AsyncLocalStorage<ActiveProgram>()
  private readonly active = new Map<string, ActiveProgram>()

  cancel(agentId: string): void {
    const program = this.active.get(agentId)
    if (program) program.active = false
    this.active.delete(agentId)
  }

  dispose(): void {
    for (const program of this.active.values()) program.active = false
    this.active.clear()
  }

  /** Snapshot the granted invocation before subsequent host/prewriter callbacks can run. */
  prepare(executor: ToolExecutor, input: ToolBatchInput): AdmittedExecutorDispatch {
    const agent = executionOwner(input.agent!)
    const session = executionOwner(agent.session)
    const agentId = agent.id
    const toolSet = input.toolSet
    const { id: callId, name, arguments: argumentsJson } = input.calls[0]!
    const program: ActiveProgram = { agent, session, agentId, sessionId: session.id, callId, name,
      arguments: argumentsJson, signal: input.signal, active: false }
    this.cancel(agentId)
    this.active.set(agentId, program)
    const dispose = (): void => {
      program.active = false
      if (this.active.get(agentId) === program) this.active.delete(agentId)
    }
    return {
      callId,
      execute: async () => {
        // Host callbacks can run after the grant. Never submit a revoked or
        // changed batch and then merely omit its provenance from the monitor.
        const call = input.calls[0]
        if (this.active.get(agentId) !== program || program.signal.aborted || input.signal !== program.signal
          || !input.agent || executionOwner(input.agent) !== agent || executionOwner(input.agent.session) !== session
          || input.toolSet !== toolSet || input.log !== undefined || input.maxParallelToolCalls !== 1
          || input.calls.length !== 1 || call?.type !== 'tool-call' || call.id !== callId
          || call.name !== name || call.arguments !== argumentsJson) {
          dispose()
          program.signal.throwIfAborted()
          return undefined
        }
        program.active = true
        try { return await this.scope.run(program, () => executor.execute(input)) }
        finally { dispose() }
      },
      dispose,
    }
  }

  capture(exec: ToolDispatchExecution): (() => ExecutorProgram | undefined) | undefined {
    const program = this.scope.getStore()
    if (!program?.active || program.signal.aborted || exec.signal.aborted || program.token !== undefined
      || exec.parent !== undefined || !exec.agent || exec.callId !== program.callId || exec.name !== program.name
      || executionOwner(exec.agent) !== program.agent || exec.agent.id !== program.agentId
      || executionOwner(exec.agent.session) !== program.session || exec.agent.session.id !== program.sessionId) return undefined
    let argumentsJson: string | undefined
    try { argumentsJson = typeof exec.arguments === 'string' ? exec.arguments : JSON.stringify(exec.arguments) }
    catch { return undefined }
    if (argumentsJson !== program.arguments) return undefined
    program.token = exec.token
    const descriptor: ExecutorProgram = Object.freeze({ origin: 'system1-admission', callId: exec.callId,
      name: exec.name, arguments: argumentsJson })
    return () => program.active && !program.signal.aborted && !exec.signal.aborted
      && executionOwner(exec.agent!) === program.agent && exec.agent!.id === program.agentId
      && executionOwner(exec.agent!.session) === program.session && exec.agent!.session.id === program.sessionId
      ? descriptor : undefined
  }
}

const programs = new WeakMap<PtcSystem1Service, AdmittedExecutorPrograms>()

export function admittedExecutorPrograms(service: PtcSystem1Service): AdmittedExecutorPrograms {
  let value = programs.get(service)
  if (!value) { value = new AdmittedExecutorPrograms(); programs.set(service, value) }
  return value
}
