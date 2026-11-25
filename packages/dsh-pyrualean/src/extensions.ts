import type { Context } from '@deepseek-ai/cordis'
import { injectedSdkText } from './interface.js'
import { interfaceTools } from './protocol.js'
import type { RobotReady, SurfaceInterfaceName } from './protocol.js'
import { INTERFACE_VARIANTS, isInterfaceVariant } from './variants.js'
import type { SdkVariant } from './variants.js'
import { actionSnapshot, completedProgram, hostControl, rememberActionSnapshot, snapshotOptions } from './lifecycle.js'
import type { ObservationSnapshot, SnapshotIdentity, SnapshotOptions } from './lifecycle.js'
import { isRecord } from './type-guard.js'

interface CaptureContext {
  exec: { token: symbol }
  result: unknown
  signal: AbortSignal
}
interface Observation {
  state?: unknown
  images?: ObservationSnapshot['images']
  note?: string
  captureError?: string
  terminal?: boolean
  program?: number
  sequence?: number
}

function capturedAction({ exec, result }: Pick<CaptureContext, 'exec' | 'result'>): SnapshotIdentity | undefined {
  if (actionSnapshot(exec)) return actionSnapshot(exec)
  if (isRecord(result)) {
    if (isRecord(result.value)) rememberActionSnapshot(exec, result.value.structuredContent)
    if (!actionSnapshot(exec) && Array.isArray(result.content)) {
      for (const block of result.content) {
        if (!isRecord(block) || block.type !== 'text' || typeof block.text !== 'string') continue
        try { rememberActionSnapshot(exec, JSON.parse(block.text)) } catch { /* Non-JSON tool text is not action evidence. */ }
      }
    }
  }
  return actionSnapshot(exec)
}

interface OptionalSystem1Service {
  readonly config?: { observation?: SnapshotOptions; failClosed?: boolean; rootToolName?: string }
  registerObservationProvider?(owner: string, capture: (signal: AbortSignal) => Promise<Observation>): () => void
  registerMonitoredActions(
    owner: string,
    specs: ReadonlyArray<{
      toolName: string
      actionKind?: string
      description?: string
      match?: (args: Record<string, unknown>) => boolean
      isAction?: (ctx: CaptureContext) => boolean
      captureObservation?: (ctx: CaptureContext) => Promise<Observation | undefined>
    }>,
  ): () => void
}

interface OptionalCodeEvolutionService {
  registerPrimitiveContract(contract: {
    owner: string
    language: 'python' | 'typescript'
    globalName: string
    declarationText: string
    apiReference?: string
    toolNames: readonly string[]
    callConvention?: 'named-object' | 'positional' | 'any'
  }): () => void
}

/**
 * Thin optional integration with sibling standalone plugins (`dsh-ptc-system1` and
 * `dsh-code-evolution`). Performs a duck-typed Cordis lookup so `dsh-pyrualean`
 * has zero hard dependency and zero behavioral change when neither plugin is installed.
 */
export function attachOptionalExtensions(
  ctx: Context,
  scope: Context,
  ready: RobotReady,
  variant: SdkVariant | null,
  iface: SurfaceInterfaceName,
  options: { hostControlToken?: string } = {},
): () => void {
  const disposers: Array<() => void> = []

  const system1 = (ctx.get('ptcSystem1' as never) ?? scope.get('ptcSystem1' as never)) as OptionalSystem1Service | undefined
  if (system1 && typeof system1.registerMonitoredActions === 'function' && ready.mode === 'ptc') {
    const captureOptions = snapshotOptions(system1.config?.observation)
    const rootTool = system1.config?.rootToolName ?? 'run_code'
    const token = options.hostControlToken ?? ''
    const requestSnapshot = (signal: AbortSignal, identity?: SnapshotIdentity) => hostControl(ready, token, 'observe_snapshot', {
      signal, options: captureOptions, ...identity,
    })
    const capture = async (signal: AbortSignal, identity?: SnapshotIdentity, expectedProgram?: number): Promise<Observation> => {
      try {
        const snapshot = await requestSnapshot(signal, identity)
        if (expectedProgram !== undefined && snapshot.program !== expectedProgram) {
          throw new Error(`Final snapshot program ${snapshot.program} does not match completed program ${expectedProgram}`)
        }
        const missing = snapshot.state === undefined || snapshot.state === null || captureOptions.mode === 'vision'
          && (!snapshot.images.length || snapshot.images.length !== snapshot.configured_cameras.length)
        const diagnostic = snapshot.note || (missing ? 'System 1 snapshot is missing state or configured camera images' : undefined)
        let state = snapshot.state
        if (ready.vla_enabled === false && isRecord(state)) {
          // Only explicit host configuration makes this one VLA-specific flag inapplicable.
          // Keep every physical fault, terminal bit and capture error unchanged.
          const { vla_desync: _inapplicable, ...physicalState } = state
          state = { ...physicalState, vla_enabled: false }
        }
        return {
          ...(state === undefined ? {} : { state }),
          images: snapshot.images, terminal: snapshot.terminal,
          program: snapshot.program, sequence: snapshot.sequence,
          ...(snapshot.note ? { note: snapshot.note } : {}),
          ...(diagnostic ? { captureError: diagnostic, note: diagnostic } : {}),
        }
      } catch (error) {
        const diagnostic = `System 1 observation capture failed: ${error instanceof Error ? error.message : String(error)}`
        return { note: diagnostic, captureError: diagnostic }
      }
    }
    const captureObservation = (context: CaptureContext): Promise<Observation> => {
      const identity = capturedAction(context)
      if (!identity) return Promise.resolve({ note: 'Missing host action snapshot identity', captureError: 'Missing host action snapshot identity' })
      return capture(context.signal, identity)
    }
    const isAction = (context: CaptureContext): boolean => capturedAction(context) !== undefined
    const diagnostics = new WeakMap<symbol, string>()
    // Opt in before the first action. Pending initial frames are expected; transport/negotiation failures are not.
    disposers.push(scope.on('tools/execute', async (exec, next) => {
      if (exec.name === rootTool && exec.parent === undefined) {
        try { await requestSnapshot(exec.signal) }
        catch (error) {
          const diagnostic = `System 1 snapshot initialization failed: ${error instanceof Error ? error.message : String(error)}`
          diagnostics.set(exec.token, diagnostic)
          if (system1.config?.failClosed !== false) throw new Error(diagnostic)
        }
      }
      return next()
    }))
    disposers.push(scope.on('tools/post-execute', async (exec, result, next) => {
      const decision = await next()
      const diagnostic = diagnostics.get(exec.token)
      if (!diagnostic || decision.kind !== 'accept') return decision
      diagnostics.delete(exec.token)
      return { kind: 'accept', content: [...(decision.content ?? result.content), { type: 'text', text: `[System 1 Observation]\n${diagnostic}` }],
        ...(decision.additionalContexts ? { additionalContexts: decision.additionalContexts } : {}) }
    }))
    if (system1.registerObservationProvider) disposers.push(system1.registerObservationProvider('pyrualean-episode', signal => {
      const expectedProgram = completedProgram(ready)
      if (expectedProgram === undefined) {
        const diagnostic = 'No completed host program is available for final observation'
        return Promise.resolve({ note: diagnostic, captureError: diagnostic })
      }
      return capture(signal, undefined, expectedProgram)
    }))

    if (iface === 'registered' || iface === 'injected') {
      const actionSpecs = interfaceTools(ready)
        .filter(tool => tool.kind === 'method')
        .map(tool => ({
          toolName: tool.name,
          actionKind: 'robot_action',
          description: tool.description || tool.signature,
          isAction, captureObservation,
        }))
      if (actionSpecs.length) {
        disposers.push(system1.registerMonitoredActions('pyrualean-episode', actionSpecs))
      }
    } else {
      disposers.push(
        system1.registerMonitoredActions('pyrualean-episode', [
          {
            toolName: 'mcp__pyrualean__robot_call',
            actionKind: 'robot_action',
            description: 'Robot primitive invocation via MCP robot_call',
            match: args => typeof args.method === 'string',
            isAction, captureObservation,
          },
        ]),
      )
    }
  }

  const codeEvolution = (ctx.get('codeEvolution' as never) ?? scope.get('codeEvolution' as never)) as OptionalCodeEvolutionService | undefined
  if (codeEvolution && typeof codeEvolution.registerPrimitiveContract === 'function' && ready.mode === 'ptc') {
    const spec = isInterfaceVariant(variant) ? INTERFACE_VARIANTS[variant] : undefined
    const language: 'python' | 'typescript' = spec?.language === 'python' || variant === 'python-stdlib' || variant === 'python-libs'
      ? 'python'
      : 'typescript'
    const tools = iface === 'registered' || iface === 'injected' ? interfaceTools(ready) : []
    const globalName = spec?.interface === 'injected' ? 'robo' : variant === 'adapter' ? 'robot' : 'tools'
    const registered = spec?.interface === 'registered'
    const declarationText = registered
      ? [
          'Call every registered member as await tools.<name>({...}) with exactly one JSON object of named parameters. Pass {} for no arguments, including property reads. Do not use positional arguments.',
          'Registered members and argument schemas:',
          ...tools.map(tool => JSON.stringify({ name: tool.name, description: tool.description, parameters: tool.input_schema })),
        ].join('\n')
      : spec?.interface === 'injected' && tools.length ? injectedSdkText(tools) : ready.surface_manifest.api_reference
    const toolNames = tools.length
      ? tools.map(t => t.name)
      : ready.surface_manifest.tools.map(t => t.name)
    disposers.push(
      codeEvolution.registerPrimitiveContract({
        owner: 'pyrualean-episode',
        language,
        globalName,
        declarationText,
        ...(!registered && { apiReference: ready.surface_manifest.api_reference }),
        toolNames,
        ...(registered && { callConvention: 'named-object' as const }),
      }),
    )
  }

  return () => {
    for (const dispose of disposers) dispose()
  }
}
