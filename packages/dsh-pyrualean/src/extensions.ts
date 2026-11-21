import type { Context } from '@deepseek-ai/cordis'
import { injectedSdkText } from './interface.js'
import { interfaceTools } from './protocol.js'
import type { RobotReady, SurfaceInterfaceName } from './protocol.js'
import { INTERFACE_VARIANTS, isInterfaceVariant } from './variants.js'
import type { SdkVariant } from './variants.js'
import type { RobotWire } from './wire.js'

/** Read-only robot inspection methods excluded from System 1 action monitoring by default. */
export const READ_ONLY_ROBOT_METHODS: ReadonlySet<string> = new Set([
  'state', 'get_state', 'observe', 'rgbd', 'rgb', 'depth', 'camera', 'cameras',
  'point', 'points', 'detect', 'segment', 'task', 'info', 'status', 'screenshot', 'artifact',
])

interface OptionalSystem1Service {
  registerMonitoredActions(
    owner: string,
    specs: ReadonlyArray<{
      toolName: string
      actionKind?: string
      description?: string
      match?: (args: Record<string, unknown>) => boolean
      captureObservation?: (ctx: { signal: AbortSignal }) => Promise<{ state?: unknown } | undefined>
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
  robotWire?: RobotWire,
): () => void {
  const disposers: Array<() => void> = []

  const system1 = (ctx.get('ptcSystem1' as never) ?? scope.get('ptcSystem1' as never)) as OptionalSystem1Service | undefined
  if (system1 && typeof system1.registerMonitoredActions === 'function' && ready.mode === 'ptc') {
    const captureObservation = robotWire
      ? async ({ signal }: { signal: AbortSignal }) => {
          try {
            const reply = await robotWire.call('robot_call', { method: 'state', args: [], kwargs: {} }, signal)
            const structured = reply.structuredContent as { value?: unknown } | undefined
            return structured && 'value' in structured ? { state: structured.value } : undefined
          } catch {
            return undefined
          }
        }
      : undefined

    if (iface === 'registered' || iface === 'injected') {
      const actionSpecs = interfaceTools(ready)
        .filter(tool => tool.kind === 'method' && !READ_ONLY_ROBOT_METHODS.has(tool.name))
        .map(tool => ({
          toolName: tool.name,
          actionKind: 'robot_action',
          description: tool.description || tool.signature,
          ...(captureObservation ? { captureObservation } : {}),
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
            match: args => typeof args.method === 'string' && !READ_ONLY_ROBOT_METHODS.has(args.method),
            ...(captureObservation ? { captureObservation } : {}),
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
    const declarationText = spec?.interface === 'injected' && tools.length
      ? injectedSdkText(tools)
      : ready.surface_manifest.api_reference
    const toolNames = tools.length
      ? tools.map(t => t.name)
      : ready.surface_manifest.tools.map(t => t.name)
    disposers.push(
      codeEvolution.registerPrimitiveContract({
        owner: 'pyrualean-episode',
        language,
        globalName,
        declarationText,
        apiReference: ready.surface_manifest.api_reference,
        toolNames,
      }),
    )
  }

  return () => {
    for (const dispose of disposers) dispose()
  }
}
