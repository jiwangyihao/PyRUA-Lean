import { assembleExecutableCodeDetailed } from './assembly.js'
import { EvolutionFlight } from './planner.js'
import type { EvolutionFlightOptions } from './planner.js'
import type { DeclareFunctionRequest, ImproveFunctionRequest, ResolveResult } from './types.js'

export { assembleExecutableCode, assembleExecutableCodeDetailed } from './assembly.js'
export { formatCatalogSummary } from './catalog.js'

export interface ResolveOptions extends EvolutionFlightOptions {
  readonly declare?: readonly DeclareFunctionRequest[]
  readonly improve?: readonly ImproveFunctionRequest[]
  readonly flight?: EvolutionFlight
  readonly usageNonce?: string
}

/** Streaming handoff and full-call fallback share the same scheduler and commit path. */
export async function resolveAndEvolveCode(code: string, options: ResolveOptions): Promise<ResolveResult> {
  const flight = options.flight ?? new EvolutionFlight(options)
  const onAbort = (): void => flight.abort(options.signal.reason)
  options.signal.addEventListener('abort', onAbort, { once: true })
  try {
    if (options.signal.aborted) onAbort()
    const result = await flight.finalize(code, { declare: options.declare, improve: options.improve })
    const assembled = assembleExecutableCodeDetailed(options.store, result.modules, result.parsed.compositionCode, options.primitiveContract, options.usageNonce)
    const changed = new Set([
      ...result.summary.implemented.map(item => item.id),
      ...result.summary.improved.map(item => item.id),
    ])
    const reused = [...new Set([
      ...result.summary.reused,
      ...assembled.referencedSymbols.filter(id => !changed.has(id)),
    ])]
    return {
      executableCode: assembled.executableCode,
      summary: { ...result.summary, reused },
    }
  } finally {
    options.signal.removeEventListener('abort', onAbort)
  }
}
