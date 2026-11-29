import type { Context } from '@deepseek-ai/cordis'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { runReadOnlyFork } from './fork.js'
export { COMPILER_FORK_IMAGE_STUB, runReadOnlyFork, stripForkContentImages, stripForkMessageImages } from './fork.js'
import type {
  CodeEvolutionConfig,
  CodeEvolutionDispatcher,
  ImplementTaskInput,
  ImproveTaskInput,
  PrimitiveContract,
  SubagentWorkResult,
} from './types.js'

export const MODULE_EDIT_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    source: { type: 'string', description: 'Complete valid module source code ready to persist to disk.' },
    summary: { type: 'string', description: 'Brief engineering summary of what was implemented or improved.' },
  },
  required: ['source', 'summary'],
  additionalProperties: false,
}

function currentContext(input: ImplementTaskInput | ImproveTaskInput): string {
  return [input.streamingContext && 'VISIBLE CURRENT TURN (context only):\n'+input.streamingContext,
    ...((input.dependencyModules ?? []).map(m => `VALIDATED DEPENDENCY ${m.modulePath}@${m.digest}:\n${m.source}`)),
    input.lastError && 'Previous validation failed. Correct this specific problem:\n'+input.lastError].filter(Boolean).join('\n\n')
}

function renderPrimitiveSection(contract: PrimitiveContract | null): string {
  if (!contract) return 'No host primitives declared; write pure library logic.'
  const lines = [
    `HOST EXECUTION PRIMITIVES (${contract.owner}, language=${contract.language}, global=${contract.globalName}):`,
    'Functions in this repository may naturally invoke these host primitives directly; do NOT execute hardware during implementation.',
    contract.declarationText,
  ]
  if (contract.callConvention === 'named-object') {
    lines.push(`Every ${contract.globalName} member takes exactly one positional object/dict of named arguments, including {} for no parameters. Never spread positional arguments or pass Python keywords directly. Only call registered members: ${contract.toolNames.join(', ')}. This is checked statically before publication.`)
  }
  if (contract.apiReference) lines.push(contract.apiReference)
  return lines.join('\n')
}

export function buildImplementPrompt(input: ImplementTaskInput): string {
  return [
    `You are a Code Evolution Implementer sub-agent writing ${input.language} module ${input.modulePath} (layer: ${input.layer}).`,
    'Write concise, direct, idiomatic code (typically ~30–90 lines; keep it lean—prefer ~25–55 lines of crisp executable logic without verbose boilerplate or redundant comments). Implement ONLY the requested exported function(s) matching the exact declared name, async modifier, parameter list, and return type—do NOT invent bloated class hierarchies or unrequested duplicate *WithOptions wrapper functions.',
    'Build solid rule-based runtime error handling and parameterization matching the declared signature: validate inputs and episode/environment state cleanly; compose cohesive multi-stage action phases with concrete, composable stage checks (preconditions, arrival/progress/stall checks, held-state or post-action verification, optional safe post-action clearance/retreat when supported by declared parameters, and bounded retry only when declared and safe) so one invocation executes a complete guarded phase smoothly under System 1 monitoring; honor every optional parameter or opts field with explicit safe defaults so callers can tune behavior without editing code; respect primitive postconditions and tolerance-based partial-progress results cleanly rather than aborting unnecessarily when already within caller tolerance; and return crisp structured diagnostic fields (within the declared return type, e.g., ok/reached, failedStage, reason, and key final state) when a stage fails or stops early rather than failing silently.',
    'Preserve native primitive efficiency: invoke host motion/control primitives directly using their native parameters (such as step_clip, tol, max_steps) and substantial step/duration budgets (exposed as caller-overridable defaults) rather than splitting ordinary calls into slow micro-segmented loops, adding redundant state resets when the desired state already holds, or polling status inside tight loops, unless the declaration explicitly requires chunking.',
    'Give each exported function a concise 1-line JSDoc/docstring clearly stating parameter defaults, tunable option fields, and return/failure diagnostic fields so callers can invoke it cleanly from the catalog without reading the file.',
    'Reuse lower-layer or same-layer functions from the repository catalog whenever appropriate; NEVER import from higher layers or create circular imports.',
    'Return ONLY JSON matching {source, summary} containing the COMPLETE module file source (preserving any existing functions if the module already exists).',
    renderPrimitiveSection(input.primitiveContract),
    currentContext(input),
    `EXISTING LAYERED REPOSITORY CATALOG:\n${input.catalogSummary}`,
    input.existingModuleSource !== null ? `CURRENT MODULE SOURCE (${input.modulePath}):\n${input.existingModuleSource}` : `NEW MODULE: ${input.modulePath}`,
    `REQUIRED FUNCTION DECLARATION:\n${JSON.stringify(input.declaration, null, 2)}`,
  ].join('\n\n')
}

export function buildImprovePrompt(input: ImproveTaskInput): string {
  return [
    `You are a Code Evolution Improver sub-agent refactoring ${input.language} function ${input.targetSymbol.id} in module ${input.record.modulePath} (layer: ${input.record.layer}).`,
    'Apply the Main Agent improvement guidance with concise, direct, idiomatic code (typically ~30–90 lines; keep it lean—prefer ~25–55 lines of crisp executable logic; avoid bloated class hierarchies, unrequested duplicate *WithOptions exports, or slow micro-segmented 10–15 step motion/rotation loops).',
    'Strengthen rule-based runtime error handling and parameterization matching the target signature: validate inputs and episode/environment state; compose cohesive multi-stage action phases and enforce stage checks (preconditions, arrival/progress/stall checks, held-state or post-action verification, optional safe clearance/retreat or bounded retry when declared and safe) so one invocation executes a complete guarded phase smoothly under System 1 monitoring; honor every optional parameter or opts field with explicit safe defaults; respect primitive postconditions and tolerance-based partial-progress results cleanly rather than aborting unnecessarily when within caller tolerance; and return crisp structured diagnostic fields on failure or early stop rather than failing silently.',
    'Preserve native primitive efficiency (use native primitive parameters such as step_clip, tol, max_steps and substantial step/duration budgets directly—avoid unnecessary micro-segmented loops, redundant state resets when the desired state already holds, or tight status polling unless explicitly requested) and give the exported function a crisp 1-line JSDoc/docstring clearly stating parameter defaults, tunable option fields, and return/failure diagnostic fields.',
    'Preserve all other unrelated functions in the module unchanged. NEVER import from higher layers or create circular dependencies.',
    'Return ONLY JSON matching {source, summary} containing the COMPLETE updated module file source.',
    renderPrimitiveSection(input.primitiveContract),
    currentContext(input),
    input.request?.targetSignature ? `Required target signature: ${input.request.targetSignature}` : '',
    `EXISTING LAYERED REPOSITORY CATALOG:\n${input.catalogSummary}`,
    `CURRENT MODULE SOURCE (${input.record.modulePath}, digest=${input.record.digest}):\n${input.record.source}`,
    `IMPROVEMENT GUIDANCE FOR ${input.targetSymbol.id}:\n${input.guidance}`,
  ].join('\n\n')
}

/**
 * Default sub-agent dispatcher built on DSH 0.2.2-rc.1 native fork activations.
 * Dispatches read-only Implementer / Improver children with structured output.
 */
export class SubagentForkDispatcher implements CodeEvolutionDispatcher {
  readonly name = 'subagent-fork-code-evolution'

  constructor(
    private readonly ctx: Context,
    private readonly config: CodeEvolutionConfig = {},
  ) {}

  private async runChild(
    role: 'implementer' | 'improver',
    label: string,
    promptText: string,
    input: { agent: ImplementTaskInput['agent']; signal: AbortSignal },
  ): Promise<SubagentWorkResult> {
    const out = await runReadOnlyFork(this.ctx, this.config, {...input, role, label, prompt:promptText, schema:MODULE_EDIT_SCHEMA}) as SubagentWorkResult
    if (!out.source.trim()) throw new Error(`${role} returned empty module source`)
    return out
  }

  implement(input: ImplementTaskInput): Promise<SubagentWorkResult> {
    return this.runChild('implementer', `implement: ${input.modulePath}.${input.declaration.name}`, buildImplementPrompt(input), input)
  }

  improve(input: ImproveTaskInput): Promise<SubagentWorkResult> {
    return this.runChild('improver', `improve: ${input.targetSymbol.id}`, buildImprovePrompt(input), input)
  }
}
