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
    summary: { type: 'string', description: 'One-sentence (<= 25 words) engineering summary of what was implemented or improved.' },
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
    'Write a compact, self-contained closed-loop rule-based policy (target ~30–70 lines; avoid bloated class hierarchies, unrequested duplicate *WithOptions wrapper functions, unused utilities, or repetitive runtime type-reflection guards already guaranteed by static types—invest your code budget in concrete observation and adaptive control rules). Implement ONLY the requested exported function(s) matching the exact declared name, async modifier, parameter list, and return type.',
    'Include crisp rule-based runtime error handling and parameterization matching the declared signature: honor every optional parameter or opts field with explicit safe defaults; build the skill as a closed-loop rule-based policy that actively invokes available state/observation primitives (such as live state reads, progress metrics, contact/hold status, arrival/progress/stall checks, held-state or post-action verification, and diagnostic observation tools when appropriate) to drive bounded in-skill adaptive recovery rules within safe physical envelopes (e.g., incremental contact/alignment probing, bounded local offset or depth micro-adjustments, bounded re-acquisition, or progress-driven continuation passes until target criteria hold) rather than immediately failing back to the caller on small environmental variations; respect primitive postconditions and tolerance-based partial-progress results without aborting unnecessarily when within tolerance; and return compact structured diagnostic fields (within the declared return type, e.g., ok, failedStage, reason, finalState) on failure.',
    'Preserve native primitive efficiency: invoke host primitives directly with their native parameters (such as step_clip, tol, max_steps) and substantial step/duration budgets rather than micro-segmented loops, redundant state resets when the desired state already holds, or tight status polling unless explicitly requested.',
    'Give each exported function a concise 1-line JSDoc/docstring stating parameter defaults, tunable option fields, and return/failure diagnostic fields.',
    'Reuse lower-layer or same-layer functions from the repository catalog whenever appropriate; NEVER import from higher layers or create circular imports.',
    'Submit the complete module file source and a concise one-sentence summary using the compiler submission tool (preserving any existing functions if the module already exists).',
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
    'Apply the Main Agent improvement guidance as a compact, self-contained closed-loop rule-based policy (target ~30–70 lines; avoid bloated class hierarchies, unrequested duplicate *WithOptions exports, slow micro-segmented loops, or repetitive runtime type-reflection guards already guaranteed by static types—invest your code budget in concrete observation and adaptive control rules).',
    'Strengthen rule-based runtime error handling and parameterization matching the target signature: honor every optional parameter or opts field with explicit safe defaults; actively use available state/observation primitives (live state reads, progress metrics, contact/hold status, arrival/progress/stall checks, held-state or post-action verification, and diagnostic observation tools when appropriate) to drive bounded in-skill adaptive recovery rules within safe envelopes (e.g., incremental contact/alignment probing, bounded local offset/depth adjustment, bounded re-acquisition, or progress-driven continuation passes) rather than immediately failing back to the caller on minor cross-episode variations; respect primitive postconditions and tolerance-based partial-progress results cleanly; and return compact structured diagnostic fields on failure.',
    'Preserve native primitive efficiency (use native primitive parameters such as step_clip, tol, max_steps directly; avoid redundant state resets when the desired state already holds) and give the exported function a crisp 1-line JSDoc/docstring stating parameter defaults, tunable option fields, and return/failure diagnostic fields.',
    'Preserve all other unrelated functions in the module unchanged. NEVER import from higher layers or create circular dependencies.',
    'Submit the complete updated module file source and a concise one-sentence summary using the compiler submission tool.',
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
