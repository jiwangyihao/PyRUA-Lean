import type { Context } from '@deepseek-ai/cordis'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { runReadOnlyFork } from './fork.js'
import {
  applyHashlineEdits,
  computeFileTag,
  formatHashlines,
  HashlineEditError,
  type HashlineEdit,
} from './hashline.js'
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

export const HASHLINE_EDIT_ITEM_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    op: {
      type: 'string',
      enum: ['replace', 'insert_after', 'insert_before'],
      description: 'Edit operation: replace replaces start_ref..end_ref (empty lines deletes); insert_after inserts after start_ref (or 0#BOF); insert_before inserts before start_ref.',
    },
    start_ref: {
      type: 'string',
      description: '1-indexed LINE#HASH anchor from the annotated module source (e.g. "12#ZP"), or "0#BOF" for insert_after at top of file.',
    },
    end_ref: {
      oneOf: [{ type: 'string' }, { type: 'null' }],
      description: 'Inclusive end LINE#HASH anchor for multi-line replace, or null for single-line replace, insert_after, or insert_before.',
    },
    lines: {
      type: 'array',
      items: { type: 'string' },
      description: 'Final literal replacement or inserted lines (no LINE#HASH| prefixes, no +/- diff markers). Empty array deletes the replaced range.',
    },
  },
  required: ['op', 'start_ref', 'end_ref', 'lines'],
  additionalProperties: false,
}

export const MODULE_IMPROVE_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    summary: {
      type: 'string',
      description: 'One-sentence (<= 25 words) engineering summary of what was improved.',
    },
    edits: {
      oneOf: [
        { type: 'array', items: HASHLINE_EDIT_ITEM_SCHEMA },
        { type: 'null' },
      ],
      description: 'Preferred for @improve: atomic hashline edits against the annotated current module source. Set to null only when submitting a full rewrite via source.',
    },
    source: {
      oneOf: [{ type: 'string' }, { type: 'null' }],
      description: 'Escape hatch for a complete module rewrite. Set to null when using edits (provide exactly one of non-empty edits or non-empty source).',
    },
  },
  required: ['summary', 'edits', 'source'],
  additionalProperties: false,
}

export interface SubagentImproveRawResult {
  readonly summary: string
  readonly edits?: readonly HashlineEdit[] | null
  readonly source?: string | null
  readonly code?: string | null
}

/**
 * Resolve an `@improve` subagent payload into final `{ source, summary }`.
 * Enforces mutual exclusion between non-empty `edits` and non-empty `source`.
 * Applies `edits` atomically against `existingSource` via `applyHashlineEdits`.
 */
export function resolveImproveSubmission(raw: unknown, existingSource: string): SubagentWorkResult {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new HashlineEditError('Improver returned a malformed submission object.', 'invalid_edit')
  }
  const record = raw as SubagentImproveRawResult
  if (typeof record.summary !== 'string' || !record.summary.trim()) {
    throw new HashlineEditError('Improver submission requires a non-empty summary.', 'invalid_edit')
  }
  const summary = record.summary.trim()
  const rawSource = record.source !== undefined ? record.source : record.code
  const hasSource = typeof rawSource === 'string' && rawSource.trim().length > 0
  const hasEdits = Array.isArray(record.edits) && record.edits.length > 0

  if (hasSource && hasEdits) {
    throw new HashlineEditError(
      'Improver submission must provide either non-empty edits or non-empty source, not both.',
      'invalid_edit',
    )
  }
  if (!hasSource && !hasEdits) {
    throw new HashlineEditError(
      'Improver submission must provide either non-empty edits or non-empty source.',
      'invalid_edit',
    )
  }
  if (hasEdits) {
    const patched = applyHashlineEdits(existingSource, record.edits!)
    if (!patched.trim()) {
      throw new HashlineEditError('Applying hashline edits produced empty module source.', 'invalid_edit')
    }
    return { source: patched, summary }
  }
  return { source: rawSource!, summary }
}

export function formatHashlineRetryError(
  error: HashlineEditError,
  modulePath: string,
  existingSource: string,
): string {
  return [
    error.message,
    `Fresh hashline-annotated module source (${modulePath}, tag=${computeFileTag(existingSource)}):`,
    formatHashlines(existingSource),
    'Retry once with the exact current LINE#HASH anchors above (or provide full source as an escape hatch).',
  ].join('\n\n')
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
    'Write a clean, lean, cohesive baseline skill (target ~20–50 lines; avoid bloated class hierarchies, unrequested duplicate *WithOptions wrapper functions, unused utilities, repetitive runtime type-reflection guards already guaranteed by static types, or speculative retry loops for unseen edge cases—cross-scene generalization will grow incrementally through targeted `@improve` edits when real scene differences occur). Implement ONLY the requested exported function(s) matching the exact declared name, async modifier, parameter list, and return type.',
    'Include crisp rule-based runtime error handling and parameterization matching the declared signature: honor every optional parameter or opts field with explicit safe defaults; include essential live state (`tools.state()`) entry/exit, arrival/progress/stall, held-state or post-action verification, and success guards for what is actually observed in the current scene; respect primitive postconditions and tolerance-based partial-progress results without aborting unnecessarily when within tolerance; and return compact structured diagnostic fields (within the declared return type, e.g., ok, failedStage, reason, finalState) on failure.',
    'Preserve native primitive efficiency and NEVER artificially slice a single smooth motion into multi-iteration micro-segment loops (for example, do NOT split a free-space move into 5–12 tiny `move_to` passes with ultra-tight tolerances like `0.002 m` or tiny `step_clip`): invoke direct full-segment motion primitives in free space using native parameters (`step_clip`, `tol`, `max_steps`) and substantial step budgets (relying on System-1 visual early-stop for mid-flight safety), use practical contact tolerances (`>= 0.01–0.02 m` or bounded single continuous sweep passes) during intentional surface or fixture contact so normal contact progress does not repeatedly trigger `reached=false` stalls, and avoid redundant state resets when the desired state already holds or tight status polling.',
    'Give each exported function a concise 1-line JSDoc/docstring stating parameter defaults, tunable option fields, and return/failure diagnostic fields.',
    'Reuse lower-layer or same-layer functions from the repository catalog whenever appropriate; NEVER import from higher layers or create circular imports.',
    'Submit the complete module file source and a concise one-sentence summary using the compiler submission tool (preserving any existing functions if the module already exists; incremental edits are not allowed when creating a new module).',
    renderPrimitiveSection(input.primitiveContract),
    currentContext(input),
    `EXISTING LAYERED REPOSITORY CATALOG:\n${input.catalogSummary}`,
    input.existingModuleSource !== null ? `CURRENT MODULE SOURCE (${input.modulePath}):\n${input.existingModuleSource}` : `NEW MODULE: ${input.modulePath}`,
    `REQUIRED FUNCTION DECLARATION:\n${JSON.stringify(input.declaration, null, 2)}`,
  ].join('\n\n')
}

export function buildImprovePrompt(input: ImproveTaskInput): string {
  const fileTag = computeFileTag(input.record.source)
  const annotatedSource = formatHashlines(input.record.source)
  return [
    `You are a Code Evolution Improver sub-agent refactoring ${input.language} function ${input.targetSymbol.id} in module ${input.record.modulePath} (layer: ${input.record.layer}).`,
    'Treat cross-scene differences and observed failure modes as the concrete signal to grow skill generalization organically: apply the Main Agent improvement guidance surgically to add or update ONLY the needed observation check, parameter default, or bounded adaptive recovery branch while keeping already-working logic intact (keep the skill compact and cohesive, ~20–60 lines; avoid bloated class hierarchies, unrequested duplicate *WithOptions exports, or repetitive runtime type-reflection guards already guaranteed by static types).',
    'Strengthen rule-based runtime error handling and parameterization matching the target signature: honor every optional parameter or opts field with explicit safe defaults; use available live state/observation primitives (arrival/progress/stall checks, contact/hold or post-action verification, and success checks) to drive bounded in-skill adaptive recovery rules within safe physical envelopes rather than failing unnecessarily on minor cross-scene variations; respect primitive postconditions and tolerance-based partial-progress results cleanly; and return compact structured diagnostic fields on failure.',
    'Preserve native primitive efficiency and NEVER artificially slice a single smooth motion into multi-iteration micro-segment loops (do NOT wrap a free-space move in 5–12 tiny `move_to` passes with ultra-tight tolerances like `0.002 m` or tiny `step_clip`): invoke direct full-segment motion primitives in free space using native parameters (`step_clip`, `tol`, `max_steps`) with substantial step budgets (relying on System-1 visual early-stop for mid-flight safety), use practical contact tolerances (`>= 0.01–0.02 m` or bounded single continuous sweep passes) during intentional surface or fixture contact so normal contact progress does not repeatedly trigger `reached=false` stalls, and avoid redundant state resets when the desired state already holds. Keep the exported function\'s crisp 1-line JSDoc/docstring stating parameter defaults, tunable option fields, and return/failure diagnostic fields.',
    'INCREMENTAL HASHLINE EDITING (PREFERRED FOR @improve): The current module source below is annotated with `LINE#HASH|content`. Strongly prefer compact, atomic `hashline` `edits` over rewriting the entire file (use full `source` ONLY as an escape hatch when restructuring most of the module; provide exactly one of `edits` or `source`, never both). Follow these rules strictly:\n'
      + '- Keep ranges TIGHT: cover ONLY lines that actually change; untouched lines stay outside every range.\n'
      + '- Use `insert_after` / `insert_before` for pure additions: NEVER widen a `replace` range over unchanged lines and retype them (retyped keepers get dropped accidentally). Use `replace` with empty lines (`lines: []` or empty body) to delete lines; use `insert_before` on `1#<hash>` (or `insert_after` on `0#BOF`) to prepend at top of file.\n'
      + '- Body is ONLY final literal lines: NEVER write unified-diff `-old` / `+new` markers or `LINE#HASH|` gutter prefixes inside replacement/inserted lines.\n'
      + '- All line refs refer to the ORIGINAL annotated snapshot below: line numbers do NOT shift between multiple edits in the same call.',
    'Preserve all other unrelated functions in the module unchanged. NEVER import from higher layers or create circular dependencies.',
    'Submit your compact hashline `edits` (or full `source` escape hatch) and a concise one-sentence summary using the compiler submission tool.',
    renderPrimitiveSection(input.primitiveContract),
    currentContext(input),
    input.request?.targetSignature ? `Required target signature: ${input.request.targetSignature}` : '',
    `EXISTING LAYERED REPOSITORY CATALOG:\n${input.catalogSummary}`,
    `CURRENT MODULE SOURCE (${input.record.modulePath}, digest=${input.record.digest}, tag=${fileTag}, hashline-annotated):\n${annotatedSource}`,
    `IMPROVEMENT GUIDANCE FOR ${input.targetSymbol.id}:\n${input.guidance}`,
  ].filter(Boolean).join('\n\n')
}

/**
 * Default sub-agent dispatcher built on DSH 0.2.2-rc.1 native fork activations.
 * Dispatches read-only Implementer / Improver children with structured output or CFG `submit_module_code`.
 */
export class SubagentForkDispatcher implements CodeEvolutionDispatcher {
  readonly name = 'subagent-fork-code-evolution'

  constructor(
    private readonly ctx: Context,
    private readonly config: CodeEvolutionConfig = {},
  ) {}

  private async runImplementChild(
    label: string,
    promptText: string,
    input: ImplementTaskInput,
  ): Promise<SubagentWorkResult> {
    const out = await runReadOnlyFork(this.ctx, this.config, {
      agent: input.agent,
      signal: input.signal,
      role: 'implementer',
      label,
      prompt: promptText,
      schema: MODULE_EDIT_SCHEMA,
      allowEdits: false,
      modulePath: input.modulePath,
    }) as SubagentWorkResult
    if (!out.source.trim()) throw new Error('implementer returned empty module source')
    return out
  }

  private async runImproveChild(
    label: string,
    promptText: string,
    input: ImproveTaskInput,
  ): Promise<unknown> {
    return runReadOnlyFork(this.ctx, this.config, {
      agent: input.agent,
      signal: input.signal,
      role: 'improver',
      label,
      prompt: promptText,
      schema: MODULE_IMPROVE_SCHEMA,
      allowEdits: true,
      existingSource: input.record.source,
      modulePath: input.record.modulePath,
    })
  }

  implement(input: ImplementTaskInput): Promise<SubagentWorkResult> {
    return this.runImplementChild(`implement: ${input.modulePath}.${input.declaration.name}`, buildImplementPrompt(input), input)
  }

  async improve(input: ImproveTaskInput): Promise<SubagentWorkResult> {
    const label = `improve: ${input.targetSymbol.id}`
    const first = await this.runImproveChild(label, buildImprovePrompt(input), input)
    try {
      return resolveImproveSubmission(first, input.record.source)
    } catch (error) {
      if (!(error instanceof HashlineEditError)) throw error
      const retryPrompt = buildImprovePrompt({
        ...input,
        lastError: [input.lastError, formatHashlineRetryError(error, input.record.modulePath, input.record.source)]
          .filter(Boolean)
          .join('\n\n'),
      })
      const second = await this.runImproveChild(label, retryPrompt, input)
      return resolveImproveSubmission(second, input.record.source)
    }
  }
}
