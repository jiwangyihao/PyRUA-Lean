import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { AgentOptions } from '@deepseek-ai/dsh-agent'
import { validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-subagent'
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

function renderPrimitiveSection(contract: PrimitiveContract | null): string {
  if (!contract) return 'No host primitives declared; write pure library logic.'
  const lines = [
    `HOST EXECUTION PRIMITIVES (${contract.owner}, language=${contract.language}, global=${contract.globalName}):`,
    'Functions in this repository may naturally invoke these host primitives directly; do NOT execute hardware during implementation.',
    contract.declarationText,
  ]
  if (contract.apiReference) lines.push(contract.apiReference)
  return lines.join('\n')
}

function buildImplementPrompt(input: ImplementTaskInput): string {
  return [
    `You are a Code Evolution Implementer sub-agent writing ${input.language} module ${input.modulePath} (layer: ${input.layer}).`,
    'Design clean, parameterized, general-purpose engineering code — avoid hardcoded one-off task constants when parameters with sensible defaults are cleaner.',
    'Reuse lower-layer or same-layer functions from the repository catalog whenever appropriate; NEVER import from higher layers or create circular imports.',
    'Return ONLY JSON matching {source, summary} containing the COMPLETE module file source (preserving any existing functions if the module already exists).',
    renderPrimitiveSection(input.primitiveContract),
    `EXISTING LAYERED REPOSITORY CATALOG:\n${input.catalogSummary}`,
    input.existingModuleSource !== null ? `CURRENT MODULE SOURCE (${input.modulePath}):\n${input.existingModuleSource}` : `NEW MODULE: ${input.modulePath}`,
    `REQUIRED FUNCTION DECLARATION:\n${JSON.stringify(input.declaration, null, 2)}`,
  ].join('\n\n')
}

function buildImprovePrompt(input: ImproveTaskInput): string {
  return [
    `You are a Code Evolution Improver sub-agent refactoring ${input.language} function ${input.targetSymbol.id} in module ${input.record.modulePath} (layer: ${input.record.layer}).`,
    'Apply the Main Agent improvement guidance while keeping the function parameterized, general-purpose, well-documented, and cleanly layered.',
    'Preserve all other unrelated functions in the module unchanged. NEVER import from higher layers or create circular dependencies.',
    'Return ONLY JSON matching {source, summary} containing the COMPLETE updated module file source.',
    renderPrimitiveSection(input.primitiveContract),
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
    const childId = `code-evo-${role}-${randomUUID()}`
    const agentOptions: AgentOptions = {
      ...(this.config.subagentProvider ? { provider: this.config.subagentProvider } : {}),
      ...(this.config.subagentModel ? { model: this.config.subagentModel } : {}),
      ...(this.config.subagentReasoning ? { reasoningEffort: this.config.subagentReasoning } : {}),
    }
    const hasOptions = Object.keys(agentOptions).length > 0
    let activation: Awaited<ReturnType<typeof this.ctx.subagents.startActivation>> | undefined
    let disposal: Promise<void> | undefined
    const onAbort = (): void => {
      if (!activation) return
      const active = disposal ?? (disposal = activation.dispose())
      void active.catch(() => {})
    }
    try {
      activation = await this.ctx.subagents.startActivation({
        provider: 'fork',
        label,
        childId: childId as never,
        delivery: 'caller',
        signal: input.signal,
        request: {
          parent: input.agent,
          prompt: [{ type: 'text', text: promptText }] as never,
          maxDepth: 1,
          outputSchema: MODULE_EDIT_SCHEMA,
          ...(hasOptions ? { agentOptions } : {}),
          ...(this.config.subagentPreset ? { agentPreset: this.config.subagentPreset } : {}),
        },
      })
      input.signal.addEventListener('abort', onAbort, { once: true })
      if (input.signal.aborted) onAbort()
      const result = await activation.result
      input.signal.throwIfAborted()
      if (result.stopReason !== 'completed' || result.structured === undefined) {
        throw new Error(`Code evolution ${role} failed: ${result.stopReason}${result.diagnostic ? ': ' + result.diagnostic : ''}`)
      }
      if (validateJsonSchemaValue(MODULE_EDIT_SCHEMA, result.structured).length) {
        throw new Error(`Malformed ${role} structured output`)
      }
      const out = result.structured as unknown as SubagentWorkResult
      if (!out.source.trim()) throw new Error(`${role} returned empty module source`)
      return { source: out.source, summary: out.summary.trim() || `${role} updated module` }
    } finally {
      input.signal.removeEventListener('abort', onAbort)
      if (activation) await (disposal ?? activation.dispose())
    }
  }

  implement(input: ImplementTaskInput): Promise<SubagentWorkResult> {
    return this.runChild('implementer', `implement: ${input.modulePath}.${input.declaration.name}`, buildImplementPrompt(input), input)
  }

  improve(input: ImproveTaskInput): Promise<SubagentWorkResult> {
    return this.runChild('improver', `improve: ${input.targetSymbol.id}`, buildImprovePrompt(input), input)
  }
}
