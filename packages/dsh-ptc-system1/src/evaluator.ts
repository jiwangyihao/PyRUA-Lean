import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { AgentOptions } from '@deepseek-ai/dsh-agent'
import type { AdmittedPromptContentPart } from '@deepseek-ai/dsh-attachment'
import { validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-subagent'
import { MAX_REASON_CHARS } from './types.js'
import type { System1Config, System1EvaluateInput, System1Evaluator, System1Verdict } from './types.js'

export const SYSTEM1_VERDICT_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    stop: { type: 'boolean', description: 'True if the running program must stop immediately and return control to the main agent to replan.' },
    reason: { type: 'string', description: 'Concise, evidence-grounded explanation (<= 4000 chars).' },
  },
  required: ['stop', 'reason'],
  additionalProperties: false,
}

export interface RawVerdict {
  readonly stop?: unknown
  readonly replan?: unknown
  readonly reason?: unknown
}

export function normalizeVerdict(
  raw: unknown,
  options: { actualJudgment?: boolean; model?: string } = {},
): Omit<System1Verdict, 'stepIndex' | 'toolName' | 'evaluator'> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('System 1 verdict must be a JSON object')
  }
  const record = raw as RawVerdict
  const flag = typeof record.stop === 'boolean' ? record.stop : record.replan
  if (typeof flag !== 'boolean') {
    throw new Error('System 1 verdict requires boolean stop (or replan) field')
  }
  if (typeof record.reason !== 'string' || !record.reason.trim() || record.reason.length > MAX_REASON_CHARS) {
    throw new Error(`System 1 verdict reason must be non-empty text <= ${MAX_REASON_CHARS} chars`)
  }
  const actualJudgment = options.actualJudgment ?? true
  if (!actualJudgment && !flag) {
    throw new Error('Host fallback System 1 verdict must request stop=true')
  }
  return {
    stop: flag,
    replan: flag,
    reason: record.reason.trim(),
    actualJudgment,
    ...(options.model ? { model: options.model } : {}),
  }
}

function buildSystem1Prompt(input: System1EvaluateInput): string {
  const policy = input.policy.trim() ? `\nOPERATOR POLICY:\n${input.policy.trim()}` : ''
  const semantics = input.monitoredSpec.description ? ` (${input.monitoredSpec.description})` : ''
  const prior = input.previousSteps.map(s => ({
    step: s.stepIndex,
    tool: s.toolName,
    kind: s.actionKind,
    isError: s.isError,
    result: s.resultText.slice(0, 800),
  }))
  const current = {
    step: input.step.stepIndex,
    tool: input.step.toolName,
    kind: input.step.actionKind,
    owner: input.step.owner,
    args: input.step.args,
    isError: input.step.isError,
    result: input.step.resultText.slice(0, 2000),
    observationState: input.step.observation?.state,
    observationNote: input.step.observation?.note,
  }
  return [
    'You are the asynchronous System 1 execution monitor.',
    `Inspect step #${input.step.stepIndex} (${input.step.toolName}${semantics}) executed inside a running PTC program.`,
    'Decide whether execution is proceeding safely and consistently with the task goal, or whether the program must STOP immediately for replanning.',
    'Return ONLY JSON matching {stop: boolean, reason: string}. Do NOT call hardware or modify files. If evidence is missing, contradictory, or shows an unrecovered error/misalignment, return stop: true with a concise reason.',
    policy,
    `PREVIOUS MONITORED STEPS:\n${JSON.stringify(prior)}`,
    `CURRENT STEP EVIDENCE:\n${JSON.stringify(current)}`,
  ].filter(Boolean).join('\n\n')
}

/**
 * Model-agnostic System 1 evaluator using DSH's native fork subagent activation.
 * Supports JEV or any other configured provider/model/preset via config.
 */
export class SubagentForkSystem1Evaluator implements System1Evaluator {
  readonly name = 'subagent-fork-system1'

  constructor(
    private readonly ctx: Context,
    private readonly config: System1Config = {},
  ) {}

  async evaluate(input: System1EvaluateInput): Promise<Omit<System1Verdict, 'stepIndex' | 'toolName' | 'evaluator'>> {
    const childId = `system1-${randomUUID()}`
    const promptText = buildSystem1Prompt(input)
    let imageParts: AdmittedPromptContentPart[] = []
    const rawImages = input.step.observation?.images ?? []
    if (rawImages.length) {
      imageParts = await this.ctx.attachments.admitPromptContent(
        rawImages.map(image => ({
          type: 'image' as const,
          data: image.data,
          mediaType: image.mimeType,
          ...(image.name ? { name: image.name } : {}),
        })),
      )
    }
    const prompt = [{ type: 'text' as const, text: promptText }, ...imageParts]
    const agentOptions: AgentOptions = {
      ...(this.config.provider ? { provider: this.config.provider } : {}),
      ...(this.config.model ? { model: this.config.model } : {}),
      ...(this.config.reasoningEffort ? { reasoningEffort: this.config.reasoningEffort } : {}),
      ...(this.config.maxTokens !== undefined ? { maxTokens: this.config.maxTokens } : {}),
    }
    const hasAgentOptions = Object.keys(agentOptions).length > 0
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
        label: `system1: step ${input.step.stepIndex} (${input.step.toolName})`,
        childId: childId as never,
        delivery: 'caller',
        signal: input.signal,
        request: {
          parent: input.agent,
          prompt: prompt as never,
          maxDepth: 1,
          outputSchema: SYSTEM1_VERDICT_SCHEMA,
          ...(hasAgentOptions ? { agentOptions } : {}),
          ...(this.config.agentPreset ? { agentPreset: this.config.agentPreset } : {}),
        },
      })
      input.signal.addEventListener('abort', onAbort, { once: true })
      if (input.signal.aborted) onAbort()
      const result = await activation.result
      input.signal.throwIfAborted()
      if (result.stopReason !== 'completed' || result.structured === undefined) {
        throw new Error(`System 1 evaluation ended with ${result.stopReason}${result.diagnostic ? ': ' + result.diagnostic : ''}`)
      }
      if (validateJsonSchemaValue(SYSTEM1_VERDICT_SCHEMA, result.structured).length) {
        throw new Error('Malformed System 1 structured verdict')
      }
      return normalizeVerdict(result.structured, { actualJudgment: true, model: this.config.model })
    } finally {
      input.signal.removeEventListener('abort', onAbort)
      if (activation) await (disposal ?? activation.dispose())
    }
  }
}
