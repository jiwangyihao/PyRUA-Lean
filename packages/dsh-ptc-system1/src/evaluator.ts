import type { Context } from '@deepseek-ai/cordis'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { MAX_REASON_CHARS } from './types.js'
import type { System1AdmissionInput, System1AdmissionVerdict, System1Config, System1EvaluateInput, System1Evaluator, System1JudgeHistoryEntry, System1Verdict } from './types.js'
import { inferSystem1Json } from './inference.js'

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

const PRIOR_STATE_WINDOW = 4
const MAX_PRIOR_STATE_CHARS = 2400
const MAX_PRIOR_ARGS_CHARS = 400

function compactPriorState(state: unknown): { observationState?: unknown; observationStateExcerpt?: string } {
  if (state === undefined) return {}
  try {
    const serialized = JSON.stringify(state)
    if (serialized === undefined) return {}
    if (serialized.length <= MAX_PRIOR_STATE_CHARS) return { observationState: state }
    return { observationStateExcerpt: serialized.slice(0, MAX_PRIOR_STATE_CHARS) }
  } catch {
    return {}
  }
}

export function buildSystem1Prompt(input: System1EvaluateInput): string {
  const policy = input.policy.trim() ? `\nOPERATOR POLICY:\n${input.policy.trim()}` : ''
  const semantics = input.monitoredSpec.description ? ` (${input.monitoredSpec.description})` : ''
  const stateStart = Math.max(0, input.previousSteps.length - PRIOR_STATE_WINDOW)
  const prior = input.previousSteps.map((s, index) => {
    const argsJson = JSON.stringify(s.args)
    return {
      step: s.stepIndex,
      tool: s.toolName,
      kind: s.actionKind,
      ...(argsJson && argsJson.length <= MAX_PRIOR_ARGS_CHARS ? { args: s.args } : {}),
      isError: s.isError,
      result: s.resultText.slice(0, 800),
      ...(index >= stateStart ? compactPriorState(s.observation?.state) : {}),
    }
  })
  const current = {
    step: input.step.stepIndex,
    tool: input.step.toolName,
    kind: input.step.actionKind,
    owner: input.step.owner,
    args: input.step.args,
    isError: input.step.isError,
    result: input.step.resultText,
    observationState: input.step.observation?.state,
    observationNote: input.step.observation?.note,
    captureError: input.step.observation?.captureError,
    terminal: input.step.observation?.terminal,
    program: input.step.observation?.program,
    sequence: input.step.observation?.sequence,
    ...(input.executorProgram ? { executorProgram: input.executorProgram } : {}),
  }
  // Current evidence remains complete; recent prior steps keep bounded non-image physical state for transition checks.
  const images = input.step.observation?.images ?? []
  return [
    'You are the asynchronous System 1 execution monitor.',
    `Inspect step #${input.step.stepIndex} (${input.step.toolName}${semantics}) executed inside a running PTC program.`,
    'Decide whether execution is proceeding safely and consistently with the task goal, or whether the program must STOP immediately for replanning.',
    'Return ONLY JSON matching {stop: boolean, reason: string}. Do NOT call hardware or modify files. Compare prior-step and current-step physical state transitions, camera views, and the current program intent. Stop immediately for positive evidence of a physical failure—including grasp or object loss ONLY when the current program intended to grasp, hold, lift, carry, or pull a grasped object (or had previously established a grasp) and lost it (fingers collapsing shut from a prior held opening, the target object visibly absent from between the fingers or left behind during an intended lift or carry, or state/progress fields regressing from near/held to far)—as well as an unrecovered action/runtime error, collision/jam, severe deviation from the current code intent, or safety violation. Do NOT stop when no object was supposed to be held by this action—including intentional pushing, sliding, nudging, or pusher positioning with closed fingers, base movement (move_base), retracting or reorienting an already-empty gripper, normal open-gripper approach/positioning, intentional release, or unchanged far flags for an ungrasped task object—nor when an object remains visibly clamped with non-zero opening and intact proximity, for bounded-step motion that stops at max_steps while still moving safely toward its target with any held object intact, for incomplete information, or for not yet reaching the final task goal. vla_desync is not a fault when VLA is disabled or inapplicable. Explicit capture corruption is a capture fault, not task incompleteness.',
    policy,
    `PREVIOUS MONITORED STEPS:\n${JSON.stringify(prior)}`,
    `CURRENT STEP EVIDENCE:\n${JSON.stringify(current)}`,
    images.length ? `Attached camera views (in order): ${images.map((image, index) => image.name ?? `unnamed camera ${index + 1}`).join(', ')}` : 'No camera images are attached.',
  ].filter(Boolean).join('\n\n')
}

export const SYSTEM1_ADMISSION_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    admit: { type: 'boolean', description: 'Permit this exact candidate only if its assumptions agree with current evidence and it is safe to execute.' },
    reason: { type: 'string', description: `Non-empty, evidence-grounded explanation of at most ${MAX_REASON_CHARS} characters.` },
  },
  required: ['admit', 'reason'],
  additionalProperties: false,
}

export function normalizeAdmissionVerdict(raw: unknown, evaluator: string, latencyMs: number): System1AdmissionVerdict {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) throw new Error('System 1 admission must be a JSON object')
  const value = raw as { admit?: unknown; reason?: unknown }
  if (typeof value.admit !== 'boolean' || typeof value.reason !== 'string' || !value.reason.trim()
    || value.reason.length > MAX_REASON_CHARS) throw new Error('Malformed System 1 admission verdict')
  return { admit: value.admit, reason: value.reason.trim(), actualJudgment: true, evaluator, latencyMs }
}

export function buildAdmissionPrompt(input: System1AdmissionInput): string {
  const views = input.actualPostState.images?.map((image, index) => image.name ?? `view_${index + 1}`) ?? []
  return [
    'You are the System 1 admission judge for a speculative program. Do not execute the candidate.',
    'The author made a prediction before the predecessor finished. Use the completed result, measured post-state and current camera views to resolve its assumptions now; the prediction is not a second observation.',
    'Evaluate whether starting this next action now is safe and consistent with current evidence, not whether eventual task success or grasp retention is already proven. Distinguish entry conditions from postconditions and account for inline runtime guards the candidate checks before moving. Admit a safe, bounded next step (such as closing at a reached aligned pose, a short low-speed diagnostic lift or pull after non-empty closure, a vertical retreat after release or push, or advancing to an already-localized clear waypoint) when the predecessor finished cleanly and actual post-state and camera views satisfy its starting conditions—even if earlier attempts before this clean predecessor needed replanning. Do not admit a violated material starting precondition, contradicted visual or measured state, repeated action, unresolved hazard, or terminal state.',
    `OPERATOR POLICY:\n${input.policy}`,
    `CANDIDATE CODE:\n${input.candidateCode}`,
    `ASSUMED START CONTEXT:\n${input.assumedContextSummary}`,
    `PREVIOUS RUN:\n${JSON.stringify({ ...input.previousRunSummary, steps: input.previousRunSummary.steps.map(step => ({
      ...step, observation: step.observation ? { ...step.observation, images: undefined } : undefined,
    })) })}`,
    `CURRENT STEP: ACTUAL POST STATE:\n${JSON.stringify({ ...input.actualPostState, images: undefined })}`,
    views.length ? `Attached camera views (in order): ${views.join(', ')}` : 'No camera images are available.',
  ].join('\n\n')
}

/** The public evaluator uses one-shot inference, not a tool-capable child Agent. */
export class SubagentForkSystem1Evaluator implements System1Evaluator {
  readonly name = 'read-only-system1'

  constructor(
    private readonly ctx: Context,
    private readonly config: System1Config = {},
    private readonly history: (agentId: string) => readonly System1JudgeHistoryEntry[] = () => [],
  ) {
    if (config.agentPreset) throw new Error('Read-only System 1 inference cannot mount agentPreset; configure provider/model instead')
  }

  async evaluate(input: System1EvaluateInput): Promise<Omit<System1Verdict, 'stepIndex' | 'toolName' | 'evaluator'>> {
    const raw = await inferSystem1Json(this.ctx, {
      agent: input.agent, runId: input.runId, purpose: 'system1-monitor',
      prompt: buildSystem1Prompt(input), images: input.step.observation?.images,
      schema: SYSTEM1_VERDICT_SCHEMA,
      context: { config: this.config, history: input.recentJudgments ?? this.history(input.agent.id), sourceInput: input },
      signal: AbortSignal.any([input.signal, AbortSignal.timeout(this.config.evaluateTimeoutMs ?? 60_000)]),
      options: this.config, pricing: this.config.pricing,
    })
    return normalizeVerdict(raw, { actualJudgment: true, model: this.config.model })
  }

  async evaluateAdmission(input: System1AdmissionInput): Promise<System1AdmissionVerdict> {
    const started = performance.now()
    const prompt = buildAdmissionPrompt(input)
    const raw = await inferSystem1Json(this.ctx, {
      agent: input.agent, runId: input.runId, purpose: 'system1-admission', prompt,
      images: input.actualPostState.images, schema: SYSTEM1_ADMISSION_SCHEMA,
      context: { config: this.config, history: input.recentJudgments ?? this.history(input.agent.id), sourceInput: input },
      signal: AbortSignal.any([input.signal, AbortSignal.timeout(this.config.admission?.evaluateTimeoutMs ?? 12_000)]),
      options: this.config, pricing: this.config.pricing,
    })
    return normalizeAdmissionVerdict(raw, this.name, performance.now() - started)
  }
}
