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
  const { actualJudgment: stopActualJudgment, ...runSummary } = input.previousRunSummary
  const previousRun = {
    ...runSummary,
    ...(runSummary.stoppedEarly ? { stopActualJudgment } : {}),
    steps: runSummary.steps.map(step => ({
      ...step, observation: step.observation ? { ...step.observation, images: undefined } : undefined,
    })),
  }
  return [
    'You are the System 1 admission judge for a speculative program. Do not execute the candidate.',
    'You already have the exact committed main-agent conversation context above. Judge CANDIDATE CODE directly against that shared main-agent context, the completed PREVIOUS RUN, the fresh ACTUAL POST STATE, and the attached camera views. Prior turns\' [System 1 Admission] notices or non-stopping monitor notes (stop=false) are historical only and do not invalidate a clean current predecessor.',
    'Evaluate whether starting CANDIDATE CODE now is a safe, well-grounded, unfinished next step—not whether eventual task success, future grasp retention, or post-release stability is already proven. Distinguish starting conditions from postconditions and account for the inline runtime guards CANDIDATE CODE checks before acting. Admit a safe, bounded next step—open-gripper approach or lowering toward a localized target, closing at a reached aligned pose, a short low-speed verification lift or pull after non-empty closure, carrying or lowering a held object toward a localized placement waypoint (on_table=false while carrying in the air is normal), guarded release when ACTUAL POST STATE reports tabletop support and alignment (e.g., on_table=true and target group flag true with non-empty grip), vertical retreat after release or tabletop push (closed empty fingers and unfinished task flags are normal during push/retreat), or invoking/evolving a documented catalog or workspace skill (`./skills/...`, `@improve`, or `declare` / `@module` multi-stage skill with inline runtime guards)—whenever PREVIOUS RUN completed cleanly without fault, ACTUAL POST STATE is consistent with starting the step, and no visible collision, drop, slip, misalignment, or capture fault contradicts it. Trust simulator-measured state flags unless camera views positively show a drop, wrong target, or hazard; do NOT reject merely because an occluded region (such as space beneath a held object, the base contact point, or behind the robot arm/wrist) cannot be negatively proven clear from a single camera view. Reject ONLY when there is a positive contradiction or clear starting-condition violation: predecessor fault/error/early-stop, target move not reached (reached=false) or far off target, missed grasp or collapsed empty fingers when holding is required, visible drop/slip/collision/misalignment, already finished (success=true) or redundant action, or corrupt/unusable required camera views.',
    ...(input.policy.trim() ? [`OPERATOR POLICY:\n${input.policy.trim()}`] : []),
    `CANDIDATE CODE:\n${input.candidateCode}`,
    `PREVIOUS RUN:\n${JSON.stringify(previousRun)}`,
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
