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

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function extractBooleanStateFlags(state: unknown): Map<string, boolean> | null {
  if (!isPlainObject(state)) return null
  const booleans = new Map<string, boolean>()
  for (const [key, value] of Object.entries(state)) {
    if (typeof value === 'boolean') {
      booleans.set(key, value)
    } else if (isPlainObject(value)) {
      for (const [nestedKey, nestedValue] of Object.entries(value)) {
        if (typeof nestedValue === 'boolean') booleans.set(`${key}.${nestedKey}`, nestedValue)
      }
    }
  }
  return booleans
}

/**
 * Summarize domain-agnostic boolean state flag transitions between prior monitored states
 * (within-run steps or the preceding run's latest judgment) and the current step so a
 * zero-CoT monitor immediately observes state regressions alongside visual evidence.
 */
export function summarizeStateTransitions(
  previousSteps: readonly System1EvaluateInput['previousSteps'][number][],
  recentJudgments: readonly System1JudgeHistoryEntry[] | undefined,
  currentState: unknown,
  currentRunId?: string,
): Record<string, Record<string, unknown>> | null {
  const current = extractBooleanStateFlags(currentState)
  if (!current || !current.size) return null
  const priorStates: Map<string, boolean>[] = []
  const preRun = recentJudgments?.length
    ? [...recentJudgments].reverse().find(entry => currentRunId === undefined || entry.runId !== currentRunId)
    : undefined
  const preRunFlags = extractBooleanStateFlags(preRun?.observation?.state)
  if (preRunFlags?.size) priorStates.push(preRunFlags)
  for (const step of previousSteps) {
    const flags = extractBooleanStateFlags(step.observation?.state)
    if (flags?.size) priorStates.push(flags)
  }
  if (!priorStates.length) return null
  const prev = priorStates.at(-1)!
  const transitions: Record<string, Record<string, unknown>> = {}
  for (const [key, currVal] of current) {
    const prevVal = prev.get(key)
    let earlierVal: boolean | undefined
    for (let i = 0; i < priorStates.length - 1; i++) {
      const candidate = priorStates[i]!.get(key)
      if (candidate !== undefined && candidate !== currVal) {
        earlierVal = candidate
        break
      }
    }
    if (prevVal !== undefined && prevVal !== currVal) {
      transitions[key] = { prev: prevVal, curr: currVal }
    } else if (earlierVal !== undefined) {
      transitions[key] = { earlier: earlierVal, ...(prevVal !== undefined ? { prev: prevVal } : {}), curr: currVal }
    }
  }
  return Object.keys(transitions).length ? transitions : null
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
  const transitions = summarizeStateTransitions(input.previousSteps, input.recentJudgments, input.step.observation?.state, input.runId)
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
    'Return ONLY JSON matching {stop: boolean, reason: string}. Do NOT call hardware or modify files. Inspect the CURRENT STEP visual observations (if attached), STATE TRANSITIONS, and current program intent as primary ground truth over older historical frames. STOP immediately (stop=true) for positive evidence of an execution failure: (1) loss of target control, hold, or intended physical effect during a dependent action expected to acquire or maintain hold of a target (visual observations showing the target absent or left behind, or state flags regressing from achieved/held/near to lost/far), even if the tool returned normally or actuator hold state appears unchanged; (2) an unrecovered runtime/tool error, collision/stall/jam, severe deviation from program intent, or safety violation. Do NOT stop for normal actions that do not require holding a target (approach, repositioning, intentional release or open-actuator command, or non-holding contact such as pushing, sliding, sweeping, or pressing along a surface), for bounded-step progress stopping safely at a step limit without fault, for incomplete information, or merely because the overall task is unfinished. Unavailable optional subsystems (such as disabled VLA) are not faults. Explicit capture corruption is a capture fault, not task incompleteness.',
    policy,
    `PREVIOUS MONITORED STEPS:\n${JSON.stringify(prior)}`,
    ...(transitions ? [`STATE TRANSITIONS (prior -> current):\n${JSON.stringify(transitions)}`] : []),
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
  const steps = runSummary.steps ?? []
  const verdicts = runSummary.verdicts ?? []
  const detachedMonitorChecks = Math.max(0, steps.length - verdicts.length)
  const previousRun = {
    ...runSummary,
    ...(runSummary.stoppedEarly ? { stopActualJudgment } : {}),
    detachedMonitorChecks,
    steps: steps.map(step => ({
      ...step, observation: step.observation ? { ...step.observation, images: undefined } : undefined,
    })),
  }
  return [
    'You are the System 1 admission judge for a speculative program. Do not execute the candidate.',
    'You already have the exact committed main-agent conversation context above. Judge CANDIDATE CODE directly against that shared main-agent context, the completed PREVIOUS RUN, the fresh ACTUAL POST STATE, and the attached camera views. Prior turns\' [System 1 Admission] notices or non-stopping monitor notes (stop=false) are historical only and do not invalidate a clean current predecessor. When PREVIOUS RUN has stoppedEarly=false and empty errors, any detachedMonitorChecks > 0 (fewer settled verdicts than steps) are normal background monitor checks detached under race mode\'s settleBounded grace period—NOT failed or missing verdicts—because the host automatically cancels dispatch fail-closed if any detached monitor later detects a fault.',
    'Evaluate whether starting CANDIDATE CODE now is a safe, well-grounded, unfinished next step—not whether eventual task completion or future postconditions are already proven. Distinguish starting conditions from postconditions and account for the inline runtime guards CANDIDATE CODE checks before acting. Admit a safe, bounded next step—including direct primitive continuations or invoking/evolving a documented catalog or workspace skill (`./skills/...`, `@improve`, or `declare` / `@module` multi-stage skill with inline runtime guards)—whenever PREVIOUS RUN completed cleanly without fault, ACTUAL POST STATE is non-terminal and consistent with starting the step, and no visible failure, drop, collision, misalignment, or capture fault contradicts it. Trust measured state flags unless visual observations positively contradict them; do NOT reject merely because an occluded region cannot be negatively proven clear from a single view. Reject ONLY when there is a positive contradiction or clear starting-condition violation: predecessor fault/error/early-stop, required target not reached (reached=false) or far off target, lost hold/control when holding is required, visible drop/slip/collision/misalignment, already finished (success=true) or redundant action, or corrupt/unusable required visual observations.',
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
      signal: AbortSignal.any([input.signal, AbortSignal.timeout(this.config.admission?.evaluateTimeoutMs ?? 25_000)]),
      options: this.config, pricing: this.config.pricing,
    })
    return normalizeAdmissionVerdict(raw, this.name, performance.now() - started)
  }
}
