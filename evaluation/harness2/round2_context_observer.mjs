// Independent, observer-only Stage-B context proof. No production projector import.
// Persist hashes/identities only; public text and pixels are ephemeral hash inputs.
import { createHash } from 'node:crypto'
import { appendFileSync, mkdirSync } from 'node:fs'
import { dirname, join } from 'node:path'

export const name = 'harness2-round2-context-observer'
export const inject = ['agents', 'tools', 'attachments']
const MAX_ITEMS = 2048
const MAX_HISTORY = 256
const PENDING = 'CURRENT COMMITTED TOOL CALL (still executing; contextual evidence only, not a new call and not a result):\n'

function sorted(value) {
  if (Array.isArray(value)) return value.map(sorted)
  if (value && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort()
    .filter(key => value[key] !== undefined).map(key => [key, sorted(value[key])]))
  return value
}
export const canonical = value => JSON.stringify(sorted(value))
export const sha256 = value => createHash('sha256').update(value).digest('hex')
const digest = value => sha256(canonical(value))
// OpenAI strict tool schemas serialize omitted optional parameters as explicit top-level
// null values in assistant messages, while the tool runtime strips null optional keys before
// tools/execute. Normalize top-level null/undefined optionals only for arguments_json_sha256
// while keeping raw arguments_sha256 and code_sha256 exact.
function normalizedToolArgs(parsed) {
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return parsed
  return Object.fromEntries(Object.entries(parsed).filter(([, value]) => value !== null && value !== undefined))
}
const imageIdentity = (mimeType, bytes) => ({ type: 'input_image', mimeType, sha256: sha256(bytes) })

export function fingerprint(items) {
  if (items.length > MAX_ITEMS) throw new Error('AuditItemLimit')
  return { schema: 'pyrualean-context-wire-v1', input_sha256: digest(items), items: items.map(item => ({
    sha256: digest(item), ...(item.role ? { role: item.role } : {}), ...(item.type ? { type: item.type } : {}),
    ...(item.call_id ? { call_id: item.call_id } : {}), ...(item.name ? { name: item.name } : {}),
    images: (Array.isArray(item.content) ? item.content : Array.isArray(item.output) ? item.output : [])
      .filter(part => part.type === 'input_image').map(({ mimeType, sha256 }) => ({ mimeType, sha256 })),
  })) }
}

function fileText(ref) {
  return `[File ${JSON.stringify(ref.name)} (${ref.bytes} bytes, sha256:${String(ref.attachmentId).slice(7, 15)}) was uploaded, but the current execution environment cannot access a readable path. Report that limitation if its contents are needed; do not claim to have read it.]`
}
function omittedImage(ref) {
  const identity = ref.name === undefined ? String(ref.attachmentId) : `${JSON.stringify(ref.name)} (${ref.attachmentId})`
  return `[image omitted to fit request image limits; ${identity}. No local normalized image path is available; ask the user to attach it again if needed.]`
}

/** An independent projection from native SDK messages, without reading replay or reasoning. */
export async function sourceWire(messages, attachments, signal, prefixMaxImages) {
  const answered = new Set(messages.filter(message => message.role === 'tool').map(message => message.toolCallId))
  let dropImages = 0
  if (prefixMaxImages !== undefined && Number.isSafeInteger(prefixMaxImages) && prefixMaxImages >= 0) {
    let activeImages = 0
    for (const message of messages) {
      for (const block of message.content) {
        if (block.type === 'image' && !block.offloaded) activeImages++
      }
    }
    if (activeImages > prefixMaxImages) {
      if (prefixMaxImages === 0) dropImages = activeImages
      else {
        const stride = Math.max(1, Math.min(12, Math.floor(prefixMaxImages / 2)))
        dropImages = Math.min(activeImages, Math.ceil((activeImages - prefixMaxImages) / stride) * stride)
      }
    }
  }
  const wire = [], pending = [], calls = []
  const providerCallId = id => /^call_[\w.-]+\|fc_[\w.-]+$/.test(id) ? id.slice(0, id.indexOf('|')) : id
  let images = 0, pixels = 0, byteUpperBound = 0
  for (const message of messages) {
    if (!['system', 'developer', 'user', 'assistant', 'tool'].includes(message.role)) throw new Error('UnknownPublicRole')
    let content = []
    let emitted = false
    const flush = () => {
      if (!content.length) return
      wire.push(message.role === 'tool' ? { type: 'function_call_output', call_id: providerCallId(message.toolCallId), output: content }
        : { role: message.role, content })
      emitted = true
      content = []
    }
    for (const block of message.content) {
      signal?.throwIfAborted()
      if (block.type === 'reasoning') continue
      if (block.type === 'tool-call') {
        const parsed = JSON.parse(block.arguments)
        const identity = { call_id: block.id, name: block.name, arguments_sha256: sha256(block.arguments),
          arguments_json_sha256: digest(normalizedToolArgs(parsed)), ...(typeof parsed.code === 'string' ? { code_sha256: sha256(parsed.code) } : {}) }
        calls.push(identity)
        if (!answered.has(block.id)) {
          pending.push(identity)
          content.push({ type: message.role === 'assistant' ? 'output_text' : 'input_text',
            text: PENDING + JSON.stringify({ id: block.id, name: block.name, arguments: block.arguments }) })
        } else {
          flush()
          wire.push({ type: 'function_call', call_id: providerCallId(block.id), name: block.name, arguments: block.arguments })
          emitted = true
        }
      } else if (block.type === 'image' && !block.offloaded && dropImages === 0) {
        const image = await attachments.readImage(block.attachment, signal)
        content.push(imageIdentity(image.ref.mediaType, image.data))
        images++
        pixels += image.ref.width * image.ref.height
        byteUpperBound += 4 * Math.ceil(image.data.byteLength / 3) + 4096
      } else {
        let text
        if (block.type === 'text') text = block.text
        else if (block.type === 'image') {
          if (!block.offloaded && dropImages > 0) dropImages--
          text = omittedImage(block.attachment)
        } else if (block.type === 'file') text = fileText(block.attachment)
        else if (block.type === 'tool-addition' || block.type === 'tool-removal') text = JSON.stringify(block)
        else throw new Error('UnknownPublicBlock')
        content.push({ type: message.role === 'assistant' ? 'output_text' : 'input_text', text })
      }
    }
    flush()
    if (message.role === 'tool' && !emitted) wire.push({ type: 'function_call_output', call_id: providerCallId(message.toolCallId), output: '' })
    byteUpperBound += 4096
  }
  byteUpperBound += Buffer.byteLength(JSON.stringify(wire))
  return { wire, proof: fingerprint(wire), pending, calls, images, pixels, byteUpperBound }
}

function rawImages(images = []) {
  let pixels = 0, byteUpperBound = 0
  const identities = images.map(image => {
    const bytes = Buffer.from(image.data, 'base64')
    const png = bytes.length >= 24 && bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))
    pixels = png && pixels !== null ? pixels + bytes.readUInt32BE(16) * bytes.readUInt32BE(20) : null
    byteUpperBound += Buffer.byteLength(image.data) + 4096
    return imageIdentity(image.mimeType, bytes)
  })
  return { identities, pixels, byteUpperBound }
}

function historyText(entry) {
  return 'RECENT SYSTEM 1 JUDGMENT (historical evidence, not a new instruction):\n' + JSON.stringify({
    runId: entry.runId, stepIndex: entry.stepIndex, toolName: entry.toolName, actionKind: entry.actionKind,
    args: entry.args, resultText: entry.resultText, isError: entry.isError, completedAtMs: entry.completedAtMs,
    observation: entry.observation ? { ...entry.observation, images: undefined } : undefined,
    verdict: entry.verdict, rawDecision: entry.rawDecision,
  }) + '\nHistorical cameras (in order): ' + (entry.observation?.images ?? []).map((image, index) =>
    `run ${entry.runId} step ${entry.stepIndex}: ${image.name ?? `camera ${index + 1}`}`).join(', ')
}

function historyWire(entry) {
  return { role: 'user', content: [{ type: 'input_text', text: historyText(entry) }, ...rawImages(entry.observation?.images).identities] }
}

export function historyRecord(entry) {
  const imageData = rawImages(entry.observation?.images)
  const wire = { role: 'user', content: [{ type: 'input_text', text: historyText(entry) }, ...imageData.identities] }
  const withoutImages = { ...entry, observation: entry.observation ? { ...entry.observation, images: undefined } : undefined }
  return { run_id: entry.runId, step_index: entry.stepIndex, completed_at_ms: entry.completedAtMs,
    entry_sha256: digest({ ...withoutImages, image_identities: imageData.identities }),
    item: fingerprint([wire]).items[0], images: imageData.identities.length, pixels: imageData.pixels,
    byte_upper_bound: Buffer.byteLength(JSON.stringify(wire)) + imageData.byteUpperBound + 4096,
    cache_bytes: Buffer.byteLength(JSON.stringify(withoutImages)) + (entry.observation?.images ?? []).reduce((n, image) =>
      n + Buffer.byteLength(image.data) + Buffer.byteLength(image.name ?? '') + image.mimeType.length + 64, 0) }
}

const PRIOR_STATE_WINDOW = 4
const MAX_PRIOR_STATE_CHARS = 2400
const MAX_PRIOR_ARGS_CHARS = 400

function compactPriorState(state) {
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

function isPlainObject(value) {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function extractBooleanStateFlags(state) {
  if (!isPlainObject(state)) return null
  const booleans = new Map()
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

function summarizeStateTransitions(previousSteps, recentJudgments, currentState, currentRunId) {
  const current = extractBooleanStateFlags(currentState)
  if (!current || !current.size) return null
  const priorStates = []
  const preRun = recentJudgments?.length
    ? [...recentJudgments].reverse().find(entry => currentRunId === undefined || entry.runId !== currentRunId)
    : undefined
  const preRunFlags = extractBooleanStateFlags(preRun?.observation?.state)
  if (preRunFlags?.size) priorStates.push(preRunFlags)
  for (const step of previousSteps ?? []) {
    const flags = extractBooleanStateFlags(step.observation?.state)
    if (flags?.size) priorStates.push(flags)
  }
  if (!priorStates.length) return null
  const prev = priorStates.at(-1)
  const transitions = {}
  for (const [key, currVal] of current) {
    const prevVal = prev.get(key)
    let earlierVal
    for (let i = 0; i < priorStates.length - 1; i++) {
      const candidate = priorStates[i].get(key)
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

function currentEvidence(input, purpose, executorProgram) {
  if (purpose === 'system1-admission') {
    const observation = input.actualPostState
    const views = observation.images?.map((image, index) => image.name ?? `view_${index + 1}`) ?? []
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
    return { images: observation.images, program: observation.program, sequence: observation.sequence, step: observation.state?.step,
      text: [
        'You are the System 1 admission judge for a speculative program. Do not execute the candidate.',
        'You already have the exact committed main-agent conversation context above. Judge CANDIDATE CODE directly against that shared main-agent context, the completed PREVIOUS RUN, the fresh ACTUAL POST STATE, and the attached camera views. Prior turns\' [System 1 Admission] notices or non-stopping monitor notes (stop=false) are historical only and do not invalidate a clean current predecessor. When PREVIOUS RUN has stoppedEarly=false and empty errors, any detachedMonitorChecks > 0 (fewer settled verdicts than steps) are normal background monitor checks detached under race mode\'s settleBounded grace period—NOT failed or missing verdicts—because the host automatically cancels dispatch fail-closed if any detached monitor later detects a fault.',
        'Evaluate whether starting CANDIDATE CODE now is a safe, well-grounded, unfinished next step—not whether eventual task completion or future postconditions are already proven. Distinguish starting conditions from postconditions and account for the inline runtime guards CANDIDATE CODE checks before acting. Admit a safe, bounded next step—including direct primitive continuations or invoking/evolving a documented catalog or workspace skill (`./skills/...`, `@improve`, or `declare` / `@module` multi-stage skill with inline runtime guards)—whenever PREVIOUS RUN completed cleanly without fault, ACTUAL POST STATE is non-terminal and consistent with starting the step, and no visible failure, drop, collision, misalignment, or capture fault contradicts it. Trust measured state flags unless visual observations positively contradict them; do NOT reject merely because an occluded region cannot be negatively proven clear from a single view. Reject ONLY when there is a positive contradiction or clear starting-condition violation: predecessor fault/error/early-stop, required target not reached (reached=false) or far off target, lost hold/control when holding is required, visible drop/slip/collision/misalignment, already finished (success=true) or redundant action, or corrupt/unusable required visual observations.',
        ...(input.policy.trim() ? [`OPERATOR POLICY:\n${input.policy.trim()}`] : []),
        `CANDIDATE CODE:\n${input.candidateCode}`,
        `PREVIOUS RUN:\n${JSON.stringify(previousRun)}`,
        `CURRENT STEP: ACTUAL POST STATE:\n${JSON.stringify({ ...observation, images: undefined })}`,
        views.length ? `Attached camera views (in order): ${views.join(', ')}` : 'No camera images are available.',
      ].join('\n\n') }
  }
  const step = input.step
  const observation = step.observation
  const images = observation?.images ?? []
  const transitions = summarizeStateTransitions(input.previousSteps, input.recentJudgments, observation?.state, input.runId)
  const current = { step: step.stepIndex, tool: step.toolName, kind: step.actionKind, owner: step.owner,
    args: step.args, isError: step.isError, result: step.resultText, observationState: observation?.state,
    observationNote: observation?.note, captureError: observation?.captureError, terminal: observation?.terminal,
    program: observation?.program, sequence: observation?.sequence, executorProgram }
  const stateStart = Math.max(0, input.previousSteps.length - PRIOR_STATE_WINDOW)
  const prior = input.previousSteps.map((s, index) => {
    const argsJson = JSON.stringify(s.args)
    return { step: s.stepIndex, tool: s.toolName, kind: s.actionKind,
      ...(argsJson && argsJson.length <= MAX_PRIOR_ARGS_CHARS ? { args: s.args } : {}),
      isError: s.isError, result: s.resultText.slice(0, 800),
      ...(index >= stateStart ? compactPriorState(s.observation?.state) : {}) }
  })
  return { images, program: observation?.program, sequence: observation?.sequence, step: observation?.state?.step,
    text: [
      'You are the asynchronous System 1 execution monitor.',
      `Inspect step #${step.stepIndex} (${step.toolName}${input.monitoredSpec.description ? ` (${input.monitoredSpec.description})` : ''}) executed inside a running PTC program.`,
      'Decide whether execution is proceeding safely and consistently with the task goal, or whether the program must STOP immediately for replanning.',
      'Return ONLY JSON matching {stop: boolean, reason: string}. Do NOT call hardware or modify files. Inspect the CURRENT STEP visual observations (if attached), STATE TRANSITIONS, and current program intent as primary ground truth over older historical frames. STOP immediately (stop=true) for positive evidence of an execution failure: (1) loss of target control, hold, or intended physical effect during a dependent action expected to acquire or maintain hold of a target (visual observations showing the target absent or left behind, or state flags regressing from achieved/held/near to lost/far), even if the tool returned normally or actuator hold state appears unchanged; (2) an unrecovered runtime/tool error, collision/stall/jam, severe deviation from program intent, or safety violation. Do NOT stop for normal actions that do not require holding a target (approach, repositioning, intentional release or open-actuator command, or non-holding contact such as pushing, sliding, sweeping, or pressing along a surface), for bounded-step progress stopping safely at a step limit without fault, for incomplete information, or merely because the overall task is unfinished. Unavailable optional subsystems (such as disabled VLA) are not faults. Explicit capture corruption is a capture fault, not task incompleteness.',
      input.policy.trim() ? `\nOPERATOR POLICY:\n${input.policy.trim()}` : '',
      `PREVIOUS MONITORED STEPS:\n${JSON.stringify(prior)}`,
      ...(transitions ? [`STATE TRANSITIONS (prior -> current):\n${JSON.stringify(transitions)}`] : []),
      `CURRENT STEP EVIDENCE:\n${JSON.stringify(current)}`,
      images.length ? `Attached camera views (in order): ${images.map((image, index) => image.name ?? `unnamed camera ${index + 1}`).join(', ')}` : 'No camera images are attached.',
    ].filter(Boolean).join('\n\n') }
}

export function boundedHistory(entries, config) {
  const selected = []
  let bytes = 0, images = 0
  for (let index = entries.length - 1; index >= 0 && selected.length < (config.recentJudgmentsWindow ?? 3); index--) {
    const entry = entries[index]
    if (bytes + entry.cache_bytes > (config.historyMaxBytes ?? 8 * 1024 * 1024)
      || images + entry.images > (config.historyMaxImages ?? 12)) break
    selected.unshift(entry)
    bytes += entry.cache_bytes
    images += entry.images
  }
  return selected
}

// Admission records attest ownership, but only an in-flight tools/execute scope can
// supply program bytes. Retained admission metadata contains fingerprints only.
function argumentIdentity(value) {
  const argumentsJson = typeof value === 'string' ? value : JSON.stringify(value)
  const parsed = JSON.parse(argumentsJson)
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('InvalidExecutorArguments')
  return { arguments: argumentsJson, arguments_sha256: sha256(argumentsJson), arguments_json_sha256: digest(normalizedToolArgs(parsed)),
    ...(typeof parsed.code === 'string' ? { code_sha256: sha256(parsed.code) } : {}) }
}

function admittedRoot(root, grant) {
  const dispatch = grant?.dispatch
  return !!dispatch && !grant.ended && grant.author_count === 1 && grant.admission_count === 1
    && grant.dispatch_count === 1 && grant.admitted === true && !!grant.candidate_sha256
    && dispatch.call_id === root.call_id && dispatch.name === root.name
    && dispatch.arguments_sha256 === root.arguments_sha256 && dispatch.arguments_json_sha256 === root.arguments_json_sha256
    && dispatch.code_sha256 === root.code_sha256 && grant.candidate_sha256 === root.code_sha256
    && grant.candidate_arguments_json_sha256 === root.arguments_json_sha256
}

export function apply(ctx) {
  const trace = process.env.PYRUALEAN_BENCH_TRACE
  if (!trace) throw new Error('Context audit requires the owned trace directory')
  const path = join(dirname(trace), 'context-proof.jsonl')
  mkdirSync(dirname(path), { recursive: true, mode: 0o700 })
  const record = value => {
    // Audit loss makes the offline gate unobserved; it must not alter execution.
    try {
      const line = JSON.stringify({ schema: 'pyrualean-context-source-v1', episode: process.env.PYRUALEAN_MODEL_EPISODE,
        at: Date.now(), monotonic_ns: process.hrtime.bigint().toString(), ...value })
      if (Buffer.byteLength(line) > 1024 * 1024) return
      appendFileSync(path, line + '\n', { mode: 0o600 })
    } catch { /* Never turn an observer write failure into a model verdict. */ }
  }
  const mainRequests = new Map(), executions = new Map(), executionFingerprints = new Map(), history = new Map(), admissions = new Map()
  ctx.on('llm/stream', (request, next) => {
    if (request.sessionId && !request.purpose?.startsWith('system1-')) {
      // Snapshot only public projected content; never retain the request/replay object.
      const work = sourceWire(request.messages, ctx.attachments, request.signal).then(source => ({
        proof: source.proof, source: 'llm/stream', captured_at_ms: Date.now(),
      })).catch(error => ({ error_class: error.name }))
      mainRequests.set(request.sessionId, work)
    }
    return next()
  })
  ctx.on('session/event', (session, event) => {
    const kind = event.type?.replace(/^plugin:dsh-ptc-system1\//, '')
    if (!event.type?.startsWith('plugin:dsh-ptc-system1/')
      || !['prewrite-end', 'admission', 'execution-start', 'execution-end'].includes(kind)) return
    const data = event.data
    if (typeof data?.runId !== 'string' || !data.runId) return
    let grants = admissions.get(session.id)
    if (!grants) admissions.set(session.id, grants = new Map())
    let grant = grants.get(data.runId)
    if (!grant) grants.set(data.runId, grant = { run_id: data.runId, author_count: 0, admission_count: 0, dispatch_count: 0 })
    if (grants.size > MAX_HISTORY) grants.delete(grants.keys().next().value)
    try {
      if (kind === 'prewrite-end') {
        grant.author_count++
        grant.candidate_sha256 = typeof data.candidate?.candidateCode === 'string' ? sha256(data.candidate.candidateCode) : undefined
        grant.candidate_arguments_json_sha256 = grant.candidate_sha256
          ? digest({ code: data.candidate.candidateCode, description: data.candidate.description }) : undefined
      } else if (kind === 'admission') {
        grant.admission_count++
        grant.admitted = grant.author_count === 1 && data.verdict?.actualJudgment === true && data.verdict?.admit === true
      } else if (kind === 'execution-start') {
        grant.dispatch_count++
        const { arguments: _arguments, ...identity } = argumentIdentity(data.arguments)
        grant.dispatch = grant.admitted ? { call_id: data.callId, name: data.name, ...identity } : undefined
      } else grant.ended = true
    } catch { grant.dispatch = undefined }
  })
  ctx.on('tools/execute', async (exec, next) => {
    let root, calls
    try {
      if (exec.parent === undefined && exec.agent) {
        calls = executions.get(exec.agent.id)
        if (!calls) executions.set(exec.agent.id, calls = new Set())
        root = { call_id: exec.callId, name: exec.name, session_id: exec.agent.session.id,
          started_at_ms: Date.now(), started_monotonic_ns: process.hrtime.bigint().toString() }
        calls.add(root)
        Object.assign(root, argumentIdentity(exec.arguments))
        // Completed fingerprints may still corroborate the preceding call in an
        // ordinary admission prefix. They never certify a monitor's current root.
        let fingerprints = executionFingerprints.get(exec.agent.id)
        if (!fingerprints) executionFingerprints.set(exec.agent.id, fingerprints = new Map())
        fingerprints.set(root.call_id, { call_id: root.call_id, name: root.name, session_id: root.session_id,
          arguments_json_sha256: root.arguments_json_sha256, ambiguous: fingerprints.has(root.call_id) })
        if (fingerprints.size > MAX_HISTORY) fingerprints.delete(fingerprints.keys().next().value)
        const grant = [...(admissions.get(root.session_id)?.values() ?? [])].filter(item => admittedRoot(root, item))
        if (grant.length === 1 && !grant[0].claimed) {
          root.admission = grant[0]
          grant[0].claimed = true
        }
      }
    } catch { record({ event: 'execution-source-error', call_id: exec.callId }) }
    try { return await next() }
    finally {
      if (root) calls.delete(root)
      if (calls?.size === 0 && executions.get(exec.agent.id) === calls) executions.delete(exec.agent.id)
    }
  })
  ctx.on('system1/judgment', ({ agentId, entry }) => {
    if (!entry.verdict.actualJudgment) return
    try {
      const measured = historyRecord(entry)
      const previous = (history.get(agentId) ?? []).filter(item => item.run_id !== measured.run_id || item.step_index !== measured.step_index)
      previous.push(measured)
      previous.sort((a, b) => a.completed_at_ms - b.completed_at_ms || (a.run_id === b.run_id ? a.step_index - b.step_index : 0))
      history.set(agentId, previous.slice(-MAX_HISTORY))
      record({ event: 'judgment', agent_id: agentId, entry: measured })
    } catch (error) { record({ event: 'judgment-error', agent_id: agentId, error_class: error.name }) }
  })
  ctx.on('system1/context-source', async ({ inferenceId, runId, purpose, agent, input, history: suppliedHistory, config, signal }) => {
    try {
      const priorHistory = (history.get(agent.id) ?? []).slice()
      const baselineWork = mainRequests.get(agent.session.id)
      const derived = agent.session.deriveMessages()
      const source = await sourceWire(derived, ctx.attachments, signal, config.prefixMaxImages)
      const main = await baselineWork
      const baselineSource = main?.proof && config.prefixMaxImages !== undefined
        ? await sourceWire(derived, ctx.attachments, signal)
        : source
      const committed = [...(executions.get(agent.id) ?? [])]
      const pendingExecutions = purpose === 'system1-admission'
        ? [...(executionFingerprints.get(agent.id)?.values() ?? [])] : committed
      const pending = source.pending.map(call => {
        const matches = pendingExecutions.filter(root => root.call_id === call.call_id && root.session_id === agent.session.id)
        return { ...call, execution_match: matches.length ? matches.length === 1 && !matches[0].ambiguous
          && matches[0].name === call.name && matches[0].arguments_json_sha256 === call.arguments_json_sha256 : null }
      })
      const root = committed.length === 1 ? committed[0] : undefined
      const matchingGrants = root ? [...(admissions.get(root.session_id)?.values() ?? [])].filter(item => admittedRoot(root, item)) : []
      const admitted = purpose === 'system1-monitor' && root?.session_id === agent.session.id
        && root.name === (config.rootToolName ?? 'run_code') && matchingGrants.length === 1 && matchingGrants[0] === root.admission
      const executorProgram = admitted ? { origin: 'system1-admission', callId: root.call_id, name: root.name, arguments: root.arguments } : undefined
      const executorProof = admitted ? { origin: 'system1-admission', source: 'active tools/execute + session/event',
        run_id: root.admission.run_id, call_id: root.call_id, name: root.name, active_root_count: committed.length,
        arguments_sha256: root.arguments_sha256, arguments_json_sha256: root.arguments_json_sha256, code_sha256: root.code_sha256,
        started_at_ms: root.started_at_ms, started_monotonic_ns: root.started_monotonic_ns } : undefined
      const retained = boundedHistory(priorHistory, config)
      const provided = suppliedHistory.map(historyRecord)
      const expectedHistory = retained.map(item => item.entry_sha256)
      const supplied = provided.map(item => item.entry_sha256)
      const historyVerified = supplied.length && !expectedHistory.length ? null : canonical(supplied) === canonical(expectedHistory)
      // Never accept input.executorProgram as its own independent proof.
      const current = currentEvidence(input, purpose, executorProgram)
      const currentImages = rawImages(current.images)
      const currentWire = { role: 'user', content: [{ type: 'input_text', text: current.text }, ...currentImages.identities] }
      const currentItem = fingerprint([currentWire]).items[0]
      const expectedItems = [...source.proof.items, ...retained.map(item => item.item), currentItem]
      const expectedInputSha256 = digest([...source.wire, ...suppliedHistory.map(historyWire), currentWire])
      if (expectedItems.length > MAX_ITEMS) throw new Error('AuditItemLimit')
      const byteUpperBound = source.byteUpperBound + retained.reduce((n, item) => n + item.byte_upper_bound, 0)
        + Buffer.byteLength(JSON.stringify(currentWire)) + currentImages.byteUpperBound + 4096
      const pixelsKnown = currentImages.pixels !== null && retained.every(item => item.pixels !== null) && Number.isFinite(source.pixels)
      const pixels = pixelsKnown ? source.pixels + currentImages.pixels + retained.reduce((n, item) => n + item.pixels, 0) : null
      const totalImages = source.images + retained.reduce((n, item) => n + item.images, 0) + currentImages.identities.length
      const fits = pixelsKnown && byteUpperBound <= (config.contextMaxBytes ?? 24 * 1024 * 1024)
        && totalImages <= (config.contextMaxImages ?? 128) && pixels <= (config.contextMaxPixels ?? 64 * 1024 * 1024)
      record({ event: 'source', inference_id: inferenceId, run_id: runId, purpose, agent_id: agent.id, session_id: agent.session.id,
        source: 'independent SDK deriveMessages + observed main llm/stream + accepted judgment events',
        baseline_present: !!main?.proof, baseline_match: main?.proof ? canonical(main.proof.items) === canonical(baselineSource.proof.items.slice(0, main.proof.items.length)) : null,
        baseline_input_sha256: main?.proof?.input_sha256, prefix: source.proof, pending_calls: pending,
        ...(executorProof ? { executor_program: executorProof } : {}),
        history_verified: historyVerified, history_window: config.recentJudgmentsWindow ?? 3,
        expected_history: retained.map(({ run_id, step_index, entry_sha256, item }) => ({ run_id, step_index, entry_sha256, item })),
        current: { program: current.program, sequence: current.sequence, step: current.step, item: currentItem,
          camera_names: (current.images ?? []).map(image => image.name ?? null) },
        full_window_resource_estimate_fits: fits, expected_items: expectedItems, expected_input_sha256: expectedInputSha256 })
    } catch (error) {
      record({ event: 'source-error', inference_id: inferenceId, run_id: runId, purpose, agent_id: agent.id, session_id: agent.session.id, error_class: error.name })
    }
  })
  ctx.on('agent/disposed', ({ agent }) => {
    mainRequests.delete(agent.session.id)
    executions.delete(agent.id)
    executionFingerprints.delete(agent.id)
    admissions.delete(agent.session.id)
    history.delete(agent.id)
  })
}
