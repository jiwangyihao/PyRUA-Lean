import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import { createAssistantMessage, createDeveloperMessage, createSystemMessage, createToolResultMessage, createUserMessage, ToolCallId } from '@deepseek-ai/dsh-llm'

export const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aOc8AAAAASUVORK5CYII='
export const image = name => ({ mimeType: 'image/png', data: png, name })
export const signal = () => new AbortController().signal
export const publicCode = 'await tools.move({ x: 0.25 });\nawait tools.grasp({ object: "cup" });'
export const currentArguments = JSON.stringify({ code: publicCode, description: 'Approach and grasp the cup' })

export function attachmentFixture() {
  const reads = [], admissions = []
  const bytes = Buffer.from(png, 'base64')
  const ref = name => ({ attachmentId: createHash('sha256').update(bytes).digest('hex'), mediaType: 'image/png',
    bytes: bytes.length, width: 1, height: 1, ...(name ? { name } : {}) })
  return { reads, admissions, ref, attachments: {
    async admitPromptContent(parts) {
      admissions.push(parts)
      return parts.map(part => part.type === 'image' ? { type: 'image', attachment: ref(part.name) } : part)
    },
    async readImage(reference, abortSignal) {
      abortSignal?.throwIfAborted()
      assert.equal(reference.attachmentId, ref().attachmentId)
      reads.push(reference)
      return { ref: reference, data: bytes }
    },
  } }
}

export function contextFixture() {
  const attachments = attachmentFixture()
  const session = Session.create(SessionId('shared-system1-context'))
  const append = (type, data) => session.append(type, data, { surfaceOp: 'append' })
  append('system/message', { turn: 1, step: 1, message: createSystemMessage('Exact assembled system prompt: use only safe actions.') })
  append('developer/message', { turn: 1, step: 1, message: createDeveloperMessage({ source: { kind: 'user' },
    content: [{ type: 'text', text: 'Explicit operator consent: perform the authorized cup task only.' }] }) })
  append('user/message', createUserMessage({ source: { kind: 'user' }, content: [
    { type: 'text', text: 'Put the cup on the marked pad, starting from this camera view.' },
    { type: 'image', attachment: attachments.ref('initial-front') },
  ] }))
  const source = { provider: 'main-chat', model: 'main-model', replayState: { private: 'PRIVATE_REPLAY_SENTINEL' } }
  append('assistant/message', { turn: 1, step: 1, stream: [], message: createAssistantMessage({ source, content: [
    { type: 'text', text: 'I will inspect the target first.' },
    { type: 'reasoning', text: 'PRIVATE_REASONING_SENTINEL' },
    { type: 'tool-call', id: ToolCallId('closed-call'), name: 'run_code', arguments: '{"code":"return await tools.state({});"}' },
  ] }) })
  append('tool/result', { turn: 1, step: 1, message: createToolResultMessage({ callId: ToolCallId('closed-call'), isError: false,
    content: [{ type: 'text', text: '{"cup_visible":true}' }, { type: 'image', attachment: attachments.ref('state-front') }] }),
    meta: { private: 'PRIVATE_TOOL_METADATA' } })
  append('user/message', createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'Keep the cup upright.' }] }))
  append('assistant/message', { turn: 1, step: 2, stream: [], message: createAssistantMessage({ source, content: [
    { type: 'text', text: 'I will approach the cup and grasp it now.' },
    { type: 'reasoning', text: 'PRIVATE_CURRENT_REASONING' },
    { type: 'tool-call', id: ToolCallId('open-call'), name: 'run_code', arguments: currentArguments },
  ] }) })
  session.append('assistant/attempt', { turn: 1, step: 3, stream: [] })
  const agent = { id: 'episode-agent', session, options: { provider: 'main-chat', model: 'main-model' },
    model: { current: () => ({ provider: 'main-chat', model: 'main-model' }) } }
  return { ...attachments, agent, session, ctx: { attachments: attachments.attachments } }
}

export function judgment(runId, stepIndex, completedAtMs = stepIndex) {
  const verdict = { stepIndex, toolName: 'move', stop: false, replan: false, reason: 'Precise normal motion.', actualJudgment: true, evaluator: 'fixture' }
  return { runId, stepIndex, completedAtMs, toolName: 'move', actionKind: 'motion', owner: 'robot', args: { x: stepIndex / 10 },
    resultText: 'ok', isError: false, observation: { state: { x: stepIndex / 10 }, images: [image(`${runId}-step-${stepIndex}-front`)] }, verdict }
}

export function monitorInput(agent, extra = {}) {
  return { runId: 'current-run', step: { ...judgment('current-run', 4, 10), observation: { state: { vla_enabled: false, vla_desync: true }, images: [image('current-front'), image('current-wrist')] } },
    previousSteps: [], monitoredSpec: { owner: 'robot', toolName: 'move' }, agent, signal: signal(), policy: 'Keep the cup upright.', ...extra }
}

export function admissionInput(agent, extra = {}) {
  return { agent, runId: 'admission-run', signal: signal(), policy: 'Keep the cup upright.', candidateCode: 'await tools.place({ target: "pad" });',
    assumedContextSummary: 'Cup is securely held.', actualPostState: { state: { held: true }, images: [image('post-front')] },
    previousRunSummary: { runId: 'previous-run', stoppedEarly: false, stopReason: null, actualJudgment: false, steps: [], verdicts: [], errors: [] }, ...extra }
}
