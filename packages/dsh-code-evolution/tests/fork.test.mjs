import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import {
  createAssistantMessage,
  createToolResultMessage,
  createUserMessage,
  isAgentLoopRequest,
  LlmAdapter,
  LlmRuntime,
  markAgentLoopRequest,
  ToolCallId,
} from '@deepseek-ai/dsh-llm'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import {
  clearMainRequestTemplate,
  COMPILER_FORK_IMAGE_STUB,
  isIsomorphicReadOnlyFork,
  ownsReadOnlyFork,
  parseStructuredTextOutput,
  recordCapturedModuleSubmission,
  recordMainRequestTemplate,
  runReadOnlyFork,
  stripForkContentImages,
  stripForkMessageImages,
} from '../lib/fork.js'
import { unfinishedTurnContext } from '../lib/fork-context.js'
import { parseModuleCodeSubmission, SUBMIT_MODULE_CODE_LARK_GRAMMAR, SUBMIT_MODULE_CODE_TOOL, SUBMIT_MODULE_CODE_TOOL_SCHEMA } from '../lib/module-tool.js'
import { MODULE_EDIT_SCHEMA } from '../lib/subagent.js'

const imgRef = name => ({
  attachmentId: `sha256:${name}`,
  mediaType: 'image/png',
  bytes: 120_000,
  width: 512,
  height: 512,
  name,
})

test('stripForkContentImages and stripForkMessageImages replace all image variants with compact stubs while preserving text, tool calls, contracts, and errors', () => {
  const originalMessages = [
    createUserMessage({
      source: { kind: 'user' },
      content: [
        { type: 'text', text: 'Task contract: compute trajectory.' },
        { type: 'image', attachment: imgRef('turn1-main') },
        { type: 'image', attachment: imgRef('turn1-aux'), offloaded: true },
      ],
    }),
    createAssistantMessage({
      source: { provider: 'p', model: 'm' },
      content: [
        { type: 'text', text: 'Calling run_code.' },
        { type: 'tool-call', id: ToolCallId('call-1'), name: 'run_code', arguments: '{"code":"return 1"}' },
      ],
    }),
    createToolResultMessage({
      callId: ToolCallId('call-1'),
      isError: true,
      content: [
        { type: 'text', text: 'RuntimeError: boundary exceeded' },
        { type: 'image', attachment: imgRef('turn1-error-frame') },
      ],
    }),
    // Wire-style image blocks are also stripped cleanly if encountered.
    {
      role: 'user',
      content: [
        { type: 'text', text: 'Wire payload' },
        { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
        { type: 'input_image', image_url: 'data:image/png;base64,BBBB' },
      ],
    },
  ]
  const snapshotBefore = JSON.stringify(originalMessages)

  const stripped = stripForkMessageImages(originalMessages)
  assert.notEqual(stripped, originalMessages)
  assert.equal(JSON.stringify(originalMessages), snapshotBefore, 'must never mutate input messages')

  // Assistant message with no images keeps referential identity.
  assert.equal(stripped[1], originalMessages[1])

  // All image blocks are replaced with the compact stub.
  const allBlocks = stripped.flatMap(m => m.content)
  assert.equal(allBlocks.some(b => b.type === 'image' || b.type === 'image_url' || b.type === 'input_image'), false)
  assert.equal(allBlocks.filter(b => b.type === 'text' && b.text === COMPILER_FORK_IMAGE_STUB).length, 5)

  // All text, tool calls, toolCallId, and isError fields remain verbatim.
  assert.equal(stripped[0].content[0].text, 'Task contract: compute trajectory.')
  assert.deepEqual(stripped[1].content[1], { type: 'tool-call', id: 'call-1', name: 'run_code', arguments: '{"code":"return 1"}' })
  assert.equal(stripped[2].toolCallId, 'call-1')
  assert.equal(stripped[2].isError, true)
  assert.equal(stripped[2].content[0].text, 'RuntimeError: boundary exceeded')
  assert.equal(stripped[3].content[0].text, 'Wire payload')

  // Text-only content returns identical reference without copying.
  const textOnly = [{ type: 'text', text: 'plain' }]
  assert.equal(stripForkContentImages(textOnly), textOnly)
})

test('unfinishedTurnContext with stripImages=true omits binary image blocks while preserving text, answered tool calls, and errors', () => {
  const imageBlock = { type: 'image', attachment: imgRef('unfinished-view') }
  const session = {
    snapshotEvents: () => [
      { type: 'user/message', msg: { role: 'user', content: [{ type: 'text', text: 'old-turn' }] } },
      { type: 'turn/end' },
      { type: 'user/message', msg: { role: 'user', content: [{ type: 'text', text: 'active-turn-contract' }, imageBlock] } },
      { type: 'assistant/message', msg: { role: 'assistant', content: [{ type: 'tool-call', id: 'c1', name: 'inspect', arguments: '{"k":1}' }] } },
      { type: 'tool/result', msg: { role: 'tool', toolCallId: 'c1', isError: true, content: [{ type: 'text', text: 'err-detail' }, imageBlock] } },
    ],
    deriveEventMessage: e => e.msg,
  }
  const strippedBlocks = unfinishedTurnContext(session, { stripImages: true })
  assert.equal(strippedBlocks.length, 1)
  assert.equal(strippedBlocks[0].type, 'text')
  assert.match(strippedBlocks[0].text, /active-turn-contract/)
  assert.match(strippedBlocks[0].text, /err-detail/)
  assert.match(strippedBlocks[0].text, /inspect/)
  assert.ok(strippedBlocks[0].text.includes(COMPILER_FORK_IMAGE_STUB))
  assert.doesNotMatch(strippedBlocks[0].text, /old-turn|attachmentId/)
})

test('runReadOnlyFork strips historical and unfinished-turn images on real LlmRuntime without affecting concurrent main requests or parent effort inheritance', async t => {
  const ctx = new Context()
  const llmFiber = await ctx.plugin(LlmRuntime)
  t.after(() => llmFiber.dispose())

  const adapterRequests = []
  const downstreamStreamRequests = []
  const offStreamObserver = ctx.on('llm/stream', (request, next) => {
    downstreamStreamRequests.push(request)
    return next()
  })
  t.after(offStreamObserver)
  class RecordingAdapter extends LlmAdapter {
    async resolveModel(provider, model) {
      return {
        provider,
        id: model,
        name: model,
        reasoning: { efforts: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }], defaultEffort: 'high' },
      }
    }
    async *stream(request) {
      adapterRequests.push(request)
      yield { type: 'text-delta', index: 0, text: 'ok' }
      yield { type: 'finish', reason: { kind: 'stop' } }
    }
  }
  const disposeAdapter = ctx.llm.registerAdapter(['main-provider'], new RecordingAdapter())
  t.after(disposeAdapter)

  const parentSession = Session.create(SessionId('main-parent-session'))
  parentSession.append('user/message', createUserMessage({
    source: { kind: 'user' },
    content: [
      { type: 'text', text: 'Historical turn 1 specification.' },
      { type: 'image', attachment: imgRef('hist-1') },
    ],
  }), { surfaceOp: 'append' })
  parentSession.append('assistant/message', {
    turn: 1,
    step: 1,
    stream: [],
    message: createAssistantMessage({
      source: { provider: 'main-provider', model: 'main-model' },
      content: [{ type: 'tool-call', id: ToolCallId('hist-call'), name: 'run_code', arguments: '{"code":"await tools.step({})"}' }],
    }),
  }, { surfaceOp: 'append' })
  parentSession.append('tool/result', {
    turn: 1,
    step: 1,
    message: createToolResultMessage({
      callId: ToolCallId('hist-call'),
      isError: false,
      content: [
        { type: 'text', text: '{"ok":true}' },
        { type: 'image', attachment: imgRef('hist-2') },
      ],
    }),
  }, { surfaceOp: 'append' })
  parentSession.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
  parentSession.append('user/message', createUserMessage({
    source: { kind: 'user' },
    content: [
      { type: 'text', text: 'Unfinished turn note.' },
      { type: 'image', attachment: imgRef('active-turn-img') },
    ],
  }), { surfaceOp: 'append' })

  const parentBefore = JSON.stringify(parentSession.deriveMessages())
  const parentAgent = {
    id: parentSession.id,
    session: parentSession,
    ctx,
    options: { provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' },
    model: { current: () => ({ provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' }) },
  }

  const activations = []
  let ownedDuringActivation = false
  ctx.provide('subagents', {
    async startActivation(spec) {
      activations.push(spec)
      ownedDuringActivation = ownsReadOnlyFork(ctx, spec.childId)
      const childHistory = [
        ...parentSession.deriveMessages(),
        createUserMessage({ source: { kind: 'user' }, content: spec.request.prompt }),
      ]
      // Simulate real child agent calling prepared.stream (frozen agent-loop request) AND concurrent main request.
      const childReq = markAgentLoopRequest(Object.freeze({
        provider: 'main-provider',
        model: 'main-model',
        reasoningEffort: spec.request.agentOptions?.reasoningEffort ?? 'high',
        messages: childHistory,
        sessionId: spec.childId,
        signal: spec.signal,
      }))
      const mainReq = markAgentLoopRequest(Object.freeze({
        provider: 'main-provider',
        model: 'main-model',
        reasoningEffort: 'high',
        messages: parentSession.deriveMessages(),
        sessionId: parentSession.id,
        signal: spec.signal,
      }))
      const preparedChild = await ctx.llm.prepareCall({ provider: 'main-provider', model: 'main-model', reasoningEffort: childReq.reasoningEffort }, spec.signal)
      const dispatchedChild = markAgentLoopRequest(Object.freeze({ ...childReq, ...preparedChild.config }))
      for await (const _chunk of preparedChild.stream(dispatchedChild)) { /* drain */ }
      for await (const _chunk of ctx.llm.stream(mainReq)) { /* drain */ }

      return {
        result: Promise.resolve({
          stopReason: 'completed',
          structured: { source: 'export function f() { return 1 }', summary: 'implemented f' },
        }),
        async dispose() {},
      }
    },
  })

  // 1. Default config inherits parent reasoning effort (does NOT force reasoningEffort='low').
  const out = await runReadOnlyFork(ctx, {}, {
    agent: parentAgent,
    signal: new AbortController().signal,
    role: 'implementer',
    label: 'implement: skills/f.f',
    prompt: 'Implement function f.',
    schema: MODULE_EDIT_SCHEMA,
  })
  assert.equal(out.summary, 'implemented f')
  assert.equal(ownedDuringActivation, true)
  assert.equal(ownsReadOnlyFork(ctx, activations[0].childId), false, 'child reservation must be released after fork settles')
  assert.equal(activations[0].request.agentOptions, undefined, 'default fork must inherit parent reasoning effort instead of forcing low')
  assert.equal(activations[0].request.prompt.some(b => b.type === 'image'), false, 'fork prompt must not carry binary/attachment images')
  assert.equal(JSON.stringify(parentSession.deriveMessages()), parentBefore, 'parent session must stay unmutated')

  assert.equal(adapterRequests.length, 2)
  assert.equal(downstreamStreamRequests.length, 2, 'prepend interceptor must avoid double-observing unstripped fork requests downstream')
  assert.equal(isAgentLoopRequest(downstreamStreamRequests[0]), true, 'stripped fork request must preserve agent-loop marker')
  const [childAdapterReq, mainAdapterReq] = adapterRequests
  assert.equal(childAdapterReq.sessionId, activations[0].childId)
  const childBlocks = childAdapterReq.messages.flatMap(m => m.content)
  assert.equal(childBlocks.some(b => b.type === 'image'), false, 'compiler fork must send ZERO image blocks to LLM adapter')
  assert.ok(childBlocks.some(b => b.type === 'text' && b.text === COMPILER_FORK_IMAGE_STUB))
  assert.ok(childBlocks.some(b => b.type === 'text' && b.text.includes('Historical turn 1 specification.')))
  assert.ok(childBlocks.some(b => b.type === 'tool-call' && b.name === 'run_code'))
  assert.ok(childBlocks.some(b => b.type === 'text' && b.text === '{"ok":true}'))
  assert.ok(childBlocks.some(b => b.type === 'text' && b.text.includes('Unfinished turn note.')))

  // Main session request running concurrently keeps all 3 of its images intact!
  assert.equal(mainAdapterReq.sessionId, parentSession.id)
  const mainImages = mainAdapterReq.messages.flatMap(m => m.content).filter(b => b.type === 'image')
  assert.equal(mainImages.length, 3, 'concurrent Main Agent requests must retain all images untouched')

  // 2. Explicit subagentReasoning='low' override is still honored cleanly for A/B comparison.
  await runReadOnlyFork(ctx, { subagentReasoning: 'low' }, {
    agent: parentAgent,
    signal: new AbortController().signal,
    role: 'implementer',
    label: 'implement: skills/g.g',
    prompt: 'Implement function g.',
    schema: MODULE_EDIT_SCHEMA,
  })
  assert.deepEqual(activations[1].request.agentOptions, { reasoningEffort: 'low' })
})

test('runReadOnlyFork uses truly isomorphic parent system, tools, and untouched image messages when a MainRequestTemplate is recorded', async t => {
  const ctx = new Context()
  const llmFiber = await ctx.plugin(LlmRuntime)
  t.after(() => {
    clearMainRequestTemplate(ctx)
    return llmFiber.dispose()
  })

  const adapterRequests = []
  class RecordingAdapter extends LlmAdapter {
    async resolveModel(provider, model) {
      return {
        provider,
        id: model,
        name: model,
        reasoning: { efforts: [{ id: 'low', name: 'Low' }, { id: 'high', name: 'High' }], defaultEffort: 'high' },
      }
    }
    async *stream(request) {
      adapterRequests.push(request)
      yield { type: 'text-delta', index: 0, text: '{"source":"export async function h() { return 42 }","summary":"implemented h"}' }
      yield { type: 'finish', reason: { kind: 'stop' } }
    }
  }
  const disposeAdapter = ctx.llm.registerAdapter(['main-provider'], new RecordingAdapter())
  t.after(disposeAdapter)

  const parentSession = Session.create(SessionId('pyrualean-iso-parent'))
  const parentTools = [
    { name: 'run_code', description: 'Execute PTC', parameters: { type: 'object', properties: { code: { type: 'string' } }, required: ['code'] } },
  ]
  const parentMessages = [
    createUserMessage({
      source: { kind: 'user' },
      content: [
        { type: 'text', text: 'Turn 1 visual task context.' },
        { type: 'image', attachment: imgRef('turn1-cam') },
      ],
    }),
  ]
  const mainRequest = {
    provider: 'main-provider',
    model: 'main-model',
    reasoningEffort: 'high',
    system: 'EXACT_MAIN_SYSTEM_PROMPT',
    tools: parentTools,
    messages: parentMessages,
    sessionId: parentSession.id,
  }
  recordMainRequestTemplate(ctx, String(parentSession.id), mainRequest)

  const parentAgent = {
    id: parentSession.id,
    session: parentSession,
    ctx,
    options: { provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' },
    model: { current: () => ({ provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' }) },
  }

  let activationSpec
  let isoFlagDuringActivation = false
  ctx.provide('subagents', {
    async startActivation(spec) {
      activationSpec = spec
      isoFlagDuringActivation = isIsomorphicReadOnlyFork(ctx, spec.childId)
      const prepared = await ctx.llm.prepareCall({ provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' }, spec.signal)
      const childReq = markAgentLoopRequest(Object.freeze({
        ...prepared.config,
        system: 'DIFFERENT_CHILD_SYSTEM',
        tools: [],
        // Simulate real DSH agent loop: child system + parent history + compiler prompt + trailing runtime-context snapshot!
        messages: [
          createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'stale-fork-seed' }] }),
          createUserMessage({ source: { kind: 'user' }, content: spec.request.prompt }),
          createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'Current runtime context. This snapshot supersedes earlier runtime-context snapshots.' }] }),
        ],
        sessionId: spec.childId,
        signal: spec.signal,
      }))
      let text = ''
      for await (const chunk of prepared.stream(childReq)) {
        if (chunk.type === 'text-delta') text += chunk.text
      }
      return {
        result: Promise.resolve({
          stopReason: 'completed',
          output: [{ type: 'text', text }],
        }),
        async dispose() {},
      }
    },
  })

  const out = await runReadOnlyFork(ctx, {}, {
    agent: parentAgent,
    signal: new AbortController().signal,
    role: 'implementer',
    label: 'implement: skills/h.h',
    prompt: 'Implement function h.',
    schema: MODULE_EDIT_SCHEMA,
  })
  assert.equal(out.summary, 'implemented h')
  assert.equal(out.source, 'export async function h() { return 42 }')
  assert.equal(isoFlagDuringActivation, true)
  assert.equal(isIsomorphicReadOnlyFork(ctx, activationSpec.childId), false)
  assert.equal(activationSpec.request.outputSchema, undefined, 'isomorphic fork must omit outputSchema so structured_output tool is not injected')

  assert.equal(adapterRequests.length, 1)
  const sent = adapterRequests[0]
  assert.equal(sent.sessionId, activationSpec.childId, 'child sessionId attribution must remain intact for auditing')
  assert.equal(sent.system, 'EXACT_MAIN_SYSTEM_PROMPT', 'must preserve exact Main Agent system prompt')
  assert.deepEqual(sent.tools, parentTools, 'must preserve exact Main Agent tools array')
  assert.equal(sent.messages.length, 3, 'must preserve exact parent messages prefix plus compiler prompt AND trailing runtime-context snapshot')
  assert.deepEqual(sent.messages[0], parentMessages[0], 'must keep parent image message untouched for KV-cache sharing')
  assert.match(sent.messages[1].content[0].text, /Implement function h\./, 'must NEVER drop the compiler fork prompt when DSH appends trailing runtime context')
  assert.match(sent.messages[2].content[0].text, /Current runtime context/)

  // Verify fenced JSON parsing fallback as well.
  const fenced = parseStructuredTextOutput(
    [{ type: 'text', text: '```json\n{"source":"export const x = 1","summary":"set x"}\n```' }],
    MODULE_EDIT_SCHEMA,
  )
  assert.equal(fenced.source, 'export const x = 1')
})

test('parseModuleCodeSubmission parses CFG Lark raw source format (preserving template literals) and runReadOnlyFork returns captured submit_module_code result', async t => {
  assert.equal(SUBMIT_MODULE_CODE_TOOL, 'submit_module_code')
  assert.equal(SUBMIT_MODULE_CODE_TOOL_SCHEMA.name, 'submit_module_code')
  assert.match(SUBMIT_MODULE_CODE_LARK_GRAMMAR, /SUMMARY: /)
  assert.match(SUBMIT_MODULE_CODE_LARK_GRAMMAR, /---SOURCE---/)

  const rawTs = 'export function fmt(x: number): string {\n  return `val=${x}`;\n}\n'
  const parsed = parseModuleCodeSubmission(
    { input: `SUMMARY: Format numeric value with template literal.\n---SOURCE---\n${rawTs}` },
    MODULE_EDIT_SCHEMA,
  )
  assert.deepEqual(parsed, {
    source: rawTs,
    summary: 'Format numeric value with template literal.',
  })

  // Also accepts JSON inside input or direct {source, summary}, and rejects malformed payloads.
  assert.deepEqual(
    parseModuleCodeSubmission({ input: JSON.stringify({ source: 'export const a = 1', summary: 'const a' }) }, MODULE_EDIT_SCHEMA),
    { source: 'export const a = 1', summary: 'const a' },
  )
  assert.deepEqual(
    parseModuleCodeSubmission({ source: 'export const b = 2', summary: 'const b' }, MODULE_EDIT_SCHEMA),
    { source: 'export const b = 2', summary: 'const b' },
  )
  assert.equal(parseModuleCodeSubmission({ input: 'no delimiter here' }, MODULE_EDIT_SCHEMA), undefined)
  assert.equal(parseModuleCodeSubmission({ input: 'SUMMARY: empty\n---SOURCE---\n   \n' }, MODULE_EDIT_SCHEMA), undefined)

  // Verify runReadOnlyFork prioritizes captured submit_module_code submission even when output text is empty.
  const ctx = new Context()
  t.after(() => clearMainRequestTemplate(ctx))
  const parentSession = Session.create(SessionId('pyrualean-cfg-parent'))
  recordMainRequestTemplate(ctx, String(parentSession.id), {
    provider: 'main-provider',
    model: 'main-model',
    reasoningEffort: 'high',
    system: 'MAIN_SYS',
    tools: [
      { name: 'run_code', description: 'Run PTC', parameters: { type: 'object', properties: { code: { type: 'string' } }, required: ['code'] } },
      SUBMIT_MODULE_CODE_TOOL_SCHEMA,
    ],
    messages: [createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'Turn 1' }] })],
    sessionId: parentSession.id,
  })
  const parentAgent = {
    id: parentSession.id,
    session: parentSession,
    ctx,
    options: { provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' },
    model: { current: () => ({ provider: 'main-provider', model: 'main-model', reasoningEffort: 'high' }) },
  }
  ctx.provide('subagents', {
    async startActivation(spec) {
      recordCapturedModuleSubmission(ctx, spec.childId, { source: rawTs, summary: 'Captured via CFG tool' })
      return {
        result: Promise.resolve({ stopReason: 'completed', output: [] }),
        async dispose() {},
      }
    },
  })
  const result = await runReadOnlyFork(ctx, {}, {
    agent: parentAgent,
    signal: new AbortController().signal,
    role: 'implementer',
    label: 'implement: skills/fmt.fmt',
    prompt: 'Implement fmt.',
    schema: MODULE_EDIT_SCHEMA,
  })
  assert.deepEqual(result, { source: rawTs, summary: 'Captured via CFG tool' })
})
