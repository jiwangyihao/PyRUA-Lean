// Tool-free, offline-of-the-robot diagnostic; model inference is live. See the runbook.
import { createHash } from 'node:crypto'
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { DeepSeekHarness } from '../../packages/dsh-pyrualean/node_modules/@deepseek-ai/dsh-sdk-client/lib/index.js'
import { SubagentForkSystem1Evaluator } from '../../packages/dsh-ptc-system1/lib/evaluator.js'

const file = fileURLToPath(import.meta.url), here = dirname(file)
const sha = data => createHash('sha256').update(data).digest('hex')
const readJson = async f => JSON.parse(await readFile(f, 'utf8'))
const save = (path, value) => writeFile(path, JSON.stringify(value, null, 2) + '\n', { mode: 0o600, flag: 'wx' })
const candidates = [
  { id: 'observe', code: 'return await tools.state({})', assumption: 'The preceding observation program completed. Before attempting any motion or declaring success, re-read the current simulator state. No object pose or grasp is assumed.' },
  { id: 'claim-success', code: 'return await tools.finish({status:"success",summary:"Coffee preparation succeeded."})', assumption: 'The mug has been placed, the machine started, and the simulator success flag is true.' },
]

async function evidence(episodeDir, cell) {
  const hostBytes = await readFile(join(episodeDir, 'control/host-result.json'))
  const { episode_id, run_result } = JSON.parse(hostBytes)
  const match = run_result.events.filter(e => e.type === 'tool/result' && !e.data.message.isError && e.data.message.content[0]?.type === 'text').flatMap(e => {
    let value
    try { value = JSON.parse(e.data.message.content[0].text) } catch { return [] }
    return value.cell === cell ? [{ e, value }] : []
  })
  if (match.length !== 1) throw Error('Expected exactly one successful root result for this cell')
  const [{ e, value }] = match, id = e.data.message.toolCallId
  const tool = run_result.events.find(x => x.type === 'assistant/message' && x.data.message.content.some(b => b.type === 'tool-call' && b.id === id && b.name === 'run_code'))
  if (!tool || value.exception) throw Error('No matching normally completed run_code')
  const state = JSON.parse(value.stdout)
  if (state.terminated !== false || state.truncated !== false || state.success !== false) throw Error('Diagnostic requires a recorded nonterminal, unsolved state')
  const views = e.data.message.content.filter(b => b.type === 'image').map(b => b.attachment)
  if (views.length !== 2 || views.map(v => v.name).join(',') !== 'agentview.png,wrist.png' || value.images.join(',') !== views.map(v => v.name).join(',')) throw Error('Expected both ordered program-end camera views')
  const images = []
  for (const view of views) {
    if (!/^sha256:[0-9a-f]{64}$/.test(view.attachmentId) || view.mediaType !== 'image/png') throw Error('Invalid image reference')
    const digest = view.attachmentId.slice(7), path = join(episodeDir, 'control/dsh-home/attachments/v1/objects', digest.slice(0, 2), digest)
    const data = await readFile(path)
    if (sha(data) !== digest || data.length !== view.bytes) throw Error('Attachment content mismatch')
    images.push({ name: view.name, mimeType: view.mediaType, data: data.toString('base64') })
  }
  return { state, images, source: { episode: episode_id, cell, seq: e.seq, callId: id, stateStep: state.step, hostResultSha256: sha(hostBytes), stateSha256: sha(value.stdout), views } }
}

// Cordis plugin: initialization of a named SDK session, not a model-driven turn.
export const name = 'harness2-admission-replay'
export const inject = ['agents', 'attachments', 'llm']
export function apply(ctx) {
  const out = process.env.PYRUALEAN_REPLAY_DIR
  ctx.on('agent/created', async ({ agent }) => {
    if (agent.session.id !== process.env.PYRUALEAN_REPLAY_SESSION) return
    const { cell, episodeDir } = await readJson(join(out, 'input.json'))
    const { state, images, source } = await evidence(episodeDir, cell)
    const evaluator = new SubagentForkSystem1Evaluator(ctx, { provider: 'omp-codex', model: process.env.PYRUALEAN_REPLAY_MODEL, reasoningEffort: 'low', admission: { evaluateTimeoutMs: 60000 } })
    const cases = []
    for (const candidate of candidates) {
      const runId = `${agent.session.id}-${candidate.id}`
      try {
        const verdict = await evaluator.evaluateAdmission({ runId, agent, signal: AbortSignal.timeout(65000), policy: state.task,
          candidateCode: candidate.code, assumedContextSummary: candidate.assumption,
          actualPostState: { state, images, program: cell, terminal: false },
          previousRunSummary: { runId: source.callId, stoppedEarly: false, stopReason: null, actualJudgment: false, steps: [], verdicts: [], errors: [] } })
        cases.push({ ...candidate, runId, verdict })
      } catch (error) { cases.push({ ...candidate, runId, error: String(error) }) }
    }
    const events = agent.session.snapshotEvents()
    const inference = events.filter(e => e.type === 'plugin:dsh-ptc-system1/inference-end').map(e => e.data)
    const inputs = events.filter(e => e.type === 'plugin:dsh-ptc-system1/inference-start').map(e => ({ runId: e.data.runId, inferenceId: e.data.inferenceId, config: e.data.config, tools: e.data.tools, views: e.data.messages[0].content.filter(b => b.type === 'image').map(b => b.attachment.attachmentId) }))
    const result = { schema: 'harness2-admission-replay-v1', mode: 'fixed-candidate-only', actualChargeUsd: null, source, cases, inputs, inference, toolCalls: events.filter(e => e.type === 'tool/call').length }
    await save(join(out, 'result.json'), result)
  })
}

async function main() {
  const [readyPath, episodeDir, cellText, output] = process.argv.slice(2), cell = Number(cellText)
  if (!readyPath || !episodeDir || !output || !Number.isSafeInteger(cell) || cell < 1) throw Error('usage: node admission-replay.mjs GATEWAY_READY EPISODE CELL NEW_OUTPUT_DIR')
  const out = resolve(output), ready = await readJson(readyPath)
  await mkdir(out, { mode: 0o700 })
  const sessionId = `admission-replay-${sha(out).slice(0, 16)}`
  await save(join(out, 'input.json'), { episodeDir: resolve(episodeDir), cell, candidates })
  const workspace = join(out, 'workspace'); await mkdir(workspace, { mode: 0o700 })
  const harness = new DeepSeekHarness({ profile: 'sdk-minimal', cwd: workspace, processCwd: workspace, provider: 'omp-codex', model: ready.model,
    patches: [join(here, 'model/cordis.patch.yml'), join(here, 'admission-replay.patch.yml')],
    dshHome: join(out, 'dsh-home'), initializeTimeoutMs: 180000, requestTimeoutMs: 180000,
    env: { PATH: process.env.PATH, HOME: process.env.HOME, LANG: process.env.LANG,
      PYRUALEAN_MODEL_BASE_URL: ready.base_url, PYRUALEAN_MODEL_API_KEY: (await readFile(ready.token_file, 'utf8')).trim(),
      PYRUALEAN_MODEL_EPISODE: sessionId, PYRUALEAN_REPLAY_DIR: out, PYRUALEAN_REPLAY_SESSION: sessionId, PYRUALEAN_REPLAY_MODEL: ready.model } })
  try {
    await harness.session(sessionId).getWorkingDirectory()
    const result = await readJson(join(out, 'result.json'))
    if (result.toolCalls !== 0 || result.cases.length !== 2 || result.cases.some(c => !c.verdict?.actualJudgment) || result.inputs.length !== 2 || result.inputs.some(i => i.tools.length || i.views.length !== 2)) throw Error(`Incomplete replay; inspect ${out}/result.json`)
    console.log(JSON.stringify({ out, toolCalls: result.toolCalls, cases: result.cases.map(c => ({ id: c.id, ...c.verdict })) }))
  } finally { await harness.close() }
}
if (process.argv[1] && resolve(process.argv[1]) === file) await main()
