// Node >=24.9: node health.mjs <private-ready.json> <new-simulator-frame.png>
import { readFile, writeFile, mkdir, mkdtemp, copyFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { tmpdir } from 'node:os'
import { fileURLToPath } from 'node:url'
import { DeepSeekHarness } from '../../../packages/dsh-pyrualean/node_modules/@deepseek-ai/dsh-sdk-client/lib/index.js'

if (!process.argv[2] || !process.argv[3]) throw new Error('Expected gateway ready.json and a NEW real simulator PNG')
const ready = JSON.parse(await readFile(resolve(process.argv[2]), 'utf8'))
const reasoningEffort = ready.main_reasoning_effort ?? 'low'
const token = await readFile(ready.token_file, 'utf8')
const output = await mkdtemp(join(tmpdir(), 'pyrualean-model-health-'))
const workspace = join(output, 'workspace')
await mkdir(workspace, { mode: 0o700 })
const image = join(workspace, 'simulator-agentview.png')
await copyFile(resolve(process.argv[3]), image)
const here = dirname(fileURLToPath(import.meta.url))
const harness = new DeepSeekHarness({
  profile: 'sdk-minimal', provider: 'omp-codex', model: ready.model,
  patches: [join(here, 'cordis.patch.yml'), join(here, 'health.patch.yml')],
  dshHome: join(output, 'dsh-home'), cwd: workspace, processCwd: workspace,
  maxTokens: 1200, reasoningEffort, initializeTimeoutMs: 30000,
  requestTimeoutMs: 180000,
  env: { PATH: process.env.PATH, HOME: process.env.HOME, LANG: process.env.LANG,
    PYRUALEAN_MODEL_BASE_URL: ready.base_url, PYRUALEAN_MODEL_API_KEY: token,
    PYRUALEAN_MODEL_SELECTOR: ready.model,
    ...(ready.main_reasoning_effort ? { PYRUALEAN_MODEL_REASONING_EFFORT: ready.main_reasoning_effort } : {}),
    PYRUALEAN_CODE_EVOLUTION_LOW: ready.code_evolution_low === true ? '1' : '0',
    DSH_HOME: join(output, 'dsh-home') },
})
const started = Date.now()
const deadline = setTimeout(() => { void harness.close() }, 180000)
try {
  const result = await harness.run(`Inspect the real RoboCasa365 PrepareCoffee seed 0 simulator frame at ${image}. Call read_image exactly once on that file. Then briefly describe two visible scene details and one conservative next observation for the robot. Do not claim task success and do not execute any actions or commands. This is an authenticated bounded T1/T2 model-transport health inference, not a task-performance result.`)
  const eventTypes = {}
  for (const event of result.events) eventTypes[event.type] = (eventTypes[event.type] ?? 0) + 1
  const evidence = { schema: 'pyrualean-model-health-v1', actual_inference: true,
    source_frame: resolve(process.argv[3]), session_id: result.sessionId,
    provider: 'omp-codex', model: ready.model, finish_reason: result.finishReason,
    main_reasoning_effort: reasoningEffort, code_evolution_low: ready.code_evolution_low === true,
    elapsed_ms: Date.now() - started, final_response: result.finalResponse,
    event_types: eventTypes, gateway_ledger: ready.ledger,
    billing_mode: 'codex-subscription', actual_charge_usd: null }
  await writeFile(join(output, 'health.json'), JSON.stringify(evidence, null, 2) + '\n', { flag: 'wx', mode: 0o600 })
  console.log(JSON.stringify({ output, ...evidence }, null, 2))
} finally {
  clearTimeout(deadline)
  await harness.close()
}
