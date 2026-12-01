import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { test } from 'node:test'

test('packed metadata carries Apache licensing and both root attribution documents', async () => {
  const metadata = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'))
  assert.equal(metadata.license, 'Apache-2.0')
  assert.equal(metadata.version, '0.1.0-next.8')
  assert.equal(metadata.engines.dsh, '0.2.2-rc.1')
  assert.equal(metadata.devDependencies['@deepseek-ai/dsh'], '0.2.2-rc.1')
  assert.equal(metadata.dependencies.undici, '8.11.2')
  for (const name of ['LICENSE', 'NOTICE']) {
    assert.ok(metadata.files.includes(name))
    assert.deepEqual(
      await readFile(new URL(`../${name}`, import.meta.url)),
      await readFile(new URL(`../../../${name}`, import.meta.url)),
    )
  }
})

test('overlay retains shared defaults and selects only the mode executor', async () => {
  const overlay = await readFile(new URL('../cordis.patch.yml', import.meta.url), 'utf8')
  const rows = new Map()
  let row
  for (const line of overlay.split('\n')) {
    const id = line.match(/^\s*- id: (.+)$/)
    if (id) { row = []; rows.set(id[1], row) }
    else if (row) row.push(line)
  }
  const disabled = (id, mode) => {
    const field = rows.get(id).find(line => /^\s*disabled:/.test(line)).trim()
    const expression = field.slice('disabled: !!js '.length)
    return new Function('process', `return (${expression})`)({ env: { PYRUALEAN_DSH_MODE: mode } })
  }
  for (const mode of ['ptc', 'direct']) {
    assert.equal(disabled('tool-executor-native', mode), mode === 'ptc')
    assert.equal(disabled('ptc-runtime', mode), mode !== 'ptc')
    assert.equal(disabled('tool-executor-ptc', mode), mode !== 'ptc')
  }
  assert.match(rows.get('agent-loop').join('\n'), /agents: \[\]\n\s+maxParallelToolCalls: 1/)
  assert.match(rows.get('system-prompt').join('\n'), /personaPrefix: ''/)
  assert.match(rows.get('sandbox-policy').join('\n'), /mode: workspace-write/)
  assert.match(rows.get('sandbox-policy').join('\n'), /workspaceRoot: !!js process.cwd\(\)/)
  assert.match(rows.get('ptc-runtime').join('\n'), /executionMode: !!js .*'persistent-in-memory' \|\| 'per-call'/)
  assert.match(rows.get('tool-executor-ptc').join('\n'), /maxParallelSubCalls: 1/)
  assert.match(rows.get('llm-retry').join('\n'), /disabled: true/)
  for (const id of ['compaction-basic', 'image-offload', 'token-meter', 'attachment-local']) assert.equal(rows.has(id), false)
  assert.doesNotMatch(overlay, /timeoutMs|maxTimeoutMs|PROMPT_STYLE|prompt_style|imageLimit/)
})

test('launcher passes mode and capabilities and retains the host workspace', async () => {
  const launch = await readFile(new URL('../src/launch.ts', import.meta.url), 'utf8')
  const policy = await readFile(new URL('../src/index.ts', import.meta.url), 'utf8')
  assert.match(launch, /patches: \[\.\.\.options.patches, fileURLToPath\(new URL\('\.\.\/cordis.patch.yml', import.meta.url\)\)\]/)
  assert.match(launch, /PYRUALEAN_DSH_MODE: ready.mode/)
  assert.match(launch, /ATOMIC_RELAY_CAPABILITY: capability/)
  assert.match(launch, /PYRUALEAN_HOST_CONTROL_TOKEN: ready.mode === 'ptc'/)
  assert.match(launch, /realpath\(ready.workspace\)/)
  assert.doesNotMatch(launch, /rm\(workspace|mkdtemp/)
  assert.doesNotMatch(policy, /agent\/request-error|agent\/assistant-stream|rateLimitControl/)
  assert.doesNotMatch(policy, /headers: \{ Authorization/)
  assert.match(policy, /ready.absolute_deadline_ms - Date.now\(\)/)
  assert.doesNotMatch(policy.match(/export const inject = .+/)[0], /ptcRuntime/)
  assert.match(policy, /ready.mode === 'ptc' \? \['ptcRuntime'\] : \[\]/)
})

test('stripNullRunCodeControls removes explicit null optional control keys without changing schema or non-null args', async () => {
  const { stripNullRunCodeControls } = await import('../lib/index.js')
  const forwarded = []
  const inner = {
    sections: [{ name: 's', text: 't' }],
    describe: tools => ({ schemas: tools }),
    async execute(input) {
      forwarded.push(input.calls.map(c => JSON.parse(c.arguments)))
      return { results: [], concluded: false, additionalContexts: [] }
    },
  }
  const wrapped = stripNullRunCodeControls(inner, () => 'workspace-write')
  assert.deepEqual(wrapped.sections, inner.sections)
  assert.deepEqual(wrapped.describe(['x']), { schemas: ['x'] })
  await wrapped.execute({
    calls: [
      { type: 'tool-call', id: '1', name: 'run_code', arguments: JSON.stringify({ code: '1', description: 'd', timeoutMs: null, sandbox_permissions: null, justification: null }) },
      { type: 'tool-call', id: '2', name: 'run_code', arguments: JSON.stringify({ code: '2', description: 'd', timeoutMs: 120000, sandbox_permissions: 'workspace-write', justification: 'needed' }) },
      { type: 'tool-call', id: '3', name: 'other', arguments: JSON.stringify({ timeoutMs: null }) },
      { type: 'tool-call', id: '4', name: 'run_code', arguments: JSON.stringify({ code: '4', description: 'd', timeoutMs: 120000, sandbox_permissions: 'workspace-write', justification: '' }) },
      { type: 'tool-call', id: '5', name: 'run_code', arguments: JSON.stringify({ code: '5', description: 'd', sandbox_permissions: 'danger-full-access', justification: '' }) },
    ],
  })
  assert.deepEqual(forwarded[0], [
    { code: '1', description: 'd' },
    { code: '2', description: 'd', timeoutMs: 120000, sandbox_permissions: 'workspace-write', justification: 'needed' },
    { timeoutMs: null },
    { code: '4', description: 'd', timeoutMs: 120000 },
    { code: '5', description: 'd', sandbox_permissions: 'danger-full-access', justification: '' },
  ])
})
