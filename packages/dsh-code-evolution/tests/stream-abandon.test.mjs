import assert from 'node:assert/strict'
import { mkdtemp, readdir, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { EvolutionFlight } from '../lib/planner.js'
import { LayeredCodeStore } from '../lib/store.js'
import { StreamingCodeEvolutionSession } from '../lib/stream.js'

async function filesUnder(root) {
  const entries = await readdir(root, { recursive: true, withFileTypes: true })
  const files = new Map()
  for (const entry of entries) {
    if (!entry.isFile()) continue
    const path = join(entry.parentPath, entry.name)
    files.set(path.slice(root.length + 1), await readFile(path, 'utf8'))
  }
  return [...files.entries()].sort(([a], [b]) => a.localeCompare(b))
}

const code = '# @module primitives/first\ndef first(value: int) -> int:\n    ...\n# @module skills/second\ndef second(value: int) -> int:\n    ...\n# === COMPOSITION ===\n'

test('abandoning at the second function aborts and drains every fork without module or audit writes', async () => {
  for (const cancellation of ['abandoned', 'abort-signal']) {
    const dir = await mkdtemp(join(tmpdir(), `code-evo-stream-${cancellation}-`))
    let manager
    const flights = []
    try {
      const store = new LayeredCodeStore(dir, 'python')
      await store.init()
      const before = await filesUnder(dir)
      const external = new AbortController()
      const started = []
      const released = []
      let resolveStarted
      const bothStarted = new Promise(resolve => { resolveStarted = resolve })
      const dispatcher = {
        name: 'abort-observing-dispatcher',
        async implement(input) {
          started.push({ name: input.declaration.name, signal: input.signal })
          if (started.length === 2) resolveStarted()
          try {
            await new Promise((resolve, reject) => {
              if (input.signal.aborted) { reject(input.signal.reason); return }
              input.signal.addEventListener('abort', () => reject(input.signal.reason), { once: true })
            })
            throw new Error('The cancellation test must never produce source')
          } finally { released.push(input.declaration.name) }
        },
        async improve() { throw new Error('No improvement was requested') },
      }
      const agent = { id: `abort-${cancellation}`, session: {} }
      manager = new StreamingCodeEvolutionSession({
        language: 'python',
        createFlight(parent, signal) {
          const flight = new EvolutionFlight({
            store, dispatcher, primitiveContract: null, agent: parent,
            signal: AbortSignal.any([signal, external.signal]), maxConcurrentSubagents: 8,
          })
          flights.push(flight)
          return flight
        },
      })
      manager.handleFrame(agent, { type: 'start', attemptId: 'abandon', revision: 1, turn: 1, step: 1 })
      manager.handleFrame(agent, { type: 'chunk', attemptId: 'abandon', revision: 2, index: 0, time: Date.now(), chunk: {
        type: 'tool-call-delta', index: 0, id: 'uncommitted-call', name: 'run_code', argumentsDelta: '{"code":"' + JSON.stringify(code).slice(1, -1),
      } })
      let timer
      try {
        await Promise.race([
          bothStarted,
          new Promise((resolve, reject) => { timer = setTimeout(() => reject(new Error('Both independent forks must start before cancellation')), 3000) }),
        ])
      } finally { clearTimeout(timer) }
      assert.equal(started.length, 2)
      assert.deepEqual(await filesUnder(dir), before, 'even in-flight generation has no repository writes')
      if (cancellation === 'abandoned') {
        manager.handleFrame(agent, { type: 'end', attemptId: 'abandon', revision: 3, index: 1, outcome: { kind: 'abandoned' } })
      } else {
        external.abort(new Error('Parent turn canceled'))
      }
      await Promise.all(flights.map(flight => flight.drain()))
      await manager.drain()
      assert.ok(started.every(task => task.signal.aborted))
      assert.deepEqual(released.sort(), ['first', 'second'])
      assert.deepEqual(await store.listModules(), [])
      assert.deepEqual(await filesUnder(dir), before, 'no modules, audit entries, or temporary transaction files survived')
      assert.equal(manager.take(agent, 'uncommitted-call', { code }, new AbortController().signal), undefined)
    } finally {
      manager?.dispose()
      await manager?.drain()
      await rm(dir, { recursive: true, force: true })
    }
  }
})
