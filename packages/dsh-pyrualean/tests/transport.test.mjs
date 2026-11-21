import assert from 'node:assert/strict'
import { once } from 'node:events'
import { createServer } from 'node:http'
import { test } from 'node:test'
import { Agent, getGlobalDispatcher, setGlobalDispatcher } from 'undici'
import { configureTransport } from '../lib/index.js'

test('global fetch survives delayed headers and bodies after transport configuration', { timeout: 30_000 }, async t => {
  const original = getGlobalDispatcher()
  const control = new Agent({ headersTimeout: 20, bodyTimeout: 20 })
  const nativeFetch = globalThis.fetch
  let configured
  // Undici's fast timer has coarse resolution; leave ample room for the control to expire.
  const delay = 2_000
  const server = createServer((request, response) => {
    if (request.url === '/body') {
      response.writeHead(200, { 'content-type': 'text/plain' })
      response.write('delayed ')
    }
    const timer = setTimeout(() => response.end(request.url === '/body' ? 'body' : 'delayed headers'), delay)
    response.once('close', () => clearTimeout(timer))
  })
  t.after(async () => {
    setGlobalDispatcher(original)
    await Promise.all([control.destroy(), configured?.destroy()])
    server.closeAllConnections()
    if (server.listening) await new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()))
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const origin = `http://127.0.0.1:${server.address().port}`
  const request = path => fetch(`${origin}${path}`, { signal: AbortSignal.timeout(10_000) })

  setGlobalDispatcher(control)
  await assert.rejects(request('/headers'), error => {
    assert.equal(error.cause?.code, 'UND_ERR_HEADERS_TIMEOUT')
    return true
  })
  await assert.rejects(async () => (await request('/body')).text(), error => {
    assert.equal(error.cause?.code, 'UND_ERR_BODY_TIMEOUT')
    return true
  })

  const now = Date.now()
  const state = configureTransport({ absolute_deadline_ms: now + 60_000 }, now)
  configured = getGlobalDispatcher()
  assert.notEqual(configured, control)
  assert.deepEqual(state, {
    dispatcher: 'undici-agent', headers_timeout_ms: 60_000, body_timeout_ms: 60_000,
    previous: { dispatcher: 'Agent', headers_timeout_ms: 20, body_timeout_ms: 20 },
  })
  assert.equal(globalThis.fetch, nativeFetch, 'the plugin must configure the dispatcher, not replace fetch')
  for (const [path, body] of [['/headers', 'delayed headers'], ['/body', 'delayed body']]) {
    const response = await request(path)
    assert.equal(response.status, 200)
    assert.equal(await response.text(), body)
  }
  assert.strictEqual(configureTransport({ absolute_deadline_ms: now + 120_000 }, now + 1_000), state)
  assert.strictEqual(getGlobalDispatcher(), configured, 'repeated setup must not replace the Agent')
})

test('transport timeouts clamp to positive signed 32-bit milliseconds and preserve defaults', async t => {
  const original = getGlobalDispatcher()
  t.after(() => setGlobalDispatcher(original))
  const now = 1_000
  for (const [name, deadline, expected] of [
    ['expired', now - 1, 1],
    ['at-deadline', now, 1],
    ['remaining', now + 12_345, 12_345],
    ['overflow', now + 2_147_483_648, 2_147_483_647],
  ]) {
    const defaults = new Agent()
    setGlobalDispatcher(defaults)
    let configured
    try {
      // Fresh plugin instances isolate the once-per-module setup without a production reset hook.
      const { configureTransport } = await import(`../lib/index.js?transport=${name}`)
      const state = configureTransport({ absolute_deadline_ms: deadline }, now)
      configured = getGlobalDispatcher()
      assert.equal(state.headers_timeout_ms, expected)
      assert.equal(state.body_timeout_ms, expected)
      assert.deepEqual(state.previous, { dispatcher: 'Agent', headers_timeout_ms: 300_000, body_timeout_ms: 300_000 })
      assert.strictEqual(configureTransport({ absolute_deadline_ms: now + 99_999 }, now), state)
      assert.strictEqual(getGlobalDispatcher(), configured)
    } finally {
      setGlobalDispatcher(original)
      await Promise.all([defaults.destroy(), configured?.destroy()])
    }
  }
})
