import assert from 'node:assert/strict'
import { once } from 'node:events'
import { randomUUID } from 'node:crypto'
import { createServer } from 'node:net'
import { test } from 'node:test'
import { hostControl, snapshotOptions, validateHostResponse } from '../lib/lifecycle.js'
import { png, jpeg, webp, webpLossy, webpAlpha, ready } from './fixtures.mjs'

const options = { format: 'image/png', maxImages: 2, maxImageBytes: 2 * 1024 * 1024 }
const snapshot = (patch = {}) => ({
  ok: true, episode_id: 'test-episode', terminal: false, program: 1, sequence: 3,
  state: { step: 9 }, available_cameras: ['front', 'wrist', 'side'], configured_cameras: ['front', 'wrist'],
  images: [{ name: 'front', mimeType: 'image/png', data: png }, { name: 'wrist', mimeType: 'image/png', data: png }],
  ...patch,
})
const validate = (value, request = {}) => validateHostResponse(ready(), 'observe_snapshot', value, { options, ...request })

async function socketFixture(t, respond) {
  const descriptor = { ...ready(), host_control_socket: `@pyrualean-snapshot-test-${randomUUID()}` }
  const sockets = new Set()
  const requests = []
  const server = createServer(socket => {
    sockets.add(socket)
    socket.on('close', () => sockets.delete(socket))
    socket.on('error', () => {})
    socket.setEncoding('utf8')
    let data = ''
    socket.on('data', chunk => {
      data += chunk
      if (!data.includes('\n')) return
      const request = JSON.parse(data.slice(0, data.indexOf('\n')))
      requests.push(request)
      respond(socket, request)
    })
  })
  server.listen(`\0${descriptor.host_control_socket.slice(1)}`)
  await once(server, 'listening')
  t.after(async () => {
    for (const socket of sockets) socket.destroy()
    await new Promise(resolve => server.close(resolve))
  })
  return { descriptor, requests, sockets }
}

test('snapshot validation preserves ordered real images and explicit terminal snapshots', () => {
  const response = snapshot()
  assert.equal(validate(response, { program: 1, sequence: 3 }), response)
  assert.deepEqual(validate(snapshot({ terminal: true })).images.map(image => image.name), ['front', 'wrist'])
  assert.equal(validate(snapshot({ terminal: true, state: undefined, images: [], note: 'No action completed before terminal' })).terminal, true)
  assert.equal(snapshotOptions().captureTimeoutMs, 2000)
  assert.equal(snapshotOptions().maxImages, 2)
  assert.equal(snapshotOptions().format, 'image/jpeg')
})

test('captureTimeoutMs matches the host inclusive ten-second ceiling', async t => {
  const host = await socketFixture(t, (socket, request) => {
    assert.equal(request.options.captureTimeoutMs, 10_000)
    socket.end(JSON.stringify(snapshot()) + '\n')
  })
  assert.equal(snapshotOptions({ captureTimeoutMs: 10_000 }).captureTimeoutMs, 10_000)
  assert.throws(() => snapshotOptions({ captureTimeoutMs: 10_001 }), /Invalid System 1 snapshot options/)
  assert.equal((await hostControl(host.descriptor, 'private-token', 'observe_snapshot', {
    options: { ...options, captureTimeoutMs: 10_000 },
  })).sequence, 3)
  await assert.rejects(hostControl(host.descriptor, 'private-token', 'observe_snapshot', {
    options: { ...options, captureTimeoutMs: 10_001 },
  }), /Invalid System 1 snapshot options/)
  await assert.rejects(hostControl(host.descriptor, 'private-token', 'observe_snapshot', {
    options, timeoutMs: 10_001,
  }), /Invalid host control timeout/)
  assert.equal(host.requests.length, 1, 'out-of-protocol timeouts must fail locally before opening a host request')
})

test('snapshot validation rejects unauthenticated, misaligned, malformed or oversized evidence', () => {
  for (const value of [
    snapshot({ ok: false }), snapshot({ episode_id: 'other' }), snapshot({ terminal: 'false' }),
    snapshot({ sequence: -1 }), snapshot({ program: 1.5 }), snapshot({ available_cameras: ['front', 'front'] }),
    snapshot({ configured_cameras: ['missing'] }), snapshot({ images: [] }),
    snapshot({ images: [snapshot().images[1], snapshot().images[0]] }),
    snapshot({ images: [snapshot().images[0], snapshot().images[0]] }),
    snapshot({ images: [{ name: 'front', mimeType: 'image/svg+xml', data: png }] }),
    snapshot({ images: [{ name: 'front', mimeType: 'image/png', data: Buffer.from('not a PNG').toString('base64') }] }),
    snapshot({ images: [{ name: 'front', mimeType: 'image/png', data: png + '\n' }] }),
  ]) assert.throws(() => validate(value))
  assert.throws(() => validate(snapshot(), { program: 2, sequence: 3 }), /identity mismatch/)
  assert.throws(() => validate(snapshot(), { program: 1, sequence: 4 }), /identity mismatch/)
  assert.throws(() => validate(snapshot(), { options: { ...options, cameras: ['wrist', 'front'] } }), /negotiation mismatch/)
  assert.throws(() => validate(snapshot(), { options: { ...options, maxImageBytes: 8 } }), /size/)
  assert.throws(() => validate(snapshot(), { options: { ...options, maxImages: 1 } }))
  for (const invalid of [
    { maxImages: 4 }, { maxImageBytes: 2 * 1024 * 1024 + 1 }, { captureTimeoutMs: 0 },
    { jpegQuality: 101 }, { cameras: ['front', 'front'] }, { cameras: [] }, { format: 'image/gif' },
  ]) assert.throws(() => snapshotOptions(invalid), /Invalid System 1 snapshot options/)
})

test('JPEG and WebP negotiation accepts real encoded pixels and matching media structure', () => {
  for (const [mimeType, data] of [['image/jpeg', jpeg], ...[webp, webpLossy, webpAlpha].map(data => ['image/webp', data])]) {
    const value = snapshot({ configured_cameras: ['front'], images: [{ name: 'front', mimeType, data }] })
    assert.equal(validate(value, { options: { format: mimeType } }).images[0].data, data)
    assert.throws(() => validate({ ...value, images: [{ name: 'front', mimeType, data: png }] }, { options: { format: mimeType } }), /bytes/)
  }
})

test('snapshot validation rejects header-only JPEG and WebP before publishing image evidence', () => {
  const emptyJpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x02, 0xff, 0xd9])
  const jpegWithoutEntropy = Buffer.from([
    0xff, 0xd8,
    0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00,
    0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00,
    0xff, 0xd9,
  ])
  const riff = (chunk, data) => {
    const bytes = Buffer.alloc(20 + data.length + data.length % 2)
    bytes.write('RIFF'); bytes.writeUInt32LE(bytes.length - 8, 4); bytes.write('WEBP', 8)
    bytes.write(chunk, 12); bytes.writeUInt32LE(data.length, 16); data.copy(bytes, 20)
    return bytes
  }
  const malformed = [
    ['image/jpeg', emptyJpeg], ['image/jpeg', jpegWithoutEntropy], ['image/jpeg', Buffer.from(jpeg, 'base64').subarray(0, -2)],
    ['image/webp', riff('VP8L', Buffer.alloc(0))],
    ['image/webp', riff('VP8L', Buffer.from([0x2f, 0, 0, 0, 0]))],
    ['image/webp', riff('VP8 ', Buffer.from([0x10, 0, 0, 0x9d, 1, 0x2a, 1, 0, 1, 0]))],
    ['image/webp', riff('VP8X', Buffer.alloc(10))],
  ]
  for (const [mimeType, bytes] of malformed) {
    assert.throws(() => validate(snapshot({ configured_cameras: ['front'], images: [
      { name: 'front', mimeType, data: bytes.toString('base64') },
    ] }), { options: { format: mimeType } }), /invalid (JPEG|WebP) bytes/)
  }
})

test('hostControl sends authenticated exact-step requests and rejects auth failures', async t => {
  const host = await socketFixture(t, (socket, request) => socket.end(JSON.stringify(
    request.token === 'private-token' ? snapshot() : { ok: false, error: 'unauthorized' },
  ) + '\n'))
  const result = await hostControl(host.descriptor, 'private-token', 'observe_snapshot', { options, program: 1, sequence: 3 })
  assert.equal(result.sequence, 3)
  assert.equal(host.requests[0].token, 'private-token')
  assert.equal(host.requests[0].episode_id, 'test-episode')
  assert.equal(host.requests[0].operation, 'observe_snapshot')
  assert.deepEqual([host.requests[0].program, host.requests[0].sequence], [1, 3])
  assert.equal(host.requests[0].options.resolution, 'low')
  await assert.rejects(hostControl(host.descriptor, 'wrong-token', 'observe_snapshot', { options }), /rejected/)
})

test('timeout and AbortSignal close capture connections without hanging the caller', async t => {
  const host = await socketFixture(t, () => {})
  await assert.rejects(hostControl(host.descriptor, 'private-token', 'observe_snapshot', { options, timeoutMs: 20 }), /timed out/)
  const controller = new AbortController()
  const work = hostControl(host.descriptor, 'private-token', 'observe_snapshot', { options, signal: controller.signal })
  controller.abort(new Error('run cancelled'))
  await assert.rejects(work, /run cancelled/)
  await assert.rejects(hostControl(host.descriptor, 'private-token', 'observe_snapshot', { options, signal: controller.signal }), /run cancelled/)
})

test('streaming response caps reject oversized unterminated replies', async t => {
  const host = await socketFixture(t, socket => socket.write('x'.repeat(600 * 1024)))
  await assert.rejects(hostControl(host.descriptor, 'private-token', 'observe_snapshot', {
    options: { format: 'image/png', maxImages: 1, maxImageBytes: 32 },
  }), /size limit/)
})

test('program_end waits for quiescence beyond the old five-second observation timeout', async t => {
  let accept
  const accepted = new Promise(resolve => { accept = resolve })
  const host = await socketFixture(t, socket => accept(socket))
  const now = Date.now()
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now })
  host.descriptor.absolute_deadline_ms = now + 10_000
  const draining = hostControl(host.descriptor, 'private-token', 'program_end')
  const socket = await accepted
  t.mock.timers.tick(5_001)
  socket.end(JSON.stringify({ ok: true, episode_id: 'test-episode', program: 1,
    executions_used: 1, counted: true, images: [], image_errors: [] }) + '\n')
  assert.equal((await draining).counted, true)
})

test('text-only mode permits state without imagery but rejects camera data', () => {
  const text = snapshot({ available_cameras: [], configured_cameras: [], images: [] })
  const request = { options: { mode: 'text' } }
  assert.equal(validate(text, request), text)
  assert.equal(snapshotOptions(request.options).mode, 'text')
  assert.throws(() => validate(snapshot(), request), /camera discovery/)
  assert.throws(() => validate({ ...text, images: [snapshot().images[0]] }, request), /image count/)
  const { state, ...empty } = text
  assert.throws(() => validate(empty, request), /missing observation/)
  assert.equal(validate({ ...empty, note: 'Waiting for action state' }, request).note, 'Waiting for action state')
  assert.throws(() => snapshotOptions({ mode: 'disabled' }), /Invalid System 1 snapshot options/)
})
