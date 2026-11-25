import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import * as system1Plugin from '../lib/index.js'
import { attachOptionalExtensions } from '../../dsh-pyrualean/lib/extensions.js'
import { snapshotOptions } from '../../dsh-pyrualean/lib/lifecycle.js'
import { ready } from '../../dsh-pyrualean/tests/fixtures.mjs'

for (const [name, config, expected] of [
  ['omitted observation', {}, { mode: 'vision', resolution: 'low', format: 'image/jpeg' }],
  ['exact vision smoke overlay', { observation: { mode: 'vision', resolution: 'low', format: 'image/png' } }, { mode: 'vision', resolution: 'low', format: 'image/png' }],
  ['text-only mode', { observation: { mode: 'text' } }, { mode: 'text', resolution: 'low', format: 'image/jpeg' }],
  ['explicit camera choices', { observation: { cameras: ['front', 'wrist'] } }, { mode: 'vision', resolution: 'low', format: 'image/jpeg', cameras: ['front', 'wrist'] }],
]) {
  test(`real Cordis observation config preserves strict defaults: ${name}`, async t => {
    const ctx = new Context()
    ctx.provide('tools', { register() { assert.fail('System 1 must not add model-visible tools') } })
    ctx.provide('agents', {})
    ctx.provide('attachments', { admitPromptContent() { assert.fail('Config resolution must not admit images') } })
    ctx.provide('llm', { prepareCall() { assert.fail('Config resolution must not invoke a provider') } })
    const fiber = await ctx.plugin(system1Plugin, config)
    let detach
    try {
      const service = ctx.get('ptcSystem1')
      assert.ok(service)
      const resolved = service.config.observation
      t.diagnostic(`resolved observation: ${JSON.stringify(resolved)}`)
      assert.deepEqual(resolved.cameras, expected.cameras)
      const normalized = snapshotOptions(resolved)
      assert.deepEqual(normalized, { ...expected, jpegQuality: 75, maxImages: 2, maxImageBytes: 2 * 1024 * 1024, captureTimeoutMs: 2000 })
      if (!expected.cameras) assert.equal(Object.hasOwn(normalized, 'cameras'), false, 'omitted cameras must select host discovery, not an empty explicit selection')
      detach = attachOptionalExtensions(ctx, ctx, ready(), 'per-call', 'mcp', { hostControlToken: 'fixture-token' })
      assert.deepEqual(service.listMonitoredActions().map(spec => spec.toolName), ['mcp__pyrualean__robot_call'])
      // Schema defaults must not weaken the private protocol's explicit-input validation.
      assert.throws(() => snapshotOptions({ ...resolved, cameras: [] }), /Invalid System 1 snapshot options/)
      assert.throws(() => snapshotOptions({ ...resolved, maxImages: 4 }), /Invalid System 1 snapshot options/)
      assert.throws(() => snapshotOptions({ ...resolved, captureTimeoutMs: 10_001 }), /Invalid System 1 snapshot options/)
      assert.throws(() => snapshotOptions({ ...resolved, format: 'image/svg+xml' }), /Invalid System 1 snapshot options/)
    } finally {
      detach?.()
      await fiber.dispose()
    }
  })
}
