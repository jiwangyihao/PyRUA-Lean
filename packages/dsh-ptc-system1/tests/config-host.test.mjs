import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Config } from '../lib/index.js'
import { snapshotOptions } from '../../dsh-pyrualean/lib/lifecycle.js'

test('parsed Cordis defaults preserve automatic host camera discovery in text and vision modes', () => {
  for (const input of [{}, { observation: { mode: 'text' } }, { observation: { mode: 'vision' } }]) {
    const config = Config(input)
    assert.equal(config.observation.cameras, undefined)
    const options = snapshotOptions(config.observation)
    assert.equal(options.mode, input.observation?.mode ?? 'vision')
    assert.equal(Object.hasOwn(options, 'cameras'), false)
  }
})

test('an explicitly empty camera list remains invalid after Cordis config parsing', () => {
  for (const mode of ['text', 'vision']) {
    const config = Config({ observation: { mode, cameras: [] } })
    assert.deepEqual(config.observation.cameras, [])
    assert.throws(() => snapshotOptions(config.observation), /Invalid System 1 snapshot options/)
  }
})

test('explicit nonempty camera selection survives the config to host boundary', () => {
  const config = Config({ observation: { mode: 'vision', cameras: ['main-view', 'wrist-view'] } })
  assert.deepEqual(snapshotOptions(config.observation).cameras, ['main-view', 'wrist-view'])
})
