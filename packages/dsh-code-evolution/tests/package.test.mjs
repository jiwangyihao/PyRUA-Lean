import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { test } from 'node:test'

test('dsh-code-evolution metadata carries Apache-2.0, DSH 0.2.2-rc.1 pins, and subpath exports', async () => {
  const metadata = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'))
  assert.equal(metadata.name, 'dsh-code-evolution')
  assert.equal(metadata.license, 'Apache-2.0')
  assert.equal(metadata.engines.dsh, '0.2.2-rc.1')
  for (const subpath of ['.', './store', './indexer', './parser', './resolver', './subagent', './hashline', './cordis.patch.yml']) {
    assert.ok(Object.hasOwn(metadata.exports, subpath), `missing export ${subpath}`)
  }
  for (const name of ['LICENSE', 'NOTICE']) {
    assert.ok(metadata.files.includes(name))
    assert.deepEqual(
      await readFile(new URL(`../${name}`, import.meta.url)),
      await readFile(new URL(`../../../${name}`, import.meta.url)),
    )
  }
})

test('cordis.patch.yml stays domain-free and configurable', async () => {
  const overlay = await readFile(new URL('../cordis.patch.yml', import.meta.url), 'utf8')
  assert.doesNotMatch(overlay, /franka|gpt-6-astra/i)
  assert.match(overlay, /DSH_CODE_EVOLUTION_REPO_DIR/)
  assert.match(overlay, /DSH_CODE_EVOLUTION_LANGUAGE/)
})
