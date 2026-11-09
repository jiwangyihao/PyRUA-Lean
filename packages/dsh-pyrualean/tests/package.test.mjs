import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { test } from 'node:test'

test('packed metadata carries Apache licensing and both root attribution documents', async () => {
  const metadata = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'))
  assert.equal(metadata.license, 'Apache-2.0')
  assert.equal(metadata.engines.dsh, '0.2.2-rc.1')
  assert.equal(metadata.devDependencies['@deepseek-ai/dsh'], '0.2.2-rc.1')
  for (const name of ['LICENSE', 'NOTICE']) {
    assert.ok(metadata.files.includes(name))
    assert.deepEqual(
      await readFile(new URL(`../${name}`, import.meta.url)),
      await readFile(new URL(`../../../${name}`, import.meta.url)),
    )
  }
})
