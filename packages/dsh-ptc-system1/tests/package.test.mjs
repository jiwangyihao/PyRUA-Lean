import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { test } from 'node:test'

test('dsh-ptc-system1 metadata carries Apache-2.0, DSH 0.2.2-rc.1 pins, and subpath exports', async () => {
  const metadata = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'))
  assert.equal(metadata.name, 'dsh-ptc-system1')
  assert.equal(metadata.license, 'Apache-2.0')
  assert.equal(metadata.engines.dsh, '0.2.2-rc.1')
  for (const subpath of ['.', './registry', './evaluator', './monitor', './cordis.patch.yml']) {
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

test('cordis.patch.yml stays model-agnostic and domain-free', async () => {
  const overlay = await readFile(new URL('../cordis.patch.yml', import.meta.url), 'utf8')
  assert.doesNotMatch(overlay, /franka|gpt-6-astra|robot_call/i)
  assert.match(overlay, /DSH_PTC_SYSTEM1_MODEL/)
  assert.match(overlay, /DSH_PTC_SYSTEM1_PROVIDER/)
  assert.match(overlay, /DSH_PTC_SYSTEM1_PRESET/)
  assert.match(overlay, /DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS/)
  assert.match(overlay, /DSH_PTC_SYSTEM1_PREWRITE_TIMEOUT_MS/)
  assert.match(overlay, /DSH_PTC_SYSTEM1_ADMISSION_EVALUATE_TIMEOUT_MS/)
  assert.match(overlay, /DSH_PTC_SYSTEM1_MAX_CHAINED_PROGRAMS/)
  assert.match(overlay, /recentJudgmentsWindow: 1/)
  assert.match(overlay, /historyMaxImages: 3/)
  assert.match(overlay, /prefixMaxImages: !!js Number\(process\.env\.DSH_PTC_SYSTEM1_PREFIX_MAX_IMAGES \?\? 4\)/)
  assert.match(overlay, /prewriteReasoningEffort: !!js process\.env\.DSH_PTC_SYSTEM1_PREWRITE_REASONING \|\| undefined/)
  assert.match(overlay, /admitThreshold: !!js Number\(process\.env\.DSH_PTC_SYSTEM1_ADMIT_THRESHOLD \?\? 0\.65\)/)
})
