import assert from 'node:assert/strict'
import { test } from 'node:test'
import { bearerAuthorization } from '../lib/credentials.js'

test('valid credential becomes only an in-memory Authorization value', () => {
  assert.equal(bearerAuthorization('test-only_token-123'), 'Bearer test-only_token-123')
})

test('invalid HTTP credential values are rejected without echoing their bytes or causes', () => {
  for (const token of ['opaque-token\r\nInjected: value', 'opaque-token\u0000', 'opaque-token-é', '', ' ']) {
    assert.throws(() => bearerAuthorization(token), error => {
      assert.equal(error.cause, undefined)
      assert.ok(!error.message.includes('opaque-token'))
      assert.ok(!error.stack.includes('opaque-token'))
      return true
    })
  }
})
