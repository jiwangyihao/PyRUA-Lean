import { createHash } from 'node:crypto'
import type { DecisionsBody } from './decisions-wire'
import { GatewayError } from './gateway-policy'

export interface WireImageDigest {
  mimeType: string
  sha256: string
}
export interface WireItemDigest {
  sha256: string
  role?: string
  type?: string
  call_id?: string
  name?: string
  images: WireImageDigest[]
}
export interface WireContextEvidence {
  schema: 'pyrualean-context-wire-v1'
  input_sha256: string
  items: WireItemDigest[]
}

const digest = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')

// Canonicalization shared as a contract with the independent SDK-source observer:
// sorted object keys, unchanged arrays/text, no undefined object fields. Images
// identify decoded bytes and MIME, deliberately excluding transport detail.
function normalize(value: unknown, images: WireImageDigest[]): unknown {
  if (Array.isArray(value)) return value.map(item => normalize(item, images))
  if (value === null || typeof value !== 'object') return value
  const object = value as Record<string, unknown>
  if (object.type === 'input_image') {
    const match = typeof object.image_url === 'string'
      ? /^data:(image\/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/]+={0,2})$/.exec(object.image_url) : null
    if (!match) throw new GatewayError(400, 'invalid_decisions_request')
    const image = { mimeType: match[1], sha256: digest(Buffer.from(match[2], 'base64')) }
    images.push(image)
    return { mimeType: image.mimeType, sha256: image.sha256, type: 'input_image' }
  }
  return Object.fromEntries(Object.keys(object).sort()
    .filter(key => object[key] !== undefined)
    .map(key => [key, normalize(object[key], images)]))
}

// Call only after request validation. Evidence is computed from actual outbound
// input, never from evaluator/client supplied hashes. Neither canonical content
// nor original image bytes escape this function into the evidence object.
export function decisionsWireContext(input: DecisionsBody['input']): WireContextEvidence {
  const whole = createHash('sha256').update('[')
  const items = input.map((item, index): WireItemDigest => {
    const images: WireImageDigest[] = []
    const canonical = JSON.stringify(normalize(item, images))
    if (index) whole.update(',')
    whole.update(canonical)
    const metadata: Pick<WireItemDigest, 'role' | 'type' | 'call_id' | 'name'> = {}
    for (const key of ['role', 'type', 'call_id', 'name'] as const) {
      if (typeof item[key] === 'string') metadata[key] = item[key]
    }
    return { sha256: digest(canonical), ...metadata, images }
  })
  return { schema: 'pyrualean-context-wire-v1', input_sha256: whole.update(']').digest('hex'), items }
}
