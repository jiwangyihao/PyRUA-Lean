import { digestManifest, PROTOCOL, READY_SCHEMA } from '../lib/protocol.js'
export const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aOc8AAAAASUVORK5CYII='
// Real 1×1 encoder outputs: JPEG, lossless WebP, lossy WebP and alpha WebP.
export const jpeg = '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDkaKKK+nPmz//Z'
export const webp = 'UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAdQsGIUtP+BiOh/AAA='
export const webpLossy = 'UklGRjgAAABXRUJQVlA4ICwAAADQAQCdASoBAAEAAUAmJaACdLoB+AADsAD+8U2v/M0YSkjyA/+YJX5BuuQAAA=='
export const webpAlpha = 'UklGRlQAAABXRUJQVlA4WAoAAAAQAAAAAAAAAAAAQUxQSAIAAAAAgFZQOCAsAAAA0AEAnQEqAQABAAFAJiWgAnS6AfgAA7AA/vFNr/zNGEpI8gP/mCV+QbrkAAA='
export function ready(mode = 'ptc') {
  const manifest = { protocol: PROTOCOL, mode, api_reference: 'Fixture only', result_contract: { complete: true },
    tools: (mode === 'ptc' ? ['robot_call', 'robot_get', 'finish'] : ['python', 'finish']).map(name => ({
      name, description: name, input_schema: { type: 'object', additionalProperties: false },
    })) }
  return { schema: READY_SCHEMA, mode, episode_id: 'test-episode', mcp_url: 'http://127.0.0.1:12345/mcp',
    surface_manifest: manifest, surface_digest: digestManifest(manifest), prompt: 'Fixture only', images: [],
    deadline_ms: Date.now() + 60000, absolute_deadline_ms: Date.now() + 120000,
    policy_clock_url: 'http://127.0.0.1:12346/v1/policy-clock', capability_env: 'ATOMIC_RELAY_CAPABILITY',
    host_control_socket: mode === 'ptc' ? '@pyrualean-host-control-test-episode' : null,
    host_control_token_env: mode === 'ptc' ? 'PYRUALEAN_HOST_CONTROL_TOKEN' : null,
    max_turns: 40, max_executions: 40, out_dir: '/tmp/episode-control', workspace: '/tmp/episode-workspace' }
}
export function response(value, episode = { id: 'test-episode', terminal: false, reason: null }) {
  const structuredContent = episode === null ? value : { ...value, episode }
  const content = [{ type: 'text', text: JSON.stringify(structuredContent, null, 2) }]
  return { isError: false, content,
    value: { content, ...episode === null ? {} : { structuredContent } } }
}
export function finished(mode = 'ptc') {
  return response({ ok: true, status: 'success', summary: 'Declared, not scored.' },
    mode === 'ptc' ? { id: 'test-episode', terminal: true, reason: 'finished' } : null)
}
