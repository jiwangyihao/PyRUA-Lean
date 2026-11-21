import { digestManifest, PROTOCOL, READY_SCHEMA } from '../lib/protocol.js'
export const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aOc8AAAAASUVORK5CYII='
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
