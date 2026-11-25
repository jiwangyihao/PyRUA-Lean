import { createRequire } from 'node:module'
import { bearerAuthorization } from './credentials.js'

export interface McpCallResult { content?: unknown; structuredContent?: unknown; isError?: boolean }
interface McpClient {
  connect(transport: unknown): Promise<void>
  callTool(params: { name: string; arguments: Record<string, unknown> }, options: { signal: AbortSignal; timeout: number }): Promise<McpCallResult>
  close(): Promise<void>
}
interface McpSdk {
  Client: new (info: { name: string; version: string }, options: { capabilities: Record<string, never> }) => McpClient
  StreamableHTTPClientTransport: new (url: URL, options?: {requestInit: RequestInit}) => unknown
}

// The MCP SDK pinned by the official dsh-mcp-client peer; the plugin installs no second copy.
const sdk = createRequire(createRequire(import.meta.url).resolve('@deepseek-ai/dsh-mcp-client'))('@modelcontextprotocol/client') as McpSdk

/**
 * Private MCP connection to the robot host's existing endpoint. Interface-v3
 * tools forward through it, so host admission, ledgers and program windows are
 * unchanged while no MCP-namespaced tool enters the model's tool set.
 */
export class RobotWire {
  private constructor(private readonly client: McpClient, private readonly deadlineMs: number) {}

  static async connect(url: string, deadlineMs: number, robotToken?: string): Promise<RobotWire> {
    const client = new sdk.Client({ name: 'pyrualean-interface-v3', version: '1' }, { capabilities: {} })
    const endpoint = new URL(url)
    if (!['127.0.0.1', '[::1]'].includes(endpoint.hostname) || endpoint.protocol !== 'http:') throw new Error('RobotWire requires literal loopback HTTP')
    await client.connect(new sdk.StreamableHTTPClientTransport(endpoint, robotToken === undefined ? undefined : {
      requestInit: {headers: {Authorization: bearerAuthorization(robotToken)}, redirect:'error'},
    }))
    return new RobotWire(client, deadlineMs)
  }

  /** The SDK's 60-second default would cut long motions; the episode deadline bounds every call. */
  call(name: string, args: Record<string, unknown>, signal: AbortSignal): Promise<McpCallResult> {
    const timeout = Math.max(1, Math.min(2_147_483_647, this.deadlineMs - Date.now()))
    return this.client.callTool({ name, arguments: args }, { signal, timeout })
  }

  close(): Promise<void> { return this.client.close() }
}
