import type { Context } from '@deepseek-ai/cordis'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import { createMcpToolDefinition } from '@deepseek-ai/dsh-mcp-client'
import { jsonSchemaToTs } from '@deepseek-ai/dsh-tool-executor-ptc'
import type { PtcExecutor } from '@deepseek-ai/dsh-tool-executor-ptc'
import type { ToolBatchInput, ToolBatchResult, ToolDefinition, ToolExecutor, ToolModelInput, ToolPromptSection } from '@deepseek-ai/dsh-tools'
import type { EpisodeGate, InterfaceTool, RobotReady } from './protocol.js'
import { isRecord } from './type-guard.js'
import { rememberActionSnapshot } from './lifecycle.js'
import type { RobotWire } from './wire.js'

/** Robot values are unconstrained JSON; the API reference documents their shapes. */
const ROBOT_OUTPUT: ToolDefinition['output'] = {
  schema: {},
  render: (_args, value): ContentBlock[] => [{ type: 'text', text: JSON.stringify(value) }],
}

/**
 * One natively registered robo member. The host still receives robot_call /
 * robot_get / finish over the private wire; the program receives the bare
 * robot value, and a host error rejects as ToolCallError with its message.
 */
export function robotTool(tool: InterfaceTool, gate: EpisodeGate, wire: RobotWire): ToolDefinition {
  return {
    name: tool.name, description: tool.description, parameters: tool.input_schema, output: ROBOT_OUTPUT,
    async execute(args, exec) {
      if (!isRecord(args)) throw new TypeError(`${tool.name}(): pass named parameters as one object; signature: ${tool.signature}`)
      if (tool.kind === 'property' && Object.keys(args).length) throw new TypeError(`${tool.name}(): takes no arguments; signature: ${tool.signature}`)
      const result = tool.kind === 'method' ? await wire.call('robot_call', { method: tool.name, args: [], kwargs: args }, exec.signal)
        : tool.kind === 'property' ? await wire.call('robot_get', { property: tool.name }, exec.signal)
          : await wire.call('finish', args, exec.signal)
      const response = isRecord(result.structuredContent) ? result.structuredContent : undefined
      const declaration = gate.recordRobot(tool.kind, response)
      if (response === undefined) throw new Error('Robot host returned no structured result')
      rememberActionSnapshot(exec, response)
      if (typeof response.error === 'string') throw new Error(response.error)
      if (tool.kind !== 'finish') return response.value ?? null
      if (declaration) exec.concludeTurn()
      const { episode: _episode, ...acknowledgement } = response
      return acknowledgement
    },
  }
}

/** Direct (cells) mode: the same MCP python/finish semantics under their bare names. */
export function directTools(ctx: Context, ready: RobotReady, wire: RobotWire): ToolDefinition[] {
  return ready.surface_manifest.tools.map(tool => createMcpToolDefinition(ctx, {
    name: tool.name, rawName: tool.name, description: tool.description, inputSchema: tool.input_schema,
    call: (args, execution) => wire.call(tool.name, args, execution.signal),
  }))
}

/** The injected-robo SDK section: same program contract as the official one, declaring `robo`. */
export function injectedSdkText(tools: readonly InterfaceTool[]): string {
  const members = [...tools].sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0).flatMap(tool => {
    const doc = tool.description ? [`  /** ${tool.description.replace(/\s+/g, ' ').trim().replaceAll('*/', String.raw`*\/`)} */`] : []
    if (tool.kind === 'property') return [...doc, `  readonly ${tool.name}: Promise<JsonValue>;`]
    const properties = isRecord(tool.input_schema.properties) ? tool.input_schema.properties : {}
    const required = Array.isArray(tool.input_schema.required) ? tool.input_schema.required : []
    const positional = tool.positional.map(name => `${name}${required.includes(name) ? '' : '?'}: ${jsonSchemaToTs(properties[name] ?? {}, 1)}`)
    // Keyword-only parameters (after `*`) are declared in the trailing options object.
    const keywords = Object.fromEntries(Object.entries(properties).filter(([name]) => !tool.positional.includes(name)))
    const options = Object.keys(keywords).length ? [`options?: ${jsonSchemaToTs({ type: 'object', properties: keywords, additionalProperties: false }, 1)}`] : []
    return [...doc, `  ${tool.name}(${[...positional, ...options].join(', ')}): Promise<JsonValue>;`]
  })
  return `## Writing code for run_code

\`run_code\` takes two required arguments: \`code\`, the body of an async TypeScript function (erasable syntax only — no \`enum\` or namespaces; type annotations are advisory, the code runs type-stripped), and \`description\`, a short summary of what the program does. The declarations below describe the \`robo\` object available inside the program; its members are not directly callable tools.

Inside the program:

- Call robot methods as \`await robo.name(...)\`: parameters before \`*\` in the Python signature positionally, keyword-only parameters in a trailing options object. Properties are awaited: \`await robo.task\`. Every call resolves to the robot's JSON value.
- A FAILED robot call rejects with \`ToolCallError\`, whose \`toolName\` identifies the failed member and whose \`message\` is human-readable — \`try/catch\` it to handle and continue.
- Emit results with \`return\` and/or \`console.log(...)\`. Only what you print or return is program output.

\`\`\`ts
type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue }

declare class ToolCallError extends Error {
  readonly name: "ToolCallError";
  readonly toolName: string;
}

declare const robo: {
${members.join('\n')}
}
\`\`\``
}

/** Official PTC execution with only its SDK section replaced; dispatch and transport are untouched. */
export class InjectedRoboExecutor implements ToolExecutor {
  readonly sections: readonly ToolPromptSection[]
  constructor(private readonly inner: PtcExecutor, sdk: string) {
    if (!inner.sections.some(section => section.name === 'tools:sdk')) throw new Error('PTC executor lacks its SDK section')
    this.sections = inner.sections.map(section => section.name === 'tools:sdk' ? { ...section, text: sdk } : section)
  }
  describe(tools: readonly ToolDefinition[]): ToolModelInput { return this.inner.describe(tools) }
  execute(input: ToolBatchInput): Promise<ToolBatchResult> { return this.inner.execute(input) }
}
