import type { ToolDefinition } from '@deepseek-ai/dsh-tools'
import type { CodeEvolutionService } from './types.js'

/** Scope registers these read-only definitions, never repository mutation tools. */
export function repositoryTools(service:CodeEvolutionService): ToolDefinition[] {
  return [
      {
        name: 'code_repo_tree',
        description: 'List the layered evolving code repository catalog (layers, function IDs, signatures, and docstrings).',
        parameters: { type: 'object', properties: {}, additionalProperties: false },
        output: { schema: {}, render: (_a, value) => [{ type: 'text', text: String(value) }] },
        async execute() { return service.formatCatalogSummary() },
      },
      {
        name: 'code_repo_search',
        description: 'Search functions in the layered code repository by name, signature, or docstring.',
        parameters: {
          type: 'object',
          properties: { query: { type: 'string' }, limit: { type: 'integer', minimum: 1, maximum: 50 } },
          required: ['query'],
          additionalProperties: false,
        },
        output: { schema: {}, render: (_a, value) => [{ type: 'text', text: JSON.stringify(value, null, 2) }] },
        async execute(args) {
          const a = (args ?? {}) as { query?: string; limit?: number }
          return service.searchFunctions(a.query ?? '', a.limit ?? 20)
        },
      },
      {
        name: 'code_repo_read',
        description: 'Read the full source and metadata of a module in the layered code repository (e.g. skills/pick).',
        parameters: {
          type: 'object',
          properties: { module_path: { type: 'string' } },
          required: ['module_path'],
          additionalProperties: false,
        },
        output: { schema: {}, render: (_a, value) => [{ type: 'text', text: JSON.stringify(value, null, 2) }] },
        async execute(args) {
          const a = (args ?? {}) as { module_path: string }
          return service.readModule(a.module_path)
        },
      },
  ]
}
