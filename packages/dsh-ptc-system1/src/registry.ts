import type { MonitoredActionSpec } from './types.js'

/**
 * Stores action primitives declared by external domain plugins (such as dsh-pyrualean).
 * System 1 never hardcodes domain tool names; it monitors only declared actions.
 */
export class MonitoredActionRegistry {
  private readonly entries: MonitoredActionSpec[] = []

  register(spec: MonitoredActionSpec): () => void {
    if (typeof spec.owner !== 'string' || !spec.owner.trim()) {
      throw new Error('MonitoredActionSpec.owner must be a non-empty string')
    }
    if (typeof spec.toolName !== 'string' || !spec.toolName.trim()) {
      throw new Error('MonitoredActionSpec.toolName must be a non-empty string')
    }
    const normalized: MonitoredActionSpec = {
      ...spec,
      owner: spec.owner.trim(),
      toolName: spec.toolName.trim(),
      actionKind: spec.actionKind?.trim() || spec.toolName.trim(),
    }
    this.entries.push(normalized)
    let disposed = false
    return () => {
      if (disposed) return
      disposed = true
      const index = this.entries.indexOf(normalized)
      if (index !== -1) this.entries.splice(index, 1)
    }
  }

  registerMany(owner: string, specs: readonly Omit<MonitoredActionSpec, 'owner'>[]): () => void {
    const disposers = specs.map(spec => this.register({ ...spec, owner }))
    return () => {
      for (const dispose of disposers) dispose()
    }
  }

  list(): readonly MonitoredActionSpec[] {
    return [...this.entries]
  }

  match(toolName: string, args: Record<string, unknown>): MonitoredActionSpec | undefined {
    // Exact toolName declarations take priority over wildcard ('*') declarations.
    for (const entry of this.entries) {
      if (entry.toolName !== toolName) continue
      if (!entry.match || entry.match(args)) return entry
    }
    for (const entry of this.entries) {
      if (entry.toolName !== '*') continue
      if (!entry.match || entry.match(args)) return entry
    }
    return undefined
  }
}
