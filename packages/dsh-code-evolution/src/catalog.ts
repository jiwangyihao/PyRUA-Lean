import type { ModuleRecord } from './types.js'

export function formatCatalogSummary(modules: readonly ModuleRecord[], layers: readonly string[], maxChars = Number.MAX_SAFE_INTEGER): string {
  if (!Number.isSafeInteger(maxChars) || maxChars < 0) throw new RangeError('Catalog character budget must be a non-negative integer')
  if (!maxChars) return ''
  if (!modules.length) return `Repository is empty (layers: ${layers.join(' -> ')}). Declare reusable helpers for multi-step tasks to seed lower layers first.`.slice(0, maxChars)
  let summary = ''
  const append = (line: string): boolean => {
    const entry = (summary ? '\n' : '') + line
    if (summary.length + entry.length <= maxChars) {
      summary += entry
      return true
    }
    const marker = '\n[Catalog truncated; use code_repo_search/code_repo_read for more.]'
    summary = summary.slice(0, Math.max(0, maxChars - marker.length)) + marker.slice(0, maxChars)
    return false
  }
  if (!append(`Layered Code Repository (${layers.join(' -> ')}):`)) return summary
  for (const layer of layers) {
    let listed = false
    for (const mod of modules) {
      if (mod.layer !== layer) continue
      if (!listed && !append(`## Layer: ${layer}`)) return summary
      listed = true
      for (const fn of mod.functions) {
        const doc = fn.doc ? ` — ${fn.doc.slice(0, 120).split('\n')[0]}` : ''
        if (!append(`- ${fn.id}: ${fn.signature}${doc}`)) return summary
      }
    }
  }
  return summary
}
