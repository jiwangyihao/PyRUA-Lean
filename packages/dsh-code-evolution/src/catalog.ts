import type { ModuleRecord } from './types.js'

export function formatCatalogSummary(modules: readonly ModuleRecord[], layers: readonly string[]): string {
  if (!modules.length) return `Repository is empty (layers: ${layers.join(' -> ')}). Declare new functions to seed lower layers first.`
  const lines = [`Layered Code Repository (${layers.join(' -> ')}):`]
  for (const layer of layers) {
    const group = modules.filter(mod => mod.layer === layer)
    if (!group.length) continue
    lines.push(`## Layer: ${layer}`)
    for (const mod of group) {
      for (const fn of mod.functions) {
        const doc = fn.doc ? ` — ${fn.doc.split('\n')[0]!.slice(0, 120)}` : ''
        lines.push(`- ${fn.id}: ${fn.signature}${doc}`)
      }
    }
  }
  return lines.join('\n')
}
