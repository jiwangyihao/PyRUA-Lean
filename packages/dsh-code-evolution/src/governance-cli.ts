#!/usr/bin/env node
import { constants } from 'node:fs'
import { open } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'
import { LayeredCodeStore } from './store.js'
import { analyzeGovernance, applyGovernancePlan } from './governance.js'
import type { GovernanceAnalysis, GovernancePlan } from './governance.js'

const USAGE = [
  'Usage:',
  '  code-evolution-governance analyze --repo DIR --language python|typescript [--similarity 0.85]',
  '  code-evolution-governance apply --repo DIR --language python|typescript --analysis FILE --plan FILE --approve PLAN_ID --actor NAME',
  '',
  'Analysis is read-only and prints JSON. Propose a plan through the DSH codeEvolution governance service,',
  'then explicitly approve its immutable id to atomically apply it. No automatic scoring or pruning.',
].join('\n')

async function readJson(path: string): Promise<unknown> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW)
  try {
    const stat = await file.stat()
    if (!stat.isFile() || stat.size > 16 * 1024 * 1024) throw new Error('Input must be a bounded regular JSON file')
    return JSON.parse(await file.readFile('utf8')) as unknown
  } finally { await file.close() }
}

export async function runGovernanceCli(args: readonly string[]): Promise<string> {
  if (!args.length || args[0] === '--help' || args[0] === 'help') return USAGE
  const command = args[0]
  if (command !== 'analyze' && command !== 'apply') throw new Error(USAGE)
  const flags = new Map<string, string>()
  const allowed = new Set(command === 'analyze' ? ['--repo', '--language', '--similarity'] : ['--repo', '--language', '--analysis', '--plan', '--approve', '--actor'])
  for (let i = 1; i < args.length; i += 2) {
    const name = args[i]!, value = args[i + 1]
    if (!allowed.has(name) || !value || value.startsWith('--') || flags.has(name)) throw new Error(`Invalid or duplicated option ${name}\n${USAGE}`)
    flags.set(name, value)
  }
  const required = (name: string): string => {
    const value = flags.get(name)
    if (!value) throw new Error(`Missing ${name}\n${USAGE}`)
    return value
  }
  const language = required('--language')
  if (language !== 'python' && language !== 'typescript') throw new Error('--language must be python or typescript')
  const store = new LayeredCodeStore(required('--repo'), language)
  if (command === 'analyze') {
    const analysis = await analyzeGovernance(store, { ...(flags.has('--similarity') ? { similarityThreshold: Number(flags.get('--similarity')) } : {}) })
    return JSON.stringify(analysis, null, 2)
  }
  const approvedPlanId = required('--approve'), actor = required('--actor')
  const analysis = await readJson(required('--analysis')) as GovernanceAnalysis
  const plan = await readJson(required('--plan')) as GovernancePlan
  if (!analysis || typeof analysis !== 'object' || !Array.isArray(analysis.modules) || !plan || typeof plan !== 'object') throw new Error('Invalid governance analysis or plan document')
  const records = await applyGovernancePlan(store, analysis, plan, { approvedPlanId, actor })
  return JSON.stringify({ planId: plan.id, applied: records.map(record => ({ modulePath: record.modulePath, digest: record.digest })) }, null, 2)
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  runGovernanceCli(process.argv.slice(2)).then(result => process.stdout.write(result + '\n'), error => {
    process.stderr.write((error instanceof Error ? error.message : String(error)) + '\n')
    process.exitCode = 1
  })
}
