import { realpath } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import type { PtcRunSpec } from '@deepseek-ai/dsh-ptc-runtime'

// repoDir can be absent on the first call. Resolve physical ancestors without
// creating the directory or treating permission/I/O errors as nonexistence.
async function physical(path: string): Promise<string> {
  const full = resolve(path)
  try { return await realpath(full) } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT' || dirname(full) === full) throw error
    return join(await physical(dirname(full)), basename(full))
  }
}
function contains(parent:string, child:string):boolean {
  const rel = relative(parent,child)
  return rel === '' || (!isAbsolute(rel) && rel !== '..' && !rel.startsWith(`..${sep}`))
}
export async function requirePrivateRepo(repo:string, policy:PtcRunSpec['sandboxPolicy']):Promise<void> {
  if (!policy || policy.mode === 'danger-full-access') throw new Error('Code Evolution requires a confined PTC execution policy')
  if (policy.mode === 'read-only') return
  const repository = await physical(repo)
  for (const path of [policy.workspaceRoot, ...(policy.additionalWritableRoots ?? [])]) {
    const writable = await physical(path)
    if (contains(writable,repository) || contains(repository,writable)) throw new Error('Code Evolution repository must be disjoint from writable sandbox roots')
  }
}
