import type { Fiber } from '@deepseek-ai/cordis'
import { randomUUID } from 'node:crypto'
import { renameSync, writeFileSync } from 'node:fs'
import { isAbsolute, relative, sep } from 'node:path'

/** Atomic, owner-private control output, outside the model's working directory. */
export function writeControl(path: string, value: unknown): void {
  const temporary = `${path}.${randomUUID()}.tmp`
  writeFileSync(temporary, `${JSON.stringify(value, null, 2)}\n`, { flag: 'wx', mode: 0o600 })
  renameSync(temporary, path)
}

export function outsideWorkspace(workspace: string, path: string): void {
  const local = relative(workspace, path)
  if (!isAbsolute(path) || local === '' || (!isAbsolute(local) && local !== '..' && !local.startsWith(`..${sep}`))) {
    throw new Error('PyRUA-Lean control files must be absolute and outside the policy workspace')
  }
}

/** Keep the fixed epoch deadline even when it exceeds a single Node timer. */
export function armDeadline(deadline: number, callback: () => void): () => void {
  let timer: NodeJS.Timeout | undefined
  const schedule = (): void => {
    const remaining = deadline - Date.now()
    if (remaining <= 0) { callback(); return }
    timer = setTimeout(schedule, Math.min(remaining, 2_147_483_647))
  }
  schedule()
  return () => { clearTimeout(timer) }
}

export interface ErrorRecord { name: string; message: string; stack?: string; cause?: ErrorRecord; errors?: ErrorRecord[] }
export function errorRecord(error: unknown, seen = new Set<unknown>()): ErrorRecord {
  if (!(error instanceof Error)) return { name: 'ThrownValue', message: String(error) }
  if (seen.has(error)) return { name: error.name, message: '[circular error cause]' }
  seen.add(error)
  return {
    name: error.name, message: error.message, stack: error.stack,
    ...error.cause === undefined ? {} : { cause: errorRecord(error.cause, seen) },
    ...error instanceof AggregateError ? { errors: error.errors.map(item => errorRecord(item, seen)) } : {},
  }
}

/** Only the published Cordis lifecycle is observable; this is not transport-close proof. */
export type McpFiberLifecycle = Pick<Fiber, 'dispose' | 'await' | 'uid' | 'inertia'>

export async function disposeMcpFiber(fiber: McpFiberLifecycle, timeoutMs = 5_000): Promise<void> {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0 || timeoutMs > 2_147_483_647) {
    throw new RangeError('MCP Fiber cleanup timeout must be positive and within the Node timer range')
  }
  let timer: NodeJS.Timeout | undefined
  const work = Promise.resolve().then(async () => {
    await fiber.dispose()
    // A repeated public disposer can be single-shot. await() joins the retained
    // lifecycle inertia even after teardown has detached status observers.
    await fiber.await()
    if (fiber.uid !== null || fiber.inertia !== undefined) throw new Error('MCP Fiber lifecycle did not settle after disposal')
  })
  const timeout = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error(`MCP Fiber cleanup timed out after ${timeoutMs} ms`)), timeoutMs)
  })
  try { await Promise.race([work, timeout]) }
  finally { clearTimeout(timer) }
}
