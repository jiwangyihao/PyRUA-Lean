import { randomUUID } from 'node:crypto'
import { lstat, mkdir, open, readdir, rename, rmdir, unlink } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const LOCK = '.evolution-lock'
const OWNER = /^owner-([1-9][0-9]*)-[a-f0-9-]+$/

/** A nonempty directory is installed atomically, so a lock never has a missing owner. */
export async function withRepositoryLock<T>(rootDir: string, signal: AbortSignal | undefined, run: () => Promise<T>): Promise<T> {
  const token = `owner-${process.pid}-${randomUUID()}`
  const pending = join(rootDir, `${LOCK}.${token}`)
  const lock = join(rootDir, LOCK)
  let acquired = false
  signal?.throwIfAborted()
  await mkdir(pending, { mode: 0o700 })
  try {
    await mkdir(join(pending, token), { mode: 0o700 })
    while (!acquired) {
      signal?.throwIfAborted()
      try {
        await rename(pending, lock)
        acquired = true
      } catch (error) {
        if (!['EEXIST', 'ENOTEMPTY'].includes((error as NodeJS.ErrnoException).code ?? '')) throw error
        try {
          const st = await lstat(lock)
          if (st.isSymbolicLink() || !st.isDirectory()) throw new Error('Invalid code repository publication lock')
          const owners = await readdir(lock)
          // A releasing holder may have removed its owner immediately before rmdir.
          if (owners.length === 0) continue
          if (owners.length !== 1 || !OWNER.test(owners[0]!)) throw new Error('Invalid code repository publication lock owner')
          const owner = owners[0]!
          const pid = Number(OWNER.exec(owner)![1])
          let dead = false
          try { process.kill(pid, 0) } catch (error) {
            if ((error as NodeJS.ErrnoException).code === 'ESRCH') dead = true
            else if ((error as NodeJS.ErrnoException).code !== 'EPERM') throw error
          }
          if (dead) {
            // Only the contender removing this exact owner can reap the directory.
            // A freshly acquired nonempty lock cannot be removed by rmdir.
            await rmdir(join(lock, owner))
            try { await rmdir(lock) } catch (error) {
              if (!['ENOENT', 'ENOTEMPTY', 'EEXIST'].includes((error as NodeJS.ErrnoException).code ?? '')) throw error
            }
            continue
          }
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code === 'ENOENT') continue
          throw error
        }
        await delay(10, undefined, { signal })
      }
    }
    signal?.throwIfAborted()
    return await run()
  } finally {
    const location = acquired ? lock : pending
    try { await rmdir(join(location, token)) } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
    }
    try { await rmdir(location) } catch (error) {
      if (!['ENOENT', 'ENOTEMPTY', 'EEXIST'].includes((error as NodeJS.ErrnoException).code ?? '')) throw error
    }
  }
}

export async function syncDirectory(path: string): Promise<void> {
  const handle = await open(path, 'r')
  try { await handle.sync() } finally { await handle.close() }
}

/** Persist both file contents and the directory entry created by rename. */
export async function durableWrite(filePath: string, content: string, signal?: AbortSignal): Promise<void> {
  signal?.throwIfAborted()
  const parent = dirname(filePath)
  const created = await mkdir(parent, { recursive: true, mode: 0o700 })
  if (created) {
    let current = parent
    for (;;) {
      await syncDirectory(current)
      if (current === dirname(created)) break
      current = dirname(current)
    }
  }
  const tmp = `${filePath}.${randomUUID()}.tmp`
  const handle = await open(tmp, 'wx', 0o600)
  try {
    try {
      await handle.writeFile(content, 'utf8')
      await handle.sync()
    } finally {
      await handle.close()
    }
    signal?.throwIfAborted()
    await rename(tmp, filePath)
    await syncDirectory(parent)
  } finally {
    try { await unlink(tmp) } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
    }
  }
}
