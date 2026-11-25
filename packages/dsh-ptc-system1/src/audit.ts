import { symbols } from '@deepseek-ai/cordis'
import { appendPluginRecord } from '@deepseek-ai/dsh-session'
import type { PluginRecordMap, PluginRecordType, Session } from '@deepseek-ai/dsh-session'

/** Static Session primitives require the real receiver, not a Cordis service-return proxy. */
export function recordSystem1<K extends Extract<keyof PluginRecordMap, PluginRecordType>>(
  session: Session, type: K, data: PluginRecordMap[K],
): void {
  let target = session
  for (;;) {
    const original = (target as unknown as Record<symbol, Session | undefined>)[symbols.original]
    if (original === undefined) break
    target = original
  }
  appendPluginRecord(target, type, data)
}
