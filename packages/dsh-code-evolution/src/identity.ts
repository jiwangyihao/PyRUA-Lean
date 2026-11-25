import { symbols } from '@deepseek-ai/cordis'

/** Cordis scopes can project the same live Agent/Session through distinct receivers. */
export function original<T extends object>(value:T):T {
  for (;;) {
    const target: T | undefined = (value as Record<symbol,T | undefined>)[symbols.original]
    if (target === undefined || target === value) return value
    value = target
  }
}
