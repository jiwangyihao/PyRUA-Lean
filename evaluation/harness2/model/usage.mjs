// OMP 19.2.0 initializes usage to zero even when Codex supplies no usage record.
// Positive counters remain provider telemetry; zero-only counters are unverifiable,
// not evidence of a free request. Never manufacture missing counters or prices.
export function observedUsage(value) {
  if (!value || !Number.isSafeInteger(value.prompt_tokens) || value.prompt_tokens < 0 ||
      !Number.isSafeInteger(value.completion_tokens) || value.completion_tokens < 0 ||
      value.prompt_tokens + value.completion_tokens === 0) return null
  return value
}

export function catalogEquivalentUsd(value, prices) {
  const usage = observedUsage(value)
  if (usage === null) return null
  const cached = usage.prompt_tokens_details?.cached_tokens
  if (!Number.isSafeInteger(cached) || cached < 0 || cached > usage.prompt_tokens ||
      ![prices.input, prices.output, prices.cacheRead].every(Number.isFinite)) return null
  return ((usage.prompt_tokens - cached) * prices.input + cached * prices.cacheRead + usage.completion_tokens * prices.output) / 1e6
}

// Returns whether the provider-format response changed. Keep absent/null usage absent/null.
export function suppressUnknownUsage(response) {
  if (!response || typeof response !== 'object' || response.usage == null || observedUsage(response.usage) !== null) return false
  delete response.usage
  return true
}

// Process complete SSE lines as they arrive, never buffer an entire model response.
// Tool/text/error records are unchanged. Only unverifiable usage fields are removed.
export function chatUsageStream(onData, onDone) {
  const decoder = new TextDecoder()
  const encoder = new TextEncoder()
  let pending = ''
  function line(raw, output) {
    if (raw.startsWith('data: ')) {
      const data = raw.slice(6).trimEnd()
      if (data === '[DONE]') onDone()
      else {
        let value
        try { value = JSON.parse(data) } catch { /* Preserve malformed upstream data verbatim. */ }
        if (value !== undefined) {
          if (suppressUnknownUsage(value)) raw = `data: ${JSON.stringify(value)}${raw.endsWith('\n') ? '\n' : ''}`
          onData(value)
        }
      }
    }
    output.enqueue(encoder.encode(raw))
  }
  return new TransformStream({
    transform(bytes, output) {
      pending += decoder.decode(bytes, { stream: true })
      let newline
      while ((newline = pending.indexOf('\n')) >= 0) {
        line(pending.slice(0, newline + 1), output)
        pending = pending.slice(newline + 1)
      }
    },
    flush(output) {
      pending += decoder.decode()
      if (pending) line(pending, output)
    },
  })
}
