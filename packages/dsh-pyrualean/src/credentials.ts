/** Validate before the SDK can include an invalid header value in a TypeError. */
export function bearerAuthorization(token: string): string {
  if (!token.trim()) throw new Error('PyRUA-Lean robot credential is empty')
  for (let index = 0; index < token.length; index++) {
    const code = token.charCodeAt(index)
    if (code < 0x20 || code > 0x7e) {
      throw new Error('PyRUA-Lean robot credential must contain printable ASCII without control characters')
    }
  }
  return `Bearer ${token}`
}
