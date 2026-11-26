import assert from 'node:assert/strict'
import { test } from 'node:test'
import { StreamingArgumentDecoder } from '../lib/stream-json.js'
import { StreamingDeclarationParser } from '../lib/stream-parser.js'
import { parseDeclarativeCodeBlock } from '../lib/parser.js'

function collectDecoder(options = {}) {
  const output = { code: '', codePieces: [], ends: 0, declarations: [], improvements: [] }
  const decoder = new StreamingArgumentDecoder({
    code(text) { output.code += text; output.codePieces.push(text) },
    codeEnd() { output.ends++ },
    declaration(item) { output.declarations.push(item) },
    improvement(item) { output.improvements.push(item) },
  }, options.maxChars, options.maxDepth)
  return { decoder, output }
}

function collectParser(language, strict = false) {
  const declarations = []
  const improvements = []
  const parser = new StreamingDeclarationParser(language, {
    declarations: items => declarations.push(...items),
    improvements: items => improvements.push(...items),
  }, strict)
  return { parser, declarations, improvements }
}

test('JSON extraction survives every split, JSON escapes and split UTF-16 surrogate pairs', () => {
  const expected = {
    metadata: { code: 'not code', declare: [{ name: 'decoy' }] },
    code: 'line\n\t"quote" \\ / \b\f\r \uD83D\uDE80 你好',
    declare: [{ name: 'f', signature: 'def f(x: str)', spec: 'braces } { and "\\', dependsOn: ['p.a'] }],
    improve: [{ target: 'skills/a.f', guidance: 'more general', direction: ['generalize'], targetSignature: 'def f(x=None)' }],
  }
  const raw = JSON.stringify(expected).replace('\uD83D\uDE80', '\\uD83D\\uDE80').replace('你好', '\\u4F60\\u597D').replace(' / ', ' \\/ ')
  for (let split = 0; split <= raw.length; split++) {
    const { decoder, output } = collectDecoder()
    decoder.push(raw.slice(0, split))
    decoder.push(raw.slice(split))
    assert.deepEqual(decoder.finish(), expected)
    assert.equal(output.code, expected.code)
    assert.deepEqual(output.declarations, expected.declare)
    assert.deepEqual(output.improvements, expected.improve)
    assert.equal(output.ends, 1)
    assert.ok(!output.codePieces.includes('\ud83d'), 'a paired high surrogate is held until its low half arrives')
  }
  const { decoder, output } = collectDecoder()
  for (const unit of raw.split('')) decoder.push(unit)
  decoder.finish()
  assert.equal(output.code, expected.code)
})

test('structured array items dispatch at object closure before the enclosing array or call closes', () => {
  const { decoder, output } = collectDecoder()
  decoder.push('{"declare":[{"name":"f","signature":"function f(): void","spec":"nested","extra":{"brace":"}"}}')
  assert.equal(output.declarations.length, 1)
  assert.throws(() => decoder.finish(), /Incomplete/)
  decoder.push('],"improve":[{"target":"skills/a.f","guidance":"support more inputs"}')
  assert.equal(output.improvements.length, 1)
  decoder.push('],"code":"await f()"}')
  assert.equal(decoder.finish().code, 'await f()')
  assert.equal(output.declarations.length, 1)
  assert.equal(output.improvements.length, 1)
})

test('decoder validates closure, rejects duplicate relevant fields, and bounds nesting and storage', () => {
  for (const raw of ['[]', '{"code":42}', '{"code":"\\q"}', '{"code":"x","code":"y"}', '{"declare":[null]}', '{"code":"x",}', '{"code":"x"} garbage']) {
    assert.throws(() => { const { decoder } = collectDecoder(); decoder.push(raw); decoder.finish() })
  }
  const limited = collectDecoder({ maxChars: 12 }).decoder
  assert.throws(() => limited.push('{"code":"too long"}'), /limit/)
  const nested = collectDecoder({ maxDepth: 2 }).decoder
  assert.throws(() => nested.push('{"unknown":[{}]}'), /nesting/)
  const { decoder } = collectDecoder()
  decoder.push('{"code":"abc')
  assert.equal(decoder.finish('{"code":"abcdef"}').code, 'abcdef')
  assert.throws(() => decoder.finish('{"code":"changed"}'), /differ/)
})

test('complete arguments tolerate only external JSON whitespace without replaying callbacks', () => {
  const args = {
    code: 'value = "a b"\npath = "\\\\tmp"\n',
    description: 'Keep "quoted spaces", escaped \\" quotes, and a trailing backslash \\',
    declare: [{ name: 'f', signature: 'def f(value: str)', spec: 'Keep a b unchanged.' }],
    metadata: { values: ['a b', '" c d "'], entries: [{ label: 'first' }, { label: 'second' }], enabled: true, count: 12 },
  }
  const compact = JSON.stringify(args)
  const spaced = ` \n${JSON.stringify(args, null, '\t')}\r\n`
  for (const [source, final] of [[spaced, compact], [compact, spaced]]) {
    const { decoder, output } = collectDecoder()
    for (const unit of source) decoder.push(unit)
    const pieces = output.codePieces.length
    assert.deepEqual(decoder.finish(final), args)
    assert.deepEqual(decoder.finish(final), args, 'commit can repeat the completed block')
    assert.deepEqual(decoder.finish(source), args)
    assert.equal(output.code, args.code)
    assert.equal(output.ends, 1)
    assert.equal(output.codePieces.length, pieces, 'completion must not replay code callbacks')
    assert.deepEqual(output.declarations, args.declare)
  }
})

test('whitespace comparison rejects changed strings, ambiguous or invalid JSON, and incomplete replacements', () => {
  const args = { code: 'x y', description: 'a b', n: 12 }
  const raw = JSON.stringify(args)
  for (const final of [
    JSON.stringify({ ...args, code: 'xy' }),
    JSON.stringify({ ...args, description: 'ab' }),
    raw.replace('"n":12', '"n":1 2'),
    raw.replace('"n":12', '"n":12,'),
    raw.replace('"n":12', '"code":"x y","n":12'),
    raw.replace('"n":12', '"description":"a b","n":12'),
  ]) {
    const { decoder, output } = collectDecoder()
    decoder.push(raw)
    assert.throws(() => decoder.finish(final))
    assert.equal(output.ends, 1)
    assert.equal(output.code, args.code)
  }
  const incomplete = collectDecoder().decoder
  incomplete.push(raw.slice(0, -1))
  assert.throws(() => incomplete.finish(JSON.stringify(args, null, 2)), /differ/)
  const limited = collectDecoder({ maxChars: raw.length }).decoder
  limited.push(raw)
  assert.throws(() => limited.finish(`\n${raw}`), /limit/)
  const finalized = collectDecoder().decoder
  finalized.push(raw)
  finalized.finish()
  assert.throws(() => finalized.finish(raw.replace('"n":12', '"n":1 2')), SyntaxError)
})

test('whitespace fallback rejects duplicate decoded members on both sides, including nested metadata', () => {
  for (const raw of [
    '{"code":"x","description":"first","description":"second"}',
    '{"code":"x","metadata":{"label":"first","label":"second"}}',
    '{"code":"x","metadata":[{"label":"first","\\u006cabel":"second"}]}',
  ]) {
    for (const [final, finalized] of [[` ${raw}`, false], [`${raw} `, false], [` ${raw}`, true]]) {
      const { decoder, output } = collectDecoder()
      decoder.push(raw)
      if (finalized) decoder.finish()
      assert.throws(() => decoder.finish(final), /differ/)
      assert.equal(output.code, 'x')
      assert.equal(output.ends, 1)
    }
  }
})

test('Python emits only closed multiline stubs and completed improvement continuations', () => {
  const { parser, declarations, improvements } = collectParser('python')
  const prefix = '# @layer primitives\n# @module primitives/a\nasync def a(\n    value: str,\n) -> str:\n    """Keep {braces}, quotes and Unicode 🚀.\nA deliberately unindented docstring line.\n    """\n    ...\n'
  for (const unit of prefix.split('')) parser.push(unit)
  assert.equal(declarations.length, 0)
  parser.push('#')
  assert.equal(declarations.length, 1, 'first top-level token closes the preceding suite')
  parser.push(' @improve skills/b.b: support more values\n#  and optional tolerances\n')
  assert.equal(improvements.length, 0)
  parser.push('\n')
  assert.equal(improvements.length, 1)
  assert.match(improvements[0].guidance, /optional tolerances/)
  parser.push('def b(value):\n    pass')
  assert.equal(declarations.length, 1)
  parser.finish()
  assert.equal(declarations.length, 2)
  const all = prefix + '# @improve skills/b.b: support more values\n#  and optional tolerances\n\ndef b(value):\n    pass'
  const full = parseDeclarativeCodeBlock('python', all)
  assert.deepEqual(declarations, full.declarations)
  assert.deepEqual(improvements, full.improvements)
})

test('Python real bodies and placeholder-looking docstring text never become declarations', () => {
  const { parser, declarations } = collectParser('python')
  parser.push('def real(x):\n    """\n    ...\n    """\n    return x\n\nresult = real(1)\n')
  parser.finish()
  assert.equal(declarations.length, 0)
})

test('TypeScript retains JSDoc/multiline types, waits through inner semicolons, and emits without a final newline', () => {
  const { parser, declarations, improvements } = collectParser('typescript')
  const prefix = '// @layer skills\n// @module skills/a\n/**\n * Support optional coordinates.\n * Keep object return fields.\n */\ndeclare async function a(\n  input: { x: number; y?: number },\n): Promise<{ ok: boolean; value: number }>'
  for (const unit of prefix.split('')) parser.push(unit)
  assert.equal(declarations.length, 0)
  parser.push(';')
  assert.equal(declarations.length, 1)
  assert.match(declarations[0].spec, /optional coordinates/)
  assert.match(declarations[0].signature, /Promise/)
  parser.push('\n// @improve skills/b.b: accept additional scenarios\n')
  assert.equal(improvements.length, 1)
  parser.push('declare function b(x: number): number\n')
  assert.equal(declarations.length, 2, 'a complete return type may close at newline')
  parser.push('// === COMPOSITION ===\nawait a({ x: 1 });\n')
  parser.finish()
  const full = parseDeclarativeCodeBlock('typescript', prefix + ';\n// @improve skills/b.b: accept additional scenarios\ndeclare function b(x: number): number\n// === COMPOSITION ===\nawait a({ x: 1 });\n')
  assert.deepEqual(declarations, full.declarations)
  assert.deepEqual(improvements, full.improvements)
})

test('dependency annotations, blank comments, inline JSDoc and closed directives preserve full-parser semantics', () => {
  for (const [language, source] of [
    ['python', '# @depends primitives/base.base\n# @improve skills/old.old: Handle additional inputs.\n#  and optional parameters\n#   @module skills/new\n# @depends primitives/base.base\n\n# ordinary comment\ndef fresh(value: int) -> int:\n    raise NotImplementedError(\n        "implementation required",\n    )\n# === COMPOSITION ===\n'],
    ['typescript', '// @depends primitives/base.base\n// @improve skills/old.old: Handle additional inputs.\n// @module skills/new\n// @depends primitives/base.base\n\n// ordinary comment\n/** Inline explanation. */ declare function fresh(value: number): number;'],
  ]) {
    const { parser, declarations, improvements } = collectParser(language)
    for (const unit of source.split('')) parser.push(unit)
    parser.finish()
    const full = parseDeclarativeCodeBlock(language, source)
    assert.equal(declarations.length, 1, language)
    assert.equal(improvements.length, 1, language)
    assert.deepEqual(declarations, full.declarations, language)
    assert.deepEqual(improvements, full.improvements, language)
    assert.deepEqual(declarations[0].dependsOn, ['primitives/base.base'])
    assert.deepEqual(improvements[0].dependsOn, ['primitives/base.base'])
  }
})

test('declaration-like text in composition strings and comments is never dispatched', () => {
  for (const [language, source] of [
    ['python', 'text = """\ndef fake(value):\n    ...\n# @improve skills/a.a: not a real directive\n"""\nprint(text)\n'],
    ['typescript', 'const text = `\ndeclare function fake(value: number): number;\n// @improve skills/a.a: not a real directive\n`;\n/*\ndeclare function hidden(): void;\n*/\nconsole.log(text);\n'],
  ]) {
    const { parser, declarations, improvements } = collectParser(language)
    for (const unit of source.split('')) parser.push(unit)
    parser.finish()
    assert.deepEqual(declarations, [], language)
    assert.deepEqual(improvements, [], language)
  }
})

for (const language of ['python', 'typescript']) test(`${language}: baseline description/code JSON streams without structured fields or full-call fallback`, () => {
  const code = language === 'python'
    ? 'async def convert(value: float) -> float:\n    """Return meters with a documented tolerance."""\n    ...\n# === COMPOSITION ===\nresult = await convert(0.25)\n'
    : '/** Return meters with a documented tolerance. */\ndeclare function convert(value: number): Promise<number>;\n// === COMPOSITION ===\nconst result = await convert(0.25);\n'
  for (const args of [{ description: 'Read a value', code }, { code, description: 'Read a value' }]) {
    const raw = JSON.stringify(args)
    for (let split = 0; split <= raw.length; split++) {
      const { decoder, output } = collectDecoder()
      decoder.push(raw.slice(0, split))
      decoder.push(raw.slice(split))
      assert.deepEqual(decoder.finish(), args)
      assert.equal(output.code, code)
      assert.equal(output.ends, 1)
      assert.deepEqual(output.declarations, [])
      assert.deepEqual(output.improvements, [])
    }
    const { decoder, output } = collectDecoder()
    for (const character of raw) decoder.push(character)
    assert.ok(output.codePieces.length > 1, 'code emits incrementally before final-call decoding')
    assert.deepEqual(decoder.finish(), args)
    const { parser, declarations, improvements } = collectParser(language)
    for (const part of output.codePieces) parser.push(part)
    parser.finish()
    const expected = parseDeclarativeCodeBlock(language, code)
    assert.deepEqual(declarations, expected.declarations)
    assert.deepEqual(improvements, expected.improvements)
    assert.equal(declarations.length, 1)
    assert.match(declarations[0].spec, /Return meters/)
  }
})
