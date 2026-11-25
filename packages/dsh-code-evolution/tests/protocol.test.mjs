import assert from 'node:assert/strict'
import { test } from 'node:test'
import { declarationBoundary, parseDeclarativeCodeBlock, parseImproveDirective } from '../lib/parser.js'
import { parseFunctionSignature, validateFunctionContract, validateImproveContract } from '../lib/contract.js'
import { indexModule, validateModuleSyntax } from '../lib/indexer.js'

const layers = ['primitives', 'skills', 'workflows']

test('legacy improve stays permissive while strict inline and structured contracts are validated', () => {
  const legacy = '# @improve skills/pick.grasp: support diverse objects\n#   without breaking current callers\nprint(1)'
  assert.match(parseDeclarativeCodeBlock('python', legacy).improvements[0].guidance, /diverse.*current callers/)
  assert.throws(() => parseDeclarativeCodeBlock('python', legacy, {}, { strictImproveContract: true }), /strictImproveContract/)
  assert.throws(() => parseDeclarativeCodeBlock('python', '', { improve: [{ target: 'skills/pick.grasp', guidance: 'generalize' }] }, { strictImproveContract: true }), /targetSignature/)
  assert.throws(() => validateImproveContract('python', { target: 'skills/pick.grasp', guidance: 'faster', direction: 'optimize' }), /generalize or parameterize/)
  assert.throws(() => validateImproveContract('python', { target: 'skills/pick.grasp', guidance: 'generalize', direction: [] }), /direction/)
  assert.throws(() => parseImproveDirective('python', '# @improve skills/pick.grasp [generalize] -> def other(x): ...', true), /target name mismatch/)
})

test('strong improve syntax preserves language signatures and continuation guidance', () => {
  const python = parseDeclarativeCodeBlock('python', [
    '# @depends primitives/pose.normalize',
    '# @improve skills/pick.grasp [generalize|parameterize] -> async def grasp(obj: str, offsets: dict[str, float] = {"z": 0.05}) -> bool: handle diverse objects',
    '#   while preserving backwards compatibility',
    '# === COMPOSITION ===',
    'result = await grasp("cup")',
  ].join('\n'), {}, { strictImproveContract: true })
  assert.deepEqual(python.improvements[0].direction, ['generalize', 'parameterize'])
  assert.deepEqual(python.improvements[0].dependsOn, ['primitives/pose.normalize'])
  assert.match(python.improvements[0].targetSignature, /^async def grasp.*dict\[str, float\].*bool$/)
  assert.match(python.improvements[0].guidance, /diverse objects while preserving/)
  const typescript = parseImproveDirective('typescript', '// @improve skills/pick.grasp [parameterize] -> async function grasp(obj: string, options?: { offset: number; filter: (x: number) => boolean }): Promise<boolean>: support configurable offsets', true)
  assert.match(typescript.targetSignature, /Promise<boolean>$/)
  assert.equal(typescript.guidance, 'support configurable offsets')
  assert.throws(() => parseFunctionSignature('python', 'def grasp(x): print("not a signature")'), /must not contain an implementation/)
})

test('multiline Python AST stubs support inline bodies, unicode, nested defaults, and actual docs', () => {
  const source = [
    '# @layer skills',
    '# @module skills/grasp',
    '# @depends primitives/pose.normalize, primitives/gripper.close',
    'async def grasp(',
    '    obj: str,',
    '    offsets: dict[str, float] = {"z": 0.05},',
    '    *, mode: str = "λ",',
    ') -> bool:',
    '    """General grasp.',
    'A doc line need not carry indentation.',
    '    """',
    '    raise NotImplementedError(',
    '        "implement this",',
    '    )',
    'def inline(x): ...',
    'def local(x):',
    '    # @improve skills/bogus.fake: this is not a protocol request',
    '    return x + 1',
    'text = """',
    '# @improve skills/bogus.fake: this is a string',
    'def also_fake(x): ...',
    '"""',
    'await grasp("cup")',
  ].join('\n')
  const parsed = parseDeclarativeCodeBlock('python', source)
  assert.deepEqual(parsed.declarations.map(fn => fn.name), ['grasp', 'inline'])
  assert.deepEqual(parsed.declarations[0].dependsOn, ['primitives/pose.normalize', 'primitives/gripper.close'])
  assert.equal(parsed.declarations[0].modulePath, 'skills/grasp')
  assert.match(parsed.declarations[0].spec, /doc line need not/)
  assert.equal(parsed.improvements.length, 0)
  assert.match(parsed.compositionCode, /def local/)
  assert.match(parsed.compositionCode, /def also_fake/)
  assert.doesNotMatch(parsed.compositionCode, /async def grasp/)
})

test('TypeScript compiler declarations handle generics, object return types, docs, and explicit dependencies', () => {
  const parsed = parseDeclarativeCodeBlock('typescript', [
    '// @layer skills',
    '// @depends primitives/map.project',
    '/** Preserve user-provided types. */',
    'declare function mapValue<T extends { x: number }>(',
    '  value: T,',
    '  mapper: (value: T) => { x: number; y?: number },',
    '): { original: T; mapped: { x: number; y?: number } };',
    '/** Inline documentation. */ declare async function ready(): Promise<boolean>;',
    'const text = "declare function fake(): void;";',
    'const result = mapValue({ x: 1 }, x => x);',
  ].join('\n'))
  assert.deepEqual(parsed.declarations.map(fn => fn.name), ['mapValue', 'ready'])
  assert.match(parsed.declarations[0].signature, /mapped: \{ x: number; y\?: number \}/)
  assert.deepEqual(parsed.declarations[0].dependsOn, ['primitives/map.project'])
  assert.match(parsed.declarations[0].spec, /user-provided/)
  assert.match(parsed.declarations[1].spec, /Inline documentation/)
  assert.match(parsed.compositionCode, /const result/)
  assert.doesNotMatch(parsed.compositionCode, /Inline documentation/)
})

test('shared declaration boundaries reject incomplete signatures and stop before composition', () => {
  assert.equal(declarationBoundary('typescript', 'declare function f(value: { x: number;'), undefined)
  assert.equal(declarationBoundary('typescript', 'declare function f(value: number):'), undefined)
  assert.equal(declarationBoundary('typescript', 'declare function f(value: number): number'), undefined)
  const ts = 'declare function f(value: { x: number; y: number }): { result: number };\nconst result = f({x:1,y:2});'
  const boundary = declarationBoundary('typescript', ts)
  assert.equal(ts[boundary.signatureEnd], ';')
  assert.equal(ts.slice(boundary.end).trimStart().startsWith('const result'), true)
  assert.ok(declarationBoundary('typescript', 'declare function f(value: number): number\n'))
  assert.equal(declarationBoundary('python', 'def f(value):\n    """incomplete'), undefined)
  assert.ok(declarationBoundary('python', 'def f(value):\n    raise NotImplementedError(\n        "pending"\n    )\n'))
})

test('Python contracts compare every callable component and normalize formatting, comments, and quotes', () => {
  const contract = { name: 'transform', signature: 'async def transform(x: int, /, y: str = "a", *args: float, flag: bool = True, **kwargs: int) -> str', isAsync: true }
  const good = "async def transform(\n x:int, /, y:str='a', *args:float, flag:bool=True, **kwargs:int\n)->str:\n return y\n"
  assert.doesNotThrow(() => validateFunctionContract('python', good, contract))
  assert.throws(() => validateFunctionContract('python', good.replace('async def', 'def'), contract), /async: expected true; actual false/)
  assert.throws(() => validateFunctionContract('python', good.replace('flag:bool=True', 'flag:bool=False'), contract), /- expected:.*\n\+ actual:.*\nparameter\[/)
  assert.throws(() => validateFunctionContract('python', good.replace('transform', 'renamed'), contract), /name\/export: expected implemented transform/)
  assert.throws(() => validateFunctionContract('python', good.replace(')->str:', ')->int:'), contract), /return type: expected/)
  assert.throws(() => validateFunctionContract('python', good.replace('x:int, /,', 'x:int,'), contract), /parameter/)
})

test('TypeScript compiler-visible functions include aliases, arrows, overloads and nested type signatures', () => {
  const source = [
    'const map = async <T extends { x: number }>(value: T, options: { mode?: "fast" | "safe" } = {}): Promise<T> => value;',
    'export { map as transform };',
  ].join('\n')
  const contract = { name: 'transform', signature: 'async function transform<T extends { x: number }>(value: T, options: { mode?: "fast" | "safe" } = {}): Promise<T>', isAsync: true }
  assert.doesNotThrow(() => validateFunctionContract('typescript', source, contract))
  assert.throws(() => validateFunctionContract('typescript', source.replace('mode?', 'mode'), contract), /parameter\[1\]/)
  assert.throws(() => validateFunctionContract('typescript', source.replace('async <', '<'), contract), /async: expected true; actual false/)
  assert.throws(() => validateFunctionContract('typescript', source.replace('export { map as transform };', ''), contract), /no compiler-visible functions/)
  const overloads = 'export function f(x: string): string;\nexport function f(x: number): number;\nexport function f(x: string | number): string | number { return x; }'
  assert.doesNotThrow(() => validateFunctionContract('typescript', overloads, { name: 'f', signature: 'function f(x: number): number' }))
  assert.throws(() => validateFunctionContract('typescript', 'export declare function f(x: number): number;', { name: 'f', signature: 'function f(x: number): number' }), /expected implemented f/)
})

test('compiler indexing handles true imports and signatures rather than string lookalikes', () => {
  const py = indexModule('python', 'skills', 'skills/nested/pick', [
    'from ...primitives.pose import normalize as norm',
    'async def pick(',
    '    obj: str, settings: dict[str, str] = {"key": "value"},',
    ') -> dict[str, str]:',
    '    from primitives.gripper import close',
    '    return settings',
    'text = """',
    'from workflows.evil import bad',
    'def fake(x): ...',
    '"""',
  ].join('\n'), layers)
  assert.deepEqual(py.imports, ['primitives/gripper', 'primitives/pose'])
  assert.deepEqual(py.functions.map(fn => fn.name), ['pick'])
  assert.match(py.functions[0].signature, /dict\[str, str\]/)
  const ts = indexModule('typescript', 'skills', 'skills/nested/pick', [
    'import { normalize } from "../../primitives/pose.js";',
    'export const pick = async (obj: { name: string }): Promise<{ ok: boolean }> => ({ ok: true });',
    'const text = "import {bad} from \'../../workflows/bad.js\'";',
    'export function local(): void { require("../../primitives/gripper.js"); }',
  ].join('\n'), layers)
  assert.deepEqual(ts.imports, ['primitives/gripper', 'primitives/pose'])
  assert.deepEqual(ts.functions.map(fn => fn.name), ['pick', 'local'])
  assert.match(ts.functions[0].signature, /Promise<\{ ok: boolean \}>/)
  assert.throws(() => validateModuleSyntax('typescript', 'export function broken(x: { y: number) {', 'broken.ts'), /TypeScript syntax error/)
})

test('inline TypeScript declarations retain composition after the last semicolon', () => {
  const parsed = parseDeclarativeCodeBlock('typescript', 'declare function first(): void; declare function second(): void; first(); second();')
  assert.deepEqual(parsed.declarations.map(fn => fn.name), ['first', 'second'])
  assert.equal(parsed.compositionCode, 'first(); second();')
})

test('package import alternatives are explicit and relative from-imports are resolved precisely', () => {
  const indexed = indexModule('python', 'skills', 'skills/nested/pick', 'from . import sibling\nfrom primitives.geometry import project, normalize\n\ndef pick(x):\n    return project(x)\n', layers)
  assert.deepEqual(indexed.imports, ['primitives/geometry', 'skills/nested/sibling'])
  assert.deepEqual(indexed.importAlternatives, [{ modulePath: 'primitives/geometry', alternatives: ['primitives/geometry/project', 'primitives/geometry/normalize'] }])
})

test('contracts validate the last runtime definition instead of an overwritten matching declaration', () => {
  const source = 'def f(x):\n    return x\n\ndef f(x, y):\n    return x + y\n'
  assert.throws(() => validateFunctionContract('python', source, { name: 'f', signature: 'def f(x)' }), /parameter count: expected 1; actual 2/)
  const indexed = indexModule('python', 'skills', 'skills/f', source, layers)
  assert.equal(indexed.functions.length, 1)
  assert.equal(indexed.functions[0].signature, 'def f(x, y)')
})

test('request order preserves inline interleaving and structured overrides keep their original position', () => {
  const parsed = parseDeclarativeCodeBlock('python', [
    '# @module skills/shared',
    'def first(x): ...',
    '# @improve skills/shared.first: generalize accepted values',
    '# @module skills/shared',
    'def second(x): ...',
    '# @improve skills/shared.second: parameterize thresholds',
    'print(first(1), second(2))',
  ].join('\n'), {
    declare: [
      { name: 'first', modulePath: 'skills/shared', signature: 'def first(x)', spec: 'Structured override' },
      { name: 'third', modulePath: 'skills/shared', signature: 'def third(x)', spec: 'New explicit declaration' },
    ],
    improve: [
      { target: 'skills/shared.first', guidance: 'generalize accepted values', direction: 'generalize' },
      { target: 'skills/shared.third', guidance: 'generalize inputs' },
    ],
  })
  assert.deepEqual(parsed.requestOrder, [
    { kind: 'declare', index: 0 },
    { kind: 'improve', index: 0 },
    { kind: 'declare', index: 1 },
    { kind: 'improve', index: 1 },
    { kind: 'declare', index: 2 },
    { kind: 'improve', index: 2 },
  ])
  assert.equal(parsed.declarations[0].spec, 'Structured override')
  assert.equal(parsed.improvements[0].direction, 'generalize')
})

test('default-only and type-only exports do not satisfy named runtime function contracts', () => {
  const contract = { name: 'f', signature: 'function f(x: number): number' }
  for (const source of [
    'export default function f(x: number): number { return x; }',
    'function f(x: number): number { return x; } export type { f };',
    'function f(x: number): number { return x; } export { type f };',
    'function f(x: number): number { return x; } export { f as default };',
  ]) {
    assert.equal(indexModule('typescript', 'skills', 'skills/f', source, layers).functions.length, 0)
    assert.throws(() => validateFunctionContract('typescript', source, contract), /name\/export: expected implemented f/)
  }
  const aliases = 'function local(x: number): number { return x; } export { local as f, type local as TypeOnly, local as default };'
  assert.deepEqual(indexModule('typescript', 'skills', 'skills/f', aliases, layers).functions.map(fn => fn.name), ['f'])
  assert.doesNotThrow(() => validateFunctionContract('typescript', aliases, contract))
  const both = 'export default function f(x: number): number { return x; } export { f };'
  assert.doesNotThrow(() => validateFunctionContract('typescript', both, contract))
})

test('annotated exported callable variables expose their public declared call signatures', () => {
  const source = 'export const f: (x: number, y: number) => number = (x: number): number => x;'
  assert.doesNotThrow(() => validateFunctionContract('typescript', source, { name: 'f', signature: 'function f(x: number, y: number): number' }))
  assert.throws(() => validateFunctionContract('typescript', source, { name: 'f', signature: 'function f(x: number): number' }), /parameter count: expected 1; actual 2/)
  assert.equal(indexModule('typescript', 'skills', 'skills/f', source, layers).functions[0].signature, 'function f(x: number, y: number): number')

  const aliases = 'type PublicCall<T> = (x: T, y?: T) => Promise<T>; const local: PublicCall<number> = async (x: number): Promise<number> => x; export { local as f };'
  assert.doesNotThrow(() => validateFunctionContract('typescript', aliases, { name: 'f', signature: 'async function f(x: number, y?: number): Promise<number>', isAsync: true }))
  assert.throws(() => validateFunctionContract('typescript', aliases, { name: 'f', signature: 'function f(x: number, y?: number): Promise<number>', isAsync: false }), /async: expected false; actual true/)

  const overloads = 'interface PublicCall { (x: number, y: number): number; (x: string): string; } export const f: PublicCall = (x: any): any => x;'
  assert.doesNotThrow(() => validateFunctionContract('typescript', overloads, { name: 'f', signature: 'function f(x: number, y: number): number' }))
  assert.doesNotThrow(() => validateFunctionContract('typescript', overloads, { name: 'f', signature: 'function f(x: string): string' }))
  assert.throws(() => validateFunctionContract('typescript', overloads, { name: 'f', signature: 'function f(x: number): number' }), /Function contract mismatch/)
})

test('optional parameter AST normalization ignores only redundant undefined unions', () => {
  const contract = { name: 'f', signature: 'function f(value?: number): number' }
  assert.doesNotThrow(() => validateFunctionContract('typescript', 'export function f(value?: number | undefined): number { return value ?? 0; }', contract))
  assert.doesNotThrow(() => validateFunctionContract('typescript', 'export function f(value?: (undefined | number)): number { return value ?? 0; }', contract))
  assert.throws(() => validateFunctionContract('typescript', 'export function f(value: number | undefined): number { return value ?? 0; }', contract), /parameter\[0\]/)
  assert.throws(() => validateFunctionContract('typescript', 'export function f(value: number | undefined): number { return value ?? 0; }', { name: 'f', signature: 'function f(value: number): number' }), /parameter\[0\]/)
})

test('unannotated implementations use compiler-inferred public return types', () => {
  for (const source of [
    'export function f(x: number) { return x; }',
    'export const f = (x: number) => x;',
  ]) {
    assert.doesNotThrow(() => validateFunctionContract('typescript', source, { name: 'f', signature: 'function f(x: number): number' }))
    assert.doesNotThrow(() => validateFunctionContract('typescript', source, { name: 'f', signature: 'function f(x: number)' }))
    assert.equal(indexModule('typescript', 'skills', 'skills/f', source, layers).functions[0].signature, 'function f(x: number): number')
  }
  assert.doesNotThrow(() => validateFunctionContract('typescript', 'export const f = async (x: number) => x;', { name: 'f', signature: 'async function f(x: number): Promise<number>' }))
  assert.throws(() => validateFunctionContract('typescript', 'export function f(x: number) { return String(x); }', { name: 'f', signature: 'function f(x: number): number' }), /return type: expected.*number.*actual.*string/)
})
