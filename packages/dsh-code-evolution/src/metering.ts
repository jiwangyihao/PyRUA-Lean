import ts from 'typescript'
import type { ModuleRecord } from './types.js'

export const MAX_METER_FUNCTIONS = 1_000
export const MAX_METER_ID_LENGTH = 256
export const MAX_METER_RECORD_CHARS = 512 * 1024
const METER_ID = /^[A-Za-z_][A-Za-z0-9_]{0,63}(?:\/[A-Za-z_][A-Za-z0-9_]{0,63})+\.[A-Za-z_$][A-Za-z0-9_$]*$/

export interface RuntimeUsage {
  /** Observed body entries, independent of the enclosing program's outcome. */
  readonly counts: Readonly<Record<string, number>>
  /** Null means completion was not measured, not zero successful completions. */
  readonly completedCounts: Readonly<Record<string, number>> | null
  readonly coverage: 'complete' | 'partial' | 'unknown'
}

/** One bounded snapshot; malformed, missing or duplicate records are unknown.
 * Never expose instrumentation records or parser errors as application output. */
export function parseRuntimeUsage(entries: readonly string[], prefix: string): { logs: string[]; usage: RuntimeUsage } {
  const logs: string[] = []
  const unknown: RuntimeUsage = { counts: {}, completedCounts: null, coverage: 'unknown' }
  let payload: string | undefined, records = 0
  for (const entry of entries) {
    if (entry.startsWith(prefix)) { records++; payload = entry.slice(prefix.length) }
    else logs.push(entry)
  }
  if (records !== 1 || !payload || payload.length > MAX_METER_RECORD_CHARS) return { logs, usage: unknown }
  try {
    const value: unknown = JSON.parse(payload)
    if (!value || typeof value !== 'object' || Array.isArray(value)) return { logs, usage: unknown }
    const record = value as Record<string, unknown>
    if (record.version !== 2 || !['complete', 'partial'].includes(String(record.coverage)) || !record.counts || typeof record.counts !== 'object' || Array.isArray(record.counts)) return { logs, usage: unknown }
    const pairs = Object.entries(record.counts)
    if (pairs.length > MAX_METER_FUNCTIONS) return { logs, usage: unknown }
    const counts: Record<string, number> = Object.create(null), completedCounts: Record<string, number> = Object.create(null)
    for (const [id, pair] of pairs) {
      if (id.length > MAX_METER_ID_LENGTH || !METER_ID.test(id) || !Array.isArray(pair) || pair.length !== 2 || !pair.every(n => Number.isSafeInteger(n) && n >= 0) || pair[1] > pair[0]) return { logs, usage: unknown }
      counts[id] = pair[0]; completedCounts[id] = pair[1]
    }
    return { logs, usage: { counts, completedCounts, coverage: record.coverage as 'complete' | 'partial' } }
  } catch { return { logs, usage: unknown } }
}

/** Instrument actual bodies, including recursion and private export aliases.
 * Replacing return with a labelled break lets the engine finish every original
 * finally before observing the result. No wrapper scope, promise callback or
 * return-site success counter changes the original catch/finally semantics. */
export function meteredTypeScript(mod: ModuleRecord): { source: string; functionIds: string[]; helpers: { enter: string; complete: string; leave: string } } {
  const tree = ts.createSourceFile(mod.modulePath + '.ts', mod.source, ts.ScriptTarget.Latest, true)
  const publicNames = new Map(mod.functions.map(fn => [fn.name, fn.id]))
  const aliases = new Map<string, string>()
  for (const stmt of tree.statements) if (ts.isExportDeclaration(stmt) && !stmt.moduleSpecifier && stmt.exportClause && ts.isNamedExports(stmt.exportClause)) {
    for (const exp of stmt.exportClause.elements) if (!exp.isTypeOnly) aliases.set((exp.propertyName ?? exp.name).text, exp.name.text)
  }
  const edits: { start: number; end: number; text: string }[] = [], functionIds: string[] = []
  const identifiers = new Set<string>()
  function collect(node: ts.Node): void {
    if (ts.isIdentifier(node)) identifiers.add(node.text)
    ts.forEachChild(node, collect)
  }
  collect(tree)
  function fresh(base: string): string {
    let name = base
    while (identifiers.has(name)) name += '_'
    identifiers.add(name)
    return name
  }
  const helpers = { enter: fresh('__ce_body_enter'), complete: fresh('__ce_body_complete'), leave: fresh('__ce_body_leave') }
  function instrument(name: string, fn: ts.FunctionDeclaration | ts.FunctionExpression | ts.ArrowFunction): void {
    const id = publicNames.get(name) ?? publicNames.get(aliases.get(name) ?? '')
    const body = fn.body
    if (!body || !id) return
    functionIds.push(id)
    const key = JSON.stringify(id), result = fresh('__ce_result'), exit = fresh('__ce_return')
    const isAsync = fn.modifiers?.some(modifier => modifier.kind === ts.SyntaxKind.AsyncKeyword)
    const enter = `;${helpers.enter}(${key}); try { let ${result}; ${exit}: {`
    // Await only outside the author's catch/finally, including async-generator
    // terminal values. Rejected returned thenables must not count as completed.
    const leave = `} ${isAsync ? `${result} = await ${result};` : ''} ${helpers.complete}(${key}); return ${result}; } finally { ${helpers.leave}(${key}); }`
    if (ts.isBlock(body)) {
      let start = body.getStart(tree) + 1
      for (const statement of body.statements) {
        if (!ts.isExpressionStatement(statement) || !ts.isStringLiteral(statement.expression)) break
        start = statement.end
      }
      edits.push({ start, end: start, text: enter })
      const end = body.end - 1
      edits.push({ start: end, end, text: `;${result} = void 0; ${leave}` })
      function returns(node: ts.Node): void {
        if (ts.isFunctionLike(node)) return
        if (ts.isReturnStatement(node)) {
          edits.push({ start: node.getStart(tree), end: node.end, text: `{ ${result} = ${node.expression ? `(${node.expression.getText(tree)})` : 'void 0'}; break ${exit}; }` })
          return
        }
        ts.forEachChild(node, returns)
      }
      ts.forEachChild(body, returns)
    } else {
      edits.push({ start: body.getStart(tree), end: body.getStart(tree), text: `{ ${enter} ${result} = (` })
      edits.push({ start: body.end, end: body.end, text: `); ${leave} }` })
    }
  }
  for (const stmt of tree.statements) {
    if (ts.isFunctionDeclaration(stmt) && stmt.name) instrument(stmt.name.text, stmt)
    if (ts.isVariableStatement(stmt)) for (const decl of stmt.declarationList.declarations) {
      if (ts.isIdentifier(decl.name) && decl.initializer && (ts.isArrowFunction(decl.initializer) || ts.isFunctionExpression(decl.initializer))) instrument(decl.name.text, decl.initializer)
    }
  }
  let source = mod.source
  for (const edit of edits.reverse().sort((a, b) => b.start - a.start || b.end - a.end)) source = source.slice(0, edit.start) + edit.text + source.slice(edit.end)
  return { source, functionIds, helpers }
}

/** PTC function-body programs implicitly adopt a returned promise. Emit the
 * snapshot after that adoption, not from a finally that runs before it. */
export function meteredTypeScriptProgram(source: string): string {
  const tree = ts.createSourceFile('composition.ts', source, ts.ScriptTarget.Latest, true)
  let result = '__ce_program_result', exit = '__ce_program_return'
  while (source.includes(result)) result += '_'
  while (source.includes(exit)) exit += '_'
  const edits: { start: number; end: number; text: string }[] = []
  function visit(node: ts.Node): void {
    if (ts.isFunctionLike(node)) return
    if (ts.isReturnStatement(node)) {
      edits.push({ start: node.getStart(tree), end: node.end, text: `{ ${result} = ${node.expression ? `(${node.expression.getText(tree)})` : 'void 0'}; break ${exit}; }` })
      return
    }
    ts.forEachChild(node, visit)
  }
  ts.forEachChild(tree, visit)
  for (const edit of edits.reverse()) source = source.slice(0, edit.start) + edit.text + source.slice(edit.end)
  return `let ${result}; try { ${exit}: {\n${source}\n;${result} = void 0; } return await ${result}; } finally { __ce_flush(); }`
}

export function typeScriptMeteringRuntime(prefix: string): string {
  return `const __ce_counts = Object.create(null); let __ce_partial = false, __ce_registered = 0;
const __ce_register = ids => {
  for (const id of ids) {
    if (Object.hasOwn(__ce_counts, id)) continue;
    if (id.length > ${MAX_METER_ID_LENGTH} || !${METER_ID}.test(id) || __ce_registered >= ${MAX_METER_FUNCTIONS}) { __ce_partial = true; continue; }
    __ce_counts[id] = [0, 0, 0]; __ce_registered++;
  }
};
const __ce_enter = id => { const n = __ce_counts[id]; if (n) { if (n[0] < Number.MAX_SAFE_INTEGER) n[0]++; else __ce_partial = true; n[2]++; } };
const __ce_complete = id => { const n = __ce_counts[id]; if (n) { if (n[1] < Number.MAX_SAFE_INTEGER) n[1]++; else __ce_partial = true; } };
const __ce_leave = id => { const n = __ce_counts[id]; if (n) n[2]--; };
const __ce_flush = () => {
  const counts = Object.create(null); let partial = __ce_partial;
  for (const [id, n] of Object.entries(__ce_counts)) { counts[id] = n.slice(0, 2); if (n[2]) partial = true; }
  console.log(${JSON.stringify(prefix)} + JSON.stringify({version: 2, coverage: partial ? 'partial' : 'complete', counts}));
};`
}

/** A context manager sees the final return/exception after every original
 * finally, including GeneratorExit and cancellation, without moving locals or
 * rewriting Python return/yield/await expressions. */
export function pythonMeteringRuntime(prefix: string): readonly string[] {
  return [
    'import ast as __ce_ast, json as __ce_json, re as __ce_re',
    `_ce_id_pattern = __ce_re.compile(${JSON.stringify(METER_ID.source)})`,
    '_ce_counts = {}',
    '_ce_partial = [False]',
    'def _ce_register(key):',
    '    if key in _ce_counts: return',
    `    if len(key) > ${MAX_METER_ID_LENGTH} or not _ce_id_pattern.fullmatch(key) or len(_ce_counts) >= ${MAX_METER_FUNCTIONS}:`,
    '        _ce_partial[0] = True',
    '        return',
    '    _ce_counts[key] = [0, 0, 0]',
    'class _ce_meter:',
    '    __slots__ = ("counts",)',
    '    def __init__(self, key): self.counts = _ce_counts.get(key)',
    '    def __enter__(self):',
    '        if self.counts is not None:',
    '            if self.counts[0] < 9007199254740991: self.counts[0] += 1',
    '            else: _ce_partial[0] = True',
    '            self.counts[2] += 1',
    '    def __exit__(self, kind, value, traceback):',
    '        if self.counts is not None:',
    '            self.counts[2] -= 1',
    '            if kind is None:',
    '                if self.counts[1] < 9007199254740991: self.counts[1] += 1',
    '                else: _ce_partial[0] = True',
    'def __ce_flush():',
    '    partial = _ce_partial[0] or any(n[2] for n in _ce_counts.values())',
    `    print(${JSON.stringify(prefix)} + __ce_json.dumps({"version": 2, "coverage": "partial" if partial else "complete", "counts": {key: n[:2] for key, n in _ce_counts.items()}}, separators=(",", ":")))`,
    'def __ce_compile(text, filename, names, namespace):',
    '    tree = __ce_ast.parse(text, filename)',
    '    identifiers = set()',
    '    for item in __ce_ast.walk(tree):',
    '        if isinstance(item, __ce_ast.Name): identifiers.add(item.id)',
    '        elif isinstance(item, __ce_ast.arg): identifiers.add(item.arg)',
    '        elif isinstance(item, (__ce_ast.FunctionDef, __ce_ast.AsyncFunctionDef, __ce_ast.ClassDef)): identifiers.add(item.name)',
    '        elif isinstance(item, __ce_ast.alias): identifiers.add(item.asname or item.name)',
    '        elif isinstance(item, (__ce_ast.Global, __ce_ast.Nonlocal)): identifiers.update(item.names)',
    '    meter = "_ce_body_meter"',
    '    while meter in identifiers: meter += "_"',
    '    namespace[meter] = _ce_meter',
    '    instrumented = set()',
    '    for node in tree.body:',
    '        if not isinstance(node, (__ce_ast.FunctionDef, __ce_ast.AsyncFunctionDef)) or node.name not in names: continue',
    '        instrumented.add(node.name)',
    '        _ce_register(names[node.name])',
    '        doc = int(__ce_ast.get_docstring(node, clean=False) is not None)',
    '        scope = __ce_ast.Call(func=__ce_ast.Name(id=meter, ctx=__ce_ast.Load()), args=[__ce_ast.Constant(names[node.name])], keywords=[])',
    '        body = __ce_ast.With(items=[__ce_ast.withitem(context_expr=scope, optional_vars=None)], body=node.body[doc:], type_comment=None)',
    '        node.body = node.body[:doc] + [__ce_ast.copy_location(body, node.body[doc] if len(node.body) > doc else node.body[0])]',
    '        if not body.body: body.body = [__ce_ast.Pass()]',
    '    if instrumented != names.keys(): _ce_partial[0] = True',
    '    return compile(__ce_ast.fix_missing_locations(tree), filename, "exec")',
  ]
}
