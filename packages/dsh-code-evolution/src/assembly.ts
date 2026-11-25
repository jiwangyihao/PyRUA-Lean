import { posix } from 'node:path'
import { spawnSync } from 'node:child_process'
import ts from 'typescript'
import type { LayeredCodeStore } from './store.js'
import { meteredTypeScript } from './metering.js'
import { sourceTypeChecker } from './source-analysis.js'
import type { ModuleRecord, PrimitiveContract } from './types.js'

// The disk repository belongs to the host, not the PTC process. Embed only the
// selected revision and its dependency closure. Never import host file paths or
// evaluate model-authored source in the dispatcher.
export const usagePrefix = (nonce: string) => `__code_evolution_usage_${nonce}:`
const quote = JSON.stringify
const ident = /^[a-zA-Z_][a-zA-Z_0-9]*$/

const pyRefs = `import ast,json,symtable,sys,textwrap
src=sys.stdin.read(); tree=ast.parse(src)
names=set(); modules=set()
# Symbol tables distinguish unbound names inside closures from locals and imported aliases.
scope=symtable.symtable('async def __ce_scope__():\\n    pass\\n'+textwrap.indent(src,'    '),'<composition>','exec')
def collect(table):
 for symbol in table.get_symbols():
  if symbol.is_global() and symbol.is_referenced(): names.add(symbol.get_name())
 for child in table.get_children(): collect(child)
collect(scope)
for n in ast.walk(tree):
 if isinstance(n,ast.Import): modules.update(a.name.replace('.', '/') for a in n.names)
 if isinstance(n,ast.ImportFrom) and n.module:
  p=n.module.replace('.', '/'); modules.add(p); modules.update(p+'/'+a.name for a in n.names)
flush=ast.parse('print(__ce_prefix + __ce_json.dumps(__ce_counts))').body
body=ast.Try(body=tree.body or [ast.Pass()],handlers=[],orelse=[],finalbody=flush)
wrapped=ast.unparse(ast.fix_missing_locations(body)) if sys.argv[1]=='meter' else None
print(json.dumps([sorted(names),sorted(modules),wrapped]))`
function pythonReferences(source: string, meter:boolean): [string[], string[], string | null] {
  const out = spawnSync('python3', ['-I', '-B', '-c', pyRefs, meter ? 'meter' : 'plain'], {input: source, encoding: 'utf8', timeout: 5000, maxBuffer: 8 << 20})
  if (out.error || out.status !== 0) throw new Error(`Invalid Python composition: ${out.error?.message ?? out.stderr.trim()}`)
  return JSON.parse(out.stdout)
}

function resolveImport(from: string, spec: string): string {
  return posix.normalize(spec.startsWith('.') ? posix.join(posix.dirname(from), spec) : spec).replace(/\.(?:[cm]?js|ts)$/, '')
}

function tsReferences(tree: ts.SourceFile): [string[], string[]] {
  const checker = sourceTypeChecker(tree, false)
  const names = new Set<string>(), modules = new Set<string>()
  function scan(node: ts.Node): void {
    if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
      modules.add(resolveImport('composition', node.moduleSpecifier.text)); return
    }
    if (ts.isTypeNode(node)) return
    if (ts.isIdentifier(node)) {
      const parent = node.parent
      if (ts.isPropertyAccessExpression(parent) && parent.name === node) return
      const bound = ts.isShorthandPropertyAssignment(parent) && parent.name === node
        ? checker.getShorthandAssignmentValueSymbol(parent) : checker.getSymbolAtLocation(node)
      if (!bound) names.add(node.text)
    }
    ts.forEachChild(node, scan)
  }
  ts.forEachChild(tree, scan)
  return [[...names], [...modules]]
}

export function assembleExecutableCode(store: LayeredCodeStore, modules: readonly ModuleRecord[], source: string, contract: PrimitiveContract | null, nonce?: string): string {
  if (!modules.length) return source
  const tree = store.language === 'typescript' ? ts.createSourceFile('composition.ts', source, ts.ScriptTarget.Latest, true) : undefined
  const [names, paths, pythonBody] = tree ? [...tsReferences(tree), null] as const : pythonReferences(source, nonce !== undefined)
  const needed = new Set<string>()
  const byPath = new Map(modules.map(m => [m.modulePath, m]))
  function include(path: string) {
    if (needed.has(path)) return
    const mod = byPath.get(path)
    if (!mod) return
    needed.add(path)
    for (const dep of mod.imports) include(dep)
  }
  for (const path of paths) include(path)
  const aliases = new Map<string, ModuleRecord>()
  for (const name of names) {
    const matches = modules.filter(m => m.functions.some(f => f.name === name))
    if (matches.length > 1) throw new Error(`Ambiguous function ${name}; import it from its module`)
    if (matches.length === 1) { const m = matches[0]!; include(m.modulePath); aliases.set(name, m) }
  }
  const ordered = modules.filter(m => needed.has(m.modulePath))
  if (!ordered.length) return source
  const prefix = nonce === undefined ? null : usagePrefix(nonce)
  if (!tree) {
    const globals = [...new Set(['tools', ...(contract ? [contract.globalName] : [])])]
    if (!globals.every(name => ident.test(name))) throw new Error('Invalid primitive namespace')
    const parts = [
      'import sys as __ce_sys, types as __ce_types',
      // PyRUA supports fresh-process Python. The bindings can be *locals* of
      // the runtime async function, not members of globals() or builtins.
      '__ce_env = {**globals(), **locals()}',
      `__ce_bind = {k: __ce_env[k] for k in ${quote(globals)} if k in __ce_env}`,
      '__ce_modules = {}',
      'def __ce_module(path, package=False):',
      '    if path in __ce_modules: return __ce_modules[path]',
      '    obj = __ce_types.ModuleType(path)',
      '    obj.__package__ = path if package else path.rpartition(".")[0]',
      '    if package: obj.__path__ = []',
      '    __ce_modules[path] = __ce_sys.modules[path] = obj',
      '    if "." in path: setattr(__ce_module(path.rpartition(".")[0], True), path.rpartition(".")[2], obj)',
      '    return obj',
    ]
    if (prefix !== null) parts.push(
      'import ast as __ce_ast',
      'import json as __ce_json',
      `__ce_prefix = ${quote(prefix)}`,
      '__ce_counts = {}',
      'def __ce_hit(key): __ce_counts[key] = __ce_counts.get(key, 0) + 1',
      'def __ce_compile(text, filename, names):',
      '    tree = __ce_ast.parse(text, filename)',
      '    for node in tree.body:',
      '        if not isinstance(node, (__ce_ast.FunctionDef, __ce_ast.AsyncFunctionDef)) or node.name not in names: continue',
      '        call = __ce_ast.Expr(value=__ce_ast.Call(func=__ce_ast.Name(id="__ce_log",ctx=__ce_ast.Load()),args=[__ce_ast.Constant(names[node.name])],keywords=[]))',
      '        doc = __ce_ast.get_docstring(node, clean=False) is not None',
      '        node.body.insert(int(doc), __ce_ast.copy_location(call, node.body[0]))',
      '    return compile(__ce_ast.fix_missing_locations(tree), filename, "exec")',
    )
    for (const m of ordered) {
      const module = m.modulePath.replaceAll('/', '.')
      const filename=quote('<repo:'+m.modulePath+'@'+m.digest.slice(0,12)+'>')
      parts.push(`__ce_dict = __ce_module(${quote(module)}).__dict__`, '__ce_dict.update(__ce_bind)')
      if (prefix === null) parts.push(`exec(compile(${quote(m.source)}, ${filename}, "exec"), __ce_dict)`)
      else {
        const ids=Object.fromEntries(m.functions.map(fn=>[fn.name,fn.id]))
        parts.push('__ce_dict["__ce_log"] = __ce_hit', `exec(__ce_compile(${quote(m.source)}, ${filename}, ${quote(ids)}), __ce_dict)`)
      }
    }
    for (const [name,m] of aliases) parts.push(`${name} = __ce_modules[${quote(m.modulePath.replaceAll('/', '.'))}].${name}`)
    return parts.join('\n')+'\n'+(pythonBody ?? source)
  }

  // SourceFile offsets are used only to replace import declarations. Strings,
  // comments, local variables, default parameters and named aliases stay intact.
  const chunks = ['const __ce_modules = Object.create(null);']
  if (prefix !== null) chunks.push('const __ce_counts = Object.create(null); const __ce_hit = id => { __ce_counts[id] = (__ce_counts[id] ?? 0) + 1 };')
  for (const mod of ordered) {
    const compiled = ts.transpileModule(prefix === null ? mod.source : meteredTypeScript(mod), {compilerOptions:{target:ts.ScriptTarget.ES2022, module:ts.ModuleKind.CommonJS}, fileName:mod.modulePath+'.ts'}).outputText
    const mapping = Object.fromEntries(mod.imports.map(path => [path, path]))
    const tree = ts.createSourceFile('module.ts',mod.source,ts.ScriptTarget.Latest,true)
    for (const node of tree.statements) if ((ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) && node.moduleSpecifier && ts.isStringLiteral(node.moduleSpecifier)) {
      const raw=node.moduleSpecifier.text, path=resolveImport(mod.modulePath,raw)
      if (needed.has(path)) mapping[raw]=path
    }
    chunks.push(`{ const exports = __ce_modules[${quote(mod.modulePath)}] = Object.create(null);`,
      `const require = name => { const table = ${quote(mapping)}; if (!Object.hasOwn(table,name) || !Object.hasOwn(__ce_modules,table[name])) throw Error('Unresolved repository import: '+name); return __ce_modules[table[name]] };`, compiled)
    chunks.push('}')
  }
  const bindings: string[]=[]
  for (const node of [...tree.statements].reverse()) if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
    const id=resolveImport('composition',node.moduleSpecifier.text)
    if (!needed.has(id)) continue
    const ns=`__ce_modules[${quote(id)}]`, clause=node.importClause
    if (clause?.name) bindings.push(`const ${clause.name.text}=${ns}.default;`)
    if (clause?.namedBindings && ts.isNamespaceImport(clause.namedBindings)) bindings.push(`const ${clause.namedBindings.name.text}=${ns};`)
    if (clause?.namedBindings && ts.isNamedImports(clause.namedBindings)) for (const n of clause.namedBindings.elements) bindings.push(`const ${n.name.text}=${ns}[${quote((n.propertyName ?? n.name).text)}];`)
    source=source.slice(0,node.getStart(tree))+'\n'+source.slice(node.end)
  }
  for (const [name,mod] of aliases) bindings.push(`const ${name}=__ce_modules[${quote(mod.modulePath)}][${quote(name)}];`)
  const body = prefix === null ? source : `try {\n${source}\n} finally { console.log(${quote(prefix)} + JSON.stringify(__ce_counts)) }`
  return [...chunks,...bindings,body].join('\n')
}
