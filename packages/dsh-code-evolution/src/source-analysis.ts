import { execFileSync } from 'node:child_process'
import { basename, dirname, resolve } from 'node:path'
import ts from 'typescript'

export interface SourceFunction {
  readonly name: string
  readonly isAsync: boolean
  readonly signature: string
  readonly doc: string
  readonly parameters: readonly string[]
  readonly returnType: string
  readonly typeParameters: string
  readonly start: number
  readonly headerEnd: number
  readonly end: number
  readonly implemented: boolean
  readonly bodyFingerprint: string
  readonly isStub: boolean
}

export interface PythonSourceInfo {
  readonly functions: readonly SourceFunction[]
  readonly imports: readonly { module: string; level: number; names: readonly string[] }[]
  readonly commentLines: readonly number[]
}

// Parsing is performed by the language's AST parser, never by importing/executing the source.
const PYTHON_INSPECT = String.raw`
import ast, io, json, sys, tokenize
source = sys.stdin.read()
tree = ast.parse(source)
lines = source.splitlines(keepends=True)
def offset(line, col):
    prefix = ''.join(lines[:line - 1]) + lines[line - 1].encode('utf-8')[:col].decode('utf-8')
    return len(prefix.encode('utf-16-le')) // 2
def dump(node):
    return ast.dump(node, include_attributes=False) if node is not None else ''
def argument(arg, default=None, prefix=''):
    return prefix + arg.arg + ':' + dump(arg.annotation) + ('=' + dump(default) if default is not None else '')
functions = []
for node in tree.body:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        continue
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    parameters = []
    for i, (arg, default) in enumerate(zip(positional, defaults)):
        parameters.append(argument(arg, default))
        if args.posonlyargs and i + 1 == len(args.posonlyargs):
            parameters.append('/')
    if args.vararg:
        parameters.append(argument(args.vararg, prefix='*'))
    elif args.kwonlyargs:
        parameters.append('*')
    parameters.extend(argument(arg, default) for arg, default in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg:
        parameters.append(argument(args.kwarg, prefix='**'))
    is_async = isinstance(node, ast.AsyncFunctionDef)
    signature = ('async ' if is_async else '') + 'def ' + node.name + '(' + ast.unparse(args) + ')'
    if node.returns is not None:
        signature += ' -> ' + ast.unparse(node.returns)
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    placeholder = body[0] if len(body) == 1 else None
    is_stub = isinstance(placeholder, ast.Pass) or (isinstance(placeholder, ast.Expr) and isinstance(placeholder.value, ast.Constant) and placeholder.value.value is Ellipsis)
    if isinstance(placeholder, ast.Raise):
        error = placeholder.exc.func if isinstance(placeholder.exc, ast.Call) else placeholder.exc
        is_stub = isinstance(error, ast.Name) and error.id == 'NotImplementedError'
    functions.append(dict(name=node.name, isAsync=is_async, signature=signature,
        doc=ast.get_docstring(node) or '', parameters=parameters, returnType=dump(node.returns),
        typeParameters=json.dumps([dump(t) for t in getattr(node, 'type_params', [])]),
        start=offset(node.lineno, node.col_offset), headerEnd=offset(node.body[0].lineno, node.body[0].col_offset),
        end=offset(node.end_lineno, node.end_col_offset), implemented=True, isStub=is_stub,
        bodyFingerprint='\n'.join(dump(stmt) for stmt in body)))
imports = []
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        imports.extend(dict(module=item.name, level=0, names=[]) for item in node.names)
    elif isinstance(node, ast.ImportFrom):
        imports.append(dict(module=node.module or '', level=node.level, names=[item.name for item in node.names]))
comments = [token.start[0] for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type == tokenize.COMMENT]
print(json.dumps(dict(functions=functions, imports=imports, commentLines=comments)))
`

export function inspectPythonSource(source: string): PythonSourceInfo {
  try {
    return JSON.parse(execFileSync('python3', ['-c', PYTHON_INSPECT], {
      input: source, encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'], timeout: 10_000,
      maxBuffer: Math.max(1024 * 1024, Buffer.byteLength(source) * 16),
    })) as PythonSourceInfo
  } catch (error) {
    const detail = (error as { stderr?: string }).stderr?.trim() || String(error)
    throw new Error(`Python source cannot be parsed: ${detail}`)
  }
}

export function parseTypeScript(source: string): ts.SourceFile {
  return ts.createSourceFile('module.ts', source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS)
}

export function typeScriptSyntaxErrors(file: ts.SourceFile): readonly ts.Diagnostic[] {
  return (file as ts.SourceFile & { parseDiagnostics: readonly ts.Diagnostic[] }).parseDiagnostics
}

/** Canonical tokens retain literals and punctuation, not formatting or comments. */
export function canonicalTypeScript(text: string): string {
  const scanner = ts.createScanner(ts.ScriptTarget.Latest, true, ts.LanguageVariant.Standard, text)
  const tokens: string[] = []
  for (let token = scanner.scan(); token !== ts.SyntaxKind.EndOfFileToken; token = scanner.scan()) {
    const value = token === ts.SyntaxKind.StringLiteral || token === ts.SyntaxKind.NumericLiteral
      ? scanner.getTokenValue() : scanner.getTokenText()
    tokens.push(`${token}:${JSON.stringify(value)}`)
  }
  return tokens.join(' ')
}

const signaturePrinter = ts.createPrinter({ removeComments: true })

function optionalParameterType(type: ts.TypeNode): ts.TypeNode {
  if (ts.isParenthesizedTypeNode(type)) return optionalParameterType(type.type)
  if (!ts.isUnionTypeNode(type)) return type
  const members = type.types.flatMap(member => {
    const normalized = optionalParameterType(member)
    return ts.isUnionTypeNode(normalized) ? [...normalized.types] : [normalized]
  })
  const defined = members.filter(member => member.kind !== ts.SyntaxKind.UndefinedKeyword)
  if (!defined.length) return members[0]!
  if (defined.length === type.types.length && defined.every((member, index) => member === type.types[index])) return type
  return defined.length === 1 ? defined[0]! : ts.factory.createUnionTypeNode(defined)
}

function canonicalParameter(parameter: ts.ParameterDeclaration, file: ts.SourceFile): string {
  if (!parameter.questionToken || !parameter.type) return canonicalTypeScript(parameter.getText(file))
  // Optional parameters already admit undefined; the checker may explicitly add it
  // when instantiating callable aliases. Keep required unions and the '?' distinct.
  const type = optionalParameterType(parameter.type)
  if (type === parameter.type) return canonicalTypeScript(parameter.getText(file))
  const normalized = ts.factory.updateParameterDeclaration(parameter, parameter.modifiers, parameter.dotDotDotToken, parameter.name, parameter.questionToken, type, parameter.initializer)
  return canonicalTypeScript(signaturePrinter.printNode(ts.EmitHint.Unspecified, normalized, file))
}

function describeTypeScriptFunction(
  node: ts.FunctionDeclaration | ts.FunctionExpression | ts.ArrowFunction,
  name: string,
  file: ts.SourceFile,
  checker?: ts.TypeChecker,
): SourceFunction {
  const isAsync = node.modifiers?.some(mod => mod.kind === ts.SyntaxKind.AsyncKeyword) ?? false
  const typeParameters = node.typeParameters?.map(part => part.getText(file)).join(', ') ?? ''
  const parameters = node.parameters.map(parameter => parameter.getText(file))
  let returnType = node.type?.getText(file) ?? ''
  if (!node.type && node.body && checker) {
    const call = checker.getSignatureFromDeclaration(node)
    if (!call) throw new Error(`Cannot infer public return type for ${name}`)
    returnType = checker.typeToString(checker.getReturnTypeOfSignature(call), node, ts.TypeFormatFlags.NoTruncation)
  }
  const signature = `${isAsync ? 'async ' : ''}function ${name}${typeParameters ? `<${typeParameters}>` : ''}(${parameters.join(', ')})${returnType ? `: ${returnType}` : ''}`
  const docs = ts.getJSDocCommentsAndTags(node).map(doc => 'comment' in doc && typeof doc.comment === 'string' ? doc.comment : '').filter(Boolean)
  return {
    name, isAsync, signature, doc: docs.join('\n'), parameters: node.parameters.map(parameter => canonicalParameter(parameter, file)),
    returnType: canonicalTypeScript(returnType), typeParameters: canonicalTypeScript(typeParameters),
    start: node.getStart(file), headerEnd: node.body?.getStart(file) ?? node.end,
    end: node.end, implemented: !!node.body, isStub: !node.body,
    bodyFingerprint: node.body ? canonicalTypeScript(node.body.getText(file)) : '',
  }
}

/** Resolve local callable aliases/interfaces with the real compiler, without loading repo imports. */
export function sourceTypeChecker(file: ts.SourceFile, standardLibrary = true): ts.TypeChecker {
  const options: ts.CompilerOptions = { target: ts.ScriptTarget.Latest, module: ts.ModuleKind.ESNext, strict: true, noResolve: true, noLib: !standardLibrary, types: [] }
  const host = ts.createCompilerHost(options, true)
  const sourcePath = resolve(file.fileName)
  const libraryDir = dirname(ts.getDefaultLibFilePath(options))
  const isLibrary = (path: string): boolean => dirname(resolve(path)) === libraryDir && basename(path).startsWith('lib.') && path.endsWith('.d.ts')
  const readSource = host.getSourceFile.bind(host)
  host.getSourceFile = (path, version, onError, fresh) => resolve(path) === sourcePath ? file : isLibrary(path) ? readSource(path, version, onError, fresh) : undefined
  host.readFile = path => resolve(path) === sourcePath ? file.text : isLibrary(path) ? ts.sys.readFile(path) : undefined
  host.fileExists = path => resolve(path) === sourcePath || (isLibrary(path) && ts.sys.fileExists(path))
  host.resolveModuleNames = names => names.map(() => undefined)
  host.writeFile = () => { throw new Error('Read-only source analysis cannot emit files') }
  return ts.createProgram([file.fileName], options, host).getTypeChecker()
}

function variableCallSurfaces(checker: ts.TypeChecker, declaration: ts.VariableDeclaration, implementation: SourceFunction): SourceFunction[] {
  return checker.getTypeAtLocation(declaration.name).getCallSignatures().map(signature => {
    const callable = checker.signatureToString(signature, declaration, ts.TypeFormatFlags.NoTruncation, ts.SignatureKind.Call)
    const file = parseTypeScript(`declare ${implementation.isAsync ? 'async ' : ''}function ${implementation.name}${callable};`)
    const node = file.statements[0]
    if (!node || !ts.isFunctionDeclaration(node) || typeScriptSyntaxErrors(file).length) throw new Error(`Cannot represent public call signature for ${implementation.name}`)
    return {
      ...describeTypeScriptFunction(node, implementation.name, file), doc: implementation.doc,
      start: implementation.start, headerEnd: implementation.headerEnd, end: implementation.end,
    }
  })
}

/** Include named exported functions, overloads, and exported callable variable declarations. */
export function inspectTypeScriptFunctions(file: ts.SourceFile, exportedOnly = true): SourceFunction[] {
  const exports = new Map<string, string[]>()
  for (const statement of file.statements) {
    if (!ts.isExportDeclaration(statement) || statement.isTypeOnly || statement.moduleSpecifier || !statement.exportClause || !ts.isNamedExports(statement.exportClause)) continue
    for (const item of statement.exportClause.elements) {
      if (item.isTypeOnly || item.name.text === 'default') continue
      const local = item.propertyName?.text ?? item.name.text
      exports.set(local, [...exports.get(local) ?? [], item.name.text])
    }
  }
  const functions: SourceFunction[] = []
  let checker: ts.TypeChecker | undefined
  for (const statement of file.statements) {
    const modifiers = ts.canHaveModifiers(statement) ? ts.getModifiers(statement) : undefined
    const directlyExported = modifiers?.some(mod => mod.kind === ts.SyntaxKind.ExportKeyword) && !modifiers.some(mod => mod.kind === ts.SyntaxKind.DefaultKeyword)
    const namesFor = (name: string): readonly string[] => exportedOnly
      ? [...(directlyExported ? [name] : []), ...exports.get(name) ?? []] : [name]
    if (ts.isFunctionDeclaration(statement) && statement.name) {
      for (const name of new Set(namesFor(statement.name.text))) {
        functions.push(describeTypeScriptFunction(statement, name, file, !statement.type && statement.body ? checker ??= sourceTypeChecker(file) : undefined))
      }
    } else if (ts.isVariableStatement(statement)) {
      for (const declaration of statement.declarationList.declarations) {
        if (!ts.isIdentifier(declaration.name) || !declaration.initializer) continue
        if (!ts.isArrowFunction(declaration.initializer) && !ts.isFunctionExpression(declaration.initializer)) continue
        for (const name of new Set(namesFor(declaration.name.text))) {
          const implementation = describeTypeScriptFunction(declaration.initializer, name, file, !declaration.initializer.type ? checker ??= sourceTypeChecker(file) : undefined)
          if (declaration.type) {
            const signatures = variableCallSurfaces(checker ??= sourceTypeChecker(file), declaration, implementation)
            if (!signatures.length) continue
            functions.push(...signatures)
          }
          functions.push(implementation)
        }
      }
    }
  }
  return functions
}

/** Locate a Python signature's terminating colon outside annotations/default expressions. */
export function pythonHeaderEnd(source: string): number | undefined {
  let depth = 0
  let quote = ''
  let escaped = false
  let comment = false
  for (let i = 0; i < source.length; i++) {
    const ch = source[i]!
    if (comment) { if (ch === '\n') comment = false; continue }
    if (quote) {
      if (escaped) { escaped = false; continue }
      if (ch === '\\') { escaped = true; continue }
      if (source.startsWith(quote, i)) { i += quote.length - 1; quote = '' }
      continue
    }
    if (ch === '#') { comment = true; continue }
    if (ch === '"' || ch === "'") {
      quote = source.startsWith(ch.repeat(3), i) ? ch.repeat(3) : ch
      i += quote.length - 1
    } else if ('([{'.includes(ch)) depth++
    else if (')]}'.includes(ch)) { if (--depth < 0) return undefined }
    else if (ch === ':' && depth === 0) return i
  }
  return undefined
}

export { ts }
