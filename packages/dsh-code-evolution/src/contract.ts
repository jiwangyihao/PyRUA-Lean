import type { ImproveFunctionRequest, RepoLanguage } from './types.js'
import { inspectPythonSource, inspectTypeScriptFunctions, parseTypeScript, pythonHeaderEnd, ts, typeScriptSyntaxErrors } from './source-analysis.js'
import type { SourceFunction } from './source-analysis.js'

export interface FunctionContract {
  readonly name: string
  readonly signature?: string
  readonly isAsync?: boolean
}

export function parseFunctionSignature(language: RepoLanguage, signature: string): SourceFunction {
  const text = signature.trim()
  if (!text) throw new Error('Function signature must not be empty')
  if (language === 'python') {
    if (!/^(?:async\s+)?def\s+/.test(text)) throw new Error(`Expected Python function signature, received ${JSON.stringify(text)}`)
    const colon = pythonHeaderEnd(text)
    if (colon !== undefined && !/^(?:\.\.\.|pass)?\s*$/.test(text.slice(colon + 1).trim())) throw new Error('Python target signature must not contain an implementation')
    const header = colon === undefined ? text : text.slice(0, colon)
    const parsed = inspectPythonSource(`${header}:\n    pass\n`)
    if (parsed.functions.length !== 1) throw new Error('Signature must describe exactly one Python function')
    return parsed.functions[0]!
  }
  const clean = text.replace(/^(?:export\s+)?(?:declare\s+)?/, '').replace(/;\s*$/, '')
  const file = parseTypeScript(`declare ${clean};`)
  const errors = typeScriptSyntaxErrors(file)
  const node = file.statements[0]
  if (errors.length || file.statements.length !== 1 || !node || !ts.isFunctionDeclaration(node) || node.body || !node.name) {
    const detail = errors[0] ? ts.flattenDiagnosticMessageText(errors[0].messageText, '\n') : 'expected one function signature without an implementation'
    throw new Error(`Invalid TypeScript function signature: ${detail}`)
  }
  return inspectTypeScriptFunctions(file, false)[0]!
}

export function validateImproveContract(language: RepoLanguage, request: ImproveFunctionRequest, strict = false): void {
  if (typeof request.target !== 'string' || !request.target.trim()) throw new Error('@improve requires a target')
  if (typeof request.guidance !== 'string' || !request.guidance.trim()) throw new Error(`@improve ${request.target} requires guidance`)
  const directions = request.direction === undefined ? [] : Array.isArray(request.direction) ? request.direction : [request.direction]
  if (directions.some(direction => direction !== 'generalize' && direction !== 'parameterize') || (request.direction !== undefined && directions.length === 0)) {
    throw new Error(`@improve ${request.target}: direction must be generalize or parameterize`)
  }
  if (strict && (!directions.length || !request.targetSignature?.trim())) {
    throw new Error(`@improve ${request.target}: strictImproveContract requires direction (generalize/parameterize) and targetSignature`)
  }
  if (request.targetSignature !== undefined) {
    const signature = parseFunctionSignature(language, request.targetSignature)
    const name = request.target.split(/[/.]/).pop()
    if (signature.name !== name) throw new Error(`@improve target name mismatch: expected ${name}, targetSignature declares ${signature.name}`)
  }
}

function differences(expected: SourceFunction, actual: SourceFunction, asyncValue = actual.isAsync, compareReturn = true): string[] {
  const result: string[] = []
  if (expected.name !== actual.name) result.push(`name: expected ${expected.name}; actual ${actual.name}`)
  if (expected.isAsync !== asyncValue) result.push(`async: expected ${expected.isAsync}; actual ${asyncValue}`)
  if (expected.typeParameters !== actual.typeParameters) result.push(`type parameters: expected ${expected.typeParameters || '(none)'}; actual ${actual.typeParameters || '(none)'}`)
  if (expected.parameters.length !== actual.parameters.length) result.push(`parameter count: expected ${expected.parameters.length}; actual ${actual.parameters.length}`)
  for (let i = 0; i < Math.max(expected.parameters.length, actual.parameters.length); i++) {
    if (expected.parameters[i] !== actual.parameters[i]) result.push(`parameter[${i}]: expected ${expected.parameters[i] ?? '(missing)'}; actual ${actual.parameters[i] ?? '(missing)'}`)
  }
  if (compareReturn && expected.returnType !== actual.returnType) result.push(`return type: expected ${expected.returnType || '(unspecified)'}; actual ${actual.returnType || '(unspecified)'}`)
  return result
}

/** Reject before publication, with an explicit diff suitable for a targeted repair prompt. */
export function validateFunctionContract(language: RepoLanguage, source: string, contract: FunctionContract): void {
  const expected = contract.signature ? parseFunctionSignature(language, contract.signature) : undefined
  if (expected && expected.name !== contract.name) throw new Error(`Declared name mismatch: expected ${contract.name}; signature declares ${expected.name}`)
  if (expected && contract.isAsync !== undefined && expected.isAsync !== contract.isAsync) throw new Error(`Declared async mismatch for ${contract.name}: signature is ${expected.isAsync}; isAsync is ${contract.isAsync}`)
  const functions = language === 'python' ? inspectPythonSource(source).functions : inspectTypeScriptFunctions(parseTypeScript(source))
  const candidates = functions.filter(fn => fn.name === contract.name)
  const implementation = candidates.findLast(fn => fn.implemented)
  if (!implementation) {
    throw new Error(`Function contract mismatch for ${contract.name}\n- expected: ${contract.signature ?? contract.name}\n+ actual: ${functions.map(fn => fn.signature).join('; ') || '(no compiler-visible functions)'}\nname/export: expected implemented ${contract.name}`)
  }
  if (!expected) {
    if (contract.isAsync !== undefined && contract.isAsync !== implementation.isAsync) throw new Error(`Function contract mismatch for ${contract.name}: async expected ${contract.isAsync}; actual ${implementation.isAsync}`)
    return
  }
  // An overload's call surface is compiler-visible; its implementation still owns the async contract.
  const visible = language === 'typescript' && candidates.some(fn => !fn.implemented) ? candidates.filter(fn => !fn.implemented) : [implementation]
  const compared = visible.map(fn => ({ fn, diff: differences(expected, fn, implementation.isAsync, language !== 'typescript' || expected.returnType !== '') }))
  if (compared.some(result => result.diff.length === 0)) return
  compared.sort((a, b) => a.diff.length - b.diff.length)
  const closest = compared[0]!
  throw new Error(`Function contract mismatch for ${contract.name}\n- expected: ${expected.signature}\n+ actual: ${closest.fn.signature}\n${closest.diff.join('\n')}`)
}
