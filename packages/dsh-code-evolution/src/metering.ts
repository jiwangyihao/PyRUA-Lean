import ts from 'typescript'
import type { ModuleRecord } from './types.js'

/** Instrument compiler-identified function bodies (including internal calls),
 * not just export wrappers. No repository source is rewritten on disk. */
export function meteredTypeScript(mod:ModuleRecord):string {
  const tree=ts.createSourceFile(mod.modulePath+'.ts',mod.source,ts.ScriptTarget.Latest,true)
  const publicNames=new Set(mod.functions.map(fn=>fn.name))
  const aliases=new Map<string,string>()
  for (const stmt of tree.statements) if (ts.isExportDeclaration(stmt) && !stmt.moduleSpecifier && stmt.exportClause && ts.isNamedExports(stmt.exportClause)) {
    for (const exp of stmt.exportClause.elements) if (!exp.isTypeOnly) aliases.set((exp.propertyName??exp.name).text,exp.name.text)
  }
  const edits:{offset:number;text:string}[]=[]
  function instrument(name:string, body:ts.ConciseBody | undefined) {
    const exported=publicNames.has(name)?name:aliases.get(name)
    if (!body || !exported || !publicNames.has(exported)) return
    const call=`__ce_hit(${JSON.stringify(mod.modulePath+'.'+exported)})`
    if (ts.isBlock(body)) {
      let position=body.getStart(tree)+1
      for (const s of body.statements) {
        if (!ts.isExpressionStatement(s) || !ts.isStringLiteral(s.expression)) break
        position=s.end
      }
      edits.push({offset:position,text:`;${call};`})
    } else {
      edits.push({offset:body.getStart(tree),text:`(${call}, (`},{offset:body.end,text:'))'})
    }
  }
  for (const stmt of tree.statements) {
    if (ts.isFunctionDeclaration(stmt) && stmt.name) instrument(stmt.name.text,stmt.body)
    if (ts.isVariableStatement(stmt)) for (const decl of stmt.declarationList.declarations) {
      if (ts.isIdentifier(decl.name) && decl.initializer && (ts.isArrowFunction(decl.initializer)||ts.isFunctionExpression(decl.initializer))) instrument(decl.name.text,decl.initializer.body)
    }
  }
  let source=mod.source
  for (const edit of edits.sort((a,b)=>b.offset-a.offset)) source=source.slice(0,edit.offset)+edit.text+source.slice(edit.offset)
  return source
}
