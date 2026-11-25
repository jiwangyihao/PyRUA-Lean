import type { Context } from '@deepseek-ai/cordis'
import type { ToolDefinition, ToolExecutor } from '@deepseek-ai/dsh-tools'

/** Structural contracts: the host has no install-time dependency on either plugin. */
interface CodeEvolution {
  ownsChild(sessionId:string):boolean
  repositoryTools():readonly ToolDefinition[]
  executionScope(scope:Context):Context
  wrapExecutor(inner:ToolExecutor,scope:Context):ToolExecutor
}
interface System1 {
  wrapExecutor(inner:ToolExecutor,host:{canExecute:()=>boolean;prewriteContext:string}):ToolExecutor
  cancelAdmission(agentId:string,reason:string):void
}
export function codeEvolutionFor(ctx:Context):CodeEvolution|undefined {return ctx.get('codeEvolution')}
export function system1For(ctx:Context):System1|undefined {return ctx.get('ptcSystem1')}
