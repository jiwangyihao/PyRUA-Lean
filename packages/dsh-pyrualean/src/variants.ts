import type { Context } from '@deepseek-ai/cordis'
import { NodePtcRuntime } from '@deepseek-ai/dsh-ptc-runtime-node'
import type { Config as NodeConfig } from '@deepseek-ai/dsh-ptc-runtime-node'
import { PythonPtcRuntime } from '@deepseek-ai/dsh-experimental-ptc-runtime-python'
import type { PtcRuntime, PtcRunSpec, PtcRunResult } from '@deepseek-ai/dsh-ptc-runtime'
import { existsSync, readFileSync, realpathSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'
import { execFileSync } from 'node:child_process'
import { PRELUDE_LINES, PRELUDE_REVISION } from './prelude.js'
import { LEGACY_FEEDBACK } from './protocol.js'
import type { FeedbackStyle } from './protocol.js'

export const LEGACY_PTC_VARIANTS = ['per-call', 'persist', 'adapter', 'python-stdlib', 'python-libs'] as const
/** Interface v3: natively registered robo tools or an injected robo object; JSON or ndarray data. */
export const INTERFACE_VARIANTS = Object.freeze({
  'reg-ts': { interface: 'registered', language: 'typescript', execution_mode: 'per-call', data_mode: 'json' },
  'inj-ts': { interface: 'injected', language: 'typescript', execution_mode: 'per-call', data_mode: 'json' },
  'reg-ts-persist': { interface: 'registered', language: 'typescript', execution_mode: 'persistent-in-memory', data_mode: 'json' },
  'reg-py-json': { interface: 'registered', language: 'python', execution_mode: 'python-fresh-process', data_mode: 'json' },
  'reg-py-numpy': { interface: 'registered', language: 'python', execution_mode: 'python-fresh-process', data_mode: 'ndarray' },
} as const)
export type InterfaceVariant = keyof typeof INTERFACE_VARIANTS
export type PtcVariant = typeof LEGACY_PTC_VARIANTS[number] | InterfaceVariant
export const PTC_VARIANTS: readonly PtcVariant[] = [...LEGACY_PTC_VARIANTS, ...Object.keys(INTERFACE_VARIANTS) as InterfaceVariant[]]
/** Direct (cells) mode with natively registered python/finish instead of MCP-namespaced tools. */
export type SdkVariant = PtcVariant | 'native'
export const ADAPTER_REVISION = 'robot-adapter-v2'
export const PYTHON_LIMITS = Object.freeze({
  maxWallMs: 600000, cpuSeconds: 3600, addressSpaceMb: 16384,
  maxLogBytes: 16777216, maxValueBytes: 16777216, graceMs: 3000,
})
export const PYTHON_PACKAGES = Object.freeze({ numpy: '1.26.4', PIL: '12.3.0', cv2: '4.11.0', scipy: '1.15.3', skimage: '0.25.2' })
const PYTHON_DISTRIBUTIONS = Object.freeze({ numpy: '1.26.4', pillow: '12.3.0', 'opencv-python': '4.11.0.86', scipy: '1.15.3', 'scikit-image': '0.25.2' })

export function isInterfaceVariant(variant: SdkVariant | null): variant is InterfaceVariant {
  return variant !== null && Object.hasOwn(INTERFACE_VARIANTS, variant)
}

export function sdkVariant(mode: string, env = process.env): SdkVariant | null {
  const selected = env.PYRUALEAN_DSH_PTC_VARIANT
  if (mode !== 'ptc') {
    if (selected === undefined) return null
    if (selected !== 'native') throw new Error(`Direct mode supports only the native SDK variant, not ${selected}`)
    return 'native'
  }
  if (selected === undefined) return 'per-call'
  if (!(PTC_VARIANTS as readonly string[]).includes(selected)) throw new Error(`Unknown PTC variant: ${selected}`)
  return selected as PtcVariant
}

export function feedbackStyle(variant: SdkVariant | null): FeedbackStyle {
  if (variant === 'adapter') return { compact: true, stripAdvisory: true }
  if (!isInterfaceVariant(variant)) return LEGACY_FEEDBACK
  return { compact: true, stripAdvisory: true, normalize: { language: INTERFACE_VARIANTS[variant].language, preludeLines: PRELUDE_LINES } }
}

/** Resolve from installed plugin ancestry, never an operator/model input or cwd. */
export function deploymentRoot(moduleUrl = import.meta.url): string {
  const source = realpathSync(fileURLToPath(moduleUrl))
  for (let directory = dirname(source); ; directory = dirname(directory)) {
    const manifest = join(directory, 'manifest.json')
    if (existsSync(manifest)) {
      const value = JSON.parse(readFileSync(manifest, 'utf8'))
      if (value.schema === 'native-atomic-deployment-v1'
        && value.files?.some((row: { path: string; type: string }) => row.path === relative(directory, source) && row.type === 'file')) return directory
    }
    if (dirname(directory) === directory) throw new Error('PTC Python requires a manifested deployment root')
  }
}

/** python-stdlib uses the stdlib interpreter; python-libs and interface-v3 Python variants use B's library set. */
export function pythonExecutable(variant: PtcVariant, root = deploymentRoot()): string {
  const python = variant === 'python-stdlib' || variant === 'python-libs'
    || isInterfaceVariant(variant) && INTERFACE_VARIANTS[variant].language === 'python'
  if (!python) throw new Error('Not a Python PTC variant')
  return join(root, 'python', variant === 'python-stdlib' ? 'stdlib' : 'libs', 'bin', 'python3')
}

// tools is the executor's original guarded namespace: no alternate dispatch or error wrapping.
export const ADAPTER_PRELUDE = `
const robot = Object.freeze({
  async call(method, args = [], kwargs = {}) {
    if (typeof method !== 'string' || !method.trim() || !Array.isArray(args)
      || kwargs === null || typeof kwargs !== 'object'
      || (Object.getPrototypeOf(kwargs) !== Object.prototype && Object.getPrototypeOf(kwargs) !== null)) {
      throw new TypeError("robot.call(method, args?: unknown[], kwargs?: object) — put method arguments inside args, e.g. robot.call('move_delta', [[dx, dy, dz], -1])");
    }
    return (await tools.mcp__pyrualean__robot_call({method, args, kwargs})).structuredContent.value;
  },
  async get(property) {
    if (typeof property !== 'string' || !property.trim()) {
      throw new TypeError("robot.get(property) — property must be a non-empty string");
    }
    return (await tools.mcp__pyrualean__robot_get({property})).structuredContent.value;
  },
  async finish(status, summary) {
    if (typeof status !== 'string' || typeof summary !== 'string') {
      throw new TypeError("robot.finish(status, summary) — status and summary must be strings");
    }
    const {episode, ...acknowledgement} = (await tools.mcp__pyrualean__finish({status, summary})).structuredContent;
    return acknowledgement;
  }
});
const __pyrualeanLog = console.log.bind(console);
const print = (...values) => __pyrualeanLog(values.map(value => typeof value === 'string' ? value : (JSON.stringify(value) ?? String(value))).join(' '));
for (const level of ['log', 'info', 'warn', 'error', 'debug']) console[level] = print;
`

export class AdapterPtcRuntime extends NodePtcRuntime {
  constructor(ctx: Context, config: NodeConfig) { super(ctx, { ...config, executionMode: 'per-call', scriptPersistence: false }) }
  override get executionInstructions(): string {
    return super.executionInstructions + ' A trusted prelude provides robot.call(method, args = [], kwargs = {}), robot.get(property), robot.finish(status, summary), and print(...values). Robot call/get return structuredContent.value; finish returns its acknowledgement without episode metadata. print and console.log/info/warn/error/debug print strings raw and other values as compact JSON.'
  }
  override run(spec: PtcRunSpec): Promise<PtcRunResult> {
    return super.run({ ...spec, program: ADAPTER_PRELUDE + '\n' + spec.program })
  }
}

/** One trusted line prepended to every program; installed once from the frozen ready manifest. */
class PreludeSlot {
  private text: string | undefined
  install(text: string): void {
    if (this.text !== undefined) throw new Error('PTC prelude is already installed')
    if (!text || text.includes('\n')) throw new Error('PTC prelude must be exactly one line')
    this.text = text
  }
  wrap(program: string): string {
    if (this.text === undefined) throw new Error('PTC prelude was not installed before the first program')
    return `${this.text}\n${program}`
  }
}

export class InterfaceNodePtcRuntime extends NodePtcRuntime {
  readonly variant: InterfaceVariant
  readonly prelude = new PreludeSlot()
  constructor(ctx: Context, config: NodeConfig) {
    const variant = sdkVariant(process.env.PYRUALEAN_DSH_MODE ?? '')
    if (!isInterfaceVariant(variant) || INTERFACE_VARIANTS[variant].language !== 'typescript') {
      throw new Error('Interface Node runtime selected outside a TypeScript interface variant')
    }
    const executionMode = INTERFACE_VARIANTS[variant].execution_mode
    super(ctx, { ...config, executionMode, ...executionMode === 'per-call' ? { scriptPersistence: false } : {} })
    this.variant = variant
  }
  override run(spec: PtcRunSpec): Promise<PtcRunResult> {
    return super.run({ ...spec, program: this.prelude.wrap(spec.program) })
  }
}

export class DeployedPythonPtcRuntime extends PythonPtcRuntime {
  readonly deployedPythonBin: string
  readonly variant: 'python-stdlib' | 'python-libs' | 'reg-py-json' | 'reg-py-numpy'
  /** Interface-v3 Python variants only; legacy Python variants run programs unchanged. */
  readonly prelude: PreludeSlot | null
  constructor(ctx: Context) {
    const variant = sdkVariant(process.env.PYRUALEAN_DSH_MODE ?? '')
    if (variant !== 'python-stdlib' && variant !== 'python-libs' && variant !== 'reg-py-json' && variant !== 'reg-py-numpy') {
      throw new Error('Python runtime selected outside a Python variant')
    }
    const bin = pythonExecutable(variant)
    super(ctx, Object.freeze({ ...PYTHON_LIMITS, pythonBin: bin }))
    this.variant = variant
    this.deployedPythonBin = bin
    this.prelude = isInterfaceVariant(variant) ? new PreludeSlot() : null
    const probe = JSON.parse(execFileSync(bin, ['-I', '-c', 'import sys, platform, importlib.metadata as m, json; print(json.dumps({"version":platform.python_version(),"implementation":platform.python_implementation(),"prefix":sys.prefix,"base_prefix":sys.base_prefix,"packages":{d.metadata["Name"].lower():d.version for d in m.distributions()}}))'], { encoding: 'utf8', timeout: 30000, env: {} }))
    const provenance = JSON.parse(readFileSync(join(deploymentRoot(), 'python', 'provenance.json'), 'utf8'))
    const libs = variant !== 'python-stdlib'
    const expected = libs ? provenance.libs.distributions : {}
    if (probe.version !== '3.10.21' || probe.implementation !== 'CPython'
      || realpathSync(probe.prefix) !== dirname(dirname(bin)) || realpathSync(probe.base_prefix) !== join(deploymentRoot(), 'python', 'base')
      || JSON.stringify(Object.entries(probe.packages).sort()) !== JSON.stringify(Object.entries(expected).sort())
      || libs && Object.entries(PYTHON_DISTRIBUTIONS).some(([name, version]) => probe.packages[name] !== version)) {
      throw new Error('Python interpreter or package inventory disagrees with the frozen variant')
    }
  }
  override run(spec: PtcRunSpec): Promise<PtcRunResult> {
    return super.run(this.prelude ? { ...spec, program: this.prelude.wrap(spec.program) } : spec)
  }
}

type PythonReport = { bin: string; version: '3.10.21'; packages: Record<string, string> } | null
export type PtcRuntimeReport = {
  schema: 'pyrualean-ptc-runtime-v1'
  variant: PtcVariant
  package: string
  package_version: '0.2.2-rc.1'
  language: 'typescript' | 'python'
  execution_mode: 'per-call' | 'persistent-in-memory' | 'python-fresh-process'
  retains_state: boolean
  adapter_revision: string | null
  python: PythonReport
} | {
  schema: 'pyrualean-ptc-runtime-v2'
  variant: InterfaceVariant
  package: string
  package_version: '0.2.2-rc.1'
  language: 'typescript' | 'python'
  execution_mode: 'per-call' | 'persistent-in-memory' | 'python-fresh-process'
  retains_state: boolean
  interface: 'registered' | 'injected'
  data_mode: 'json' | 'ndarray'
  prelude_revision: typeof PRELUDE_REVISION
  python: PythonReport
} | {
  schema: 'pyrualean-direct-interface-v1'
  variant: 'native'
  interface: 'registered'
  tools: ['finish', 'python']
}

export const DIRECT_INTERFACE_REPORT = Object.freeze({
  schema: 'pyrualean-direct-interface-v1', variant: 'native', interface: 'registered', tools: ['finish', 'python'],
} as const)

export function verifyPtcRuntime(runtime: PtcRuntime, variant: PtcVariant): PtcRuntimeReport {
  const spec = isInterfaceVariant(variant) ? INTERFACE_VARIANTS[variant] : undefined
  const python = variant === 'python-stdlib' || variant === 'python-libs' || spec?.language === 'python'
  const persistent = variant === 'persist' || spec?.execution_mode === 'persistent-in-memory'
  if (python) {
    if (!(runtime instanceof DeployedPythonPtcRuntime) || runtime.retainsState || runtime.language !== 'python'
      || runtime.variant !== variant || runtime.deployedPythonBin !== pythonExecutable(variant)
      || (runtime.prelude !== null) !== (spec !== undefined)) throw new Error('PyRUA-Lean requires the selected deployed Python PTC')
  } else if (!(runtime instanceof NodePtcRuntime) || runtime.retainsState !== persistent || runtime.language !== 'typescript'
    || runtime.programFormat !== (persistent ? 'repl' : 'function-body')
    || (runtime instanceof AdapterPtcRuntime) !== (variant === 'adapter')
    || (runtime instanceof InterfaceNodePtcRuntime) !== (spec !== undefined)
    || runtime instanceof InterfaceNodePtcRuntime && runtime.variant !== variant) {
    throw new Error('PyRUA-Lean requires the selected official Node PTC variant')
  }
  const name = python ? '@deepseek-ai/dsh-experimental-ptc-runtime-python' : '@deepseek-ai/dsh-ptc-runtime-node'
  const metadata = createRequire(import.meta.url)(`${name}/package.json`)
  if (metadata.version !== '0.2.2-rc.1') throw new Error('PTC runtime package version changed')
  const common = {
    package: name, package_version: metadata.version, language: python ? 'python' : 'typescript',
    execution_mode: python ? 'python-fresh-process' : persistent ? 'persistent-in-memory' : 'per-call',
    retains_state: runtime.retainsState,
  } as const
  if (spec !== undefined) {
    return {
      schema: 'pyrualean-ptc-runtime-v2', variant: variant as InterfaceVariant, ...common,
      interface: spec.interface, data_mode: spec.data_mode, prelude_revision: PRELUDE_REVISION,
      python: python ? { bin: pythonExecutable(variant), version: '3.10.21', packages: { ...PYTHON_PACKAGES } } : null,
    }
  }
  return {
    schema: 'pyrualean-ptc-runtime-v1', variant, ...common,
    adapter_revision: variant === 'adapter' ? ADAPTER_REVISION : null,
    python: python ? { bin: pythonExecutable(variant), version: '3.10.21', packages: variant === 'python-libs' ? { ...PYTHON_PACKAGES } : {} } : null,
  }
}
