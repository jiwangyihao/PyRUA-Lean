import type { InterfaceTool } from './protocol.js'

/** Every interface-v3 prelude is exactly one line; feedback subtracts it from program line numbers. */
export const PRELUDE_LINES = 1
export const PRELUDE_REVISION = 'interface-v3-prelude-v1'

// Globals only (no declarations), so model code may shadow print/robo and REPL reruns stay valid.
const TS_PRINT = "globalThis.__pyrualeanLog??=console.log.bind(console);"
  + "globalThis.print=(...values)=>globalThis.__pyrualeanLog(values.map(value=>{if(typeof value==='string')return value;"
  + "try{return JSON.stringify(value)??String(value)}catch{return String(value)}}).join(' '));"
  + "for(const level of ['log','info','warn','error','debug'])console[level]=globalThis.print;"

// A trailing plain object is the options object: no exposed positional parameter takes one.
const TS_ROBO = "globalThis.robo=((spec)=>{const robo={};"
  + "for(const [name,kind,positional,signature] of spec){"
  + "if(kind==='property'){Object.defineProperty(robo,name,{enumerable:true,get:()=>tools[name]({})});continue}"
  + "robo[name]=(...args)=>{const last=args[args.length-1];"
  + "const options=last!==null&&typeof last==='object'&&!Array.isArray(last)"
  + "&&[Object.prototype,null].includes(Object.getPrototypeOf(last))?args.pop():{};"
  + "if(args.length>positional.length)return Promise.reject(new TypeError(`${name}(): too many positional arguments; signature: ${signature}`));"
  + "const named={};args.forEach((value,index)=>{if(value!==undefined)named[positional[index]]=value});"
  + "for(const key of Object.keys(options)){if(Object.hasOwn(named,key))return Promise.reject(new TypeError(`${name}(): multiple values for argument '${key}'; signature: ${signature}`));"
  + "if(options[key]!==undefined)named[key]=options[key]}"
  + "return tools[name](named)}}"
  + "return Object.freeze(robo)})"

export function typescriptPrelude(tools: readonly InterfaceTool[], injected: boolean): string {
  const spec = tools.map(tool => [tool.name, tool.kind, tool.positional, tool.signature])
  return injected ? `${TS_PRINT}${TS_ROBO}(${JSON.stringify(spec)});` : TS_PRINT
}

// Installed through exec so no helper frame is a "<model>" frame; only tools/print are rebound.
const PY_INSTALL = `def __pyrualean_install(g, ndarray):
    import builtins, base64, json
    def numpy_value(value):
        return type(value).__module__ == "numpy"
    def to_wire(value):
        if isinstance(value, dict):
            return {key: to_wire(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [to_wire(item) for item in value]
        if numpy_value(value) and type(value).__name__ == "ndarray":
            if ndarray and value.ndim > 0 and value.dtype.kind in "biuf":
                import numpy
                array = numpy.ascontiguousarray(value)
                return {"__ndarray__": base64.b64encode(array.tobytes()).decode("ascii"),
                        "dtype": array.dtype.str, "shape": [int(size) for size in array.shape]}
            return to_wire(value.tolist())
        if numpy_value(value) and hasattr(value, "item"):
            return value.item()
        return value
    def from_wire(value):
        if isinstance(value, dict):
            if ndarray and set(value) == {"__ndarray__", "dtype", "shape"}:
                import numpy
                return numpy.frombuffer(base64.b64decode(value["__ndarray__"]),
                                        dtype=numpy.dtype(value["dtype"])).reshape(value["shape"]).copy()
            return {key: from_wire(item) for key, item in value.items()}
        if isinstance(value, list):
            return [from_wire(item) for item in value]
        return value
    class Tools:
        __slots__ = ("_raw",)
        def __init__(self, raw):
            object.__setattr__(self, "_raw", raw)
        def __getattr__(self, name):
            call = getattr(object.__getattribute__(self, "_raw"), name)
            async def invoke(args):
                return from_wire(await call(to_wire(args)))
            invoke.__name__ = invoke.__qualname__ = name
            return invoke
        def __getitem__(self, name):
            return self.__getattr__(name)
        def __dir__(self):
            return dir(object.__getattribute__(self, "_raw"))
    g["tools"] = Tools(g["tools"])
    if not ndarray:
        def text(value):
            if isinstance(value, str):
                return value
            try:
                return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=to_wire)
            except Exception:
                return repr(value)
        def print(*values, **options):
            builtins.print(*map(text, values), **options)
        g["print"] = print
`

export function pythonPrelude(dataMode: 'json' | 'ndarray'): string {
  const source = `${PY_INSTALL}__pyrualean_install(globals(), ${dataMode === 'ndarray' ? 'True' : 'False'})\ndel __pyrualean_install\n`
  return `exec(compile(${JSON.stringify(source)}, "<pyrualean-prelude>", "exec"), globals())`
}
