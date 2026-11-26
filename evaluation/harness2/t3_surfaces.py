"""T3 interface assembly over the existing owned cells and SDK program windows.

There is no agent loop here.  The official dsh-pyrualean launcher selects its
executor from the manifest and PYRUALEAN_DSH_PTC_VARIANT.  The ndarray adapter
changes only the transport representation, not robot methods or their results.
"""
from __future__ import annotations

import base64
import dataclasses
import functools
import hashlib
import math
from pathlib import Path

from pyrualean.robot_service import canonical_json, json_value
from pyrualean.sdk_ptc_surface import SdkPtcSurface
from reproduction.harness_surface import OwnedToolSurface

from .episode import interface_tools

VARIANTS = ("native", "per-call", "reg-ts", "inj-ts", "reg-ts-persist",
            "reg-py-json", "reg-py-numpy")
ARRAY_KEYS = {"__ndarray__", "dtype", "shape"}
MAX_ARRAY_BYTES = 16 * 1024 * 1024


def encode_arrays(value):
    """The exact interface-v3 numeric ndarray envelope, recursively and losslessly."""
    import numpy as np

    if isinstance(value, np.ndarray):
        if value.ndim and value.dtype.kind in "biuf":
            array = np.ascontiguousarray(value)
            if array.nbytes > MAX_ARRAY_BYTES:
                raise ValueError("ndarray exceeds the SDK value bound")
            return {"__ndarray__": base64.b64encode(array.tobytes()).decode("ascii"),
                    "dtype": array.dtype.str, "shape": list(array.shape)}
        return encode_arrays(value.tolist())
    if isinstance(value, np.generic):
        return encode_arrays(value.item())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        result = {field.name: encode_arrays(getattr(value, field.name))
                  for field in dataclasses.fields(value)}
        for cls in reversed(type(value).__mro__):
            for name, member in vars(cls).items():
                if not name.startswith("_") and isinstance(member, property):
                    result[name] = encode_arrays(getattr(value, name))
        return result
    if isinstance(value, dict):
        return {str(key): encode_arrays(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode_arrays(item) for item in value]
    return json_value(value)


def decode_arrays(value):
    """Reject unsafe/object dtypes and inconsistent lengths before allocating."""
    if isinstance(value, dict):
        if set(value) == ARRAY_KEYS:
            import numpy as np

            shape, encoded = value["shape"], value["__ndarray__"]
            dtype = np.dtype(value["dtype"])
            if (dtype.kind not in "biuf" or dtype.hasobject or dtype.itemsize == 0
                    or not isinstance(shape, list) or not shape or len(shape) > 32
                    or any(type(size) is not int or size < 0 for size in shape)
                    or not isinstance(encoded, str)):
                raise ValueError("Invalid numeric ndarray envelope")
            size = math.prod(shape) * dtype.itemsize
            if size > MAX_ARRAY_BYTES or len(encoded) > ((MAX_ARRAY_BYTES + 2) // 3) * 4:
                raise ValueError("ndarray exceeds the SDK value bound")
            data = base64.b64decode(encoded, validate=True)
            if len(data) != size:
                raise ValueError("ndarray shape/dtype disagree with its byte length")
            return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
        return {key: decode_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_arrays(item) for item in value]
    return value


class _ArrayRobot:
    """Wire-only facade; private lifecycle/ledger attributes stay on the real robot."""

    def __init__(self, robot, methods, properties):
        self._robot = robot
        self._methods = methods
        self._properties = properties

    def __getattr__(self, name):
        member = getattr(self._robot, name)
        if name in self._properties:
            return encode_arrays(member)
        if name in self._methods:
            @functools.wraps(member)
            def call(*args, **kwargs):
                return encode_arrays(member(*decode_arrays(list(args)), **decode_arrays(kwargs)))
            return call
        return member


class EvidencePtcSurface(SdkPtcSurface):
    """Keep actual-worker admission/drain and additionally retain full tool results."""

    def _execute_tool(self, name, arguments):
        try:
            if (getattr(self, "array_mode", False) and name == "robot_call"
                    and arguments.get("method") == "display"):
                # The existing display queue deliberately accepts nested lists only.
                decoded = decode_arrays(arguments)
                args = decoded.get("args", [])
                if len(args) == 1 and hasattr(args[0], "tolist"):
                    decoded = dict(decoded, args=[args[0].tolist()])
                arguments = decoded
            result = super()._execute_tool(name, arguments)
        except (TypeError, ValueError) as error:
            # Malformed model ndarray arguments are recoverable policy errors,
            # not an invalid/identity-less transport response.
            result = self._result({"error": f"{type(error).__name__}: {error}"})
        self._record({"event": "result", "index": self.calls,
                      "tool": name, "content": result.content_blocks,
                      "structured_content": result.structured_content})
        return result

    def program_begin(self):
        result = super().program_begin()
        self._record({"event": "program_begin", "result": result})
        return result

    def program_end(self):
        result = super().program_end()
        self._record({"event": "program_end", "result": result})
        return result


class EvidenceCells(OwnedToolSurface):
    def _execute_tool(self, name, arguments):
        result = super()._execute_tool(name, arguments)
        self._record({"event": "result", "index": self.calls, "tool": name,
                      "content": result.content_blocks, "result": result.result})
        return result

    def get_tools_spec(self):
        tools = super().get_tools_spec()
        for tool in tools:
            if tool["name"] == "finish":
                tool["description"] = (
                    "End the policy with a short account of what you did. The benchmark's "
                    "final verdict, never this status or summary, determines success.")
            elif tool["name"] == "python":
                tool["description"] = (
                    "Execute a persistent Python cell with robo, np, math, time and display. "
                    "Variables/functions/imports persist. Returns pure stdout/stderr, value "
                    "and exception, and only images requested with show/display at cell end.")
        return tools


def manifest_metadata(manifest):
    return {"protocol": manifest["protocol"], "surface_manifest": manifest,
            "surface_digest": hashlib.sha256(canonical_json(manifest).encode()).hexdigest()}


def create_surface(adapter, card, backend, out, workspace, spec, stopped):
    """Return owned surface, actual robot, optional cells toolkit and ready metadata."""
    from pyrualean.arms import ArmToolkit
    from pyrualean.play import build_prompt
    from pyrualean.prompt import api_reference
    from reproduction.harness_robot_host import CancellableCells

    variant = spec["case"]["variant"]
    if variant not in VARIANTS:
        raise ValueError("Unsupported T3 interface variant")
    limits = spec["limits"]
    robo = adapter.robot_cls(backend, primitives="no-vla")
    (Path(out) / "harness-tool-calls.jsonl").touch(exist_ok=False)
    arm = None
    if variant == "native":
        arm = ArmToolkit(robo, arm="cells", workspace=workspace, max_programs=None,
                         program_timeout_s=limits["policy_seconds"], images="on-demand",
                         feedback="pure", max_turns=limits["max_executions"])
        cells = CancellableCells(arm, stopped, lambda: "timeout", workspace, cell_timeouts=True)
        surface = EvidenceCells(cells, Path(out) / "harness-tool-calls.jsonl")
        manifest = dict(protocol="pyrualean-dsh-surface-v2", mode="direct",
                        tools=surface.get_tools_spec(),
                        interface={"name": "registered", "tools": ["finish", "python"]},
                        api_reference=api_reference(adapter.robot_cls, primitives="no-vla"),
                        result_contract={"feedback": "pure", "images": "on-demand at cell end",
                                         "execution": "Persistent Python cells; finish is separate and uncounted."})
        prompt = build_prompt("cells", card, budget_s=limits["policy_seconds"], max_programs=None,
                              images="on-demand", feedback="pure", guides=False,
                              budget_mode="calls", adapter=adapter, primitives="no-vla")
    else:
        surface = EvidencePtcSurface(robo, out, "no-vla", spec["execution_id"],
                                     limits["max_executions"])
        manifest = surface.metadata["surface_manifest"]
        if variant != "per-call":
            manifest["interface"] = {
                "name": "injected" if variant == "inj-ts" else "registered",
                "data_mode": "ndarray" if variant == "reg-py-numpy" else "json",
                "tools": interface_tools(surface),
            }
        if variant == "reg-py-numpy":
            manifest["result_contract"]["arrays"] = (
                "Numeric non-scalar arrays use {__ndarray__: base64 bytes, dtype: NumPy "
                "dtype.str, shape: integer dimensions}; the SDK reconstructs numpy.ndarray. "
                "Other arrays use complete nested JSON arrays; scalars are JSON values.")
            surface.array_mode = True
            surface.robo = _ArrayRobot(robo, surface.methods - {"display"}, surface.properties)
        surface._metadata = manifest_metadata(manifest)
        prompt = ptc_prompt(adapter, card, manifest, variant)
    prompt += (f"\n\nShared policy limits: at most {limits['max_turns']} model generations and "
               f"{limits['max_executions']} non-finish executions, within "
               f"{limits['policy_seconds']} seconds. No VLA, guides, System 1, or code evolution.\n")
    return surface, robo, arm, manifest_metadata(manifest), prompt


def ptc_prompt(adapter, card, manifest, variant):
    from pyrualean.prompt import knowledge_text

    language = "Python" if variant.startswith("reg-py-") else "TypeScript"
    if variant == "per-call":
        invocation = (
            "Use await tools.mcp__pyrualean__robot_call({method, args, kwargs}) for methods "
            "and await tools.mcp__pyrualean__robot_get({property}) for properties. "
            "These return JSON envelopes with value or error and episode identity. "
            "End with await tools.mcp__pyrualean__finish({status, summary}).")
    elif variant == "inj-ts":
        invocation = (
            "Use await robo.method(positionalArguments, {keywordArguments}) and await "
            "robo.property. The injected robo object's signatures are documented by the "
            "executor. End with await robo.finish(status, summary).")
    else:
        invocation = (
            'Use await tools.method({"parameter": value}) and await tools.property({}). '
            'All arguments are named. End with await tools.finish({"status": "success", '
            '"summary": "what happened"}); failure and stuck are also permitted statuses.')
    lifetime = ("Top-level variables and functions persist in memory between programs."
                if variant == "reg-ts-persist" else
                "Every program is fresh; local variables, imports and helpers do not persist.")
    data = ("Numeric array results are numpy.ndarray and numpy arguments are transported losslessly."
            if variant == "reg-py-numpy" else
            "Results are complete JSON values: objects, arrays, scalar values and base64 bytes.")
    success = ("The environment's success flag is authoritative, never the finish status."
               if adapter.live_success else
               "This robot intentionally has no done property or live success flag. The official "
               "benchmark judges the final scene after the policy finishes. Do not wait for or "
               "invent a done property. Your finish status never determines success.")
    return "\n\n".join([
        f"# Robot control\nSolve the task with {language} programs in run_code. "
        f"{invocation} {lifetime} {data} {success} "
        "Use the documented show method for camera images, or display for computed images; "
        "images arrive at program end. Use only the documented API for actions, not networking, "
        "shell, private members or simulator internals. No VLA is available.",
        "# API reference\n" + manifest["api_reference"],
        knowledge_text(adapter.knowledge, primitives="no-vla"), card.render(),
    ])
