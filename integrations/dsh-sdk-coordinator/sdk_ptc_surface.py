"""DSH coordinator adapter for the versioned PyRUA-Lean v2 host.

Copy this file to a fresh coordinator workspace's reproduction/sdk_ptc_surface.py.
Robot execution, snapshots, authentication and program windows live exclusively
in pyrualean.sdk_ptc_surface; this adapter only preserves coordinator prompting.
"""
from __future__ import annotations

import hashlib
import json
import re

from pyrualean.sdk_ptc_surface import BUDGET_ERROR, PROTOCOL, HostControlServer, SdkPtcSurface


def surface_metadata(mode, tools, reference, result_contract):
    manifest = dict(protocol=PROTOCOL, mode=mode, tools=tools,
                    api_reference=reference, result_contract=result_contract)
    encoded = json.dumps(manifest, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False, allow_nan=False).encode('utf-8')
    return dict(protocol=PROTOCOL, surface_manifest=manifest,
                surface_digest=hashlib.sha256(encoded).hexdigest())


def adapt_cells_prompt(prompt):
    """Change executor claims only; preserve API, knowledge, task and scoring text."""
    contract, marker, rest = prompt.partition('# API reference (the `robo` object)')
    contract, count = re.subn(
        r'`python\(code\)`.  Each call executes.*?without re-defining or re-importing them\.',
        '`run_code`.  Each call executes a fresh TypeScript program. Call the live robot\n'
        'through `await tools.mcp__pyrualean__robot_call({method, args, kwargs})` and read\n'
        'properties through `await tools.mcp__pyrualean__robot_get({property})`. End the\n'
        'episode with `await tools.mcp__pyrualean__finish({status, summary})`.\n'
        'Variables and helpers do not persist; re-define them in each program.',
        contract, count=1, flags=re.S)
    if count != 1 or not marker:
        raise ValueError('Upstream cells execution contract changed')
    contract = contract.replace(
        'stdout, stderr, the exception if any, and the value of a trailing expression.',
        'console output, the exception if any, and the JSON value returned by the program.')
    contract = contract.replace('`print(robo.state())`',
        '`console.log(await tools.mcp__pyrualean__robot_call({method: "state", args: [], kwargs: {}}))`')
    contract = re.sub(r'`robo\.(?:show|image)\(([^()]*)\)`',
        lambda match: '`await tools.mcp__pyrualean__robot_call({method: "show", args: ['
                      + match[1] + '], kwargs: {}})`', contract)
    contract = contract.replace('`display(image)`',
        '`await tools.mcp__pyrualean__robot_call({method: "display", args: [image], kwargs: {}})`')
    contract, count = re.subn(
        r'The session is sandboxed:.*?is refused\.',
        'Programs run in a sandbox: use TypeScript for pure computation, not Python\n'
        'imports or NumPy. Files may be read and written only in the scratch workspace;\n'
        'do not use shell or networking to reach the simulator. Python signatures in the\n'
        'API reference describe the robot. Results are complete JSON values: dataclasses\n'
        'are objects, arrays nested lists, bytes base64 objects, nonfinite numbers strings.',
        contract, count=1, flags=re.S)
    if count != 1:
        raise ValueError('Upstream cells sandbox contract changed')
    contract = contract.replace('`python`', '`run_code`')
    return contract + marker + rest


def create_sdk_ptc(adapter, card, backend, out, *, primitives, episode_id, max_turns, budget_s):
    from pyrualean.play import build_prompt
    robo = adapter.robot_cls(backend, primitives=primitives)
    prompt = build_prompt('cells', card, budget_s=budget_s, max_programs=None,
                          images='on-demand', feedback='pure', guides=False,
                          budget_mode='calls', adapter=adapter, primitives=primitives)
    return (SdkPtcSurface(robo, out, primitives, episode_id, max_turns),
            adapt_cells_prompt(prompt))
