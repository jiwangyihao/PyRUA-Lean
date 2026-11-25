"""Round-two controlled TS/Python cold/warm capability diagnostic.

Usage: python mechanism.py --authorization ... --packages ... --out ...
All launch options are those of ``round2_evolution.py run --cohort controlled``.
This is deliberately not task-efficacy evidence. Natural-policy pairs are a
separate cohort and never receive these instructions or the bootstrap helper.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys


VARIANTS = ("reg-ts", "reg-py-json")
SEEDS = {
    "reg-ts": "export function boundedSteps(steps: number): number {\n  return Math.max(1, Math.min(20, Math.trunc(steps)));\n}\n",
    "reg-py-json": "def bounded_steps(steps: int) -> int:\n    return max(1, min(20, int(steps)))\n",
}

EXAMPLES = {
    "reg-ts": '''// @improve primitives/bench_limits.boundedSteps [parameterize] -> function boundedSteps(steps: number, maximum?: number): number -- Default maximum to 20; reject non-finite inputs or non-positive maximum; truncate integers and clamp steps to [1, maximum].
// @module primitives/bench_state
/** Return the actual complete state JSON from await tools.state({}); propagate errors. */
declare async function readBenchState(): Promise<unknown>;
// @module skills/bench_camera
/** Await tools.show({camera: "agentview"}) and tools.show({camera: "wrist"}); return no value; propagate errors. */
declare async function showBenchViews(): Promise<void>;
// @module primitives/bench_gripper
/** Return await tools.set_gripper({gripper: -1.0, steps}); keep arm/base poses unchanged; propagate errors. */
declare async function openBenchGripper(steps: number): Promise<unknown>;
// === COMPOSITION ===
const steps = boundedSteps(5, 10);
console.log(await readBenchState());
console.log(await openBenchGripper(steps));
await showBenchViews();
await tools.finish({status: "stuck", summary: "Controlled capability diagnostic; no benchmark completion attempted."});
''',
    "reg-py-json": '''# @improve primitives/bench_limits.bounded_steps [parameterize] -> def bounded_steps(steps: int, maximum: int = 20) -> int: Reject non-finite inputs or non-positive maximum; truncate integers and clamp steps to [1, maximum].
# @module primitives/bench_state
async def read_bench_state() -> dict:
    """Return the actual complete state JSON from await tools.state({}); propagate errors."""
    ...
# @module skills/bench_camera
async def show_bench_views() -> None:
    """Await tools.show for agentview then wrist with named-object arguments; propagate errors."""
    ...
# @module primitives/bench_gripper
async def open_bench_gripper(steps: int) -> dict:
    """Return await tools.set_gripper({"gripper": -1.0, "steps": steps}); keep arm/base poses unchanged; propagate errors."""
    ...
# === COMPOSITION ===
steps = bounded_steps(5, 10)
print(await read_bench_state())
print(await open_bench_gripper(steps))
await show_bench_views()
await tools.finish({"status": "stuck", "summary": "Controlled capability diagnostic; no benchmark completion attempted."})
''',
}


def controlled_prompt(variant: str) -> str:
    """The exact same prompt is used for full/stream and cold/warm in a language."""
    return """This is a preregistered code-evolution capability diagnostic, NOT an attempt to complete the kitchen task. Do not claim benchmark success.
Inspect the repository through the documented code_repo_tree, code_repo_search and code_repo_read bindings. The initial pure helper is primitives/bench_limits. Reuse exact stored functions that already meet the following contracts. Only if bounded_steps/boundedSteps lacks a configurable maximum, parameterize that exact target once. Declare the other three helpers only if absent. The helpers are independent and must not import or call one another.
Use only inline declarations and @module / @improve directives in the ordinary run_code code argument, never declare/improve JSON fields. The example is the cold contract: omit directives/declarations already satisfied by the catalog in the warm episode. Functions are assembled by the documented code-evolution executor; use its documented import/reuse convention if imports are needed. Do not duplicate implementations inline.
All robot effects must be real, only via documented tools.<member>({...}) calls, including {} for no arguments. No networking, filesystem access, shell, string evaluation, or direct hardware. Only open the gripper for 5 steps, read state, show the two views; never move the arm/base. Await each async helper and propagate tool failures. Print useful results; finish stuck with an explicit non-efficacy diagnostic summary. Omit optional run_code timeoutMs, sandbox_permissions and justification fields. Do not add artificial waits or filler to create overlap. Put concise public intent in docstrings, never private reasoning.

Language-specific example (reuse rather than redeclare on warm):
""" + EXAMPLES[variant]


# A trusted source file, not --eval and not model-supplied code. The source string
# is passed to the product store as DATA; the bootstrap never executes it.
PUBLISH_SCRIPT = '''import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
const [packages, requestPath] = process.argv.slice(2);
const request = JSON.parse(await readFile(requestPath, 'utf8'));
const { LayeredCodeStore } = await import(pathToFileURL(`${packages}/dsh-code-evolution/lib/store.js`).href);
const store = new LayeredCodeStore(request.repository, request.language);
await store.init();
const result = await store.writeModule({modulePath: 'primitives/bench_limits', source: request.source,
  expectedDigest: null, operation: 'implement', actor: 'round2-experiment-bootstrap',
  reason: 'Preregistered identical pure seed, not model-generated'});
process.stdout.write(JSON.stringify({modulePath: result.record.modulePath, digest: result.record.digest}));
'''


def publish_seed(node: Path, packages: Path, root: Path, variant: str, arm: str) -> dict:
    """Called only by the authorized driver, before either cold arm is run."""
    script = root / "publish-seed.mjs"
    if not script.exists():
        with script.open("x", encoding="utf-8") as stream:
            stream.write(PUBLISH_SCRIPT)
    elif script.read_text(encoding="utf-8") != PUBLISH_SCRIPT:
        raise ValueError("Bootstrap source changed after preregistration")
    repository = root / "repositories" / f"controlled-{variant}-{arm}"
    if repository.exists():
        raise FileExistsError("Controlled repository must be new")
    request = dict(repository=str(repository), language="python" if variant == "reg-py-json" else "typescript",
                   source=SEEDS[variant])
    request_path = root / f"seed-{variant}-{arm}-request.json"
    with request_path.open("x", encoding="utf-8") as stream:
        json.dump(request, stream, allow_nan=False)
    result = subprocess.run([str(node), str(script), str(packages), str(request_path)],
                            check=True, capture_output=True, text=True, timeout=60)
    receipt = json.loads(result.stdout)
    if receipt.get("digest") != hashlib.sha256(SEEDS[variant].encode()).hexdigest():
        raise ValueError("Published seed differs from the preregistered bytes")
    with (root / f"seed-{variant}-{arm}.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    return receipt


if __name__ == "__main__":
    from round2_evolution import main
    raise SystemExit(main(["run", "--cohort", "controlled", *sys.argv[1:]]))
