"""Predeclared, non-efficacy Python fork/reuse experiment with real robot calls.

Both schedules start from identical canonically published seed bytes. Each gets
one cold and one unconditional warm episode in its own repository. This is not a
retry of, or a replacement for, any natural-task benchmark episode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


SEED = "def bounded_steps(steps: int) -> int:\n    return max(1, min(20, int(steps)))\n"
PROMPT = """This is a preregistered code-evolution capability diagnostic, NOT an attempt to complete the kitchen task. Do not claim benchmark success.
First actually call code_repo_tree, code_repo_search and code_repo_read through the documented tools to inspect the repository. Reuse exact existing function versions when they already meet the contracts below. The initial pure helper is primitives/bench_limits.bounded_steps.
If bounded_steps lacks a configurable maximum, request one parameterize improvement of that exact target to signature `def bounded_steps(steps: int, maximum: int = 20) -> int:`. It must clamp the integer step count to [1, maximum], with maximum validated positive. Do not change unrelated modules.
Declare missing helpers using ONLY the structured run_code declare array (name, layer, modulePath, signature, spec, isAsync). Do not also write inline placeholder stubs or duplicate declarations. Three independent modules are required:
1. async read_bench_state() -> dict, modulePath primitives/bench_state, layer primitives: return await tools.state({}).
2. async show_bench_views() -> None, modulePath skills/bench_camera, layer skills: call tools.show for agentview and wrist; return no value.
3. async open_bench_gripper(steps: int) -> dict, modulePath primitives/bench_gripper, layer primitives: call await tools.set_gripper({"gripper": -1.0, "steps": steps}) and return the result. This helper does not call bounded_steps.
There are no cross-helper dependencies. The composition imports the exact modules, computes bounded_steps(5,10), reads state, opens the gripper with that step count, requests both views, and prints useful measured results. Then end with tools.finish status stuck and the explicit summary that this diagnostic does not attempt benchmark completion. All action effects must be real. Keep arm/base poses unchanged. Omit optional timeoutMs, sandbox_permissions and justification fields from run_code. Use the same contracts in the warm episode: do not improve or declare a function again if the stored signature and implementation already meet it.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-url", required=True)
    parser.add_argument("--bridge-token-file", type=Path, required=True)
    parser.add_argument("--gateway-ready", type=Path, required=True)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--checksum-manifest", type=Path, required=True)
    parser.add_argument("--checksum-sha256", required=True)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--model-patch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True)
    manifest = dict(schema="pyrualean-harness2-mechanism-v1", cohort="non-efficacy controlled diagnostic",
                    task="PrepareCoffee", scene_seed=args.seed, variant="reg-py-json", budget_s=180,
                    max_programs=40, seed_source=SEED, seed_sha256=hashlib.sha256(SEED.encode()).hexdigest(),
                    prompt=PROMPT, prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
                    order=["full-cold", "streaming-cold", "full-warm", "streaming-warm"], automatic_retries=0)
    (args.out / "preregistered.json").write_text(json.dumps(manifest, indent=2)+"\n")
    selection = dict(schema="pyrualean-harness2-runtime-selection-v1", variants={"reg-py-json": {
        "evolution": dict(packages=str(args.packages.resolve()),
                          release_manifest_sha256=args.checksum_sha256,
                          checksum_manifest=str(args.checksum_manifest.resolve()),
                          reason="Preregistered fixed-Python mechanism comparison")}})
    (args.out / "runtime-selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    publish = """import {pathToFileURL} from 'node:url';
const [module,root,source] = process.argv.slice(1);
const {LayeredCodeStore} = await import(pathToFileURL(module).href);
const store = new LayeredCodeStore(root,'python'); await store.init();
const result = await store.writeModule({modulePath:'primitives/bench_limits',source,
expectedDigest:null,operation:'implement',actor:'experiment-bootstrap',reason:'Identical preregistered pure seed, not model-generated'});
console.log(JSON.stringify({modulePath:result.record.modulePath,digest:result.record.digest}));
"""
    for arm in ("full", "streaming"):
        repository = args.out / "repositories" / arm
        result = subprocess.run([str(args.node), "--input-type=module", "--eval", publish,
                                 str(args.packages / "dsh-code-evolution/lib/store.js"), str(repository), SEED],
                                check=True, capture_output=True, text=True)
        receipt = json.loads(result.stdout)
        if receipt["digest"] != manifest["seed_sha256"]:
            raise ValueError("Published seed bytes differ from the preregistered source")
        (args.out / f"seed-{arm}.json").write_text(json.dumps(receipt, indent=2)+"\n")
    results = []
    for phase in ("cold", "warm"):
        for arm in ("full", "streaming"):
            episode = f"mechanism-py-{arm}-{phase}-s{args.seed}"
            command = [sys.executable, str(Path(__file__).with_name("episode.py")),
                       "--simulator-url", args.simulator_url, "--bridge-token-file", str(args.bridge_token_file),
                       "--gateway-ready", str(args.gateway_ready), "--launch", str(args.packages / "dsh-pyrualean/lib/launch.js"),
                       "--node", str(args.node), "--patch", str(args.model_patch),
                       "--patch", str(args.packages / "dsh-code-evolution/cordis.patch.yml"),
                       "--out", str(args.out / episode), "--episode", episode,
                       "--arm", f"evolution-{arm}-mechanism-smoke-{phase}", "--variant", "reg-py-json",
                       "--evolution", arm, "--code-repo", str(args.out / "repositories" / arm),
                       "--task", "PrepareCoffee", "--seed", str(args.seed), "--budget-s", "180", "--extra-prompt", PROMPT]
            print(json.dumps({"event": "mechanism_start", "episode": episode}), flush=True)
            result = subprocess.run(command, check=False)
            results.append(dict(episode=episode, exit_code=result.returncode))
            (args.out / "attempts.json").write_text(json.dumps(results, indent=2)+"\n")
            print(json.dumps({"event": "mechanism_end", "episode": episode, "exit_code": result.returncode}), flush=True)
    return int(any(item["exit_code"] for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
