"""Run a no-retry paired ablation matrix on one independently owned simulator.

Use one invocation per language and simulator bridge. Every attempt is retained;
transport or planner failures never cause an automatic replay of robot effects.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ARMS = {
    "native-ptc": ("none", "none"),
    "system1-text": ("text", "none"),
    "system1-vision": ("vision", "none"),
    "system1-admission": ("admission", "none"),
    "evolution-full": ("none", "full"),
    "evolution-streaming": ("none", "streaming"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-url", required=True)
    parser.add_argument("--bridge-token-file", type=Path, required=True)
    parser.add_argument("--gateway-ready", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--model-patch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=("reg-ts", "reg-py-json"), required=True)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--task", default="PrepareCoffee")
    parser.add_argument("--budget-s", type=float, default=300)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-executions", type=int, default=40)
    parser.add_argument("--tag", default="paired")
    args = parser.parse_args()
    if args.max_turns <= 0 or args.max_executions <= 0:
        parser.error("--max-turns and --max-executions must be positive integers")
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = dict(schema="pyrualean-harness2-matrix-v1", task=args.task, seeds=args.seeds,
                    variant=args.variant, arms=args.arms, budget_s=args.budget_s,
                    max_turns=args.max_turns, max_executions=args.max_executions,
                    no_vla=True, automatic_retries=0, attempts=[])
    manifest_path = args.out / f"matrix-{args.tag}-{args.variant}.json"
    if manifest_path.exists():
        raise FileExistsError("Use a fresh matrix tag; previous attempts must not be overwritten")
    for index, seed in enumerate(args.seeds):
        # Reverse arm order for alternate paired inputs; do not change budgets.
        for arm in args.arms if index % 2 == 0 else reversed(args.arms):
            monitor, evolution = ARMS[arm]
            episode = f"{args.tag}-{arm}-{args.variant}-s{seed}"
            out = args.out / episode
            packages = args.baseline_root if arm == "native-ptc" else args.candidate_root
            command = [sys.executable, str(Path(__file__).with_name("episode.py")),
                       "--simulator-url", args.simulator_url,
                       "--bridge-token-file", str(args.bridge_token_file),
                       "--gateway-ready", str(args.gateway_ready),
                       "--launch", str(packages / "dsh-pyrualean" / "lib" / "launch.js"),
                       "--node", str(args.node), "--patch", str(args.model_patch),
                       "--out", str(out), "--episode", episode, "--arm", arm,
                       "--variant", args.variant, "--task", args.task, "--seed", str(seed),
                       "--budget-s", str(args.budget_s), "--max-turns", str(args.max_turns),
                       "--max-executions", str(args.max_executions), "--monitor", monitor, "--evolution", evolution]
            if monitor != "none":
                command += ["--patch", str(packages / "dsh-ptc-system1" / "cordis.patch.yml")]
            if evolution != "none":
                command += ["--patch", str(packages / "dsh-code-evolution" / "cordis.patch.yml"),
                            "--code-repo", str(args.out / "repositories" / f"{arm}-{args.variant}")]
            print(json.dumps({"event": "episode_start", "episode": episode, "arm": arm}), flush=True)
            result = subprocess.run(command, check=False)
            manifest["attempts"].append(dict(episode=episode, arm=arm, seed=seed,
                                             exit_code=result.returncode, evidence=str(out)))
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            print(json.dumps({"event": "episode_end", "episode": episode,
                              "exit_code": result.returncode}), flush=True)
    return int(any(item["exit_code"] for item in manifest["attempts"]))


if __name__ == "__main__":
    raise SystemExit(main())
