#!/usr/bin/env python3
"""Deterministic T3 pilot/held-out manifests from preserved source catalog bytes."""
from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import re

MODELS = ["gpt-6-astra", "gpt-6.2-astra"]
VARIANTS = ["native", "per-call", "reg-ts", "inj-ts", "reg-ts-persist", "reg-py-json", "reg-py-numpy"]
DIMENSIONS = {"generalization": "Generalization", "memory": "Memory", "precision": "Precision",
              "long-horizon": "Long-Horizon", "open": "Open"}
COUNTS = {"Generalization": 12, "Memory": 6, "Precision": 8, "Long-Horizon": 8, "Open": 8}
REPEATS = [1, 2]


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def ranked(values, salt, purpose):
    return sorted(values, key=lambda value: digest([salt, purpose, value]))


def source_document(catalog, name):
    record = catalog["files"][name]
    raw = record["text"].encode()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Source catalog content/hash mismatch: " + name)
    return record["text"]


def dojo_roster(catalog):
    tree = ast.parse(source_document(catalog, "dojo_tasks"))
    matches = [node.value for node in tree.body
               if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
               and node.target.id == "DIMENSION_TASKS"]
    if len(matches) != 1:
        raise ValueError("Missing unambiguous RoboDojo source task roster")
    raw = ast.literal_eval(matches[0])
    roster = {DIMENSIONS[key]: list(value) for key, value in raw.items()}
    if {key: len(value) for key, value in roster.items()} != COUNTS:
        raise ValueError("RoboDojo canonical task dimensions changed")
    if len({task for values in roster.values() for task in values}) != 42:
        raise ValueError("Duplicate canonical RoboDojo task")
    return roster


def instance(benchmark, task, seed, *, canonical_task=None, suite=None, evaluation_seed=None,
             layout_id=None, dimension=None, appearance=None, **extra):
    identity = {"benchmark": benchmark, "task": task, "seed": seed, "suite": suite,
                "evaluation_seed": evaluation_seed, "layout_id": layout_id, "appearance": appearance}
    return dict(identity, instance_id="inst-" + digest(identity)[:24], canonical_task=canonical_task or task,
                dimension=dimension, **extra)


def dojo_instance(catalog, task, canonical, dimension, appearance, evaluation_seed, salt, purpose, n):
    inventory = catalog["dojo_layouts"][str(evaluation_seed)]
    pattern = re.compile(re.escape(task) + r"_\d+\.json\Z")
    names = sorted((name for name in inventory["files"] if pattern.fullmatch(name)),
                   key=lambda name: int(Path(name).stem.rsplit("_", 1)[-1]))
    official = 25 if dimension == "Generalization" else 50
    if len(names) < official:
        raise ValueError(f"Insufficient official layouts for {task}: {len(names)}")
    # SeedManager uses numeric filename order and then assigns index IDs.
    ids = ranked(list(range(official)), salt, [purpose, task, evaluation_seed])[:n]
    return [instance("robodojo_xpl_rgb", task, layout_id, canonical_task=canonical, suite="arx_x5",
                     evaluation_seed=evaluation_seed, layout_id=layout_id, dimension=dimension,
                     appearance=appearance, layout_path=str(Path(inventory["path"]) / names[layout_id]))
            for layout_id in ids]


def selection_plan(catalog, salt="20261126-t3-v1"):
    roster = dojo_roster(catalog)
    pilots, confirmations = {}, {}
    selected_gen = set(ranked(roster["Generalization"], salt, "pilot-generalization-tasks")[:8])
    dojo_pilot, dojo_confirm = [], []
    pilot_roster = {}
    for dimension, tasks in roster.items():
        pilot_roster[dimension] = [task for task in tasks if dimension != "Generalization" or task in selected_gen]
        for task in tasks:
            if dimension == "Generalization":
                for suffix, appearance, count in (("", "standard", 2), ("_random", "randomized", 3)):
                    if task in selected_gen:
                        dojo_pilot += dojo_instance(catalog, task + suffix, task, dimension, appearance, 1, salt, "pilot", 1)
                    dojo_confirm += dojo_instance(catalog, task + suffix, task, dimension, appearance, 0, salt, "confirmation", count)
            else:
                dojo_pilot += dojo_instance(catalog, task, task, dimension, None, 1, salt, "pilot", 1)
                dojo_confirm += dojo_instance(catalog, task, task, dimension, None, 0, salt, "confirmation", 5)
    pilots["robodojo_xpl_rgb"], confirmations["robodojo_xpl_rgb"] = dojo_pilot, dojo_confirm

    twin = json.loads(source_document(catalog, "robotwin_registry"))
    if twin.get("num_tasks") != 50 or twin.get("num_episodes") != 250 or len(twin["tasks"]) != 50:
        raise ValueError("Unexpected RoboTwin source registry")
    twin_pilot, twin_confirm = [], []
    for task, records in sorted(twin["tasks"].items()):
        if len(records) != 5 or len({row["seed"] for row in records}) != 5:
            raise ValueError("RoboTwin exact seed roster changed: " + task)
        selected = ranked([row["seed"] for row in records], salt, ["pilot-twin", task])[0]
        for row in records:
            cell = instance("robotwin", task, row["seed"], suite="demo_randomized",
                            published_task_language=row["task_language"])
            (twin_pilot if row["seed"] == selected else twin_confirm).append(cell)
    pilots["robotwin"], confirmations["robotwin"] = twin_pilot, twin_confirm

    casa = json.loads(source_document(catalog, "robocasa_registry"))
    casa_pilot, casa_confirm = [], []
    for group in ("composite_seen", "composite_unseen"):
        split = casa["splits"][group]
        tasks, seeds = split["tasks"], split["seeds"]
        if len(tasks) != 16 or len(set(tasks)) != 16 or seeds != [1, 2, 3, 4, 5]:
            raise ValueError("Composite target task/seed registry changed")
        extras = set(ranked(tasks, salt, ["pilot-composite-extra", group])[:4])
        for task in tasks:
            selected = set(ranked(seeds, salt, ["pilot-composite-seeds", task])[:2 if task in extras else 1])
            for seed in seeds:
                cell = instance("robocasa_composite", task, seed, suite="target", dimension=group)
                (casa_pilot if seed in selected else casa_confirm).append(cell)
    pilots["robocasa_composite"], confirmations["robocasa_composite"] = casa_pilot, casa_confirm

    for benchmark in pilots:
        left = {row["instance_id"] for row in pilots[benchmark]}
        right = {row["instance_id"] for row in confirmations[benchmark]}
        if left & right or len(left) != len(pilots[benchmark]) or len(right) != len(confirmations[benchmark]):
            raise ValueError("Duplicate or overlapping pilot/confirmation instances")
    return {"schema": "t3-selection-plan-v1", "sampling": "sha256-ranked-v1", "sampling_salt": salt,
            "source_refs": {name: {k: row[k] for k in ("path", "sha256")} for name, row in catalog["files"].items()},
            "robo_task_roster": roster, "pilot_robo_task_roster": pilot_roster,
            "pilot": pilots, "confirmation": confirmations}


def make_manifest(plan, benchmark, phase, protocol_sha256, layout_hashes):
    variants = ["native", "reg-ts"] if phase == "pilot" else VARIANTS
    cases = []
    for item in plan[phase][benchmark]:
        instance_data = dict(item)
        if item.get("layout_path"):
            value = layout_hashes.get(item["layout_path"])
            if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
                raise ValueError("Missing source layout digest: " + item["layout_path"])
            instance_data["layout_sha256"] = value
        for model, variant, repeat in itertools.product(MODELS, variants, REPEATS):
            identity = [phase, item["instance_id"], model, variant, repeat, protocol_sha256]
            cases.append(dict(instance_data, case_id="case-" + digest(identity)[:24], model=model,
                              variant=variant, repeat=repeat,
                              max_turns=40 if benchmark == "robotwin" else 100,
                              max_executions=40 if benchmark == "robotwin" else 100, budget_s=7200))
    # Interleave conditions within an instance/repeat block, rather than run whole arms sequentially.
    cases.sort(key=lambda row: (row["repeat"], digest([plan["sampling_salt"], row["instance_id"]]),
                                digest([plan["sampling_salt"], row["case_id"]])))
    manifest = {"schema": "t3-case-manifest-v1", "phase": phase, "benchmark": benchmark,
                "protocol_sha256": protocol_sha256, "selection_plan_sha256": digest(plan),
                "sampling": plan["sampling"], "sampling_salt": plan["sampling_salt"],
                "source_manifest_refs": plan["source_refs"], "models": MODELS,
                "matrix": {"models": MODELS, "variants": variants, "repeats": REPEATS},
                "source_instance_count": len(plan[phase][benchmark]), "expected_cases": len(cases),
                "confirmation_requires_benchmark_selection": phase == "confirmation", "cases": cases}
    if benchmark == "robodojo_xpl_rgb":
        manifest["task_roster"] = plan["pilot_robo_task_roster" if phase == "pilot" else "robo_task_roster"]
    return manifest


def write_frozen(path, value):
    data = encoded(value)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    fingerprint = hashlib.sha256(data).hexdigest()
    with path.with_suffix(path.suffix + ".sha256").open("x") as stream:
        stream.write(fingerprint + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": str(path), "sha256": fingerprint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--sampling-salt", default="20261126-t3-v1")
    parser.add_argument("--print-layout-paths", action="store_true")
    parser.add_argument("--layout-hashes", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    plan = selection_plan(json.loads(args.catalog.read_bytes()), args.sampling_salt)
    if args.print_layout_paths:
        paths = sorted({item["layout_path"] for phase in ("pilot", "confirmation")
                        for item in plan[phase]["robodojo_xpl_rgb"]})
        print(json.dumps(paths))
        return
    if args.layout_hashes is None or args.protocol is None or args.out is None:
        parser.error("freeze requires --layout-hashes, --protocol and --out")
    hashes = json.loads(args.layout_hashes.read_bytes())
    protocol_sha256 = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    refs = {"selection_plan": write_frozen(args.out / "selection-plan.json", plan), "manifests": []}
    for phase in ("pilot", "confirmation"):
        for benchmark in plan[phase]:
            manifest = make_manifest(plan, benchmark, phase, protocol_sha256, hashes)
            ref = write_frozen(args.out / f"{phase}-{benchmark}.json", manifest)
            refs["manifests"].append(dict(ref, phase=phase, benchmark=benchmark,
                                          instances=manifest["source_instance_count"], cases=manifest["expected_cases"]))
    write_frozen(args.out / "index.json", refs)
    fd = os.open(args.out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print(json.dumps(refs, indent=2))


if __name__ == "__main__":
    main()
