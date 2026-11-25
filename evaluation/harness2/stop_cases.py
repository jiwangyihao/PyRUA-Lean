"""Stage outcome-blind stop cases from completed NEW episodes and simulator logs.

Raw stop evidence remains separate from the reviewer payload. Opaque case paths
prevent arm names, timing, model verdicts, and terminal task outcomes leaking into
the independent adjudication. Missing observations are recorded, never invented.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import uuid


IMAGE_BYTES = {"agentview": "_image_cam_bytes", "navview": "_image_nav_bytes", "wrist": "_image_wrist_bytes"}
FORBIDDEN = {"success", "terminated", "truncated", "robocasa_terminated", "task_progress",
             "task_language", "elapsed_s", "agent_elapsed_s", "latencyMs", "timestamp", "time"}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def physical(value):
    if isinstance(value, dict):
        return {key: physical(item) for key, item in value.items() if key not in FORBIDDEN}
    if isinstance(value, list):
        return [physical(item) for item in value]
    return value


def observation(value, directory, label, notes):
    if value is None:
        notes.append(f"{label}: no independently recorded observation available")
        return None
    state = physical(value.get("state", {}))
    if "vla_desync" in value:
        state["vla_desync"] = value["vla_desync"]
    result = {"step": value.get("step"), "observation_index": value.get("step"),
              "state_without_success_or_task_progress": state, "images": [],
              "source": "independent_environment"}
    for index, image in enumerate(value.get("images", [])):
        camera = image.get("camera")
        encoded = value.get(IMAGE_BYTES.get(camera, ""))
        if not isinstance(encoded, dict) or encoded.get("encoding") != "base64":
            notes.append(f"{label}: recorded RGB unavailable for camera {camera}")
            continue
        data = base64.b64decode(encoded["data"], validate=True)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Recorded simulator image is not PNG")
        name = f"{label}-{index}.png"
        (directory / name).write_bytes(data)
        result["images"].append(dict(camera=camera, path=str((directory / name).resolve()),
                                     sha256=hashlib.sha256(data).hexdigest(),
                                     observation_index=value.get("step"), source_image_index=index))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-root", type=Path, action="append", required=True)
    parser.add_argument("--bridge-ledger", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True)
    evidence = defaultdict(list)
    for path in args.bridge_ledger:
        for row in rows(path):
            evidence[row.get("episode")].append(row)
    cases, mapping = [], []
    for root in args.episode_root:
        # This final record is written only after the host has closed and drained.
        episode = json.loads((root / "episode.json").read_text())
        initial_bundle = json.loads((root / "initial.json").read_text())
        initial = initial_bundle["initial"]
        initial["images"] = []
        for camera, image in initial_bundle.get("card", {}).get("images", {}).items():
            if camera not in IMAGE_BYTES:
                continue
            data = base64.b64decode(image["data"], validate=True)
            if hashlib.sha256(data).hexdigest() != image["sha256"]:
                raise ValueError("Recorded initial card image digest mismatch")
            initial[IMAGE_BYTES[camera]] = {"encoding": "base64", "data": image["data"]}
            initial["images"].append({"camera": camera, "artifact": camera+".png"})
        trace_path = root / "trace.jsonl"
        trace = rows(trace_path)
        starts = {item["callId"]: item for item in trace if item.get("event") == "tools/execute-start"}
        bridge = evidence[episode["episode"]]
        recorded = {initial["step"]: initial}
        motions = []
        for index, item in enumerate(bridge):
            value = item.get("value", {})
            if item.get("event") == "tool_end" and isinstance(value, dict) and isinstance(value.get("step"), int):
                recorded.setdefault(value["step"], value)
                if isinstance(value.get("log"), dict):
                    motions.append((index, item))
        for line, item in enumerate(trace, 1):
            if item.get("event") != "tools/result" or item.get("nested"):
                continue
            feedback = [block.get("text", "") for block in item.get("result", {}).get("content", [])
                        if block.get("type") == "text" and "[System 1 Monitor]" in block.get("text", "")
                        and "status: stopped_early" in block.get("text", "")]
            if not feedback:
                continue
            case_id = hashlib.sha256((episode["episode"]+"\0"+item["callId"]).encode()).hexdigest()[:24]
            directory = args.out / case_id
            directory.mkdir(mode=0o700)
            notes = []
            text = "\n".join(feedback)
            snapshot = next((line.partition(": ")[2] for line in text.splitlines()
                             if line.startswith("latest_observation: ")), None)
            step = json.loads(snapshot).get("step") if snapshot else None
            method = re.findall(r"- step \d+ \(([^)]+)\): stop=true", text)
            selected = next(((index, entry) for index, entry in reversed(motions)
                             if entry["value"].get("step") == step and (not method or entry["name"] == method[-1])), None)
            after = recorded.get(step)
            before_steps = [index for index in recorded if step is not None and index < step]
            before = recorded[max(before_steps)] if before_steps else None
            command = {}
            effects = {}
            if selected:
                index, action = selected
                command = physical(action["value"].get("log", {}).get("command", {}))
                effects = physical(action["value"].get("log", {}).get("result", {}))
                name = action["name"]
                begin = next((entry for entry in reversed(bridge[:index])
                              if entry.get("event") == "tool_begin" and entry.get("name") == name), None)
                requested = {"method": name, "kwargs": physical(begin.get("arguments", {})) if begin else command}
            else:
                requested = {"method": method[-1] if method else None, "kwargs": None}
                notes.append("No recorded completed action could be joined to the observation index")
            arguments = starts.get(item["callId"], {}).get("arguments") or {}
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            requested["expectation"] = arguments.get("description")
            requested["program_description"] = arguments.get("description")
            subsequent = [recorded[index] for index in sorted(recorded) if step is not None and index > step][:2]
            if not subsequent:
                notes.append("No later independent recorded action observation is available")
            notes.append("API field vla_desync means a non-VLA primitive has run since the last VLA call; the next VLA call would use fresh frame history. VLA methods are unavailable in every case in this study. This field alone is not a physical motion error.")
            blinded = dict(case_id=case_id,
                           task_instruction=initial.get("task_language", ""),
                           requested_action=requested, completed_effects=effects,
                           before=observation(before, directory, "before", notes),
                           after=observation(after, directory, "after", notes),
                           subsequent_observations=[observation(value, directory, f"later-{index}", notes)
                                                    for index, value in enumerate(subsequent)],
                           available_evidence_notes=notes)
            if blinded["after"] is not None:
                blinded["after"]["primitive_result_without_terminated_or_success"] = effects
            raw_path = directory / "raw-record.json"
            raw_path.write_text(json.dumps(item, ensure_ascii=False)+"\n")
            (directory / "case.json").write_text(json.dumps(blinded, indent=2)+"\n")
            cases.append(dict(case_id=case_id, raw_stop_path=str(raw_path.resolve()),
                              blinded_case_path=str((directory / "case.json").resolve())))
            mapping.append(dict(case_id=case_id, episode=episode["episode"], call_id=item["callId"],
                                observation_step=step, source_trace=str(trace_path.resolve()),
                                source_trace_line=line))
    manifest = dict(schema="pyrualean-stop-adjudication-v1", fresh_run_id=str(uuid.uuid4()),
                    evidence_root=str(args.out.resolve()), cases=cases)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    (args.out / "mapping.json").write_text(json.dumps(mapping, indent=2)+"\n")
    print(json.dumps({"cases": len(cases), "manifest": str(args.out / "manifest.json"),
                      "mapping": str(args.out / "mapping.json")}))


if __name__ == "__main__":
    main()
