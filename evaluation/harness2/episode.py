"""Run the official DSH episode locally against a NEW SSH-forwarded simulator.

The simulator endpoint has no provider access. Gateway and host capabilities
remain in local process environments; control files and raw traces are private.
An optional study-root runtime-selection.json pins queued evolution arms by
variant. Its selection is captured once before simulator startup; live episodes
never switch artifacts.

Admission-only --candidate-wait-ms is an integer in 0..15000 ms (default 2000),
bounded by the configured prewriter lifetime. The host explicitly publishes
DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS only for admission; ambient values are ignored.
Admission-only --stereo-observation negotiates one additional recorded native
camera for System-1 snapshots; the task card and main-model prompt stay unchanged.
Full RLDX primitives require --primitives full and an operator-pinned full bridge;
the bridge's validated checkpoint manifest and execution limits enter host records.
LIBERO recording is an explicit full-primitives opt-in with its native suite and
integer task, paired Pi0.5/SAM3 profile, and no System-1/stereo support.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import inspect
import json
import os
from pathlib import Path
import secrets
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler

from rldx_policy import negotiated_profile, primitive_mode
from libero_policy import validate_libero_profile


CANDIDATE_WAIT_DEFAULT_MS = 2000
CANDIDATE_WAIT_MAX_MS = 15000
SNAPSHOT_IMAGE_MAX_BYTES = 2 * 1024 * 1024


def candidate_wait_ms(value):
    message = f"candidate wait must be an integer in 0..{CANDIDATE_WAIT_MAX_MS} ms"
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise argparse.ArgumentTypeError(message)
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(message) from error
    if not 0 <= result <= CANDIDATE_WAIT_MAX_MS:
        raise argparse.ArgumentTypeError(message)
    return result


class RemoteBackend:
    def __init__(self, endpoint, episode, token):
        self.endpoint, self.episode = endpoint, episode
        self.authorization = "Bearer " + token
        self.opener = build_opener(ProxyHandler({}))
        self.snapshot_cameras = ()
        self.primitives = "no-vla"
        self.rldx_profile = None
        self.robot = "robocasa"
        self.pi05_profile = None

    def rpc(self, op, **values):
        body = json.dumps({"op": op, "episode": self.episode, **values}).encode()
        request = Request(self.endpoint.rstrip("/") + "/rpc", body,
                          {"Content-Type": "application/json", "Authorization": self.authorization})
        try:
            with self.opener.open(request, timeout=300) as response:
                value = json.load(response)
        except HTTPError as error:
            try:
                value = json.load(error)
            except ValueError:
                value = {}
            message = value.get("error", str(error)) if isinstance(value, dict) else str(error)
            raise RuntimeError(message) from error
        if not isinstance(value, dict) or value.get("ok") is not True:
            message = value.get("error", "Bridge response lacks success") if isinstance(value, dict) else "Invalid bridge response"
            raise RuntimeError(message)
        return value["value"]

    def execute_tool(self, name, input_dict):
        if self.primitives == "no-vla" and name in {"rldx_skill", "rldx_arm", "pi0_pick", "pi0_doubled"}:
            raise ValueError("Tool is outside the no-VLA robot backend")
        if ((self.robot == "libero" and name in {"rldx_skill", "rldx_arm"})
                or (self.robot == "robocasa" and name in {"pi0_pick", "pi0_doubled", "segment"})):
            raise ValueError("Tool is outside the selected robot backend")
        return self.rpc("execute", name=name, arguments=input_dict)

    def solved(self):
        return self.rpc("status")["success"]

    def artifact(self, name, step=-1):
        value = self.rpc("artifact", name=name, step=step)
        data = base64.b64decode(value["data"], validate=True)
        if hashlib.sha256(data).hexdigest() != value["sha256"]:
            raise ValueError("Simulator artifact digest mismatch")
        return data

    def snapshot_image(self, camera, *, step):
        if camera not in self.snapshot_cameras:
            raise ValueError("Snapshot camera was not explicitly negotiated")
        if type(step) is not int or step < 0:
            raise ValueError("Snapshot step must be an exact nonnegative integer")
        value = self.rpc("snapshot_image", camera=camera, step=step)
        if (not isinstance(value, dict) or value.get("episode") != self.episode
                or type(value.get("step")) is not int or value["step"] != step
                or value.get("camera") != camera or value.get("mimeType") != "image/png"):
            raise ValueError("Simulator snapshot image identity mismatch")
        encoded = value.get("data")
        if (not isinstance(encoded, str) or not encoded
                or len(encoded) > 4 * ((SNAPSHOT_IMAGE_MAX_BYTES + 2) // 3)):
            raise ValueError("Simulator snapshot image exceeds byte bound or lacks data")
        data = base64.b64decode(encoded, validate=True)
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > SNAPSHOT_IMAGE_MAX_BYTES:
            raise ValueError("Simulator snapshot image is not a bounded PNG")
        if hashlib.sha256(data).hexdigest() != value.get("sha256"):
            raise ValueError("Simulator snapshot image digest mismatch")
        return data

    def env_steps(self):
        return self.rpc("status")["env_steps"]

    def cancel(self):
        self.rpc("cancel")


def _split_type(text, separator):
    parts, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += char == "["
        depth -= char == "]"
        if char == separator and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    return parts + [text[start:]]


def annotation_schema(annotation):
    text = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
    text = text.replace(" ", "").replace("typing.", "")
    parts = _split_type(text, "|")
    if len(parts) > 1:
        return {"oneOf": [annotation_schema(part) for part in parts]}
    scalar = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "None": "null"}
    if text in scalar:
        return {"type": scalar[text]}
    head, bracket, rest = text.partition("[")
    if bracket and rest.endswith("]") and head in {"Sequence", "list", "tuple"}:
        items = _split_type(rest[:-1], ",")
        return ({"type": "array", "items": annotation_schema(items[0])}
                if len(items) == 1 or items[1:] == ["..."] else {"type": "array"})
    return {}


def interface_tools(surface):
    tools = []
    for name in sorted(surface.methods | surface.properties):
        if name == "display":
            tools.append(dict(name=name, kind="method", positional=["image"], signature="display(image)",
                              description="Attach a computed image at program end.",
                              input_schema=dict(type="object", properties={"image": {}},
                                                required=["image"], additionalProperties=False)))
            continue
        member = getattr(type(surface.robo), name)
        function = member.fget if isinstance(member, property) else member
        description = (inspect.getdoc(function) or "").split("\n\n")[0].replace("\n", " ")
        if name in surface.properties:
            tools.append(dict(name=name, kind="property", positional=[], signature=name,
                              description=description, input_schema=dict(type="object", properties={},
                                                                         additionalProperties=False)))
            continue
        signature = inspect.signature(function)
        parameters = [p for p in signature.parameters.values() if p.name != "self"]
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.POSITIONAL_ONLY) for p in parameters):
            raise ValueError(f"Cannot expose {name} as a named-argument tool")
        shown = signature.replace(parameters=[p.replace(annotation=p.empty) for p in parameters],
                                  return_annotation=signature.empty)
        tools.append(dict(name=name, kind="method", description=description, signature=name+str(shown),
                          positional=[p.name for p in parameters if p.kind == p.POSITIONAL_OR_KEYWORD],
                          input_schema=dict(type="object", additionalProperties=False,
                                            properties={p.name: annotation_schema(p.annotation) for p in parameters},
                                            required=[p.name for p in parameters if p.default is p.empty])))
    finish = next(item for item in surface.get_tools_spec() if item["name"] == "finish")
    tools.append(dict(finish, kind="finish", positional=["status", "summary"], signature="finish(status, summary)"))
    return tools


def prompt_for(card, surface, variant, extra, primitives="no-vla", robot="robocasa"):
    from pyrualean.prompt import knowledge_text
    language = "Python" if variant == "reg-py-json" else "TypeScript"
    primitives = primitive_mode(primitives)
    if robot not in ("robocasa", "libero"):
        raise ValueError("Unsupported recording robot")
    vla = ("No VLA is available. " if primitives == "no-vla" else
           "The frozen Pi0.5 VLA and SAM3 segmentation are available through the documented primitives. "
           if robot == "libero" else
           "The frozen RLDX-1 VLA is available through the documented primitives. ")
    return "\n\n".join([
        "# Native programmatic robot control\n"
        f"Solve the benchmark task using a fresh {language} async-function body in run_code. "
        "Call documented robot methods as await tools.<method>({...}) with named parameters; "
        "read properties as await tools.<property>({}). Robot values are complete JSON values. "
        "Local variables and ordinary inline helper definitions do not persist between calls; "
        "published repository functions, when available, follow the runtime's reuse contract. "
        "Print or return useful results. "
        "Call tools.show({\"camera\": \"agentview\"}) and tools.show({\"camera\": \"wrist\"}) "
        "when visual feedback is needed; images arrive only at program end. " + vla +
        "Only the environment's success flag establishes task success. End with "
        "await tools.finish({\"status\": \"success\" or \"failure\" or \"stuck\", \"summary\": ...}); "
        "use syntax appropriate to the selected language. Never infer success from appearance alone. "
        "Use only the documented robot API for actions, no networking, shell, or simulator internals.",
        "# API reference\n" + surface.metadata["surface_manifest"]["api_reference"],
        knowledge_text(robot, primitives=primitives), card.render(), extra,
    ])


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _capture_selection(args):
    robot, suite, task = getattr(args, "robot", "robocasa"), getattr(args, "suite", "target"), args.task
    if robot not in ("robocasa", "libero"):
        raise ValueError("Unsupported recording robot")
    if robot == "libero":
        if getattr(args, "monitor", "none") != "none" or getattr(args, "stereo_observation", False):
            raise ValueError("LIBERO recording does not support stereo/System-1 observations")
        if primitive_mode(getattr(args, "primitives", "no-vla")) != "full":
            raise ValueError("LIBERO recording requires --primitives full")
        if isinstance(task, str) and re.fullmatch(r"0|[1-9][0-9]*", task):
            task = int(task)
        if not isinstance(suite, str) or not suite.startswith("libero_") or type(task) is not int or task < 0:
            raise ValueError("LIBERO recording requires a native --suite and integer --task")
    elif (not isinstance(task, str) or not task or not isinstance(suite, str)
          or not suite or suite.startswith("libero_")):
        raise ValueError("RoboCasa recording requires a named task and RoboCasa suite")
    return robot, suite, task


def _capture_profile(initial, robot, suite, task, seed, primitives):
    if not isinstance(initial, dict) or initial.get("robot", "robocasa") != robot:
        raise ValueError("Bridge robot negotiation mismatch")
    card = initial.get("card")
    if isinstance(card, dict) and "robot" in card and card["robot"] != robot:
        raise ValueError("Bridge task card robot negotiation mismatch")
    for field, expected in (("suite", suite), ("task", task), ("seed", seed)):
        if (robot == "libero" or field in initial) and (
                type(initial.get(field)) is not type(expected) or initial[field] != expected):
            raise ValueError("Bridge benchmark identity mismatch")
    if robot == "robocasa":
        if "pi05_profile" in initial or "policy_environment" in initial:
            raise ValueError("Bridge returned an unsolicited Pi0.5 profile")
        return negotiated_profile(initial, primitives)
    if (primitives != "full" or initial.get("primitives") != "full"
            or initial.get("no_vla") is not False or initial.get("vla_enabled") is not True
            or "rldx_profile" in initial or "rldx_environment" in initial):
        raise ValueError("Bridge did not agree to exclusive LIBERO full primitives")
    if (not isinstance(card, dict) or card.get("robot") != "libero"
            or any(type(card.get(key)) is not type(value) or card[key] != value
                   for key, value in (("suite", suite), ("task", task), ("seed", seed)))):
        raise ValueError("Bridge task card differs from the selected LIBERO benchmark")
    environment = initial.get("policy_environment")
    if (not isinstance(environment, dict) or set(environment) != {"PI05_CHECKPOINT_PATH", "SAM3_CHECKPOINT_PATH"}
            or any(not isinstance(path, str) or not Path(path).is_absolute() or ".." in Path(path).parts
                   for path in environment.values())
            or Path(environment["SAM3_CHECKPOINT_PATH"]).name != "sam3.pt"):
        raise ValueError("Bridge lacks manifest-derived Pi0.5/SAM3 policy environment")
    return validate_libero_profile(initial.get("pi05_profile"))


def _environment_status(value, *, closing=False):
    allowed = {"success", "env_steps", "cleanup_errors"} if closing else {"success", "env_steps"}
    if (not isinstance(value, dict) or set(value) - allowed
            or type(value.get("success")) is not bool):
        raise ValueError("Bridge status must contain only native success and environment-step evidence")
    steps = value.get("env_steps")
    if steps is not None and (type(steps) is not int or steps < 0):
        raise ValueError("Bridge status environment steps must be a nonnegative integer or null")
    if "cleanup_errors" in value and (not isinstance(value["cleanup_errors"], list)
            or any(not isinstance(error, str) for error in value["cleanup_errors"])):
        raise ValueError("Bridge close status cleanup errors must be a list of strings")
    result = {"success": value["success"]}
    if "env_steps" in value:
        result["env_steps"] = steps
    if closing and "cleanup_errors" in value:
        result["cleanup_errors"] = list(value["cleanup_errors"])
    return result


def run(args):
    stereo = getattr(args, "stereo_observation", False)
    if type(stereo) is not bool:
        raise ValueError("--stereo-observation must be a boolean")
    if stereo and args.monitor != "admission":
        raise ValueError("--stereo-observation requires --monitor admission")
    if stereo and args.variant not in ("reg-ts", "reg-py-json"):
        raise ValueError("--stereo-observation requires a registered TS or Python variant")
    candidate_wait = getattr(args, "candidate_wait_ms", None)
    if candidate_wait is not None and args.monitor != "admission":
        raise ValueError("--candidate-wait-ms requires --monitor admission")
    if args.monitor == "admission":
        candidate_wait = candidate_wait_ms(CANDIDATE_WAIT_DEFAULT_MS if candidate_wait is None else candidate_wait)
    prewrite_timeout = getattr(args, "prewrite_timeout_ms", None)
    evaluate_timeout = getattr(args, "admission_evaluate_timeout_ms", None)
    for flag, value in (("--prewrite-timeout-ms", prewrite_timeout),
                        ("--admission-evaluate-timeout-ms", evaluate_timeout)):
        if value is not None and (args.monitor != "admission" or type(value) is not int or value <= 0):
            raise ValueError(f"{flag} requires admission and a positive integer")
    for value in (args.max_turns, args.max_executions):
        if type(value) is not int or value <= 0:
            raise ValueError("Call limits must be positive integers")
    primitives = primitive_mode(getattr(args, "primitives", "no-vla"))
    robot, suite, task = _capture_selection(args)

    if robot == "libero":
        from pyrualean.libero import LiberoRobot as Robot
    else:
        from pyrualean.robocasa import RobocasaRobot as Robot
    from pyrualean.prompt import TaskCard
    from pyrualean.sdk_ptc_surface import SdkPtcSurface, HostControlServer
    from pyrualean.mcp_server import ArmMcpServer
    from pyrualean.robot_service import canonical_json

    os.umask(0o077)
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True)
    workspace, controls = out / "workspace", out / "control"
    workspace.mkdir(mode=0o700)
    controls.mkdir(mode=0o700)
    if args.bridge_token_file.stat().st_mode & 0o077:
        raise ValueError("Bridge capability file must be owner-private")
    backend = RemoteBackend(args.simulator_url, args.episode,
                            args.bridge_token_file.read_text(encoding="ascii").strip())
    started = time.monotonic()
    record = dict(schema="pyrualean-harness2-episode-v1", episode=args.episode,
                  arm=args.arm, variant=args.variant, robot=robot, task=task, seed=args.seed,
                  suite=suite, no_vla=primitives == "no-vla", status="starting", success=None,
                  success_source="simulator_predicate", errors=[], boot_s=None)
    record["limits"] = dict(max_turns=args.max_turns, max_executions=args.max_executions)
    record["placement"] = {"coordinator_host": os.uname().nodename, "coordinator_pid": os.getpid()}
    if candidate_wait is not None:
        record["candidate_wait_ms"] = candidate_wait
    if prewrite_timeout is not None:
        record["prewrite_timeout_ms"] = prewrite_timeout
    if evaluate_timeout is not None:
        record["admission_evaluate_timeout_ms"] = evaluate_timeout
    if stereo:
        record.update(stereo_observation=True, snapshot_cameras=["agentview", "wrist", "agentview_right"])
    surface = mcp = host_control = clock = None
    process = None
    try:
        gateway = json.loads(args.gateway_ready.read_bytes())
        endpoint = urlsplit(gateway['base_url'])
        if (endpoint.scheme != 'http' or endpoint.hostname != '127.0.0.1' or not endpoint.port
                or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment or endpoint.path != '/v1'):
            raise ValueError('Harness requires an authenticated loopback model gateway')
        model = gateway["model"]
        effort = gateway.get("main_reasoning_effort", "low")
        record.update(model=model, main_reasoning_effort=effort)
        decisions = args.monitor != 'none' and args.system1_backend == 'openai-decisions'
        if decisions and (gateway.get('decisions_url') != gateway['base_url'] + '/decisions'
                          or not gateway.get('decisions_auth_provider')):
            raise ValueError('Required Decisions binding is unavailable; refusing before simulator start')
        if args.monitor != 'none':
            record['system1_backend'] = args.system1_backend
        selection_path = out.parent / "runtime-selection.json"
        if args.evolution != "none" and selection_path.exists():
            selection = json.loads(selection_path.read_text())
            if selection.get("schema") != "pyrualean-harness2-runtime-selection-v1":
                raise ValueError("Unsupported study artifact selection schema")
            selected = selection.get("variants", {}).get(args.variant, {}).get("evolution")
            if selected:
                packages = Path(selected["packages"])
                if not packages.is_absolute():
                    raise ValueError("Selected artifact root must be absolute")
                checksum_path = Path(selected["checksum_manifest"])
                checksums = checksum_path.read_bytes()
                if hashlib.sha256(checksums).hexdigest() != selected["release_manifest_sha256"]:
                    raise ValueError("Selected checksum manifest digest mismatch")
                verified_files = 0
                for line in checksums.decode("utf-8").splitlines():
                    expected, filename = line.split(maxsplit=1)
                    relative = Path(filename)
                    if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "packages":
                        raise ValueError("Checksum manifest escaped the selected package root")
                    candidate = packages.joinpath(*relative.parts[1:])
                    if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
                        raise ValueError(f"Selected artifact digest mismatch: {relative}")
                    verified_files += 1
                record["runtime_selection"] = dict(selected, requested_launch=str(args.launch),
                                                   verified_files=verified_files)
                args.launch = packages / "dsh-pyrualean" / "lib" / "launch.js"
                record["runtime_selection"]["effective_launch"] = str(args.launch)
                args.patch = [packages / patch.parent.name / patch.name
                              if patch.parent.name in {"dsh-pyrualean", "dsh-code-evolution", "dsh-ptc-system1"}
                              else patch for patch in args.patch]
                save(controls / "runtime-selection.json", selected)
        start_options = {"stereo_observation": True} if stereo else {}
        if primitives == "full":
            start_options["primitives"] = primitives
        if robot == "libero":
            start_options["robot"] = robot
        initial = backend.rpc("start", task=task, suite=suite, seed=args.seed,
                              max_env_steps=args.max_env_steps, **start_options)
        profile = _capture_profile(initial, robot, suite, task, args.seed, primitives)
        profile_key = "pi05_profile" if robot == "libero" else "rldx_profile"
        profile_fields = {profile_key: profile} if profile is not None else {}
        backend.primitives, backend.robot = primitives, robot
        if profile is not None:
            setattr(backend, profile_key, profile)
        record.update(profile_fields)
        if robot == "libero":
            record["policy_environment"] = initial["policy_environment"]
        snapshot_cameras = ["agentview_right"] if stereo else []
        if initial.get("snapshot_cameras", []) != snapshot_cameras:
            raise ValueError("Bridge snapshot camera negotiation mismatch")
        backend.snapshot_cameras = tuple(snapshot_cameras)
        save(out / "initial.json", initial)
        record.update(pair_hash=initial["pair_hash"], boot_s=initial["boot_s"])
        card_data = dict(initial["card"])
        image_blocks = []
        image_paths = {}
        for name, image in card_data["images"].items():
            path = out / f"initial-{name}.png"
            path.write_bytes(base64.b64decode(image["data"], validate=True))
            image_paths[name] = str(path)
            image_blocks.append(image)
        card_data["images"] = image_paths
        card = TaskCard(**card_data)
        robo = Robot(backend, primitives=primitives)
        robo.state()
        surface = SdkPtcSurface(robo, out, primitives, args.episode, args.max_executions)
        manifest = surface.metadata["surface_manifest"]
        manifest["interface"] = dict(name="registered", data_mode="json", tools=interface_tools(surface))
        manifest.update(robot=robot, suite=suite, task=task, no_vla=primitives == "no-vla", **profile_fields)
        surface._metadata = dict(protocol=manifest["protocol"], surface_manifest=manifest,
                                 surface_digest=hashlib.sha256(canonical_json(manifest).encode()).hexdigest())
        capability, control_token, robot_token = (secrets.token_urlsafe(32) for _ in range(3))
        mcp = ArmMcpServer(surface, host="127.0.0.1", token=robot_token)
        mcp_url = mcp.start()
        host_control = HostControlServer(surface, args.episode, control_token)
        address = host_control.start()
        deadline = int(time.time()*1000 + args.budget_s*1000)
        clock_state = dict(schema="atomic-rate-limit-clock-v1", deadline_ms=deadline,
                           absolute_deadline_ms=deadline, rate_limit_unresolved=False)

        class ClockHandler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.path != "/v1/policy-clock" or not hmac.compare_digest(
                        self.headers.get("Authorization", ""), "Bearer " + capability):
                    self.send_error(403)
                    return
                body = json.dumps(clock_state).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        clock = ThreadingHTTPServer(("127.0.0.1", 0), ClockHandler)
        threading.Thread(target=clock.serve_forever, daemon=True).start()
        ready = dict(schema="pyrualean-dsh-ready-v2", mode="ptc", episode_id=args.episode,
                     mcp_url=mcp_url, **{key: surface.metadata[key] for key in ("surface_manifest", "surface_digest")},
                     prompt=prompt_for(card, surface, args.variant, args.extra_prompt, primitives, robot), images=image_blocks,
                     deadline_ms=deadline, absolute_deadline_ms=deadline,
                     policy_clock_url=f"http://127.0.0.1:{clock.server_port}/v1/policy-clock",
                     capability_env="ATOMIC_RELAY_CAPABILITY", host_control_socket=address,
                     host_control_token_env="PYRUALEAN_HOST_CONTROL_TOKEN",
                     max_turns=args.max_turns, max_executions=args.max_executions,
                     vla_enabled=primitives == "full",
                     out_dir=str(controls), workspace=str(workspace))
        ready.update(robot=robot, suite=suite, task=task, no_vla=primitives == "no-vla", **profile_fields)
        if robot == "libero":
            ready["policy_environment"] = initial["policy_environment"]
        save(controls / "ready.json", ready)
        token = Path(gateway["token_file"]).read_text().strip()
        env = {key: value for key, value in os.environ.items()
               if key in {"PATH", "LANG", "LC_ALL", "TZ", "HOME", "TMPDIR"}}
        env.update(ATOMIC_RELAY_CAPABILITY=capability, PYRUALEAN_HOST_CONTROL_TOKEN=control_token,
                   PYRUALEAN_ROBOT_TOKEN=robot_token,
                   PYRUALEAN_DSH_PTC_VARIANT=args.variant, PYRUALEAN_MODEL_API_KEY=token,
                   PYRUALEAN_MODEL_BASE_URL=gateway["base_url"],
                   PYRUALEAN_MODEL_SELECTOR=model,
                   PYRUALEAN_MODEL_EXTERNAL_CREDENTIALS="1",
                   PYRUALEAN_MODEL_EPISODE=args.episode,
                   PYRUALEAN_BENCH_TRACE=str(out / "trace.jsonl"),
                   PATH=str(args.node.parent)+":"+env.get("PATH", ""))
        if "main_reasoning_effort" in gateway:
            env.update(PYRUALEAN_MODEL_REASONING_EFFORT=effort,
                       DSH_CODE_EVOLUTION_SUBAGENT_REASONING=effort)
        if args.evolution != "none" and gateway.get("code_evolution_low") is True:
            env["PYRUALEAN_CODE_EVOLUTION_LOW"] = "1"
        if decisions:
            env.update(DSH_PTC_SYSTEM1_BACKEND='openai-decisions', PYRUALEAN_DECISIONS_URL=gateway['decisions_url'])
        env.update(DSH_PTC_SYSTEM1_PROVIDER="omp-codex",
                   DSH_PTC_SYSTEM1_MODEL=model,
                   DSH_PTC_SYSTEM1_OBSERVATION="text" if args.monitor == "text" else "vision",
                   DSH_PTC_SYSTEM1_ADMISSION="1" if args.monitor == "admission" else "0",
                   DSH_PTC_SYSTEM1_REASONING=effort,
                   DSH_CODE_EVOLUTION_LANGUAGE="python" if args.variant == "reg-py-json" else "typescript",
                   DSH_CODE_EVOLUTION_REPO_DIR=str((args.code_repo or controls / "code-repo").resolve()),
                   DSH_CODE_EVOLUTION_SUBAGENT_PROVIDER="omp-codex",
                   DSH_CODE_EVOLUTION_SUBAGENT_MODEL=model,
                   DSH_CODE_EVOLUTION_STREAMING="0" if args.evolution == "full" else "1",
                   DSH_CODE_EVOLUTION_LEGACY_BARRIERS="1" if args.evolution == "full" else "0")
        if candidate_wait is not None:
            env["DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS"] = str(candidate_wait)
        if prewrite_timeout is not None:
            env["DSH_PTC_SYSTEM1_PREWRITE_TIMEOUT_MS"] = str(prewrite_timeout)
        if evaluate_timeout is not None:
            env["DSH_PTC_SYSTEM1_ADMISSION_EVALUATE_TIMEOUT_MS"] = str(evaluate_timeout)
        if stereo:
            env["DSH_PTC_SYSTEM1_STEREO_OBSERVATION"] = "1"
        record.update(monitor=args.monitor, evolution=args.evolution,
                      code_repository=env["DSH_CODE_EVOLUTION_REPO_DIR"])
        repository = Path(env["DSH_CODE_EVOLUTION_REPO_DIR"])
        record["repository_before"] = {
            str(path.relative_to(repository).with_suffix("")): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in repository.rglob("*")
            if path.is_file() and not path.is_symlink() and path.suffix in {".ts", ".py"}
        } if repository.exists() else {}
        record["usage_before"] = sorted(path.name for path in (repository / ".evolution-audit").glob("usage-*.json"))
        command = [str(args.node), str(args.launch), "--ready-file", str(controls / "ready.json"),
                   "--provider", "omp-codex", "--model", model,
                   "--reasoning", effort, "--out", str(controls / "host-result.json"),
                   "--home", str(controls / "dsh-home")]
        for patch in [Path(__file__).with_name("trace.patch.yml"), *args.patch]:
            command.extend(["--patch", str(patch.resolve())])
        save(out / "command.json", {"argv": command, "cwd": str(workspace),
                                    "environment_keys": sorted(env), "model": model,
                                    "main_reasoning_effort": effort,
                                    "robot": robot, "suite": suite, "task": task, "no_vla": primitives == "no-vla",
                                    **profile_fields,
                                    **({"policy_environment": initial["policy_environment"]} if robot == "libero" else {}),
                                    **({"candidate_wait_ms": candidate_wait} if candidate_wait is not None else {}),
                                    **({"prewrite_timeout_ms": prewrite_timeout} if prewrite_timeout is not None else {}),
                                    **({"admission_evaluate_timeout_ms": evaluate_timeout} if evaluate_timeout is not None else {}),
                                    **({"stereo_observation": True,
                                        "snapshot_cameras": ["agentview", "wrist", "agentview_right"]} if stereo else {})})
        policy_start = time.monotonic()
        with (out / "host.stdout.log").open("wb") as stdout, (out / "host.stderr.log").open("wb") as stderr:
            process = subprocess.Popen(command, cwd=workspace, env=env, stdout=stdout, stderr=stderr,
                                       start_new_session=True)
            record["placement"]["launcher_pid"] = process.pid
            try:
                code = process.wait(timeout=args.budget_s+60)
            except subprocess.TimeoutExpired:
                process.terminate()
                code = process.wait(timeout=30)
                record["errors"].append("Owned host exceeded deadline and shutdown grace")
        record.update(exit_code=code, policy_wall_s=time.monotonic()-policy_start)
        host_result = controls / "host-result.json"
        if host_result.exists():
            native = json.loads(host_result.read_text())
            record.update(status=native["status"], host_errors=native.get("errors", []),
                          executions_used=surface.executions_used, robot_calls=surface.calls)
        else:
            record["status"] = "host_result_missing"
        record.update(_environment_status(backend.rpc("status")))
    except Exception as error:
        record["status"] = "infrastructure_error"
        record["errors"].append(f"{type(error).__name__}: {error}")
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=30)
        for name, resource, method in (("host_control", host_control, "close"), ("mcp", mcp, "stop")):
            if resource is not None:
                try:
                    getattr(resource, method)()
                except Exception as error:
                    record["errors"].append(f"{name} cleanup: {error}")
        if surface is not None:
            try:
                surface.close(cancel=backend.cancel)
                surface.write_ledger()
            except Exception as error:
                record["errors"].append(f"surface cleanup: {error}")
        if clock is not None:
            clock.shutdown()
            clock.server_close()
        try:
            record["final_environment"] = _environment_status(backend.rpc("close"), closing=True)
            record["success"] = record["final_environment"]["success"]
        except Exception as error:
            record["errors"].append(f"simulator cleanup: {error}")
        if record.get("code_repository"):
            repository = Path(record["code_repository"])
            if repository.exists():
                record["repository_after"] = {
                    str(path.relative_to(repository).with_suffix("")): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in repository.rglob("*")
                    if path.is_file() and not path.is_symlink() and path.suffix in {".ts", ".py"}
                }
                prior_usage = set(record.get("usage_before", []))
                record["runtime_usage_new"] = [json.loads(path.read_text())
                    for path in sorted((repository / ".evolution-audit").glob("usage-*.json"))
                    if path.name not in prior_usage]
                shutil.copytree(repository, out / "repository-after", ignore=shutil.ignore_patterns("*.lock", "*.tmp"))
                record["repository_archive"] = str(out / "repository-after")
        record["total_wall_s"] = time.monotonic()-started
        save(out / "episode.json", record)
    print(json.dumps(record, allow_nan=False), flush=True)
    return 0 if record["status"] in {"completed", "call_budget", "timeout"} else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-url", required=True)
    parser.add_argument("--bridge-token-file", type=Path, required=True)
    parser.add_argument("--gateway-ready", type=Path, required=True)
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--patch", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--variant", choices=("reg-ts", "reg-py-json"), required=True)
    parser.add_argument("--monitor", choices=("none", "text", "vision", "admission"), default="none")
    parser.add_argument('--system1-backend', choices=('chat', 'openai-decisions'), default='openai-decisions')
    parser.add_argument("--candidate-wait-ms", type=candidate_wait_ms,
                        help="Admission only: maximum post-program candidate wait, 0..15000 ms (default 2000)")
    parser.add_argument("--prewrite-timeout-ms", type=int,
                        help="Admission only: explicit deadline for the background candidate author, in milliseconds")
    parser.add_argument("--admission-evaluate-timeout-ms", type=int,
                        help="Admission only: deadline for the judgment on a completed candidate, in milliseconds")
    parser.add_argument("--stereo-observation", action="store_true",
                        help="Admission only: add a negotiated same-step native right camera to System-1 observations")
    parser.add_argument("--evolution", choices=("none", "full", "streaming"), default="none")
    parser.add_argument("--primitives", choices=("no-vla", "full"), default="no-vla",
                        help="Full requires a bridge explicitly pinned to the selected robot's checkpoint manifest")
    parser.add_argument("--code-repo", type=Path)
    parser.add_argument("--robot", choices=("robocasa", "libero"), default="robocasa")
    parser.add_argument("--suite", default="target")
    parser.add_argument("--task", default="PrepareCoffee")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-s", type=float, default=600)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-executions", type=int, default=40)
    parser.add_argument("--max-env-steps", type=int, default=1200)
    parser.add_argument("--extra-prompt", default="")
    args = parser.parse_args(argv)
    if args.candidate_wait_ms is not None and args.monitor != "admission":
        parser.error("--candidate-wait-ms requires --monitor admission")
    if args.stereo_observation and args.monitor != "admission":
        parser.error("--stereo-observation requires --monitor admission")
    if args.max_turns <= 0 or args.max_executions <= 0:
        parser.error("--max-turns and --max-executions must be positive integers")
    try:
        args.robot, args.suite, args.task = _capture_selection(args)
    except ValueError as error:
        parser.error(str(error))
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
