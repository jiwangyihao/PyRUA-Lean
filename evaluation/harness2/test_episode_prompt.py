"""Offline prompt and launch contracts; these do not establish natural activation."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import episode
from episode import prompt_for


@pytest.mark.parametrize(("variant", "language"), [
    ("reg-ts", "TypeScript"),
    ("reg-py-json", "Python"),
])
def test_natural_prompt_distinguishes_local_state_from_repository_helpers(variant, language):
    task_card = (
        "# Task card\n- task: PrepareCoffee\n"
        "- task instruction (authoritative): Pick the mug from the cabinet, "
        "place it under the coffee machine dispenser, and press the start button."
    )
    card = SimpleNamespace(render=lambda: task_card)
    surface = SimpleNamespace(metadata={
        "surface_manifest": {"api_reference": "Documented robot API"},
    })

    prompt = prompt_for(card, surface, variant, "")
    header = prompt.split("\n\n# API reference", 1)[0]

    assert f"fresh {language} async-function body in run_code" in header
    assert "Local variables and ordinary inline helper definitions do not persist between calls" in header
    assert "published repository functions, when available, follow the runtime's reuse contract" in header
    assert "Variables and helpers do not persist between calls" not in prompt
    assert "Only the environment's success flag establishes task success" in header
    assert "Use only the documented robot API for actions" in header
    assert "# API reference\nDocumented robot API" in prompt
    assert prompt.endswith(task_card + "\n\n")
    assert "@module" not in prompt and "@improve" not in prompt
    assert "Controlled capability diagnostic" not in prompt


@pytest.mark.parametrize("monitor,value", [
    ("admission", value) for value in ("-1", "15001", "1.5", "nan", "inf", "true", "")
] + [(monitor, "6000") for monitor in ("none", "text", "vision")])
def test_episode_rejects_invalid_or_nonadmission_wait_before_dispatch(tmp_path, monkeypatch, monitor, value):
    monkeypatch.setattr(episode, "run", lambda args: pytest.fail("Invalid admission wait reached episode dispatch"))
    argv = ["--simulator-url", "http://127.0.0.1:1", "--episode", "test", "--arm", "test",
            "--variant", "reg-ts", "--monitor", monitor, "--candidate-wait-ms", value]
    for name in ("bridge-token-file", "gateway-ready", "launch", "node", "out"):
        argv.extend(["--" + name, str(tmp_path / name)])
    with pytest.raises(SystemExit) as error:
        episode.main(argv)
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("value", [True, False, -1, 15001, 1.5, "1.5", float("inf"), float("nan")])
def test_episode_programmatic_invalid_wait_rejected_before_filesystem_or_services(tmp_path, value):
    args = SimpleNamespace(monitor="admission", candidate_wait_ms=value, out=tmp_path / "out")
    with pytest.raises(episode.argparse.ArgumentTypeError, match="0..15000"):
        episode.run(args)
    assert not args.out.exists()


@pytest.mark.parametrize("monitor", ["none", "text", "vision"])
def test_episode_programmatic_wait_on_other_monitor_rejected_before_services(tmp_path, monitor):
    args = SimpleNamespace(monitor=monitor, candidate_wait_ms=0, out=tmp_path / "out")
    with pytest.raises(ValueError, match="requires --monitor admission"):
        episode.run(args)
    assert not args.out.exists()


def test_candidate_wait_cordis_conversion_preserves_zero_and_default():
    patch = Path(__file__).resolve().parents[2] / "packages" / "dsh-ptc-system1" / "cordis.patch.yml"
    settings = [line.strip() for line in patch.read_text().splitlines() if "candidateWaitMs:" in line]
    assert settings == ["candidateWaitMs: !!js Number(process.env.DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS ?? 2000)"]


@pytest.fixture
def episode_launch(tmp_path, monkeypatch):
    captured = {}
    calls = []
    initial = {"card": {"images": {}}, "pair_hash": "offline-pair", "boot_s": 0}
    bridge_token = tmp_path / "bridge-token"
    bridge_token.write_text("offline-test-capability")
    bridge_token.chmod(0o600)
    gateway_token = tmp_path / "gateway-token"
    gateway_token.write_text("offline-test-gateway")
    gateway_ready = tmp_path / "gateway-ready.json"
    gateway_ready.write_text(json.dumps({
        "model": "gpt-6-astra",
        "base_url": "http://127.0.0.1:1/v1", "decisions_url": "http://127.0.0.1:1/v1/decisions",
        "decisions_auth_provider": "offline-test", "token_file": str(gateway_token),
    }))

    def rpc(method, **kwargs):
        calls.append((method, kwargs))
        if method == "start":
            return initial
        if method == "close":
            return {"success": False}
        assert method == "status"
        return {"success": False}

    class Surface:
        def __init__(self, *args):
            captured['surface_primitives'] = args[2]
            self._metadata = {"surface_manifest": {"protocol": "offline-test"}}
            self.executions_used = 0
            self.calls = 0

        @property
        def metadata(self):
            return self._metadata

        def close(self, **kwargs):
            pass

        def write_ledger(self):
            pass

    backend = episode.RemoteBackend("http://127.0.0.1:1", "offline-episode", "offline-test-capability")
    monkeypatch.setattr(backend, "rpc", rpc)
    monkeypatch.setattr(episode, "RemoteBackend", lambda *args: backend)
    def robot(*args, **kwargs):
        captured['robot_primitives'] = kwargs['primitives']
        return SimpleNamespace(state=lambda: None)

    monkeypatch.setitem(sys.modules, "pyrualean.robocasa", SimpleNamespace(
        RobocasaRobot=robot))
    monkeypatch.setitem(sys.modules, "pyrualean.prompt", SimpleNamespace(TaskCard=lambda **kwargs: SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "pyrualean.sdk_ptc_surface", SimpleNamespace(
        SdkPtcSurface=Surface, HostControlServer=lambda *args: SimpleNamespace(
            start=lambda: str(tmp_path / "offline-socket"), close=lambda: None)))
    monkeypatch.setitem(sys.modules, "pyrualean.mcp_server", SimpleNamespace(
        ArmMcpServer=lambda *args, **kwargs: SimpleNamespace(start=lambda: "http://127.0.0.1:1", stop=lambda: None)))
    monkeypatch.setitem(sys.modules, "pyrualean.robot_service", SimpleNamespace(canonical_json=json.dumps))
    monkeypatch.setattr(episode, "ThreadingHTTPServer", lambda *args: SimpleNamespace(
        server_port=1, serve_forever=lambda: None, shutdown=lambda: None, server_close=lambda: None))
    monkeypatch.setattr(episode, "prompt_for", lambda *args: "unchanged main prompt")
    tools = [{"name": "state", "inputSchema": {"type": "object"}}]
    monkeypatch.setattr(episode, "interface_tools", lambda *args: tools)
    monkeypatch.setenv("DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS", "14999")
    monkeypatch.setenv("DSH_PTC_SYSTEM1_STEREO_OBSERVATION", "1")
    monkeypatch.setenv("UNRELATED_ENV_MUST_NOT_LEAK", "not-for-child")
    monkeypatch.setenv("PYRUALEAN_CODE_EVOLUTION_LOW", "1")

    def popen(command, **kwargs):
        captured.update(argv=command, environment=kwargs["env"],
                        provenance=json.loads((tmp_path / "episode" / "command.json").read_text()))
        output = Path(command[command.index("--out") + 1])
        output.write_text(json.dumps({"status": "completed", "errors": []}))
        return SimpleNamespace(pid=1, poll=lambda: 0, wait=lambda **kwargs: 0)

    monkeypatch.setattr(episode.subprocess, "Popen", popen)
    args = SimpleNamespace(monitor="admission", candidate_wait_ms=None, evolution="none", stereo_observation=False,
                           out=tmp_path / "episode", bridge_token_file=bridge_token,
                           simulator_url="http://127.0.0.1:1", episode="offline-episode", arm="offline-arm",
                           variant="reg-ts", task="PrepareCoffee", seed=1, gateway_ready=gateway_ready,
                           system1_backend="openai-decisions", launch=tmp_path / "launch.js", patch=[],
                           max_env_steps=1200, budget_s=180, max_turns=40, max_executions=40,
                           extra_prompt="", node=tmp_path / "node", code_repo=None)
    return SimpleNamespace(args=args, backend=backend, calls=calls, captured=captured, initial=initial, tools=tools)


@pytest.mark.parametrize("monitor,requested,evolution,expected", [
    ("admission", None, "none", 2000),
    ("admission", 0, "none", 0),
    ("admission", 6000, "none", 6000),
    ("admission", 15000, "none", 15000),
    ("none", None, "none", None),
    ("text", None, "none", None),
    ("vision", None, "none", None),
    ("vision", None, "full", None),
])
def test_episode_explicit_wait_environment_and_provenance(episode_launch, monitor, requested, evolution, expected):
    launch = episode_launch
    args = launch.args
    args.monitor, args.candidate_wait_ms, args.evolution = monitor, requested, evolution
    assert episode.run(args) == 0
    assert launch.calls == [("start", {"task": "PrepareCoffee", "suite": "target", "seed": 1,
                                      "max_env_steps": 1200}), ("status", {}), ("close", {})]
    env = launch.captured["environment"]
    provenance = launch.captured["provenance"]
    assert provenance["argv"] == launch.captured["argv"]
    assert provenance.get("candidate_wait_ms") == expected
    assert "UNRELATED_ENV_MUST_NOT_LEAK" not in env
    assert "DSH_PTC_SYSTEM1_STEREO_OBSERVATION" not in env
    assert launch.backend.snapshot_cameras == ()
    if expected is None:
        assert "DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS" not in env
        assert "candidate_wait_ms" not in provenance
    else:
        assert env["DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS"] == str(expected)
        assert "DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS" in provenance["environment_keys"]
    assert env["DSH_PTC_SYSTEM1_ADMISSION"] == ("1" if monitor == "admission" else "0")
    assert env["DSH_CODE_EVOLUTION_STREAMING"] == ("0" if evolution == "full" else "1")
    assert env["DSH_CODE_EVOLUTION_LEGACY_BARRIERS"] == ("1" if evolution == "full" else "0")
    record = json.loads((args.out / "episode.json").read_text())
    assert record["errors"] == []
    assert record.get("candidate_wait_ms") == expected
    if expected is None:
        assert "candidate_wait_ms" not in record
    for value in (record, provenance):
        assert "stereo_observation" not in value and "snapshot_cameras" not in value
    ready = json.loads((args.out / "control" / "ready.json").read_text())
    assert ready["prompt"] == "unchanged main prompt"
    assert ready["surface_manifest"]["interface"]["tools"] == launch.tools
    assert "candidate_wait_ms" not in ready


@pytest.mark.parametrize("variant", ["reg-ts", "reg-py-json"])
def test_episode_stereo_negotiation_and_child_environment_are_explicit(episode_launch, variant):
    launch = episode_launch
    launch.args.stereo_observation = True
    launch.args.variant = variant
    launch.initial["snapshot_cameras"] = ["agentview_right"]
    assert launch.backend.snapshot_cameras == ()
    assert episode.run(launch.args) == 0
    assert launch.calls == [("start", {"task": "PrepareCoffee", "suite": "target", "seed": 1,
                                      "max_env_steps": 1200, "stereo_observation": True}),
                            ("status", {}), ("close", {})]
    assert launch.backend.snapshot_cameras == ("agentview_right",)
    env = launch.captured["environment"]
    assert env["DSH_PTC_SYSTEM1_STEREO_OBSERVATION"] == "1"
    assert env["DSH_PTC_SYSTEM1_ADMISSION"] == "1"
    assert env["PYRUALEAN_DSH_PTC_VARIANT"] == variant
    assert "DSH_PTC_SYSTEM1_RESOLUTION" not in env
    record = json.loads((launch.args.out / "episode.json").read_text())
    for value in (record, launch.captured["provenance"]):
        assert value["stereo_observation"] is True
        assert value["snapshot_cameras"] == ["agentview", "wrist", "agentview_right"]
    assert record["errors"] == []
    assert record["pair_hash"] == "offline-pair"
    assert json.loads((launch.args.out / "initial.json").read_text()) == launch.initial
    ready = json.loads((launch.args.out / "control" / "ready.json").read_text())
    assert ready["prompt"] == "unchanged main prompt" and ready["images"] == []
    assert ready["surface_manifest"]["interface"]["tools"] == launch.tools
    assert "stereo_observation" not in ready and "snapshot_cameras" not in ready


@pytest.mark.parametrize("advertised", [
    None, [], "agentview_right", ["wrist"], ["agentview_right", "wrist"],
    ["agentview_right", "agentview_right"], {"agentview_right": True},
])
def test_episode_rejects_stereo_negotiation_mismatch_before_model_submission(episode_launch, advertised):
    launch = episode_launch
    launch.args.stereo_observation = True
    if advertised is not None:
        launch.initial["snapshot_cameras"] = advertised
    assert episode.run(launch.args) == 1
    assert [method for method, _ in launch.calls] == ["start", "close"]
    assert launch.backend.snapshot_cameras == ()
    assert "argv" not in launch.captured
    assert not (launch.args.out / "control" / "ready.json").exists()
    record = json.loads((launch.args.out / "episode.json").read_text())
    assert record["status"] == "infrastructure_error"
    assert record["errors"] == ["ValueError: Bridge snapshot camera negotiation mismatch"]


def test_episode_rejects_unsolicited_stereo_capability(episode_launch):
    launch = episode_launch
    launch.initial["snapshot_cameras"] = ["agentview_right"]
    assert episode.run(launch.args) == 1
    assert [method for method, _ in launch.calls] == ["start", "close"]
    assert "stereo_observation" not in launch.calls[0][1]
    assert launch.backend.snapshot_cameras == ()
    assert "argv" not in launch.captured


@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("variant", ["reg-ts", "reg-py-json"])
def test_episode_cli_stereo_boolean_is_explicit(tmp_path, monkeypatch, stereo, variant):
    captured = []
    monkeypatch.setattr(episode, "run", lambda args: captured.append(args) or 0)
    argv = ["--simulator-url", "http://127.0.0.1:1", "--episode", "test", "--arm", "test",
            "--variant", variant, "--monitor", "admission"]
    for name in ("bridge-token-file", "gateway-ready", "launch", "node", "out"):
        argv.extend(["--" + name, str(tmp_path / name)])
    if stereo:
        argv.append("--stereo-observation")
    with pytest.raises(SystemExit) as error:
        episode.main(argv)
    assert error.value.code == 0
    assert len(captured) == 1 and captured[0].stereo_observation is stereo


@pytest.mark.parametrize("monitor,extra", [
    ("none", []), ("text", []), ("vision", []), ("admission", ["false"]),
])
def test_episode_cli_rejects_stereo_misuse_before_dispatch(tmp_path, monkeypatch, monitor, extra):
    monkeypatch.setattr(episode, "run", lambda args: pytest.fail("Invalid stereo condition reached dispatch"))
    argv = ["--simulator-url", "http://127.0.0.1:1", "--episode", "test", "--arm", "test",
            "--variant", "reg-ts", "--monitor", monitor, "--stereo-observation", *extra]
    for name in ("bridge-token-file", "gateway-ready", "launch", "node", "out"):
        argv.extend(["--" + name, str(tmp_path / name)])
    with pytest.raises(SystemExit) as error:
        episode.main(argv)
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("value", [None, 0, 1, "true", "false", [], {}])
def test_episode_programmatic_stereo_requires_boolean(tmp_path, value):
    args = SimpleNamespace(stereo_observation=value, out=tmp_path / "out")
    with pytest.raises(ValueError, match="must be a boolean"):
        episode.run(args)
    assert not args.out.exists()


@pytest.mark.parametrize("monitor,variant", [
    ("none", "reg-ts"), ("text", "reg-ts"), ("vision", "reg-ts"),
    ("admission", "inj-ts"), ("admission", "reg-py-numpy"), ("admission", ["reg-ts", "reg-py-json"]),
])
def test_episode_programmatic_stereo_misuse_precedes_filesystem_and_services(tmp_path, monitor, variant):
    args = SimpleNamespace(stereo_observation=True, monitor=monitor, variant=variant, out=tmp_path / "out")
    with pytest.raises(ValueError, match="--stereo-observation requires"):
        episode.run(args)
    assert not args.out.exists()


def test_stereo_cordis_options_preserve_default_and_native_camera_order():
    patch = Path(__file__).resolve().parents[2] / "packages" / "dsh-ptc-system1" / "cordis.patch.yml"
    settings = [line.strip() for line in patch.read_text().splitlines()
                if line.strip().startswith(("resolution:", "maxImages:", "cameras:"))]
    assert settings == [
        "resolution: !!js process.env.DSH_PTC_SYSTEM1_STEREO_OBSERVATION === '1' && 'high' || process.env.DSH_PTC_SYSTEM1_RESOLUTION || 'low'",
        "maxImages: !!js process.env.DSH_PTC_SYSTEM1_STEREO_OBSERVATION === '1' && 3 || 2",
        "cameras: !!js process.env.DSH_PTC_SYSTEM1_STEREO_OBSERVATION === '1' && ['agentview', 'wrist', 'agentview_right'] || undefined",
    ]


@pytest.fixture
def snapshot_backend():
    data = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jZ1sAAAAASUVORK5CYII=")
    value = {"episode": "offline-episode", "step": 1, "camera": "agentview_right", "mimeType": "image/png",
             "data": base64.b64encode(data).decode("ascii"), "sha256": hashlib.sha256(data).hexdigest()}
    response = {"ok": True, "value": value}
    requests = []

    def open_rpc(request, timeout):
        assert request.full_url == "http://127.0.0.1:1/rpc" and timeout == 300
        requests.append(json.loads(request.data))
        return BytesIO(json.dumps(response).encode())

    backend = episode.RemoteBackend("http://127.0.0.1:1", "offline-episode", "offline-test-capability")
    backend.opener = SimpleNamespace(open=open_rpc)
    return SimpleNamespace(backend=backend, value=value, response=response, requests=requests, data=data)


@pytest.mark.parametrize("step", [0, 1])
def test_remote_snapshot_requests_exact_negotiated_step_and_validates_bytes(snapshot_backend, step):
    fixture = snapshot_backend
    assert fixture.backend.snapshot_cameras == ()
    fixture.backend.snapshot_cameras = ("agentview_right",)
    fixture.value["step"] = step
    assert fixture.backend.snapshot_image("agentview_right", step=step) == fixture.data
    assert fixture.requests == [{"op": "snapshot_image", "episode": "offline-episode",
                                 "camera": "agentview_right", "step": step}]


def test_remote_snapshot_requires_negotiated_capability(snapshot_backend):
    with pytest.raises(ValueError, match="not explicitly negotiated"):
        snapshot_backend.backend.snapshot_image("agentview_right", step=1)
    assert snapshot_backend.requests == []


@pytest.mark.parametrize("camera,step", [
    ("agentview", 1), ("wrist", 1), ("robot0_agentview_right", 1), (None, 1),
    ("agentview_right", -1), ("agentview_right", True), ("agentview_right", False),
    ("agentview_right", 1.0), ("agentview_right", "1"), ("agentview_right", None),
])
def test_remote_snapshot_invalid_request_never_reaches_bridge(snapshot_backend, camera, step):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    with pytest.raises(ValueError):
        fixture.backend.snapshot_image(camera, step=step)
    assert fixture.requests == []


@pytest.mark.parametrize("key,value", [
    ("episode", "other"), ("episode", None), ("step", 0), ("step", 2), ("step", True),
    ("step", 1.0), ("step", "1"), ("step", -1), ("camera", "agentview"),
    ("camera", "robot0_agentview_right"), ("mimeType", "image/jpeg"), ("mimeType", None),
    ("sha256", "0" * 64), ("sha256", None), ("sha256", 1), ("data", "%%%"),
    ("data", ""), ("data", None), ("data", 1),
])
def test_remote_snapshot_rejects_wrong_identity_or_integrity(snapshot_backend, key, value):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    fixture.value[key] = value
    with pytest.raises(ValueError):
        fixture.backend.snapshot_image("agentview_right", step=1)
    assert len(fixture.requests) == 1


@pytest.mark.parametrize("field", ["episode", "step", "camera", "mimeType", "data", "sha256"])
def test_remote_snapshot_requires_every_identity_and_integrity_field(snapshot_backend, field):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    del fixture.value[field]
    with pytest.raises(ValueError):
        fixture.backend.snapshot_image("agentview_right", step=1)


@pytest.mark.parametrize("value", [None, [], "snapshot_image_error"])
def test_remote_snapshot_rejects_malformed_value(snapshot_backend, value):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    fixture.response["value"] = value
    with pytest.raises(ValueError, match="identity mismatch"):
        fixture.backend.snapshot_image("agentview_right", step=1)


def test_remote_snapshot_checks_encoded_bound_before_decoding(snapshot_backend, monkeypatch):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    fixture.value["data"] = "A" * (4 * ((episode.SNAPSHOT_IMAGE_MAX_BYTES + 2) // 3) + 4)
    monkeypatch.setattr(episode.base64, "b64decode", lambda *args, **kwargs: pytest.fail("Oversized snapshot was decoded"))
    with pytest.raises(ValueError, match="byte bound"):
        fixture.backend.snapshot_image("agentview_right", step=1)


def test_remote_snapshot_checks_decoded_bound(snapshot_backend, monkeypatch):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    monkeypatch.setattr(episode, "SNAPSHOT_IMAGE_MAX_BYTES", len(fixture.data) - 1)
    with pytest.raises(ValueError, match="bounded PNG"):
        fixture.backend.snapshot_image("agentview_right", step=1)


def test_remote_snapshot_rejects_non_png_even_with_matching_digest(snapshot_backend):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    data = b"not an image"
    fixture.value.update(data=base64.b64encode(data).decode("ascii"), sha256=hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match="bounded PNG"):
        fixture.backend.snapshot_image("agentview_right", step=1)


@pytest.mark.parametrize("error", ["snapshot_image_error: PermissionError", "snapshot_image_error: LookupError"])
def test_remote_snapshot_bridge_error_is_transparent_and_never_falls_back(snapshot_backend, error):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    fixture.response.update(ok=False, error=error)
    with pytest.raises(RuntimeError, match=error):
        fixture.backend.snapshot_image("agentview_right", step=1)
    assert [request["op"] for request in fixture.requests] == ["snapshot_image"]


@pytest.mark.parametrize("ok", ["false", "true", 1, False, None])
def test_remote_snapshot_requires_literal_rpc_success(snapshot_backend, ok):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    fixture.response["ok"] = ok
    with pytest.raises(RuntimeError, match="Bridge response lacks success"):
        fixture.backend.snapshot_image("agentview_right", step=1)
    assert [request["op"] for request in fixture.requests] == ["snapshot_image"]


@pytest.mark.parametrize("status", [401, 403, 500])
def test_remote_snapshot_rejects_http_error_even_with_success_envelope(snapshot_backend, status):
    fixture = snapshot_backend
    fixture.backend.snapshot_cameras = ("agentview_right",)
    message = "snapshot_image_error: PermissionError"
    fixture.response["error"] = message

    def denied(request, timeout):
        fixture.requests.append(json.loads(request.data))
        raise episode.HTTPError(request.full_url, status, "Denied", None,
                                BytesIO(json.dumps(fixture.response).encode()))

    fixture.backend.opener = SimpleNamespace(open=denied)
    with pytest.raises(RuntimeError, match=message) as error:
        fixture.backend.snapshot_image("agentview_right", step=1)
    assert isinstance(error.value.__cause__, episode.HTTPError)
    assert error.value.__cause__.code == status
    assert [request["op"] for request in fixture.requests] == ["snapshot_image"]


@pytest.mark.parametrize("flag", ["--max-turns", "--max-executions"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "nan", "true"])
def test_episode_invalid_call_limits_never_dispatch(tmp_path, monkeypatch, flag, value):
    monkeypatch.setattr(episode, "run", lambda args: pytest.fail("Invalid call limit reached dispatch"))
    argv = ["--simulator-url", "http://127.0.0.1:1", "--episode", "test", "--arm", "test",
            "--variant", "reg-ts", flag, value]
    for name in ("bridge-token-file", "gateway-ready", "launch", "node", "out"):
        argv.extend(["--" + name, str(tmp_path / name)])
    with pytest.raises(SystemExit) as error:
        episode.main(argv)
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("field", ["max_turns", "max_executions"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "2", float("nan")])
def test_episode_programmatic_invalid_call_limits_precede_services(tmp_path, field, value):
    args = SimpleNamespace(monitor="none", max_turns=100, max_executions=100, out=tmp_path / "out")
    setattr(args, field, value)
    with pytest.raises(ValueError):
        episode.run(args)
    assert not args.out.exists()


@pytest.mark.parametrize("flag", ["--max-turns", "--max-executions"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_matrix_invalid_call_limits_do_not_create_or_dispatch_a_wave(tmp_path, monkeypatch, flag, value):
    import matrix

    monkeypatch.setattr(matrix.subprocess, "run", lambda *args, **kwargs: pytest.fail("Invalid wave dispatched"))
    argv = ["matrix", "--simulator-url", "http://127.0.0.1:1", "--variant", "reg-ts",
            "--arms", "native-ptc", flag, value]
    for name in ("bridge-token-file", "gateway-ready", "baseline-root", "candidate-root", "node", "model-patch", "out"):
        argv.extend(["--" + name, str(tmp_path / name)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        matrix.main()
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize('evolution', ['none', 'full', 'streaming'])
@pytest.mark.parametrize('enabled', [None, False, True, 1, 'true'])
def test_episode_forwards_low_only_for_explicit_enabled_code_evolution(episode_launch, evolution, enabled):
    launch = episode_launch
    launch.args.evolution = evolution
    gateway = json.loads(launch.args.gateway_ready.read_bytes())
    if enabled is not None:
        gateway['code_evolution_low'] = enabled
    gateway['main_reasoning_effort'] = 'high'
    launch.args.gateway_ready.write_text(json.dumps(gateway))
    assert episode.run(launch.args) == 0
    env = launch.captured['environment']
    assert env['PYRUALEAN_MODEL_REASONING_EFFORT'] == 'high'
    assert env['DSH_PTC_SYSTEM1_REASONING'] == 'high'
    assert env['DSH_CODE_EVOLUTION_SUBAGENT_REASONING'] == 'high'
    if enabled is True and evolution != 'none':
        assert env['PYRUALEAN_CODE_EVOLUTION_LOW'] == '1'
        assert 'PYRUALEAN_CODE_EVOLUTION_LOW' in launch.captured['provenance']['environment_keys']
    else:
        assert 'PYRUALEAN_CODE_EVOLUTION_LOW' not in env


def _full_reply():
    return dict(primitives='full', no_vla=False, vla_enabled=True,
                rldx_profile=dict(model_manifest_sha256='a' * 64, max_chunks=40,
                                  action_steps_per_chunk=8, settle_patience=999))


@pytest.mark.parametrize('variant', ['reg-ts', 'reg-py-json'])
def test_episode_full_negotiation_binds_every_host_surface(episode_launch, variant):
    launch = episode_launch
    launch.args.primitives, launch.args.variant = 'full', variant
    reply = _full_reply()
    launch.initial.update(reply)
    assert episode.run(launch.args) == 0
    assert launch.calls == [('start', {'task': 'PrepareCoffee', 'suite': 'target', 'seed': 1,
                                       'max_env_steps': 1200, 'primitives': 'full'}),
                            ('status', {}), ('close', {})]
    assert launch.backend.primitives == 'full'
    assert launch.backend.rldx_profile == reply['rldx_profile']
    assert launch.captured['robot_primitives'] == launch.captured['surface_primitives'] == 'full'
    record = json.loads((launch.args.out / 'episode.json').read_text())
    ready = json.loads((launch.args.out / 'control/ready.json').read_text())
    assert record['no_vla'] is False and ready['vla_enabled'] is True
    for value in (record, ready, ready['surface_manifest'], launch.captured['provenance']):
        assert value['rldx_profile'] == reply['rldx_profile']


@pytest.mark.parametrize('change', ['legacy', 'mode', 'enabled', 'no_vla', 'missing_profile', 'limits'])
def test_episode_refuses_full_bridge_mismatch_before_robot_or_host(episode_launch, change):
    launch = episode_launch
    launch.args.primitives = 'full'
    reply = _full_reply()
    if change == 'legacy':
        reply = {}
    elif change == 'mode':
        reply['primitives'] = 'no-vla'
    elif change == 'enabled':
        reply['vla_enabled'] = False
    elif change == 'no_vla':
        reply['no_vla'] = True
    elif change == 'missing_profile':
        del reply['rldx_profile']
    else:
        reply['rldx_profile']['max_chunks'] = 70
    launch.initial.update(reply)
    assert episode.run(launch.args) == 1
    assert [method for method, _ in launch.calls] == ['start', 'close']
    assert 'robot_primitives' not in launch.captured and 'argv' not in launch.captured
    assert launch.backend.primitives == 'no-vla'
    assert not (launch.args.out / 'control/ready.json').exists()


@pytest.mark.parametrize('field', ['primitives', 'no_vla', 'vla_enabled', 'rldx_profile'])
def test_episode_default_rejects_unsolicited_full_capability(episode_launch, field):
    launch = episode_launch
    launch.initial[field] = _full_reply()[field]
    assert episode.run(launch.args) == 1
    assert 'primitives' not in launch.calls[0][1]
    assert 'robot_primitives' not in launch.captured and 'argv' not in launch.captured


@pytest.mark.parametrize('primitives', ['no-vla', 'full'])
def test_prompt_uses_selected_knowledge_without_false_no_vla_claim(monkeypatch, primitives):
    from pyrualean import prompt as native_prompt

    seen = []
    def knowledge(robot, *, primitives):
        seen.append((robot, primitives))
        return 'selected native knowledge'
    monkeypatch.setattr(native_prompt, 'knowledge_text', knowledge)
    card = SimpleNamespace(render=lambda: 'benchmark predicate is authoritative')
    surface = SimpleNamespace(metadata={'surface_manifest': {'api_reference': 'documented API'}})
    text = prompt_for(card, surface, 'reg-ts', '', primitives)
    assert seen == [('robocasa', primitives)]
    assert ('No VLA is available.' in text) == (primitives == 'no-vla')
    assert ('frozen RLDX-1 VLA is available' in text) == (primitives == 'full')
    assert "Only the environment's success flag establishes task success" in text


@pytest.mark.parametrize('primitives', [None, 'no-vla', 'full'])
def test_episode_cli_primitives_are_explicit(tmp_path, monkeypatch, primitives):
    seen = []
    monkeypatch.setattr(episode, 'run', lambda args: seen.append(args.primitives) or 0)
    argv = ['--simulator-url', 'http://127.0.0.1:1', '--episode', 'test', '--arm', 'test', '--variant', 'reg-ts']
    for name in ('bridge-token-file', 'gateway-ready', 'launch', 'node', 'out'):
        argv.extend(['--' + name, str(tmp_path / name)])
    if primitives is not None:
        argv.extend(['--primitives', primitives])
    with pytest.raises(SystemExit) as error:
        episode.main(argv)
    assert error.value.code == 0 and seen == [primitives or 'no-vla']


@pytest.mark.parametrize('name', ['rldx_skill', 'rldx_arm'])
def test_remote_backend_refuses_full_names_without_negotiation(name):
    backend = episode.RemoteBackend('http://127.0.0.1:1', 'offline', 'unused')
    calls = []
    backend.rpc = lambda *args, **kwargs: calls.append((args, kwargs)) or {'step': 1}
    with pytest.raises(ValueError, match='no-VLA'):
        backend.execute_tool(name, {})
    assert calls == []
    backend.primitives = 'full'
    assert backend.execute_tool(name, {}) == {'step': 1}
    assert calls == [(('execute',), {'name': name, 'arguments': {}})]
