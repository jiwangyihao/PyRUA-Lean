"""Offline prompt and launch contracts; these do not establish natural activation."""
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
def test_episode_explicit_wait_environment_and_provenance(
        tmp_path, monkeypatch, monitor, requested, evolution, expected):
    captured = {}
    calls = []
    bridge_token = tmp_path / "bridge-token"
    bridge_token.write_text("offline-test-capability")
    bridge_token.chmod(0o600)
    gateway_token = tmp_path / "gateway-token"
    gateway_token.write_text("offline-test-gateway")
    gateway_ready = tmp_path / "gateway-ready.json"
    gateway_ready.write_text(json.dumps({
        "base_url": "http://127.0.0.1:1/v1", "decisions_url": "http://127.0.0.1:1/v1/decisions",
        "decisions_auth_provider": "offline-test", "token_file": str(gateway_token),
    }))

    def rpc(method, **kwargs):
        calls.append(method)
        if method == "start":
            return {"card": {"images": {}}, "pair_hash": "offline-pair", "boot_s": 0}
        if method == "close":
            return {"success": False}
        assert method == "status"
        return {}

    class Surface:
        def __init__(self, *args):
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

    monkeypatch.setattr(episode, "RemoteBackend", lambda *args: SimpleNamespace(rpc=rpc, cancel=lambda: None))
    monkeypatch.setitem(sys.modules, "pyrualean.robocasa", SimpleNamespace(
        RobocasaRobot=lambda *args, **kwargs: SimpleNamespace(state=lambda: None)))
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
    monkeypatch.setenv("UNRELATED_ENV_MUST_NOT_LEAK", "not-for-child")

    def popen(command, **kwargs):
        captured.update(argv=command, environment=kwargs["env"])
        provenance = json.loads((tmp_path / "episode" / "command.json").read_text())
        assert provenance["argv"] == command
        assert provenance.get("candidate_wait_ms") == expected
        if expected is None:
            assert "candidate_wait_ms" not in provenance
        else:
            assert "DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS" in provenance["environment_keys"]
        output = Path(command[command.index("--out") + 1])
        output.write_text(json.dumps({"status": "completed", "errors": []}))
        return SimpleNamespace(pid=1, poll=lambda: 0, wait=lambda **kwargs: 0)

    monkeypatch.setattr(episode.subprocess, "Popen", popen)
    args = SimpleNamespace(monitor=monitor, candidate_wait_ms=requested, evolution=evolution,
                           out=tmp_path / "episode", bridge_token_file=bridge_token,
                           simulator_url="http://127.0.0.1:1", episode="offline-episode", arm="offline-arm",
                           variant="reg-ts", task="PrepareCoffee", seed=1, gateway_ready=gateway_ready,
                           system1_backend="openai-decisions", launch=tmp_path / "launch.js", patch=[],
                           max_env_steps=1200, budget_s=180, extra_prompt="", node=tmp_path / "node", code_repo=None)
    assert episode.run(args) == 0
    assert calls == ["start", "status", "close"]
    env = captured["environment"]
    assert "UNRELATED_ENV_MUST_NOT_LEAK" not in env
    if expected is None:
        assert "DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS" not in env
    else:
        assert env["DSH_PTC_SYSTEM1_CANDIDATE_WAIT_MS"] == str(expected)
    assert env["DSH_PTC_SYSTEM1_ADMISSION"] == ("1" if monitor == "admission" else "0")
    assert env["DSH_CODE_EVOLUTION_STREAMING"] == ("0" if evolution == "full" else "1")
    assert env["DSH_CODE_EVOLUTION_LEGACY_BARRIERS"] == ("1" if evolution == "full" else "0")
    record = json.loads((args.out / "episode.json").read_text())
    assert record["errors"] == []
    assert record.get("candidate_wait_ms") == expected
    if expected is None:
        assert "candidate_wait_ms" not in record
    ready = json.loads((args.out / "control" / "ready.json").read_text())
    assert ready["prompt"] == "unchanged main prompt"
    assert ready["surface_manifest"]["interface"]["tools"] == tools
    assert "candidate_wait_ms" not in ready
