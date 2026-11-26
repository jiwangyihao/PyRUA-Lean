"""Consumer-edge tests for T3; no simulator, model, server or SDK process starts."""
from __future__ import annotations

import copy
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.harness2 import t3_episode as episode
from evaluation.harness2 import t3_surfaces as surfaces


def specification(variant="reg-ts", cap=40, robot="robotwin"):
    benchmark = "robocasa_composite" if robot == "robocasa" else robot
    case = dict(case_id="paired-1-" + variant, instance_id="paired-1", benchmark=benchmark,
                task="stack_blocks" if robot == "robodojo_xpl_rgb" else "beat_block_hammer",
                seed=7, evaluation_seed=0 if robot == "robodojo_xpl_rgb" else None,
                layout_id=7 if robot == "robodojo_xpl_rgb" else None,
                dimension=None, appearance="standard", model="gpt-6-astra", variant=variant, repeat=0)
    boot = {"eval_seed": 0} if robot == "robodojo_xpl_rgb" else {"vla_enabled": False}
    return dict(schema="t3-episode-spec-v1", case=case, execution_id="execution-1",
                protocol_sha256="a" * 64,
                runtime=dict(robot=robot, python=sys.executable, rpent_root=None,
                             cell=dict(task=case["task"], seed=7, suite="arx_x5" if robot == "robodojo_xpl_rgb" else "demo_randomized"),
                             boot_options=boot, sdk={}),
                model_route=dict(provider="sub2api", base_url="http://127.0.0.1:12345/v1",
                                 capability_file="/private/model-capability",
                                 capability_binding={"execution_id": "execution-1", "model": "gpt-6-astra"}),
                limits=dict(max_turns=cap, max_executions=cap, policy_seconds=7200,
                            startup_seconds=900, shutdown_seconds=600))


def candidate(spec, success=False):
    mode = "direct" if spec["case"]["variant"] == "native" else "ptc"
    worker = dict(case=copy.deepcopy(spec["case"]), execution_id=spec["execution_id"],
                  protocol_sha256=spec["protocol_sha256"], limits=spec["limits"], errors=[],
                  ownership=dict(admission_closed=True, drained=True, servers_stopped=True,
                                 simulator_stopped=True), observed_environment_success=success,
                  score=None, surface_digest="b" * 64, executions=0, primitive_calls=0,
                  sdk_exit_code=0, policy_wall_s=5, policy_deadline_ms=7200000)
    policy = dict(episode_id=spec["execution_id"], session_id="native-session", mode=mode,
                  surface_digest=worker["surface_digest"], startup_verified=True,
                  counts=dict(admitted_generations=1, executions=0),
                  ptc_runtime={"variant": spec["case"]["variant"]},
                  mcp_fiber_disposal={"state": "settled", "error": None})
    host = dict(schema="pyrualean-dsh-result-v2", episode_id=spec["execution_id"],
                session_id="native-session", mode=mode, status="completed", errors=[],
                policy=policy, cleanup={"host_closed": True}, exit_code=0,
                requested_route=dict(provider="atomic-relay", model=spec["case"]["model"], reasoning="high"))
    attempts = [dict(generation_budget_charged=True, usage_status="reported", usage=dict(
        input_tokens=10, output_tokens=3, input_tokens_details={"cached_tokens": 2},
        output_tokens_details={"reasoning_tokens": 1}))]
    relay = dict(execution_id=spec["execution_id"], model=spec["case"]["model"], generations=1,
                 failed=False, records=[dict(path="/v1/responses", model=spec["case"]["model"],
                                            request_sha256="c" * 64, attempts=attempts)])
    evidence = dict(local_complete=True, gateway_pending=True)
    return worker, host, relay, evidence


@pytest.mark.parametrize("variant", episode.VARIANTS)
@pytest.mark.parametrize("cap", [40, 100])
def test_spec_preserves_configured_variant_and_limits(variant, cap):
    spec = specification(variant, cap)
    assert episode.validate_spec(spec) is spec
    assert spec["limits"]["max_executions"] == cap
    assert spec["case"]["variant"] == variant


def test_rejects_budget_relabel_and_cross_execution_capability():
    spec = specification()
    spec["limits"]["max_executions"] = 100
    with pytest.raises(ValueError, match="same generation"):
        episode.validate_spec(spec)
    spec = specification()
    spec["model_route"]["capability_binding"]["execution_id"] = "another-execution"
    with pytest.raises(ValueError, match="bound to this execution"):
        episode.validate_spec(spec)


@pytest.mark.parametrize("variant", episode.VARIANTS)
@pytest.mark.parametrize("cap", [40, 100])
def test_actual_surfaces_preserve_variant_budget_and_missing_done(tmp_path, variant, cap):
    from pyrualean.prompt import TaskCard
    from pyrualean.robots import get_adapter

    adapter = get_adapter("robodojo_xpl_rgb")
    card = TaskCard(suite="arx_x5", task="stack_blocks", seed=7,
                    task_language="Stack the blocks", object_names=[], robot=adapter.name)
    spec = specification(variant, cap, "robodojo_xpl_rgb")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    surface, robo, arm, metadata, prompt = surfaces.create_surface(
        adapter, card, SimpleNamespace(), tmp_path, workspace, spec, threading.Event())
    manifest = metadata["surface_manifest"]
    assert "done" in robo.ABSENT_MEMBERS
    assert str(cap) in prompt
    if variant == "native":
        assert manifest["mode"] == "direct"
        assert [tool["name"] for tool in surface.get_tools_spec()] == ["python", "finish"]
        assert manifest["interface"] == {"name": "registered", "tools": ["finish", "python"]}
        assert arm.max_turns == cap
    else:
        assert manifest["mode"] == "ptc"
        assert [tool["name"] for tool in surface.get_tools_spec()] == ["robot_call", "robot_get", "finish"]
        assert surface.max_executions == cap
        assert "done" not in surface.properties
        if variant == "per-call":
            assert "interface" not in manifest
            assert "mcp__pyrualean__robot_call" in prompt
        else:
            interface = manifest["interface"]
            assert "done" not in {tool["name"] for tool in interface["tools"]}
            assert interface["name"] == ("injected" if variant == "inj-ts" else "registered")
            assert interface["data_mode"] == ("ndarray" if variant == "reg-py-numpy" else "json")
            assert "intentionally has no done" in prompt
    surface.drain(timeout_s=1)


@pytest.mark.parametrize("raw", [None, 0, 1, "false", "true", [], {}])
def test_malformed_backend_verdict_never_becomes_boolean(raw):
    def forbidden_solved():
        raise AssertionError("Malformed raw verdict must not be bool-coerced")

    backend = SimpleNamespace(toolkit=SimpleNamespace(
        _primitives=SimpleNamespace(status=lambda: {"eval_success": raw})), solved=forbidden_solved)
    verdict = episode.final_verdict(backend, "robotwin")
    assert verdict["success"] is None


@pytest.mark.parametrize("success", [False, True])
def test_boolean_backend_verdict_not_model_finish(success):
    backend = SimpleNamespace(toolkit=SimpleNamespace(
        _primitives=SimpleNamespace(status=lambda: {"eval_success": success})), solved=lambda: success)
    assert episode.final_verdict(backend, "robotwin")["success"] is success
    spec = specification()
    worker, host, relay, evidence = candidate(spec, success)
    worker["finish"] = {"status": "success" if not success else "failure"}
    outcome = episode.normalize(spec, worker, host, relay, [], evidence, 5)
    assert outcome["status"] == "unverified"
    assert outcome["candidate_status"] == "valid"
    assert outcome["environment_success"] is None
    assert outcome["observed_environment_success"] is success
    evidence["gateway_pending"] = False
    outcome = episode.normalize(spec, worker, host, relay, [], evidence, 5)
    assert outcome["status"] == "valid"
    assert outcome["environment_success"] is success


@pytest.mark.parametrize("raw", [None, "false", 0, 1])
def test_normalizer_rejects_unobserved_verdict_even_with_finish(raw):
    spec = specification()
    worker, host, relay, evidence = candidate(spec, raw)
    worker["finish"] = {"status": "success"}
    outcome = episode.normalize(spec, worker, host, relay, [], evidence, 5)
    assert outcome["status"] == "infrastructure_error"
    assert outcome["environment_success"] is None
    assert outcome["score"] is None


def test_robodojo_final_verdict_absent_or_abandoned_stays_unknown():
    for raw in (None, {}, {"success": True, "abandoned": True}, {"success": "false"}):
        toolkit = SimpleNamespace(_primitives=SimpleNamespace(env=SimpleNamespace(bridge=SimpleNamespace(over=raw))))
        backend = SimpleNamespace(toolkit=toolkit, final_verdict=lambda: True)
        assert episode.final_verdict(backend, "robodojo_xpl_rgb")["success"] is None


def test_infrastructure_error_not_scored_despite_boolean_success():
    spec = specification()
    worker, host, relay, evidence = candidate(spec, True)
    host["errors"] = [{"phase": "sdk", "name": "ConnectionError"}]
    outcome = episode.normalize(spec, worker, host, relay, [], evidence, 5)
    assert outcome["status"] == "infrastructure_error"
    assert outcome["observed_environment_success"] is True
    assert outcome["environment_success"] is None


def test_runtime_variant_and_actual_execution_counts_must_match():
    spec = specification("reg-ts-persist", 100)
    worker, host, relay, evidence = candidate(spec)
    host["policy"]["ptc_runtime"]["variant"] = "reg-ts"
    worker["executions"] = 2
    outcome = episode.normalize(spec, worker, host, relay, [], evidence, 5)
    assert outcome["status"] == "infrastructure_error"
    assert any("interface variant" in error for error in outcome["errors"])
    assert any("execution counts" in error for error in outcome["errors"])


def test_exact_policy_timeout_cancellation_is_not_an_infrastructure_failure():
    spec = specification()
    worker, host, relay, evidence = candidate(spec)
    host.update(status="timeout", exit_code=124)
    worker["sdk_exit_code"] = 124
    relay["failed"] = True
    row = relay["records"][0]
    row.update(cancelled="request_deadline", request_deadline_ms=worker["policy_deadline_ms"],
               error_type="TimeoutError")
    row["attempts"] = [dict(generation_budget_charged=True, usage_status="unknown",
                            error_type="TimeoutError", ended_at=worker["policy_deadline_ms"] / 1000)]
    outcome = episode.normalize(spec, worker, host, relay, [], evidence, 7200)
    assert outcome["candidate_status"] == "valid"
    assert outcome["usage"]["input_tokens"] is None
    assert outcome["usage"]["missing_attempts"] == 1
    row["attempts"][0]["ended_at"] -= 100
    outcome = episode.normalize(spec, worker, host, relay, [], evidence, 7200)
    assert outcome["status"] == "infrastructure_error"


def test_unknown_usage_is_never_zero_filled():
    _, _, relay, _ = candidate(specification())
    totals = episode.usage_totals(relay["records"])
    assert totals == dict(input_tokens=10, cached_input_tokens=2, output_tokens=3, reasoning_tokens=1,
                          observed_cost_usd=None, complete=True, missing_attempts=0)
    relay["records"][0]["attempts"].append(dict(generation_budget_charged=True, usage_status="unknown"))
    totals = episode.usage_totals(relay["records"])
    assert totals["input_tokens"] is None
    assert totals["cached_input_tokens"] is None
    assert totals["output_tokens"] is None
    assert totals["reasoning_tokens"] is None
    assert totals["observed_cost_usd"] is None
    assert totals["complete"] is False
    assert totals["missing_attempts"] == 1


def test_ndarray_roundtrip_preserves_shape_dtype_and_values():
    array = np.arange(24, dtype=">i4").reshape(4, 6)[:, ::2]
    value = {"array": array, "other": [np.float32(1.25), None]}
    wire = surfaces.encode_arrays(value)
    assert set(wire["array"]) == {"__ndarray__", "dtype", "shape"}
    decoded = surfaces.decode_arrays(wire)
    assert decoded["array"].dtype == array.dtype
    np.testing.assert_array_equal(decoded["array"], array)
    assert decoded["other"] == [1.25, None]


@pytest.mark.parametrize("wire", [
    {"__ndarray__": "AAAA", "dtype": "O", "shape": [1]},
    {"__ndarray__": "AA==", "dtype": "<i4", "shape": [2]},
    {"__ndarray__": "AA==", "dtype": "u1", "shape": [-1]},
    {"__ndarray__": "AA==", "dtype": "u1", "shape": [True]},
])
def test_ndarray_contract_rejects_unsafe_or_inconsistent_payloads(wire):
    with pytest.raises((TypeError, ValueError)):
        surfaces.decode_arrays(wire)


def test_credentials_stay_out_of_child_environment_and_public_spec(tmp_path, monkeypatch):
    token = "upstream-sensitive-capability-value"
    monkeypatch.setenv("OPENAI_API_KEY", token)
    monkeypatch.setenv("ATOMIC_RELAY_CAPABILITY", token)
    monkeypatch.setenv("PYRUALEAN_MODEL_API_KEY", token)
    monkeypatch.setenv("HTTP_PROXY", "http://user:" + token + "@proxy")
    spec = specification()
    spec["runtime"]["host_python"] = "/policy-venv/bin/python"
    spec["runtime"]["python"] = "/simulator-venv/bin/python"
    env = episode.child_environment(spec["runtime"], tmp_path)
    assert not any(token in value for value in env.values())
    assert not {"OPENAI_API_KEY", "ATOMIC_RELAY_CAPABILITY", "PYRUALEAN_MODEL_API_KEY", "HTTP_PROXY"} & env.keys()
    assert env["PATH"].split(":")[0] == "/simulator-venv/bin"
    assert env["HOME"] == str(tmp_path / "home")
    assert "capability_file" not in episode.public_spec(spec)["model_route"]
    assert spec["model_route"]["capability_file"] == "/private/model-capability"


def test_private_capability_file_requirements(tmp_path):
    path = tmp_path / "capability"
    path.write_text("one-private-model-capability")
    path.chmod(0o600)
    assert episode.load_capability(path, [tmp_path / "workspace"]) == "one-private-model-capability"
    with pytest.raises(ValueError, match="outside"):
        episode.load_capability(path, [tmp_path])
    path.chmod(0o644)
    with pytest.raises(ValueError, match="owner-private"):
        episode.load_capability(path, [])
    path.chmod(0o600)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(OSError):
        episode.load_capability(link, [])


def test_archive_scan_redacts_capability_but_reports_failure(tmp_path):
    token = "sensitive-model-capability"
    path = tmp_path / "sdk.log"
    # Cross the implementation's scan-chunk boundary.
    path.write_bytes(b"x" * (1024 * 1024 - 5) + token.encode() + b"\n")
    assert episode.redact_leaks(tmp_path, [token]) == ["sdk.log"]
    assert token.encode() not in path.read_bytes()
    assert b"[REDACTED]" in path.read_bytes()


def test_official_dojo_score_uses_layout_id_not_detail_key(tmp_path):
    spec = specification(robot="robodojo_xpl_rgb")
    robot_out = tmp_path / "robot"
    bench = robot_out / "bench"
    result_dir = bench / "eval_result" / "RoboDojo" / "stack_blocks" / "PyRUA_Lean" / "arx_x5" / "0_info" / "run-1"
    result_dir.mkdir(parents=True)
    episode.save(robot_out / "host.json", dict(bench=str(bench), run_id="run-1", eval_seed=0, layout=7))
    episode.save(tmp_path / "dojo-selection.json", dict(run_id="run-1", task_name="stack_blocks", eval_seed=0,
                                                       policy_name="PyRUA_Lean", save_dir=str(result_dir)))
    episode.save(result_dir / "_result.json", dict(details={"0": {"layout_id": 7, "success": False, "score": 0.5}},
                                                   score=50.0, success_rate=0.0))
    score = episode.dojo_score(robot_out, spec, False)
    assert score["score"] == 0.5
    assert score["source"]["sha256"] == episode.digest_file(result_dir / "_result.json")
    with pytest.raises(ValueError, match="inconsistent"):
        episode.dojo_score(robot_out, spec, True)
