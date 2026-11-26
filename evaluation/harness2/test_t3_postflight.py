"""Isolated real-contract postflight fixtures; no model, simulator or server starts.

Fixtures use the real frozen normalizer, gateway wire meter and encrypted archive
writer. GPG/tar are exercised locally; none of the live study paths are accessed.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from evaluation.harness2 import t3_archive, t3_episode, t3_gateway, t3_postflight as postflight


SOURCE = Path(t3_episode.__file__).resolve().parents[2]


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(postflight.encoded(value))


@pytest.fixture(scope="module")
def encryption(tmp_path_factory):
    if shutil.which("gpg") is None or shutil.which("tar") is None:
        pytest.skip("Real encrypted archive fixtures require gpg and tar")
    keyring = tmp_path_factory.mktemp("postflight-keyring")
    keyring.chmod(0o700)
    subprocess.run(["gpg", "--homedir", str(keyring), "--batch", "--pinentry-mode", "loopback",
                    "--passphrase", "", "--quick-generate-key", "T3 isolated fixture <fixture@example.invalid>",
                    "rsa2048", "encr", "0"], check=True, capture_output=True)
    keys = subprocess.run(["gpg", "--homedir", str(keyring), "--batch", "--with-colons", "--list-keys"],
                          check=True, capture_output=True, text=True).stdout
    fingerprint = next(line.split(":")[9] for line in keys.splitlines() if line.startswith("fpr:"))
    return keyring, fingerprint


class EpisodeFixture:
    """The first real Dojo example's document/wire shapes, with tiny owned data."""

    def __init__(self, root, encryption, *, benchmark="robotwin", success=False, execution="execution-1",
                 usages=None, compact=False, timeout=False, variant="reg-ts"):
        self.root, self.encryption = root, encryption
        self.episode, self.gateway = root / "episode", root / "gateway"
        self.episode.mkdir(parents=True)
        self.gateway.mkdir()
        robot = "robocasa" if benchmark == "robocasa_composite" else benchmark
        dojo = benchmark == "robodojo_xpl_rgb"
        mode = "direct" if variant == "native" else "ptc"
        case = dict(case_id="case-isolated", instance_id="inst-isolated", benchmark=benchmark,
                    task="pour_liquid_into_cup_random" if dojo else "beat_block_hammer", seed=24,
                    evaluation_seed=1 if dojo else None, layout_id=24 if dojo else None,
                    dimension="Generalization" if dojo else None, appearance="randomized", model="gpt-6.2-astra",
                    variant=variant, repeat=1, max_turns=100, max_executions=100, budget_s=7200)
        if dojo:
            case["suite"] = "arx_x5"
        sdk = dict(root="/frozen/sdk", node="/frozen/sdk/node", launcher="/frozen/sdk/launch.js",
                   manifest_sha256="a" * 64, verification_sha256="b" * 64, release_manifest_sha256="c" * 64)
        self.spec = dict(schema="t3-episode-spec-v1", case=case, execution_id=execution,
                         protocol_sha256="d" * 64,
                         runtime=dict(robot=robot, python="/frozen/python", host_python="/frozen/host-python", rpent_root=None,
                                      cell=dict(task=case["task"], seed=24, suite="arx_x5" if dojo else "demo_randomized"),
                                      boot_options={"eval_seed": 1} if dojo else {"vla_enabled": False}, sdk=sdk),
                         model_route=dict(provider="sub2api62", base_url="http://127.0.0.1:41743/v1",
                                          capability_file="/private/fixture.token",
                                          capability_binding=dict(execution_id=execution, model=case["model"])),
                         limits=dict(max_turns=100, max_executions=100, policy_seconds=7200,
                                     startup_seconds=1800, shutdown_seconds=600))
        self.spec_path = root / "expected-spec.json"
        surface = dict(protocol="pyrualean-dsh-surface-v2", mode=mode, tools=[])
        surface_hash = postflight.sha(t3_episode.canonical(surface).encode())
        host_name = postflight.HOSTS[benchmark]
        worker = dict(schema="t3-worker-evidence-v1", case=case, execution_id=execution,
                      protocol_sha256=self.spec["protocol_sha256"], limits=self.spec["limits"], errors=[], no_replay=True,
                      runtime=dict(host=os.uname().nodename, pid=2147483647, sdk=sdk, adapter=robot,
                                   host_module="pyrualean.hosts." + host_name,
                                   host_file_sha256=postflight.hash_file(SOURCE / "src/pyrualean/hosts" / (host_name + ".py"))["sha256"]),
                      ownership=dict(admission_closed=True, drained=True, servers_stopped=True, simulator_stopped=True),
                      observed_environment_success=success, score=0.25 if dojo else None,
                      surface_digest=surface_hash, executions=1, primitive_calls=1, policy_wall_s=5,
                      sdk_exit_code=124 if timeout else 0, policy_deadline_ms=7200000,
                      finish=dict(status="success" if not success else "stuck", summary="Not a benchmark verdict"))
        policy = dict(schema="pyrualean-dsh-policy-v2", episode_id=execution, session_id="session-isolated", mode=mode,
                      surface_digest=surface_hash, startup_verified=True, counts=dict(admitted_generations=0, executions=1),
                      ptc_runtime={"variant": variant}, mcp_fiber_disposal={"state": "settled", "error": None},
                      absolute_deadline_ms=7200000, effective_deadline_ms=7200000)
        host = dict(schema="pyrualean-dsh-result-v2", episode_id=execution, session_id=policy["session_id"], mode=mode,
                    status="timeout" if timeout else "completed", exit_code=124 if timeout else 0, errors=[],
                    policy=policy, cleanup={"host_closed": True},
                    requested_route=dict(provider="atomic-relay", model=case["model"], reasoning="high"))
        ready = dict(schema="pyrualean-dsh-ready-v2", mode=mode, episode_id=execution,
                     surface_manifest=surface, surface_digest=surface_hash,
                     max_turns=100, max_executions=100, absolute_deadline_ms=7200000, deadline_ms=7200000,
                     prompt="Fixture robot task")
        if mode == "ptc":
            ready["vla_enabled"] = False
        raw_verdict = {"eval_success" if benchmark == "robotwin" else "success": success}
        self.docs = {
            "control/spec.json": t3_episode.public_spec(self.spec),
            "control/ready.json": ready,
            "control/surface.json": dict(protocol="pyrualean-dsh-surface-v2", surface_manifest=surface, surface_digest=surface_hash),
            "control/policy-state.json": policy, "control/host-result.json": host,
            "worker.json": worker,
            "verdict.json": dict(schema="t3-backend-verdict-v1", case=case, execution_id=execution,
                                 success=success, score=None, source="backend-final-verdict", raw=raw_verdict),
            "supervisor.json": dict(schema="t3-supervisor-v1", execution_id=execution, no_replay=True,
                                    source_sha256=postflight.hash_file(SOURCE / "evaluation/harness2/t3_episode.py")["sha256"],
                                    surface_source_sha256=postflight.hash_file(SOURCE / "evaluation/harness2/t3_surfaces.py")["sha256"]),
            "worker-launch.json": dict(execution_id=execution, argv=["/frozen/python"], cwd=str(self.episode)),
            "launch.json": dict(execution_id=execution, model=case["model"], variant=variant, reasoning="high",
                                limits=self.spec["limits"]),
            "owned-processes.json": dict(observed=[dict(pid=2147483647, start_ticks=1)], remaining=[], term_sent=[], kill_sent=[]),
            "robot/systemic-errors.json": [],
        }
        if dojo:
            run_id = "pyrualean-fixture-layout24"
            source = f"robot/bench/eval_result/RoboDojo/{case['task']}/PyRUA_Lean/arx_x5/1_ckpt/{run_id}/_result.json"
            raw_verdict.update(task_name=case["task"], eval_seed=1, layout=24, trial_id=case["task"] + "-" + run_id)
            detail = dict(layout_id=24, success=success, score=worker["score"])
            self.docs[source] = dict(success_rate=1.0 if success else 0.0, eval_time=1, score=25.0, details={"0": detail})
            self.docs["score.json"] = dict(schema="t3-official-score-v1", case=case, execution_id=execution,
                                           score=worker["score"], scale="normalized_0_to_1", detail=detail,
                                           source=dict(path=source, sha256=postflight.sha(postflight.encoded(self.docs[source]))), run_id=run_id)
            self.docs["dojo-selection.json"] = dict(run_id=run_id, save_dir=str(self.episode / Path(source).parent),
                                                    task_name=case["task"], policy_name="PyRUA_Lean", config_name="arx_x5", eval_seed=1)
            self.docs["robot/host.json"] = dict(bench=str(self.episode / "robot/bench"), run_id=run_id, eval_seed=1, layout=24)
            worker["official_score_evidence"] = "score.json"
        usages = usages if usages is not None else [self.usage(100, 10, 3, 1)]
        self.exchanges = []
        self.relay = dict(schema="t3-relay-evidence-v1", execution_id=execution, model=case["model"],
                          generations=len(usages), failed=timeout, exhausted=False, raw_gateway_pending=True, records=[])
        self.docs["relay.json"] = self.relay
        self.docs["model/model-requests.json"] = self.relay["records"]
        policy["counts"]["admitted_generations"] = len(usages)
        for number, usage in enumerate(usages, 1):
            self.exchange(number, usage, timeout=timeout)
        if compact:
            self.exchange(len(usages) + 1, self.usage(300000, 4000, 20, 0), compact=True)
        self.docs["worker.json"]["spec_sha256"] = postflight.sha(postflight.encoded(self.docs["control/spec.json"]))
        self.export_path = root / "node-export.json"
        self.receipt_path, self.outcome_path = root / "postflight.json", root / "valid-outcome.json"
        self.ledger = root / "accepted.jsonl"

    @staticmethod
    def usage(incoming, cached, outgoing, reasoning):
        return dict(input_tokens=incoming, output_tokens=outgoing,
                    input_tokens_details={"cached_tokens": cached}, output_tokens_details={"reasoning_tokens": reasoning})

    def exchange(self, number, usage, *, compact=False, timeout=False):
        execution, model = self.spec["execution_id"], self.spec["case"]["model"]
        rid = "request-" + str(number)
        directory = self.gateway / "raw" / execution / rid
        path = "/v1/responses/compact" if compact else "/v1/responses"
        request = dict(model=model, input=[], stream=not compact)
        response = dict(id=("cmp_" if compact else "resp_") + str(number), model=model, usage=usage,
                        **({"object": "response.compaction", "output": []} if compact else {"status": "completed"}))
        if compact:
            del response["model"]  # Official response.compaction schema need not report it.
        response_raw = postflight.encoded(response) if compact else b"event: response.completed\ndata: " + postflight.encoded(
            {"type": "response.completed", "response": response}) + b"\n"
        if timeout:
            response_raw = b""
        request_raw = postflight.encoded(request)
        attempt = dict(attempt=1, request=number, generation_budget_charged=not compact, upstream_may_have_started=True,
                       status=200, response_bytes=len(response_raw), response_sha256=postflight.sha(response_raw),
                       upstream_complete=not timeout, usage_status="unknown" if timeout else "reported",
                       usage={} if timeout else usage or {}, started_at=7199.0 if timeout else 1.0, ended_at=7200.1 if timeout else 2.0)
        row = dict(schema="coordinated-model-request-v2", request=number, logical_request=number,
                   method="POST", path=path, model=model, upstream_attempts=1, attempts=[attempt],
                   request_sha256=postflight.sha(request_raw), request_bytes=len(request_raw),
                   delivery="failed" if timeout else "complete", request_deadline_ms=7200000 if timeout else 1800000)
        if timeout:
            attempt["error_type"] = "TimeoutError"
            row.update(cancelled="request_deadline", error_type="TimeoutError")
        self.relay["records"].append(row)
        meter = t3_gateway.ResponseMeter("application/json" if compact else "text/event-stream", model)
        meter.feed(response_raw)
        if not timeout:
            meter.finish()
        start = dict(schema="t3-model-request-v1", event="request_started", execution_id=execution, request_id=rid,
                     model=model, path=path, started_unix=1.0, upstream_sent=False, request_complete=False,
                     response_complete=False, request_bytes=0, response_bytes=0, upstream_http_status=None,
                     request_body=str(directory / "request.body"), response_body=str(directory / "response.body"))
        dispatch = dict(start, event="upstream_dispatching", upstream_sent=True, request_complete=True,
                        request_sha256=postflight.sha(request_raw), request_bytes=len(request_raw))
        finish = dict(dispatch, event="request_finished", finished_unix=2.0, automatic_replay=False,
                      response_complete=not timeout, response_bytes=len(response_raw), response_sha256=postflight.sha(response_raw),
                      upstream_http_status=200, response_terminal_seen=meter.terminal_seen,
                      response_id=meter.response_id, reported_model=meter.reported_model, usage=meter.usage)
        if timeout:
            finish["error_type"] = "BrokenPipeError"
        self.exchanges.append(dict(directory=directory, request=request_raw, response=response_raw,
                                   events=[start, dispatch, finish], receipt=finish))

    def materialize(self, *, omit=(), export=True):
        put(self.spec_path, self.spec)
        for name, value in self.docs.items():
            if name not in omit:
                put(self.episode / name, value)
        (self.episode / "prompt.txt").write_text("Fixture robot task")
        put(self.episode / "trace.jsonl", dict(episode=self.spec["execution_id"], event="tools/execute-start",
                                               nested=False, name="run_code", arguments={"code": "await tools.finish({});"}))
        for name in ("robot/calls.jsonl", "robot/backend-calls.jsonl", "robot/harness-tool-calls.jsonl"):
            (self.episode / name).write_bytes(b"")
        # Host source links belong in the complete archive but must never be read.
        (self.episode / "external-source").symlink_to(self.root / "absent-external-source", target_is_directory=True)
        (self.episode / "frame.bin").write_bytes(b"retained original frame\x00\x01")
        index = t3_episode.evidence_files(self.episode)
        manifest = dict(schema="t3-local-evidence-v1", case=self.spec["case"], execution_id=self.spec["execution_id"],
                        protocol_sha256=self.spec["protocol_sha256"], files=index, missing=list(omit), gateway_pending=True)
        put(self.episode / "evidence.json", manifest)
        evidence = dict(manifest=dict(path="evidence.json", sha256=postflight.sha((self.episode / "evidence.json").read_bytes())),
                        local_complete=not omit, gateway_pending=True,
                        gateway_join=dict(execution_id=self.spec["execution_id"], relay_path="relay.json",
                                          relay_sha256=postflight.sha((self.episode / "relay.json").read_bytes())))
        outcome = t3_episode.normalize(self.spec, self.docs["worker.json"], self.docs["control/host-result.json"],
                                       self.relay, [], evidence, 8.0, [len("await tools.finish({});")])
        put(self.episode / "outcome.json", outcome)
        journal = b""
        for item in self.exchanges:
            directory = item["directory"]
            directory.mkdir(parents=True)
            (directory / "request.body").write_bytes(item["request"])
            (directory / "response.body").write_bytes(item["response"])
            put(directory / "receipt.json", item["receipt"])
            journal += b"".join(postflight.encoded(event) for event in item["events"])
        (self.gateway / "requests.jsonl").write_bytes(journal)
        destination = self.root / "archives"
        destination.mkdir()
        keyring, recipient = self.encryption
        archived = t3_archive.archive(self.episode, destination, keyring, recipient, self.spec["execution_id"])
        self.archive_path, self.archive_receipt = Path(archived["archive"]), Path(archived["receipt"])
        if export:
            put(self.export_path, postflight.node_export(self.episode, self.archive_receipt))
        return self

    def verify(self, **kwargs):
        return postflight.verify_controller(self.spec_path, self.export_path, self.archive_receipt, self.gateway, SOURCE, **kwargs)

    def credit(self, outcome, receipt):
        return postflight.credit(outcome, receipt, accepted=self.ledger, receipt_path=self.receipt_path, outcome_path=self.outcome_path)


def fixture(tmp_path, encryption, **kwargs):
    return EpisodeFixture(tmp_path, encryption, **kwargs)


@pytest.mark.parametrize("benchmark", ["robotwin", "robocasa_composite", "robodojo_xpl_rgb"])
@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("variant", ["reg-ts", "native"])
def test_complete_contract_and_genuine_boolean_not_model_finish(tmp_path, encryption, benchmark, success, variant):
    case = fixture(tmp_path, encryption, benchmark=benchmark, success=success, variant=variant).materialize()
    outcome, receipt = case.verify()
    assert outcome["status"] == "valid"
    assert outcome["environment_success"] is success
    assert outcome["score"] == (0.25 if benchmark == "robodojo_xpl_rgb" else None)
    assert receipt["verification_level"] == "node-full-index-and-controller-essential-bytes"
    assert receipt["node_full_file_hash_verification"] is True
    assert receipt["archive_fully_restored_on_controller"] is False
    assert receipt["model_calls_for_verification"] == 0
    assert receipt["model_replay_allowed"] is False
    assert case.credit(outcome, receipt)["credited"] is True
    assert json.loads(case.ledger.read_bytes())["environment_success"] is success
    assert (case.episode / "frame.bin").read_bytes() == b"retained original frame\x00\x01"
    assert (case.episode / "external-source").is_symlink()
    assert case.archive_path.is_file()


@pytest.mark.parametrize("variant", ["reg-ts", "native"])
@pytest.mark.parametrize("value", [True, None, "false"])
def test_explicit_invalid_vla_mode_is_never_credited(tmp_path, encryption, variant, value):
    case = fixture(tmp_path, encryption, variant=variant)
    case.docs["control/ready.json"]["vla_enabled"] = value
    case.materialize()
    with pytest.raises(postflight.Pending, match="vla_mode"):
        case.verify()
    assert not case.ledger.exists()


def test_ptc_still_requires_explicit_no_vla_ready_evidence(tmp_path, encryption):
    case = fixture(tmp_path, encryption)
    del case.docs["control/ready.json"]["vla_enabled"]
    case.materialize()
    with pytest.raises(postflight.Pending, match="vla_mode"):
        case.verify()
    assert not case.ledger.exists()


def test_full_controller_restoration_is_real_and_explicit(tmp_path, encryption):
    case = fixture(tmp_path, encryption, benchmark="robodojo_xpl_rgb").materialize()
    _, receipt = case.verify(controller_archive=case.archive_path, keyring=encryption[0])
    assert receipt["verification_level"] == "controller-full-archive-restoration"
    assert receipt["archive_fully_restored_on_controller"] is True
    assert receipt["controller_restoration"]["verified_files"] == receipt["verified_files"] + 2
    assert not (tmp_path / "restored").exists()


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true"])
def test_coerced_backend_verdict_is_never_credited(tmp_path, encryption, value):
    case = fixture(tmp_path, encryption)
    case.docs["verdict.json"]["raw"]["eval_success"] = value
    case.materialize()
    with pytest.raises(postflight.Pending, match="backend_verdict"):
        case.verify()
    assert not case.ledger.exists()


@pytest.mark.parametrize("target", ["host", "detail", "score", "source", "selection", "trial"])
def test_official_dojo_identity_and_score_must_match_original(tmp_path, encryption, target):
    case = fixture(tmp_path, encryption, benchmark="robodojo_xpl_rgb")
    if target == "host":
        case.docs["robot/host.json"]["layout"] = 25
    elif target == "detail":
        case.docs["score.json"]["detail"] = dict(layout_id=25, success=False, score=0.25)
    elif target == "score":
        case.docs["score.json"]["score"] = 0.75
    elif target == "source":
        case.docs["score.json"]["source"]["sha256"] = "0" * 64
    elif target == "selection":
        case.docs["dojo-selection.json"]["task_name"] = "different_task"
    else:
        case.docs["verdict.json"]["raw"]["trial_id"] = "different_trial"
    case.materialize()
    with pytest.raises(postflight.Pending, match="dojo_"):
        case.verify()


def test_each_request_tariff_includes_compaction_not_episode_context_total(tmp_path, encryption):
    usage = EpisodeFixture.usage(200000, 1000, 10, 0)
    case = fixture(tmp_path, encryption, usages=[usage, copy.deepcopy(usage)], compact=True).materialize()
    outcome, receipt = case.verify()
    expected = 2 * t3_gateway.usage_values(usage, "gpt-6.2-astra")["observed_cost_usd"]
    expected += t3_gateway.usage_values(EpisodeFixture.usage(300000, 4000, 20, 0), "gpt-6.2-astra")["observed_cost_usd"]
    assert outcome["usage"]["observed_cost_usd"] == pytest.approx(expected)
    assert outcome["usage"]["input_tokens"] == 700000
    assert outcome["usage"]["dispatched_requests"] == 3
    assert receipt["gateway"]["compaction_requests"] == 1
    assert outcome["metrics"]["model_generations"] == 2


@pytest.mark.parametrize("missing", ["cache", "reasoning", "all"])
def test_partial_usage_is_unknown_not_free(tmp_path, encryption, missing):
    partial = EpisodeFixture.usage(100, 0, 5, 1)
    if missing == "cache":
        partial["input_tokens_details"] = {}
    elif missing == "reasoning":
        partial["output_tokens_details"] = {}
    else:
        partial = None
    case = fixture(tmp_path, encryption, usages=[partial]).materialize()
    outcome, receipt = case.verify()
    assert outcome["status"] == "valid"
    assert outcome["usage"]["complete"] is False
    assert outcome["usage"]["missing_attempts"] == 1
    assert outcome["usage"]["observed_cost_usd"] is None
    assert receipt["gateway"]["usage_pending_reasons"] == [
        {"request_id": "request-1", "reason": "provider_usage_missing_or_partial"}]


def test_legitimate_policy_timeout_remains_valid_with_unknown_provider_usage(tmp_path, encryption):
    case = fixture(tmp_path, encryption, timeout=True).materialize()
    outcome, receipt = case.verify()
    assert outcome["status"] == "valid"
    assert outcome["host_status"] == "timeout"
    assert outcome["environment_success"] is False
    assert outcome["usage"]["observed_cost_usd"] is None
    assert receipt["gateway"]["requests"][0]["policy_deadline_exchange"] is True


def test_delivery_ambiguity_does_not_trigger_model_replay(tmp_path, encryption, capsys):
    case = fixture(tmp_path, encryption)
    case.exchanges[0]["receipt"]["response_complete"] = False
    case.exchanges[0]["receipt"]["error_type"] = "BrokenPipeError"
    case.materialize()
    status = postflight.main(controller_args(case))
    result = json.loads(capsys.readouterr().out)
    assert status == 2
    assert result["status"] == "unverified"
    assert result["pending_reasons"][0]["code"] == "delivery_unverified"
    assert result["model_replay_allowed"] is False
    assert result["model_calls_for_verification"] == 0
    assert not case.receipt_path.exists() and not case.outcome_path.exists() and not case.ledger.exists()


@pytest.mark.parametrize("change", ["request", "response", "receipt", "missing", "journal_duplicate", "unjoined_dispatch"])
def test_gateway_bytes_identity_and_attempt_multiplicity(tmp_path, encryption, change):
    case = fixture(tmp_path, encryption).materialize()
    item = case.exchanges[0]
    if change in {"request", "response"}:
        (item["directory"] / (change + ".body")).write_bytes(b'{"model":"wrong-model"}')
    elif change == "receipt":
        receipt = copy.deepcopy(item["receipt"])
        receipt["model"] = "gpt-6-astra"
        put(item["directory"] / "receipt.json", receipt)
    elif change == "missing":
        (item["directory"] / "response.body").unlink()
    elif change == "journal_duplicate":
        with (case.gateway / "requests.jsonl").open("ab") as stream:
            stream.write(postflight.encoded(item["receipt"]))
    else:
        extra = case.gateway / "raw" / case.spec["execution_id"] / "unjoined"
        extra.mkdir()
    with pytest.raises(postflight.Pending):
        case.verify()
    assert not case.ledger.exists()


def test_hash_consistent_wrong_provider_model_rejected(tmp_path, encryption):
    case = fixture(tmp_path, encryption)
    item = case.exchanges[0]
    raw = item["response"].replace(b"gpt-6.2-astra", b"gpt-6-astra")
    item["response"] = raw
    item["receipt"].update(response_sha256=postflight.sha(raw), response_bytes=len(raw), reported_model="gpt-6-astra")
    attempt = case.relay["records"][0]["attempts"][0]
    attempt.update(response_sha256=postflight.sha(raw), response_bytes=len(raw))
    case.materialize()
    with pytest.raises(postflight.Pending, match="wrong_response_model"):
        case.verify()


def test_duplicate_provider_terminal_is_not_last_value_wins(tmp_path, encryption):
    case = fixture(tmp_path, encryption)
    item = case.exchanges[0]
    item["response"] *= 2
    item["receipt"].update(response_sha256=postflight.sha(item["response"]), response_bytes=len(item["response"]))
    case.relay["records"][0]["attempts"][0].update(response_sha256=postflight.sha(item["response"]), response_bytes=len(item["response"]))
    case.materialize()
    with pytest.raises(postflight.Pending, match="contradictory_response"):
        case.verify()


def test_source_all_indexed_files_hashed_and_symlinks_never_followed(tmp_path, encryption):
    case = fixture(tmp_path, encryption).materialize()
    frame = case.episode / "frame.bin"
    frame.write_bytes(b"changed binary evidence")
    with pytest.raises(postflight.Pending, match="source_hash_mismatch"):
        postflight.node_export(case.episode, case.archive_receipt)
    frame.unlink()
    outside = tmp_path / "outside-frame"
    outside.write_bytes(b"retained original frame\x00\x01")
    frame.symlink_to(outside)
    with pytest.raises(OSError):
        postflight.node_export(case.episode, case.archive_receipt)
    assert outside.read_bytes() == b"retained original frame\x00\x01"


def test_source_parent_directory_symlink_is_not_traversed(tmp_path, encryption):
    case = fixture(tmp_path, encryption).materialize()
    (case.episode / "control").rename(tmp_path / "outside-control")
    (case.episode / "control").symlink_to(tmp_path / "outside-control", target_is_directory=True)
    with pytest.raises(OSError):
        postflight.node_export(case.episode, case.archive_receipt)


def test_node_requires_stopped_pid_start_identity(tmp_path, encryption):
    case = fixture(tmp_path, encryption)
    stat_text = Path(f"/proc/{os.getpid()}/stat").read_text()
    ticks = int(stat_text[stat_text.rfind(")") + 2:].split()[19])
    case.docs["owned-processes.json"]["observed"] = [dict(pid=os.getpid(), start_ticks=ticks)]
    case.docs["worker.json"]["runtime"]["pid"] = os.getpid()
    case.materialize(export=False)
    with pytest.raises(postflight.Pending, match="owner_still_running"):
        postflight.node_export(case.episode, case.archive_receipt)


def test_ciphertext_receipt_is_checked_not_assumed(tmp_path, encryption):
    case = fixture(tmp_path, encryption).materialize()
    with case.archive_path.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(postflight.Pending, match="ciphertext_hash_mismatch"):
        postflight.node_export(case.episode, case.archive_receipt)
    with pytest.raises(postflight.Pending, match="controller_ciphertext_hash"):
        case.verify(controller_archive=case.archive_path, keyring=encryption[0])


@pytest.mark.parametrize("change", ["missing", "hash", "index", "source", "protocol", "budget"])
def test_controller_requires_exact_received_raw_bytes_and_spec(tmp_path, encryption, change):
    case = fixture(tmp_path, encryption).materialize()
    exported = json.loads(case.export_path.read_bytes())
    if change == "missing":
        del exported["files"]["control/ready.json"]
    elif change == "hash":
        exported["files"]["worker.json"]["sha256"] = "0" * 64
    elif change == "index":
        altered = dict(case.docs["worker.json"], primitive_calls=123)
        exported["files"]["worker.json"] = postflight.blob(postflight.encoded(altered))
    elif change == "source":
        source = postflight.parse(postflight.unblob(exported["source_verification"], "source"), "source")
        source["indexed_regular_files_verified"] = False
        exported["source_verification"] = postflight.blob(postflight.encoded(source))
    elif change == "protocol":
        spec = copy.deepcopy(case.spec)
        spec["protocol_sha256"] = "e" * 64
        put(case.spec_path, spec)
    else:
        spec = copy.deepcopy(case.spec)
        spec["limits"]["policy_seconds"] = 3600
        put(case.spec_path, spec)
    put(case.export_path, exported)
    with pytest.raises(postflight.Pending):
        case.verify()


def test_source_version_must_match_frozen_normalizer(tmp_path, encryption):
    case = fixture(tmp_path, encryption)
    case.docs["supervisor.json"]["source_sha256"] = "0" * 64
    case.materialize()
    with pytest.raises(postflight.Pending, match="runtime_source_identity"):
        case.verify()


@pytest.mark.parametrize("missing", ["control/policy-state.json", "model/model-requests.json"])
def test_missing_local_required_evidence_stays_pending(tmp_path, encryption, missing):
    case = fixture(tmp_path, encryption).materialize(omit=[missing], export=False)
    with pytest.raises(postflight.Pending, match="missing_evidence"):
        postflight.node_export(case.episode, case.archive_receipt)


@pytest.mark.parametrize("change", ["model", "hash", "attempt_count"])
def test_disagreeing_original_request_records_block_credit(tmp_path, encryption, change):
    case = fixture(tmp_path, encryption)
    original_records = copy.deepcopy(case.relay["records"])
    case.docs["model/model-requests.json"] = original_records
    if change == "model":
        original_records[0]["model"] = "gpt-6-astra"
    elif change == "hash":
        original_records[0]["request_sha256"] = "0" * 64
    else:
        original_records[0]["attempts"].append(copy.deepcopy(original_records[0]["attempts"][0]))
        original_records[0]["upstream_attempts"] = 2
    case.materialize()
    with pytest.raises(postflight.Pending, match="model_request_records_mismatch"):
        case.verify()
    assert not case.receipt_path.exists() and not case.outcome_path.exists() and not case.ledger.exists()


def test_controller_requires_received_original_request_records(tmp_path, encryption):
    case = fixture(tmp_path, encryption).materialize()
    exported = json.loads(case.export_path.read_bytes())
    del exported["files"]["model/model-requests.json"]
    put(case.export_path, exported)
    with pytest.raises(postflight.Pending, match="export_file_set"):
        case.verify()
    assert not case.ledger.exists()


def test_credit_idempotence_preserves_existing_first_row_and_immutable_files(tmp_path, encryption):
    case = fixture(tmp_path, encryption).materialize()
    original_first = b'{"case":{"case_id":"first-already-verified"},"execution_id":"first","status":"valid"}\n'
    case.ledger.write_bytes(original_first)
    outcome, receipt = case.verify()
    first = case.credit(outcome, receipt)
    accepted_bytes = case.ledger.read_bytes()
    receipt_bytes, outcome_bytes = case.receipt_path.read_bytes(), case.outcome_path.read_bytes()
    second = case.credit(*case.verify())
    assert first["credited"] is True and second["idempotent"] is True
    assert case.ledger.read_bytes() == accepted_bytes
    assert accepted_bytes.startswith(original_first)
    assert len(accepted_bytes.splitlines()) == 2
    assert case.receipt_path.read_bytes() == receipt_bytes and case.outcome_path.read_bytes() == outcome_bytes
    with pytest.raises(postflight.Pending, match="immutable_output_conflict"):
        postflight.immutable_json(case.receipt_path, {"changed": True})


def test_second_valid_attempt_refused_not_best_of(tmp_path, encryption):
    first = fixture(tmp_path / "first", encryption, success=False).materialize()
    first.credit(*first.verify())
    before = first.ledger.read_bytes()
    second = fixture(tmp_path / "second", encryption, success=True, execution="execution-2").materialize()
    second.ledger = first.ledger
    with pytest.raises(postflight.Pending, match="second_valid_attempt_refused"):
        second.credit(*second.verify())
    assert first.ledger.read_bytes() == before
    assert not second.receipt_path.exists() and not second.outcome_path.exists()


def test_concurrent_credit_uses_flock_and_one_row(tmp_path, encryption):
    case = fixture(tmp_path, encryption).materialize()
    outcome, receipt = case.verify()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: case.credit(outcome, receipt), range(4)))
    assert sum(row["credited"] for row in results) == 1
    assert len(case.ledger.read_bytes().splitlines()) == 1


def test_same_execution_changed_evidence_is_not_idempotent(tmp_path, encryption):
    case = fixture(tmp_path, encryption).materialize()
    outcome, receipt = case.verify()
    case.credit(outcome, receipt)
    changed = copy.deepcopy(outcome)
    changed["environment_success"] = True
    changed_receipt = dict(receipt, normalized_outcome_sha256=postflight.sha(postflight.encoded(changed)))
    with pytest.raises(postflight.Pending, match="same_execution_conflict"):
        case.credit(changed, changed_receipt)


def test_unfinished_ledger_is_never_rewritten(tmp_path, encryption):
    case = fixture(tmp_path, encryption).materialize()
    case.ledger.write_bytes(b'{"partial":')
    with pytest.raises(postflight.Pending, match="incomplete_jsonl"):
        case.credit(*case.verify())
    assert case.ledger.read_bytes() == b'{"partial":'
    assert not case.receipt_path.exists()


def controller_args(case):
    return ["controller-credit", "--spec", str(case.spec_path), "--node-export", str(case.export_path),
            "--archive-receipt", str(case.archive_receipt), "--gateway-root", str(case.gateway),
            "--source-root", str(SOURCE), "--receipt", str(case.receipt_path), "--outcome", str(case.outcome_path),
            "--accepted", str(case.ledger)]


def test_both_complete_cli_subcommands(tmp_path, encryption, capsys):
    case = fixture(tmp_path, encryption, benchmark="robodojo_xpl_rgb").materialize(export=False)
    assert postflight.main(["node-export", "--episode", str(case.episode), "--archive-receipt", str(case.archive_receipt),
                            "--output", str(case.export_path)]) == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported["status"] == "exported" and exported["scientific_credit_claimed"] is False
    assert postflight.main(controller_args(case)) == 0
    credited = json.loads(capsys.readouterr().out)
    assert credited["credited"] is True
    assert credited["verification_level"] == "node-full-index-and-controller-essential-bytes"
    assert postflight.main(controller_args(case)) == 0
    assert json.loads(capsys.readouterr().out)["idempotent"] is True
