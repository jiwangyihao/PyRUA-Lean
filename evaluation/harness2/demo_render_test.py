"""Pure replay/evidence-accounting tests, not robot fixtures or performance evidence.

Run from the repository root:
    python -m unittest evaluation.harness2.demo_render_test
No rendering, ffmpeg, model, robot, or private network is invoked by these tests.
"""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import json
import runpy
import sys
import tempfile
import unittest

from evaluation.harness2 import demo_render as render
from evaluation.harness2 import demo_metric_cards as metrics


def event(index, kind, start, end):
    return render.Event(index, kind, start, end, "bookkeeping-only", None, {})


class ReplayAccountingTests(unittest.TestCase):
    def test_shared_focus_and_complete_contiguous_source_coverage(self):
        spans = render.make_spans(8 * render.NS, Fraction(4), [2, 4], 30)
        self.assertEqual([s.frame_count for s in spans], [15, 60, 30])
        self.assertEqual([s.rate for s in spans], [4, 1, 4])
        self.assertEqual([s.focus for s in spans], [False, True, False])
        self.assertEqual([s.first_frame for s in spans], [30, 45, 105])
        self.assertEqual(spans[0].source_start_ns, 0)
        self.assertEqual(spans[-1].source_end_ns, 8 * render.NS)
        for left, right in zip(spans, spans[1:]):
            self.assertEqual(left.source_end_ns, right.source_start_ns)
            self.assertEqual(left.first_frame + left.frame_count, right.first_frame)
        focus = spans[1]
        self.assertEqual(focus.source_at(46) - focus.source_at(45), Fraction(render.NS, 30))

    def test_fractional_boundaries_have_explicit_subframe_rounding_holds(self):
        spans = render.make_spans(render.NS, Fraction(3, 2), [0.15, 0.55])
        for span in spans:
            exact = (span.source_end_ns - span.source_start_ns) / render.NS / span.rate
            pad = Fraction(span.frame_count, 30) - exact
            self.assertGreaterEqual(pad, 0)
            self.assertLess(pad, Fraction(1, 30))
            self.assertEqual(span.receipt()["rounding_hold_s"], render.ratio(pad))
            self.assertEqual(span.source_at(span.first_frame), span.source_start_ns)
            self.assertLess(span.source_at(span.first_frame + span.frame_count - 1), span.source_end_ns)

    def test_focus_can_cover_entire_segment(self):
        spans = render.make_spans(render.NS, Fraction(20), [0, 1])
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].frame_count, 30)
        self.assertEqual(spans[0].rate, 1)

    def test_invalid_focus_is_rejected_not_clipped(self):
        for focus in ([-1, 1], [0, 2], [0.8, 0.2], [0, 0], [0], "0,1"):
            with self.subTest(focus=focus), self.assertRaises(render.InputError):
                render.make_spans(render.NS, Fraction(2), focus)

    def test_observations_never_come_from_the_future(self):
        offsets = [10, 20, 40]
        self.assertEqual(render.observed_index(offsets, 0), -1)
        self.assertEqual(render.observed_index(offsets, Fraction(199, 10)), 0)
        self.assertEqual(render.observed_index(offsets, 20), 1)
        self.assertEqual(render.observed_index(offsets, 39), 1)
        self.assertEqual(render.observed_index(offsets, 1000), 2)

    def test_union_does_not_double_count_overlapping_intervals(self):
        events = [event(0, "main", 100, 108), event(1, "main", 105, 112),
                  event(2, "action", 102, 109), event(3, "main", 111, 111)]
        self.assertEqual(render.union_elapsed(events, "main", 100, 10), 10)
        self.assertEqual(render.union_elapsed(events, "main", 100, 20), 12)
        self.assertEqual(render.union_elapsed(events, "action", 100, 20), 7)
        self.assertEqual(render.union_elapsed(events, "fork", 100, 20), 0)

    def test_current_timer_tracks_contiguous_state_union(self):
        events = [event(0, "action", 0, 5), event(1, "action", 5, 10), event(2, "action", 12, 14)]
        self.assertEqual(render.current_elapsed(events, "action", 8), 8)
        self.assertEqual(render.current_elapsed(events, "action", 10), 0)
        self.assertEqual(render.current_elapsed(events, "action", 13), 1)

    def test_overlaps_get_separate_timeline_lanes(self):
        events = [event(0, "fork", 0, 10), event(1, "fork", 1, 5),
                  event(2, "fork", 10, 20), event(3, "fork", 3, 3)]
        lanes, count = render.pack_lanes(events)
        self.assertEqual(count, 3)
        self.assertNotEqual(lanes[0], lanes[1])
        self.assertNotEqual(lanes[1], lanes[3])
        self.assertEqual(lanes[0], lanes[2])

    def test_same_image_after_take_end_is_a_distinct_run(self):
        runs = []
        render.add_run(runs, 10, (2, False))
        render.add_run(runs, 11, (2, False))
        render.add_run(runs, 12, (2, True))
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]["stop_frame_exclusive"], 12)
        self.assertTrue(runs[1]["ended"])

    def test_acceptance_cannot_use_official_film_names(self):
        render.check_output_name("acceptance", Path("acceptance-check.mp4"))
        for name in ("T1.mp4", "final.mp4", "acceptance-T2.mp4", "acceptance-t3-final.mp4"):
            with self.subTest(name=name), self.assertRaises(render.InputError):
                render.check_output_name("acceptance", Path(name))

    def test_existing_and_dangling_symlink_outputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.mp4"
            path.touch()
            link = Path(directory) / "dangling.mp4"
            link.symlink_to(Path(directory) / "absent.mp4")
            for output in (path, link):
                with self.subTest(output=output), self.assertRaises(render.InputError):
                    render.fresh_path(output)

    def test_nonfinite_and_ambiguous_inputs_are_rejected(self):
        for value in (float("nan"), float("inf"), True, "30"):
            with self.subTest(value=value), self.assertRaises(render.InputError):
                render.number(value, "number")
        with self.assertRaises(render.InputError):
            render._unique_object([("schema", "a"), ("schema", "b")])

    def test_completed_measurement_is_not_disclosed_before_event_end(self):
        measured = render.Event(0, "admit", 10, 20, "bookkeeping-only", 0.87, {})
        self.assertNotIn("测量值", render.event_caption(measured, 19))
        self.assertIn("测量值=0.87", render.event_caption(measured, 20))

    def test_nonintegral_focus_has_bounded_positive_rounding_holds(self):
        spans = render.make_spans(render.NS, Fraction(3, 2), [0.17, 0.59])
        for span in spans:
            pad = span.receipt()["rounding_hold_s"]
            value = Fraction(pad["numerator"], pad["denominator"])
            self.assertGreater(value, 0)
            self.assertLess(value, Fraction(1, 30))

    def test_missing_or_explicitly_nonreal_provenance_fails_closed(self):
        for raw in ({}, {"verification": {"schema": "pyrua-demo-verification-v1",
                                         "real_capture": False, "clock": "node_monotonic_ns"}}):
            take = render.Take(Path("not-an-asset.json"), "0" * 64, raw, [], [])
            with self.subTest(raw=raw), self.assertRaises(render.InputError):
                render.validate_evidence(take, "acceptance")


class FormalEvidenceTests(unittest.TestCase):
    def test_correct_source_hash_does_not_authorize_mismatched_claim(self):
        base = {"episode": "bookkeeping", "kind": "admit", "start_ns": 10, "end_ns": 20,
                "value": 0.2, "outcome": "admitted"}
        cases = [({**base, "kind": "decision", "outcome": "continue"}, "early_stop", 0.2, 10, "kind"),
                 (base, "admit", 0.9, 10, "value"),
                 ({**base, "outcome": "rejected"}, "admit", 0.2, 10, "outcome"),
                 ({**base, "episode": "another-episode"}, "admit", 0.2, 10, "episode"),
                 (base, "admit", 0.2, 11, "start_ns"),
                 (base, "admit", None, 10, "omits")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.json"
            take = render.Take(Path(directory) / "take.json", "0" * 64, {"episode": "bookkeeping"}, [], [])
            for record, kind, value, start, message in cases:
                with self.subTest(message=message):
                    path.write_text(json.dumps({"events": [record]}), encoding="utf-8")
                    reference = {"path": path.name, "sha256": render.digest(path), "pointer": "/events/0"}
                    claimed = render.Event(0, kind, start, 20, "bookkeeping-only", value, {"source": reference})
                    self.assertEqual(render.verified_source(take, reference, "test")["sha256"], reference["sha256"])
                    with self.assertRaisesRegex(render.InputError, message):
                        render.verified_event_source(take, claimed)
            decision = {**base, "kind": "decision", "outcome": "admitted"}
            path.write_text(json.dumps({"events": [decision]}) + "\n", encoding="utf-8")
            reference = {"path": path.name, "sha256": render.digest(path), "line": 1, "pointer": "/events/0"}
            matching = render.Event(0, "decision", 10, 20, "bookkeeping-only", 0.2, {"source": reference})
            self.assertEqual(render.verified_event_source(take, matching)["pointer"], "/events/0")

    @staticmethod
    def segment(phase, seed, left_events, right_events):
        raw = {"seed": seed, "task": "bookkeeping-task", "model": "bookkeeping-model", "effort": "bookkeeping"}
        left = render.Take(Path("left.json"), "0" * 64, dict(raw), [], left_events)
        right = render.Take(Path("right.json"), "0" * 64, dict(raw), [], right_events)
        return render.Segment("bookkeeping-only", left, right, [], 0, 0, phase)

    @staticmethod
    def cold_forks():
        return [render.Event(0, "fork", 10, 30, "bookkeeping-only", None,
                             {"outcome": "completed", "fork_id": "fork-a", "artifact_id": "tool-a", "version_sha256": "a" * 64}),
                render.Event(1, "fork", 20, 40, "bookkeeping-only", None,
                             {"outcome": "completed", "fork_id": "fork-b", "artifact_id": "tool-b", "version_sha256": "b" * 64})]

    @staticmethod
    def warm_hit():
        return render.Event(0, "reuse", 30, 40, "bookkeeping-only", 1,
                            {"outcome": "completed_hit", "artifact_id": "tool-a", "version_sha256": "a" * 64})

    def test_cold_evolution_requires_overlapping_completed_forks_not_reuse(self):
        forks = self.cold_forks()
        warm = self.segment("warm", 2, [], [self.warm_hit()])
        render.validate_formal_segments([self.segment("cold", 1, [], forks), warm], "evolution")
        variants = [([self.warm_hit()], "completed forks"),
                    ([forks[0], replace(forks[1], start_ns=30)], "temporal overlap"),
                    ([forks[0], replace(forks[1], raw={**forks[1].raw, "outcome": "failed"})], "completed forks")]
        for events, message in variants:
            with self.subTest(message=message), self.assertRaisesRegex(render.InputError, message):
                render.validate_formal_segments([self.segment("cold", 1, [], events), warm], "evolution")

    def test_warm_evolution_requires_distinct_seed_unchanged_version_and_completed_hits(self):
        cold, hit = self.segment("cold", 1, [], self.cold_forks()), self.warm_hit()
        variants = [(1, hit, "distinct seed"),
                    (2, replace(hit, raw={**hit.raw, "version_sha256": "c" * 64}), "unchanged"),
                    (2, replace(hit, raw={**hit.raw, "outcome": "attempted"}), "unchanged"),
                    (2, replace(hit, value=0), "warm completed hits")]
        for seed, claimed, message in variants:
            with self.subTest(message=message), self.assertRaisesRegex(render.InputError, message):
                render.validate_formal_segments([cold, self.segment("warm", seed, [], [claimed])], "evolution")

    def test_early_stop_requires_one_matched_physical_disturbance_per_side(self):
        spec = {"operation": "bookkeeping-operation", "target": "bookkeeping-object",
                "parameters": {"dx": 1}, "trigger": {"stage": "bookkeeping-stage"}}
        disturbance = render.Event(0, "disturbance", 10, 12, "bookkeeping-only", None,
                                   {"outcome": "applied", "physical": True, "disturbance_spec": spec})
        stop = render.Event(1, "early_stop", 20, 20, "bookkeeping-only", None, {"outcome": "stopped"})
        valid = self.segment(None, 1, [disturbance], [disturbance, stop])
        render.validate_formal_segments([valid], "early_stop")
        missing = self.segment(None, 1, [], [disturbance, stop])
        with self.assertRaisesRegex(render.InputError, "exactly one"):
            render.validate_formal_segments([missing], "early_stop")
        changed = replace(disturbance, raw={**disturbance.raw, "disturbance_spec": {**spec, "target": "other"}})
        with self.assertRaisesRegex(render.InputError, "not matched"):
            render.validate_formal_segments([self.segment(None, 1, [disturbance], [changed, stop])], "early_stop")


class RldxEligibilityTests(unittest.TestCase):
    PROFILE = {"model_manifest_sha256": "a" * 64, "max_chunks": 40,
               "action_steps_per_chunk": 8, "settle_patience": 999}

    def fixture(self, directory, *, native=False, no_vla=False):
        root = Path(directory)
        raw = {"episode": "profile-contract", "arm": "baseline" if native else "harness",
               "task": "ScrubCuttingBoard", "seed": 2, "model": "contract-model", "effort": "high",
               "boot_id": "contract-boot", "no_vla": no_vla, "started_ns": 10, "ended_ns": 90}
        if not no_vla:
            raw["rldx_profile"] = dict(self.PROFILE)
        take = render.Take(root / "take.json", "0" * 64, raw, [], [])
        qualification = {**raw, "schema": "pyrua-demo-model-qualification-v1", "qualified": True,
                         "environment_success": True, "host_status": "completed", "transport_terminal": None,
                         "actual_requests": 2, "stateful_calls": 1, "started_ns": 0, "ended_ns": 100}
        if not no_vla:
            qualification["rldx_profile"] = dict(self.PROFILE)
        result = {"task": raw["task"], "seed": raw["seed"], "status": "completed", "success": True,
                  "no_vla": no_vla, **({"rldx_profile": dict(self.PROFILE)} if not no_vla else {})}
        if native:
            qualification.update(schema="pyrua-demo-native-qualification-v1", arm="original-1.0/cells",
                                 reasoning_effort=raw["effort"], started_monotonic_ns=0, ended_monotonic_ns=100,
                                 vla_model_path="/pinned/rldx/checkpoint",
                                 rldx_environment={"RLDX_MAX_CHUNKS": "40", "RLDX_ACTION_STEPS_PER_CHUNK": "8",
                                                   "RLDX_SETTLE_PATIENCE": "999"})
            result = {"task": raw["task"], "seed": raw["seed"], "status": "completed", "environment_success": True,
                      "robot": "robocasa", "model": raw["model"], "reasoning_effort": raw["effort"],
                      "task_language": "Scrub the cutting board.",
                      "host": {"primitive_set": "full", "boot_options": {"env_only": False,
                               "vla_model_path": qualification["vla_model_path"]}}}
            (root / "launch.json").write_text(json.dumps(qualification), encoding="utf-8")
            qualification["launch_sha256"] = render.digest(root / "launch.json")
            calls = [{"tool": "rldx_skill", "stateful": True, "ok": True, "error": None, "env_steps": 320,
                      "kwargs": {"prompt": result["task_language"], "max_chunks": 70,
                                 "n_action_steps": 8, "settle_patience": 999},
                      "summary": {"chunks": 40, "steps_applied": 320, "status": "cap"}}]
            (root / "calls.jsonl").write_text("".join(json.dumps(v) + "\n" for v in calls), encoding="utf-8")
            qualification["calls_sha256"] = render.digest(root / "calls.jsonl")
        return take, qualification, result

    def bind(self, take, qualification, result):
        root = take.path.parent
        (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
        if qualification["schema"] == "pyrua-demo-native-qualification-v1":
            qualification.update(original_result="result.json", result_sha256=render.digest(root / "result.json"))
        else:
            qualification["source"] = {"path": "result.json", "sha256": render.digest(root / "result.json")}
        (root / "qualification.json").write_text(json.dumps(qualification), encoding="utf-8")
        return {"path": "qualification.json", "sha256": render.digest(root / "qualification.json")}

    def test_full_rldx_only_allows_matched_async_admission(self):
        left = {"no_vla": False, "rldx_profile": dict(self.PROFILE)}
        right = {"no_vla": False, "rldx_profile": dict(self.PROFILE)}
        render.validate_policy_pair(left, right, "async_admission")
        for mode in ("acceptance", "early_stop", "evolution"):
            with self.subTest(mode=mode), self.assertRaises(render.InputError):
                render.validate_policy_pair(left, right, mode)
        for key, value in (("model_manifest_sha256", "b" * 64), ("max_chunks", 70),
                           ("action_steps_per_chunk", 4), ("settle_patience", 5)):
            with self.subTest(key=key), self.assertRaises(render.InputError):
                render.validate_policy_pair(left, {**right, "rldx_profile": {**self.PROFILE, key: value}}, "async_admission")
        for profile in (None, {}, {**self.PROFILE, "max_chunks": 40.0}, {**self.PROFILE, "extra": 1},
                        {**self.PROFILE, "model_manifest_sha256": "A" * 64}):
            with self.subTest(profile=profile), self.assertRaises(render.InputError):
                render.validate_policy_pair(left, {**right, "rldx_profile": profile}, "async_admission")
        with self.assertRaises(render.InputError):
            render.validate_policy_pair(left, {"no_vla": True}, "async_admission")

    def test_qualification_and_underlying_result_each_bind_profile(self):
        for source in ("qualification", "result"):
            for key, value in (("model_manifest_sha256", "b" * 64), ("max_chunks", 70),
                               ("action_steps_per_chunk", 4), ("settle_patience", 5)):
                with self.subTest(source=source, key=key), tempfile.TemporaryDirectory() as directory:
                    take, qualification, result = self.fixture(directory)
                    target = qualification if source == "qualification" else result
                    target["rldx_profile"][key] = value
                    with self.assertRaises(render.InputError):
                        render.validate_qualification(take, self.bind(take, qualification, result))
        with tempfile.TemporaryDirectory() as directory:
            take, qualification, result = self.fixture(directory)
            render.validate_qualification(take, self.bind(take, qualification, result))
            for key in ("rldx_profile", "no_vla"):
                missing = {k: v for k, v in result.items() if k != key}
                with self.subTest(missing=key), self.assertRaises(render.InputError):
                    render.validate_qualification(take, self.bind(take, qualification, missing))

    def test_native_launch_robot_and_actual_macro_are_all_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            take, qualification, result = self.fixture(directory, native=True)
            sources = render.validate_qualification(take, self.bind(take, qualification, result))
            self.assertEqual({Path(s["path"]).name for s in sources},
                             {"qualification.json", "result.json", "launch.json", "calls.jsonl"})
        for fault in ("checkpoint", "environment", "profile", "robot", "hash", "missing-macro", "no-actuation", "too-many-steps"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                take, qualification, result = self.fixture(directory, native=True)
                root = Path(directory)
                if fault == "checkpoint":
                    result["host"]["boot_options"]["vla_model_path"] = "/other/checkpoint"
                elif fault in {"environment", "profile"}:
                    launch = json.loads((root / "launch.json").read_text())
                    if fault == "environment":
                        launch["rldx_environment"]["RLDX_ACTION_STEPS_PER_CHUNK"] = "4"
                    else:
                        launch["rldx_profile"]["model_manifest_sha256"] = "b" * 64
                    (root / "launch.json").write_text(json.dumps(launch), encoding="utf-8")
                    qualification["launch_sha256"] = render.digest(root / "launch.json")
                elif fault == "robot":
                    result["host"]["boot_options"]["env_only"] = True
                elif fault == "hash":
                    qualification["launch_sha256"] = "0" * 64
                else:
                    call = json.loads((root / "calls.jsonl").read_text())
                    if fault == "missing-macro":
                        call["tool"] = "set_gripper"
                    elif fault == "no-actuation":
                        call["summary"].update(chunks=0, steps_applied=0)
                        call["env_steps"] = 0
                    else:
                        call["summary"]["steps_applied"] = call["env_steps"] = 321
                    (root / "calls.jsonl").write_text(json.dumps(call) + "\n", encoding="utf-8")
                    qualification["calls_sha256"] = render.digest(root / "calls.jsonl")
                with self.assertRaises(render.InputError):
                    render.validate_qualification(take, self.bind(take, qualification, result))

    def test_admitted_macro_cannot_borrow_another_checkpoint_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            take, _, _ = self.fixture(directory)
            refs = []
            for name in ("host.json", "physical.json"):
                path = Path(directory) / name
                path.write_text("{}", encoding="utf-8")
                refs.append({"path": name, "sha256": render.digest(path), "pointer": ""})
            host = {"root_call_id": "root", "call_id": "macro", "start_ns": 30, "end_ns": 70,
                    "clock": "host_monotonic_ns", "raw_sources": [refs[0]]}
            physical = {"root_call_id": "root", "action_call_id": "macro", "name": "rldx_skill",
                        "start_ns": 1, "end_ns": 5, "clock": "bridge_monotonic_ns", "motion_observed": True,
                        "raw_sources": [refs[1]], "rldx_execution": {"rldx_profile": dict(self.PROFILE)}}
            raw = {"kind": "admit", "outcome": "admitted", "actual_judgment": True, "execution_completed": True,
                   "run_id": "run", "call_id": "root", "clock": "host_monotonic_ns", "action_call_ids": ["macro"],
                   "action_spans": [host], "independent_physical_actions": [physical],
                   "execution_span": {"start_ns": 20, "end_ns": 80, "clock": "host_monotonic_ns", "raw_sources": [refs[0]]}}
            event = render.Event(0, "admit", 20, 20, "contract-only", None, raw)
            render.verified_metric_fields(take, event, raw)
            physical["rldx_execution"]["rldx_profile"]["model_manifest_sha256"] = "b" * 64
            with self.assertRaisesRegex(render.InputError, "physical action profile"):
                render.verified_metric_fields(take, event, raw)

    def test_no_vla_contract_and_policy_labels_remain_explicit(self):
        for mode in render.MODES:
            render.validate_policy_pair({"no_vla": True}, {"no_vla": True}, mode)
        with tempfile.TemporaryDirectory() as directory:
            take, qualification, result = self.fixture(directory, no_vla=True)
            render.validate_qualification(take, self.bind(take, qualification, result))
            self.assertEqual(render.policy_label(take.raw), "no-VLA")
            self.assertIn("RLDX", render.policy_label({**take.raw, "no_vla": False}))


class LiberoEligibilityTests(unittest.TestCase):
    """Temporary bookkeeping records only, never robot footage or success evidence."""

    PROFILE = {"model_manifest_sha256": "a" * 64,
               "pi05_revision": "6222623f635769bfc73c9472e29fab9b7fd8e027",
               "sam3_revision": "3c879f39826c281e95690f02c7821c4de09afae7"}
    ENVIRONMENT = {"PI05_CHECKPOINT_PATH": "/pinned/pi05", "SAM3_CHECKPOINT_PATH": "/pinned/sam3/sam3.pt"}
    bind = RldxEligibilityTests.bind

    @classmethod
    def identity(cls, seed=2):
        return {"robot": "libero", "suite": "libero_10_swap", "task": 4, "seed": seed,
                "no_vla": False, "pi05_profile": dict(cls.PROFILE)}

    def fixture(self, directory, *, native=False):
        root = Path(directory)
        raw = {**self.identity(), "episode": "libero-contract", "arm": "baseline" if native else "harness",
               "model": "contract-model", "effort": "high", "boot_id": "contract-boot",
               "started_ns": 10, "ended_ns": 90}
        take = render.Take(root / "take.json", "0" * 64, raw, [], [])
        qualification = {**deepcopy(raw), "schema": "pyrua-demo-model-qualification-v1", "qualified": True,
                         "environment_success": True, "host_status": "completed", "transport_terminal": None,
                         "actual_requests": 2, "stateful_calls": 1, "env_steps": 8,
                         "policy_environment": dict(self.ENVIRONMENT), "started_ns": 0, "ended_ns": 100}
        result = {**deepcopy(raw), "status": "completed", "success": True, "env_steps": 8,
                  "main_reasoning_effort": "high", "exit_code": 0, "errors": [], "host_errors": [],
                  "policy_environment": dict(self.ENVIRONMENT),
                  "final_environment": {"success": True, "env_steps": 8, "cleanup_errors": []}}
        if native:
            qualification.update(schema="pyrua-demo-native-qualification-v1", arm="original-1.0/cells",
                                 reasoning_effort="high", started_monotonic_ns=0, ended_monotonic_ns=100)
            # Frozen original results do not acquire recorder-only profile/no_vla fields.
            result = {"robot": "libero", "suite": "libero_10_swap", "task": 4, "seed": 2,
                      "model": raw["model"], "reasoning_effort": "high", "status": "completed",
                      "environment_success": True, "stateful_calls": 1, "env_steps": 8,
                      "generation": {"errors": []},
                      "host": {"primitive_set": "full", "boot_options": {"env_only": False}}}
            (root / "launch.json").write_text(json.dumps(qualification), encoding="utf-8")
            qualification["launch_sha256"] = render.digest(root / "launch.json")
            calls = [{"tool": "pi0_pick", "stateful": True, "ok": True, "error": None, "env_steps": 8,
                      "kwargs": {"prompt": "bookkeeping-only"}, "summary": {"success": True, "chunks_used": 1}}]
            (root / "calls.jsonl").write_text("".join(json.dumps(row) + "\n" for row in calls), encoding="utf-8")
            qualification["calls_sha256"] = render.digest(root / "calls.jsonl")
        else:
            rows = [{"event": "boot_begin", "monotonic_ns": 0, "robot": "libero", "no_vla": False,
                     "cell": {"suite": "libero_10_swap", "task": 4, "seed": 2},
                     "pi05_profile": dict(self.PROFILE), "policy_environment": dict(self.ENVIRONMENT),
                     "primitives": "full", "vla_enabled": True,
                     "boot_options": {"env_only": False, "vla_endpoint": None, "sam3_endpoint": None}},
                    {"event": "boot_end", "monotonic_ns": 5},
                    {"event": "tool_begin", "monotonic_ns": 20, "name": "pi0_pick", "arguments": {"prompt": "bookkeeping-only"}},
                    {"event": "tool_end", "monotonic_ns": 80, "name": "pi0_pick", "env_steps_before": 0,
                     "env_steps_after": 8, "value": {"step": 1, "state": {}, "log": {"result": {"success": True}}}},
                    {"event": "episode_end", "monotonic_ns": 100, "success": True, "env_steps": 8, "cleanup_errors": []}]
            self.write_bridge(take, qualification, [{**self.identity(), **row, "episode": raw["episode"],
                                                    "boot_id": raw["boot_id"]} for row in rows])
        return take, qualification, result

    @staticmethod
    def write_bridge(take, qualification, rows):
        path = take.path.parent / "bridge.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        qualification["bridge"] = {"path": "bridge.jsonl", "sha256": render.digest(path)}

    def capture_fixture(self, take, *, steps=8):
        from PIL import Image

        root = take.path.parent
        views = {}
        for camera in ("main", "wrist"):
            path = root / (camera + ".png")
            Image.new("RGB", (1, 1)).save(path)
            views[camera] = {"path": path.name, "sha256": render.digest(path), "width": 1, "height": 1}
        (root / "camera.json").write_text(json.dumps({"schema": "pyrua-demo-camera-v1",
            "episode": take.raw["episode"], "boot_id": take.raw["boot_id"], "host": "contract-host", "mono_ns": 0,
            **{key: take.raw[key] for key in ("robot", "suite", "task", "seed") if key in take.raw},
            "policy_environment": dict(self.ENVIRONMENT), "step_source": "LiberoEnv.elapsed_steps"}), encoding="utf-8")
        rows = []
        for step in range(steps + 1):
            timestamp = 10 if step == 0 else 20 + step
            rows.append({"event": "reset" if step == 0 else "step", "mono_ns": timestamp,
                         "reset_index": 0, "step": step, "native_step": step, "sim_time_s": step * 0.02,
                         "physics_begin": {"mono_ns": timestamp - 2},
                         "physics_return": {"mono_ns": timestamp - 1}, "views": views})
        journal = root / "frames.jsonl"
        journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        coverage = {"schema": "pyrua-demo-libero-camera-coverage-v1", "robot": "libero", "episode": take.raw["episode"],
                    "operation_complete": True, "journal_sha256": render.digest(journal), "journal_rows": len(rows),
                    "last_capture_mono_ns": rows[-1]["mono_ns"], "mono_ns": rows[-1]["mono_ns"] + 2, "unix_ns": 0,
                    "final_observed": {key: rows[-1][key] for key in ("reset_index", "step", "native_step", "sim_time_s")}}
        (root / "camera-coverage.json").write_text(json.dumps(coverage), encoding="utf-8")
        frames = [{"mono_ns": row["mono_ns"], "main": "main.png", "wrist": "wrist.png"} for row in rows]
        return frames, {"path": journal.name, "sha256": render.digest(journal)}

    def test_both_libero_arms_require_fresh_complete_camera_coverage(self):
        for native in (False, True):
            for fault in ("missing", "stale-hash", "stale-tail", "rows", "final-step", "incomplete", "episode"):
                with self.subTest(native=native, fault=fault), tempfile.TemporaryDirectory() as directory:
                    take, _, _ = self.fixture(directory, native=native)
                    frames, reference = self.capture_fixture(take)
                    take.path.write_text(json.dumps({**take.raw, "schema": "pyrua-demo-take-v1",
                                                     "frames": frames, "events": []}), encoding="utf-8")
                    take = render.load_take(take.path)
                    sources = render.validate_capture(take, reference)
                    self.assertIn("camera-coverage.json", {Path(source["path"]).name for source in sources})
                    path = take.path.parent / "camera-coverage.json"
                    coverage = json.loads(path.read_text())
                    if fault == "missing":
                        path.unlink()
                    elif fault == "stale-tail":
                        journal = take.path.parent / "frames.jsonl"
                        row = json.loads(journal.read_text().splitlines()[-1])
                        row.update(mono_ns=110, step=9, native_step=9, sim_time_s=0.18,
                                   physics_begin={"mono_ns": 108}, physics_return={"mono_ns": 109})
                        with journal.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row) + "\n")
                        reference["sha256"] = render.digest(journal)
                    else:
                        if fault == "stale-hash":
                            coverage["journal_sha256"] = "0" * 64
                        elif fault == "rows":
                            coverage["journal_rows"] -= 1
                        elif fault == "final-step":
                            coverage["final_observed"]["native_step"] += 1
                        elif fault == "incomplete":
                            coverage["operation_complete"] = False
                        else:
                            coverage["episode"] = "other-episode"
                        path.write_text(json.dumps(coverage), encoding="utf-8")
                    with self.assertRaisesRegex(render.InputError, "LIBERO capture coverage"):
                        render.validate_capture(take, reference)

    def test_robocasa_capture_does_not_require_libero_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            take, _, _ = RldxEligibilityTests.fixture(self, directory, no_vla=True)
            frames, reference = self.capture_fixture(take)
            take.path.write_text(json.dumps({**take.raw, "schema": "pyrua-demo-take-v1",
                                             "frames": frames, "events": []}), encoding="utf-8")
            (take.path.parent / "camera-coverage.json").unlink()
            sources = render.validate_capture(render.load_take(take.path), reference)
            self.assertEqual({Path(source["path"]).name for source in sources}, {"frames.jsonl", "camera.json"})

    def test_libero_camera_identity_and_checkpoint_match_the_qualified_run(self):
        for native in (False, True):
            for key, value in (("robot", "robocasa"), ("suite", "libero_10"), ("task", 4.0), ("seed", 3),
                               ("step_source", "observation_index"),
                               ("policy_environment", {**self.ENVIRONMENT, "PI05_CHECKPOINT_PATH": "/other/pi05"})):
                with self.subTest(native=native, key=key), tempfile.TemporaryDirectory() as directory:
                    take, qualification, result = self.fixture(directory, native=native)
                    frames, capture = self.capture_fixture(take)
                    raw = {**take.raw, "schema": "pyrua-demo-take-v1", "frames": frames, "events": [],
                           "verification": {"schema": "pyrua-demo-verification-v1", "real_capture": True,
                               "clock": "node_monotonic_ns", "normal_model_run": True, "capture": capture,
                               "qualification": self.bind(take, qualification, result)}}
                    take.path.write_text(json.dumps(raw), encoding="utf-8")
                    take = render.load_take(take.path)
                    path = take.path.parent / "camera.json"
                    header = json.loads(path.read_text())
                    header[key] = value
                    path.write_text(json.dumps(header), encoding="utf-8")
                    with self.assertRaisesRegex(render.InputError, "LIBERO camera"):
                        render.validate_evidence(take, "evolution")

    def test_libero_coverage_cannot_borrow_a_different_episode_step_count(self):
        for native in (False, True):
            with self.subTest(native=native), tempfile.TemporaryDirectory() as directory:
                take, qualification, result = self.fixture(directory, native=native)
                frames, capture = self.capture_fixture(take, steps=9)
                raw = {**take.raw, "schema": "pyrua-demo-take-v1", "frames": frames, "events": [],
                       "verification": {"schema": "pyrua-demo-verification-v1", "real_capture": True,
                           "clock": "node_monotonic_ns", "normal_model_run": True, "capture": capture,
                           "qualification": self.bind(take, qualification, result)}}
                take.path.write_text(json.dumps(raw), encoding="utf-8")
                with self.assertRaisesRegex(render.InputError, "coverage physical steps differ"):
                    render.validate_evidence(render.load_take(take.path), "evolution")

    def test_libero_capture_cannot_skip_native_steps_or_reset_after_motion(self):
        for fault in ("missing-reset", "step-gap", "native-gap", "native-time", "late-reset"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                take, _, _ = self.fixture(directory)
                _, reference = self.capture_fixture(take)
                journal = take.path.parent / "frames.jsonl"
                rows = [json.loads(line) for line in journal.read_text().splitlines()]
                if fault == "missing-reset":
                    rows.pop(0)
                elif fault == "step-gap":
                    rows.pop(4)
                elif fault == "native-gap":
                    rows[4]["native_step"] += 1
                elif fault == "native-time":
                    rows[-1]["sim_time_s"] = rows[-2]["sim_time_s"]
                else:
                    rows[-1].update(event="reset", reset_index=1, step=0, native_step=0, sim_time_s=0)
                journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                reference["sha256"] = render.digest(journal)
                path = take.path.parent / "camera-coverage.json"
                coverage = json.loads(path.read_text())
                coverage.update(journal_sha256=reference["sha256"], journal_rows=len(rows),
                    final_observed={key: rows[-1][key] for key in ("reset_index", "step", "native_step", "sim_time_s")})
                path.write_text(json.dumps(coverage), encoding="utf-8")
                frames = [{"mono_ns": row["mono_ns"], "main": "main.png", "wrist": "wrist.png"} for row in rows]
                take.path.write_text(json.dumps({**take.raw, "schema": "pyrua-demo-take-v1",
                                                 "frames": frames, "events": []}), encoding="utf-8")
                with self.assertRaisesRegex(render.InputError, "LIBERO capture"):
                    render.validate_capture(render.load_take(take.path), reference)

    def test_both_pi05_primitives_preserve_recorded_native_success(self):
        for native in (False, True):
            for name in ("pi0_pick", "pi0_doubled"):
                for recorded_success in (False, True):
                    with self.subTest(native=native, name=name, recorded_success=recorded_success), tempfile.TemporaryDirectory() as directory:
                        take, qualification, result = self.fixture(directory, native=native)
                        root = take.path.parent
                        if native:
                            call = json.loads((root / "calls.jsonl").read_text())
                            call["tool"] = name
                            if not recorded_success:
                                del call["summary"]["success"]
                            (root / "calls.jsonl").write_text(json.dumps(call) + "\n", encoding="utf-8")
                            qualification["calls_sha256"] = render.digest(root / "calls.jsonl")
                        else:
                            rows = [json.loads(line) for line in (root / "bridge.jsonl").read_text().splitlines()]
                            rows[2]["name"] = rows[3]["name"] = name
                            payload = rows[3]["value"]["log"]["result"]
                            if not recorded_success:
                                del payload["success"]
                            if name == "pi0_doubled":
                                rows[3]["value"] = payload
                            self.write_bridge(take, qualification, rows)
                        render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)

    def test_model_tails_are_not_clipped_to_bridge_lifetime(self):
        with tempfile.TemporaryDirectory() as directory:
            take, qualification, result = self.fixture(directory)
            rows = [json.loads(line) for line in (take.path.parent / "bridge.jsonl").read_text().splitlines()]
            rows[0]["monotonic_ns"], rows[1]["monotonic_ns"] = 5, 10
            self.write_bridge(take, qualification, rows)
            take.raw.update(started_ns=0, ended_ns=110)
            qualification["ended_ns"] = 120
            render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)

    def test_real_evidence_entrypoint_rejects_faked_no_vla_and_model_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            take, qualification, result = self.fixture(directory)
            root = take.path.parent
            frames, capture = self.capture_fixture(take)
            events = [{"episode": take.raw["episode"], "kind": kind, "start_ns": a, "end_ns": b,
                       "label": "bookkeeping-only"} for kind, a, b in (("main", 10, 20), ("action", 20, 80))]
            (root / "events.json").write_text(json.dumps({"events": events}), encoding="utf-8")
            raw = {**take.raw, "schema": "pyrua-demo-take-v1",
                   "frames": frames,
                   "events": [{**row, "source": {"path": "events.json", "sha256": render.digest(root / "events.json"),
                                                  "pointer": f"/events/{index}"}} for index, row in enumerate(events)],
                   "verification": {"schema": "pyrua-demo-verification-v1", "real_capture": True,
                       "clock": "node_monotonic_ns", "normal_model_run": True,
                       "capture": capture,
                       "qualification": self.bind(take, qualification, result)}}
            take.path.write_text(json.dumps(raw), encoding="utf-8")
            take = render.load_take(take.path)
            render.validate_evidence(take, "evolution")
            take.raw["no_vla"] = True
            with self.assertRaisesRegex(render.InputError, "no_vla:false"):
                render.validate_evidence(take, "evolution")
            take.raw["no_vla"] = False
            result["generation"] = {"errors": [], "returncode": 1}
            take.raw["verification"]["qualification"] = self.bind(take, qualification, result)
            with self.assertRaisesRegex(render.InputError, "clean model exit"):
                render.validate_evidence(take, "evolution")

    def test_only_exact_matched_full_libero_evolution_is_eligible(self):
        left = self.identity()
        render.validate_policy_pair(left, self.identity(), "evolution")
        for mode in ("acceptance", "early_stop", "async_admission"):
            with self.subTest(mode=mode), self.assertRaisesRegex(render.InputError, "only eligible for evolution"):
                render.validate_policy_pair(left, self.identity(), mode)
        variants = [{"robot": "robocasa"}, {"suite": "libero_10"}, {"task": "4"}, {"task": 4.0},
                    {"task": True}, {"seed": 3}, {"seed": 2.0}, {"no_vla": True},
                    {"rldx_profile": RldxEligibilityTests.PROFILE}, {"pi05_profile": None}]
        variants += [{"pi05_profile": {**self.PROFILE, key: value}} for key, value in (
            ("model_manifest_sha256", "b" * 64), ("model_manifest_sha256", "A" * 64),
            ("pi05_revision", "b" * 40), ("sam3_revision", "b" * 40), ("extra", True))]
        for variant in variants:
            with self.subTest(variant=variant), self.assertRaises(render.InputError):
                render.validate_policy_pair(left, {**self.identity(), **variant}, "evolution")
        self.assertIn("Pi0.5", render.policy_label(left))
        self.assertIn("SAM3", render.policy_label(left))
        self.assertNotIn("RLDX", render.policy_label(left))

    def test_integer_task_loads_and_standalone_import_uses_shared_profile_validation(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            take, _, _ = self.fixture(directory)
            for camera in ("main", "wrist"):
                Image.new("RGB", (1, 1)).save(take.path.parent / (camera + ".png"))
            raw = {**take.raw, "schema": "pyrua-demo-take-v1", "events": [],
                   "frames": [{"mono_ns": 10, "main": "main.png", "wrist": "wrist.png"}]}
            take.path.write_text(json.dumps(raw), encoding="utf-8")
            self.assertEqual(render.load_take(take.path).raw["task"], 4)
            for task in ("4", 4.0, True):
                take.path.write_text(json.dumps({**raw, "task": task}), encoding="utf-8")
                with self.subTest(task=task), self.assertRaisesRegex(render.InputError, "LIBERO task"):
                    render.load_take(take.path)
        original_path = sys.path[:]
        try:
            sys.path.insert(0, str(Path(render.__file__).parent))
            standalone = runpy.run_path(render.__file__, run_name="renderer_import_contract")
            standalone["validate_policy_pair"](self.identity(), self.identity(), "evolution")
        finally:
            sys.path[:] = original_path

    def test_native_and_harness_bind_qualification_and_raw_result_identities(self):
        for native in (False, True):
            with self.subTest(native=native), tempfile.TemporaryDirectory() as directory:
                take, qualification, result = self.fixture(directory, native=native)
                sources = render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)
                expected = {"qualification.json", "result.json"} | ({"launch.json", "calls.jsonl"} if native else {"bridge.jsonl"})
                self.assertEqual({Path(source["path"]).name for source in sources}, expected)
                if native:
                    self.assertNotIn("no_vla", result)
                    self.assertNotIn("pi05_profile", result)
            for source in ("qualification", "result"):
                for key, value in (("robot", "robocasa"), ("suite", "libero_10"), ("task", 5), ("task", 4.0),
                                   ("seed", 3), ("seed", 2.0), ("model", "other-model"), ("no_vla", True),
                                   ("pi05_profile", {**self.PROFILE, "model_manifest_sha256": "b" * 64}),
                                   ("rldx_profile", RldxEligibilityTests.PROFILE)):
                    with self.subTest(native=native, source=source, key=key, value=value), tempfile.TemporaryDirectory() as directory:
                        take, qualification, result = self.fixture(directory, native=native)
                        target = qualification if source == "qualification" else result
                        target[key] = value
                        if key == "pi05_profile":
                            target["no_vla"] = False
                        with self.assertRaises(render.InputError):
                            render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)

    def test_libero_qualification_schema_cannot_substitute_the_other_arm(self):
        for native in (False, True):
            with self.subTest(native=native), tempfile.TemporaryDirectory() as directory:
                take, qualification, result = self.fixture(directory, native=native)
                take.raw["arm"] = "harness" if native else "baseline"
                if not native:
                    qualification["arm"] = "baseline"
                    self.assertFalse((take.path.parent / "launch.json").exists())
                    self.assertFalse((take.path.parent / "calls.jsonl").exists())
                with self.assertRaisesRegex(render.InputError, "LIBERO qualification schema must match"):
                    render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)

    def test_native_launch_checkpoints_and_successful_actuation_cannot_be_substituted(self):
        faults = ("launch-profile", "launch-environment", "launch-identity", "launch-hash", "calls-hash",
                  "endpoint", "env-only", "primitive-set", "missing-macro", "no-actuation", "failed-call",
                  "native-failure", "native-error", "native-interrupted", "wrong-totals")
        for fault in faults:
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                take, qualification, result = self.fixture(directory, native=True)
                root = take.path.parent
                if fault in {"launch-profile", "launch-environment", "launch-identity"}:
                    launch = json.loads((root / "launch.json").read_text())
                    if fault == "launch-profile":
                        launch["pi05_profile"]["model_manifest_sha256"] = "b" * 64
                    elif fault == "launch-environment":
                        launch["policy_environment"]["SAM3_CHECKPOINT_PATH"] = "/other/sam3.pt"
                    else:
                        launch["seed"] = 3
                    (root / "launch.json").write_text(json.dumps(launch), encoding="utf-8")
                    qualification["launch_sha256"] = render.digest(root / "launch.json")
                elif fault in {"launch-hash", "calls-hash"}:
                    qualification[fault.split("-")[0] + "_sha256"] = "0" * 64
                elif fault == "endpoint":
                    result["host"]["boot_options"]["vla_endpoint"] = "127.0.0.1:9000"
                elif fault == "env-only":
                    result["host"]["boot_options"]["env_only"] = True
                elif fault == "primitive-set":
                    result["host"]["primitive_set"] = "no-vla"
                elif fault == "wrong-totals":
                    result["env_steps"] = 9
                else:
                    call = json.loads((root / "calls.jsonl").read_text())
                    if fault == "missing-macro":
                        call["tool"] = "set_gripper"
                    elif fault == "no-actuation":
                        call["env_steps"] = result["env_steps"] = qualification["env_steps"] = 0
                    elif fault == "failed-call":
                        call["ok"] = False
                    elif fault == "native-failure":
                        call["summary"]["success"] = False
                    elif fault == "native-error":
                        call["summary"]["error"] = "native primitive failure"
                    else:
                        call["summary"]["interrupted"] = True
                    (root / "calls.jsonl").write_text(json.dumps(call) + "\n", encoding="utf-8")
                    qualification["calls_sha256"] = render.digest(root / "calls.jsonl")
                with self.assertRaises(render.InputError):
                    render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)

    def test_harness_requires_real_bridge_motion_boot_and_clean_terminal_result(self):
        faults = ("missing-bridge", "hash", "boot-profile", "boot-environment", "host-environment", "boot-cell",
                  "boot-top-level", "boot-endpoint", "boot-clock", "call-clock", "missing-call-clock", "call-profile", "no-actuation",
                  "step-index-only", "native-failure", "envelope-failure", "native-error", "interrupted",
                  "wrong-tool", "unmatched-start", "outside-take", "terminal-failure", "bridge-cleanup",
                  "host-cleanup", "final-steps", "other-episode")
        for fault in faults:
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                take, qualification, result = self.fixture(directory)
                rows = [json.loads(line) for line in (take.path.parent / "bridge.jsonl").read_text().splitlines()]
                boot, call, terminal = rows[0], rows[3], rows[-1]
                if fault == "boot-profile":
                    boot["pi05_profile"]["model_manifest_sha256"] = "b" * 64
                elif fault in {"boot-environment", "host-environment"}:
                    (boot if fault == "boot-environment" else result)["policy_environment"]["PI05_CHECKPOINT_PATH"] = "/other/pi05"
                elif fault == "boot-cell":
                    boot["cell"]["task"] = 4.0
                elif fault == "boot-top-level":
                    boot["seed"] = 3
                elif fault == "boot-endpoint":
                    boot["boot_options"]["sam3_endpoint"] = "127.0.0.1:9000"
                elif fault == "boot-clock":
                    boot["boot_id"] = "other-boot"
                elif fault == "call-clock":
                    call["boot_id"] = "other-boot"
                elif fault == "missing-call-clock":
                    del call["boot_id"]
                elif fault == "call-profile":
                    call["pi05_profile"]["model_manifest_sha256"] = "b" * 64
                elif fault == "no-actuation":
                    call["env_steps_after"] = call["env_steps_before"]
                elif fault == "step-index-only":
                    del call["env_steps_after"]
                    call["value"]["step"] = 900
                elif fault == "native-failure":
                    call["value"]["log"]["result"]["success"] = False
                elif fault == "envelope-failure":
                    call["value"]["success"] = False
                elif fault == "native-error":
                    call["value"]["log"]["result"]["error"] = "native primitive failure"
                elif fault == "interrupted":
                    call["value"]["log"]["result"]["interrupted"] = True
                elif fault == "wrong-tool":
                    rows[2]["name"] = call["name"] = "set_gripper"
                elif fault == "unmatched-start":
                    rows[2]["name"] = "pi0_doubled"
                elif fault == "outside-take":
                    take.raw["ended_ns"] = 79
                elif fault == "terminal-failure":
                    terminal["success"] = False
                elif fault == "bridge-cleanup":
                    terminal["cleanup_errors"] = ["shutdown failed"]
                elif fault == "host-cleanup":
                    result["final_environment"]["cleanup_errors"] = ["shutdown failed"]
                elif fault == "final-steps":
                    result["final_environment"]["env_steps"] = 9
                elif fault == "other-episode":
                    for row in rows:
                        row["episode"] = "other-episode"
                self.write_bridge(take, qualification, rows)
                if fault == "missing-bridge":
                    del qualification["bridge"]
                elif fault == "hash":
                    qualification["bridge"]["sha256"] = "0" * 64
                with self.assertRaises(render.InputError):
                    render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)

    def test_libero_evolution_requires_qualified_success_and_clean_host(self):
        for native in (False, True):
            for fault in ("failed", "call-budget", "unqualified", "transport", "raw-outcome", "model-errors", "host-errors"):
                with self.subTest(native=native, fault=fault), tempfile.TemporaryDirectory() as directory:
                    take, qualification, result = self.fixture(directory, native=native)
                    success_key = "environment_success" if native else "success"
                    if fault == "failed":
                        qualification.update(qualified=False, environment_success=False)
                        result[success_key] = False
                    elif fault == "call-budget":
                        qualification.update(qualified=False, host_status="call_budget")
                        result["status"] = "call_budget"
                    elif fault == "unqualified":
                        qualification["qualified"] = False
                    elif fault == "transport":
                        qualification["transport_terminal"] = {"kind": "transport_error"}
                    elif fault == "raw-outcome":
                        result[success_key] = False
                    elif fault == "model-errors":
                        result["generation"] = {"errors": ["provider failure"]}
                    else:
                        result["host_errors"] = ["host failure"]
                    with self.assertRaises(render.InputError):
                        render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)

    def test_no_vla_evolution_still_admits_observed_unsuccessful_outcomes(self):
        for status in ("completed", "call_budget"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                take, qualification, result = RldxEligibilityTests.fixture(self, directory, no_vla=True)
                qualification.update(qualified=False, environment_success=False, host_status=status)
                result.update(status=status, success=False)
                render.validate_qualification(take, self.bind(take, qualification, result), evolution=True)

    def test_libero_cold_and_warm_must_keep_one_policy_and_cell(self):
        def pair():
            cold = FormalEvidenceTests.segment("cold", 2, [], FormalEvidenceTests.cold_forks())
            warm = FormalEvidenceTests.segment("warm", 3, [], [FormalEvidenceTests.warm_hit()])
            for segment in (cold, warm):
                for take in (segment.left, segment.right):
                    take.raw.update(self.identity(take.raw["seed"]))
            return cold, warm

        render.validate_formal_segments(list(pair()), "evolution")
        for key, value in (("suite", "libero_10"), ("task", 5),
                           ("pi05_profile", {**self.PROFILE, "model_manifest_sha256": "b" * 64})):
            cold, warm = pair()
            for take in (warm.left, warm.right):
                take.raw[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(render.InputError, "across seeds"):
                render.validate_formal_segments([cold, warm], "evolution")


class QuantitativeCardTests(unittest.TestCase):
    """Small arithmetic examples, not capture fixtures or performance claims."""

    @staticmethod
    def measured(index, kind, start, end, value=None, **raw):
        return render.Event(index, kind, start * render.NS, end * render.NS, "bookkeeping-only", value, raw)

    @staticmethod
    def take(events, start=0, duration=30):
        return render.Take(Path("bookkeeping.json"), "0" * 64,
                           {"episode": "bookkeeping", "started_ns": start * render.NS,
                            "ended_ns": (start + duration) * render.NS}, [], events)

    @staticmethod
    def reference(name="bookkeeping.json", pointer=""):
        return {"path": name, "sha256": "a" * 64, "pointer": pointer}

    @classmethod
    def continuation(cls):
        return {"outcome": "admitted", "actual_judgment": True, "execution_completed": True,
                "run_id": "bookkeeping-run", "call_id": "program", "action_call_ids": ["move"],
                "clock": "host_monotonic_ns",
                "execution_span": {"start_ns": render.NS, "end_ns": 3 * render.NS, "clock": "host_monotonic_ns",
                                   "raw_sources": [cls.reference("host.json")]},
                "action_spans": [{"call_id": "move", "root_call_id": "program", "name": "move_to_pose",
                                  "start_ns": render.NS + 100, "end_ns": 2 * render.NS, "clock": "host_monotonic_ns",
                                  "raw_sources": [cls.reference("host.json")]}],
                "independent_physical_actions": [{"action_call_id": "move", "root_call_id": "program",
                                                   "name": "move_to_pose", "motion_observed": True,
                                                   "start_ns": 9000, "end_ns": 9010, "clock": "bridge_monotonic_ns",
                                                   "raw_sources": [cls.reference("bridge.json")]}]}

    def test_wait_is_main_union_minus_intersection_not_wall_clock_or_duration_sum(self):
        events = [self.measured(0, "main", 0, 8), self.measured(1, "main", 5, 12),
                  self.measured(2, "main", 20, 24),
                  self.measured(3, "action", 2, 6, physical=True),
                  self.measured(4, "action", 4, 10, physical=True, outcome="failed"),
                  self.measured(5, "action", 14, 18, physical=True),
                  self.measured(6, "action", 21, 23, physical=True)]
        observed = metrics.TakeMetrics(self.take(events))
        self.assertEqual(observed.final["main"]["value"], 16)
        self.assertEqual(observed.final["action"]["value"], 14)
        self.assertEqual(observed.final["model_wait"]["value"], 6)
        self.assertEqual(observed.records(("model_wait",), 8 * render.NS)["model_wait"]["value"], 2)
        self.assertEqual(observed.records(("model_wait",), 19 * render.NS)["model_wait"]["value"], 4)
        self.assertEqual(observed.records(("model_wait",), 99 * render.NS)["model_wait"], observed.final["model_wait"])
        self.assertEqual(observed.final["gap_mean"]["exact_value"], {"numerator": 7, "denominator": 3})
        self.assertEqual(observed.final["gap_median"]["value"], 3)
        self.assertEqual(observed.receipt(("gap_mean",))["gap_mean"]["sample_count"], 3)

    def test_unknown_action_coverage_does_not_infer_robot_idle(self):
        observed = metrics.TakeMetrics(self.take([self.measured(0, "main", 1, 9),
                                                  self.measured(1, "action", 2, 3)]))
        self.assertIsNone(observed.final["model_wait"]["value"])
        self.assertIsNone(observed.final["action"]["value"])
        self.assertIsNone(observed.final["gap_mean"]["value"])

    def test_fork_overlap_is_distinct_identity_union_and_wait_is_not_a_proxy(self):
        events = [self.measured(0, "fork", 0, 10, fork_id="a", waitMs=900),
                  self.measured(1, "fork", 2, 8, fork_id="b"),
                  self.measured(2, "fork", 4, 6, fork_id="c"),
                  self.measured(3, "fork", 0, 10, fork_id="a"),
                  self.measured(4, "main", 5, 12)]
        observed = metrics.TakeMetrics(self.take(events))
        self.assertEqual(observed.final["fork_overlap"]["value"], 6)
        self.assertEqual(observed.final["fork_main_overlap"]["value"], 5)
        self.assertIsNone(observed.final["child_wait"]["value"])
        waits = [{"start_ns": 2 * render.NS, "end_ns": 7 * render.NS,
                  "clock": "node_monotonic_ns", "raw_sources": [self.reference()]},
                 {"start_ns": 4 * render.NS, "end_ns": 9 * render.NS,
                  "clock": "node_monotonic_ns", "raw_sources": [self.reference(pointer="/second")]}]
        events.append(self.measured(5, "decision", 2, 9, child_wait_intervals=waits))
        measured_wait = metrics.TakeMetrics(self.take(events))
        self.assertEqual(measured_wait.final["child_wait"]["value"], 7)
        self.assertEqual(measured_wait.records(("child_wait",), 5 * render.NS)["child_wait"]["value"], 3)

    def test_positive_decisions_and_unexecuted_admissions_never_count_as_handoffs(self):
        raw = self.continuation()
        cases = [{"outcome": "admitted", "actual_judgment": True},
                 {**raw, "execution_completed": False}, {**raw, "actual_judgment": False},
                 {**raw, "independent_physical_actions": []},
                 {**raw, "execution_span": None},
                 {**raw, "execution_span": {**raw["execution_span"], "clock": "bridge_monotonic_ns"}},
                 {**raw, "action_call_ids": ["unrelated"]},
                 {**raw, "independent_physical_actions": [{**raw["independent_physical_actions"][0], "motion_observed": False}]},
                 {**raw, "action_spans": [{**raw["action_spans"][0], "root_call_id": "unrelated"}]}]
        for invalid in cases:
            with self.subTest(raw=invalid):
                self.assertFalse(metrics.executed_handoff(invalid))
                observed = metrics.TakeMetrics(self.take([self.measured(0, "admit", 1, 2, **invalid)]))
                self.assertIsNone(observed.final["handoffs"]["value"])
        decision = self.measured(0, "decision", 1, 2, **raw)
        self.assertIsNone(metrics.TakeMetrics(self.take([decision])).final["handoffs"]["value"])

    def test_completed_physical_handoff_is_deduplicated_and_not_disclosed_early(self):
        raw = self.continuation()
        self.assertTrue(metrics.executed_handoff(raw))  # Host/bridge epochs intentionally differ.
        observed = metrics.TakeMetrics(self.take([self.measured(0, "admit", 1, 1, **raw),
                                                  self.measured(1, "admit", 1, 1, **raw)]))
        pending = observed.records(("handoffs",), 2 * render.NS)
        completed = observed.records(("handoffs",), 3 * render.NS)
        self.assertIsNone(pending["handoffs"]["value"])
        self.assertEqual(completed["handoffs"]["value"], 1)
        runs = []
        render.add_metric_run(runs, 0, pending)
        render.add_metric_run(runs, 1, completed)
        self.assertIsNone(runs[0]["values"]["handoffs"]["value"])
        self.assertEqual(runs[1]["values"]["handoffs"]["value"], 1)
        self.assertEqual(observed.final["handoffs"]["value"], 1)
        self.assertEqual(observed.final["handoffs"]["unit"], "handoffs")

    def test_handoff_execution_span_must_match_source_and_fit_the_take(self):
        raw = self.continuation()
        claimed = self.measured(0, "admit", 1, 1, **raw)
        take = self.take([claimed])
        changed = {**raw, "execution_span": {**raw["execution_span"], "end_ns": 8 * render.NS}}
        with self.assertRaisesRegex(render.InputError, "source mismatch: execution_span"):
            render.verified_metric_fields(take, claimed, changed)
        with self.assertRaisesRegex(render.InputError, "source mismatch: clock"):
            render.verified_metric_fields(take, claimed, {**raw, "clock": "bridge_monotonic_ns"})
        outside = {**raw, "execution_span": {**raw["execution_span"], "end_ns": 35 * render.NS}}
        claimed = self.measured(0, "admit", 1, 1, **outside)
        with self.assertRaisesRegex(render.InputError, "within the take"):
            render.verified_metric_fields(take, claimed, outside)

    def test_handoff_count_orders_host_completions_not_dispatches(self):
        slow = self.continuation()
        slow["execution_span"]["end_ns"] = 8 * render.NS
        fast = self.continuation()
        fast["call_id"] = "second-program"
        fast["action_call_ids"] = ["second-move"]
        fast["execution_span"].update(start_ns=2 * render.NS, end_ns=5 * render.NS)
        fast["action_spans"][0].update(call_id="second-move", root_call_id="second-program",
                                        start_ns=2 * render.NS + 100, end_ns=3 * render.NS)
        fast["independent_physical_actions"][0].update(action_call_id="second-move", root_call_id="second-program")
        observed = metrics.TakeMetrics(self.take([self.measured(0, "admit", 1, 1, **slow),
                                                  self.measured(1, "admit", 2, 2, **fast)]))
        self.assertIsNone(observed.records(("handoffs",), 4 * render.NS)["handoffs"]["value"])
        self.assertEqual(observed.records(("handoffs",), 5 * render.NS)["handoffs"]["value"], 1)
        self.assertEqual(observed.records(("handoffs",), 8 * render.NS)["handoffs"]["value"], 2)

    def test_feedback_is_not_physical_halt_or_invalidity_evidence(self):
        events = [self.measured(0, "disturbance", 1, 2, physical=True, outcome="applied"),
                  self.measured(1, "early_stop", 4, 5, actual_judgment=True, stopped_early=True, outcome="stopped"),
                  self.measured(2, "action", 2, 7, physical=True)]
        observed = metrics.TakeMetrics(self.take(events))
        self.assertEqual(observed.final["feedback_latency"]["value"], 3)
        for key in ("stop_latency", "invalid_actions", "invalid_time"):
            self.assertIsNone(observed.final[key]["value"])
        events.append(self.measured(3, "early_stop", 6, 6, stop_confirmed=True,
                                   confirmed_stop_ns=6 * render.NS, confirmation_clock="node_monotonic_ns",
                                   stop_confirmation_sources=[self.reference()]))
        confirmed = metrics.TakeMetrics(self.take(events))
        self.assertEqual(confirmed.final["stop_latency"]["value"], 4)
        self.assertIsNone(confirmed.records(("stop_latency",), 5 * render.NS)["stop_latency"]["value"])
        events[-1] = replace(events[-1], raw={**events[-1].raw, "confirmation_clock": "bridge_monotonic_ns"})
        self.assertIsNone(metrics.TakeMetrics(self.take(events)).final["stop_latency"]["value"])

    def test_invalid_actions_need_positive_identification_and_union_their_spans(self):
        evidence = [self.reference()]
        events = [self.measured(0, "disturbance", 1, 2, physical=True, outcome="applied"),
                  self.measured(1, "action", 3, 5, physical=True, invalid_action=True, call_id="a", invalid_action_evidence=evidence),
                  self.measured(2, "action", 4, 7, physical=True, invalid_action=True, call_id="a", invalid_action_evidence=evidence),
                  self.measured(3, "action", 5, 9, physical=True, invalid_action=True, call_id="b", invalid_action_evidence=evidence),
                  self.measured(4, "action", 10, 15, physical=True),
                  self.measured(5, "action", 16, 20, physical=True, invalid_action=True, call_id="c")]
        observed = metrics.TakeMetrics(self.take(events))
        self.assertEqual(observed.final["invalid_actions"]["value"], 2)
        self.assertEqual(observed.final["invalid_time"]["value"], 6)
        self.assertIsNone(observed.records(("invalid_actions",), 6 * render.NS)["invalid_actions"]["value"])

    def test_known_main_output_tokens_are_typed_and_deduplicated_per_request(self):
        fields = {"unit": "tokens", "token_kind": "output", "value_scope": "main", "run_id": "run"}
        events = [self.measured(0, "tokens", 1, 2, value=0, call_id="first", **fields),
                  self.measured(1, "tokens", 2, 3, value=100, call_id="second", **fields),
                  self.measured(2, "tokens", 2, 3, value=100, call_id="second", **fields),
                  self.measured(3, "tokens", 3, 4, value=900)]
        observed = metrics.TakeMetrics(self.take(events))
        self.assertEqual(observed.final["main_output_tokens"]["value"], 100)
        self.assertEqual(observed.records(("main_output_tokens",), 2 * render.NS)["main_output_tokens"]["value"], 0)
        self.assertIsNone(metrics.TakeMetrics(self.take(events[-1:])).final["main_output_tokens"]["value"])
        conflicting = self.measured(4, "tokens", 3, 4, value=200, call_id="second", **fields)
        self.assertIsNone(metrics.TakeMetrics(self.take(events + [conflicting])).final["main_output_tokens"]["value"])

    def test_completed_warm_hits_are_not_attempts_or_duplicate_source_counts(self):
        fields = {"unit": "calls", "value_scope": "completed_function_invocations", "outcome": "completed_hit",
                  "source": self.reference(pointer="/hit")}
        hit = self.measured(0, "reuse", 1, 2, value=3, **fields)
        events = [hit, replace(hit, index=1), self.measured(2, "reuse", 2, 3, value=99, outcome="attempted")]
        observed = metrics.TakeMetrics(self.take(events))
        self.assertEqual(observed.final["reuse_hits"]["value"], 3)
        self.assertIn("reuse_hits", metrics.metric_keys("evolution", "warm"))
        self.assertNotIn("reuse_hits", metrics.metric_keys("evolution", "cold"))

    def test_pair_delta_uses_own_elapsed_clocks_not_cross_host_epochs(self):
        left = metrics.TakeMetrics(self.take([], start=1000, duration=12))
        right = metrics.TakeMetrics(self.take([], start=900000, duration=15))
        card = metrics.pair_card(left, right, "early_stop", None, "bookkeeping-only", 1)
        self.assertEqual(card["baseline"]["elapsed"]["value"], 12)
        self.assertEqual(card["harness"]["elapsed"]["value"], 15)
        self.assertEqual(card["pair_delta"]["elapsed"]["value"], 3)
        self.assertEqual(card["pair_delta"]["elapsed"]["display"], "+3.00 s")
        self.assertIsNone(card["pair_delta"]["stop_latency"]["value"])
        self.assertEqual(metrics.metric_keys("acceptance"), ())

    def test_live_receipt_keeps_numeric_units_exact_values_and_frozen_runs(self):
        observed = metrics.TakeMetrics(self.take([self.measured(0, "main", 0, 2)]))
        values = observed.records(("main",), Fraction(render.NS, 3))
        self.assertEqual(values["main"]["display"], "0.33 s")
        self.assertEqual(values["main"]["exact_value"], {"numerator": 1, "denominator": 3})
        self.assertEqual(values["main"]["unit"], "s")
        runs = []
        render.add_metric_run(runs, 0, values)
        render.add_metric_run(runs, 1, values)
        render.add_metric_run(runs, 2, observed.records(("main",), render.NS))
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]["stop_frame"], 2)
        self.assertEqual(runs[1]["values"]["main"]["value"], 1)

    def test_probability_and_latency_have_distinct_display_units(self):
        probability = self.measured(0, "decision", 1, 2, value=0.87, unit="probability")
        latency = self.measured(1, "decision", 1, 2, value=87, unit="ms")
        self.assertNotIn("87%", render.event_caption(probability, render.NS))
        self.assertIn("概率=87%", render.event_caption(probability, 2 * render.NS))
        self.assertIn("87 ms", render.event_caption(latency, 2 * render.NS))
        self.assertNotIn("概率", render.event_caption(latency, 2 * render.NS))

    def test_formal_admit_rejects_positive_judgment_without_independent_execution(self):
        raw = {"outcome": "admitted", "actual_judgment": True, "run_id": "run", "call_id": "call"}
        for variant in (raw, {**raw, "execution_completed": True}):
            claimed = self.measured(0, "admit", 1, 2, **variant)
            with self.subTest(variant=variant), self.assertRaisesRegex(render.InputError, "positive decision"):
                render.verified_metric_fields(self.take([claimed]), claimed, variant)

    def test_metric_units_and_semantics_must_match_source_not_just_numeric_value(self):
        measured = self.measured(0, "tokens", 1, 2, value=30, unit="tokens", value_scope="main", token_kind="output",
                                 run_id="run", call_id="call")
        for key, forged in (("unit", "ms"), ("token_kind", "input"), ("value_scope", "child"), ("call_id", "another")):
            with self.subTest(key=key), self.assertRaisesRegex(render.InputError, key):
                render.verified_metric_fields(self.take([measured]), measured, {**measured.raw, key: forged})

    def test_physical_admission_references_are_hash_bound_and_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = []
            for name in ("host.json", "bridge.json"):
                path = root / name
                path.write_text(json.dumps({"bookkeeping": name}), encoding="utf-8")
                refs.append({"path": name, "sha256": render.digest(path), "pointer": ""})
            raw = self.continuation()
            raw["execution_span"]["raw_sources"] = [refs[0]]
            raw["action_spans"][0]["raw_sources"] = [refs[0]]
            raw["independent_physical_actions"][0]["raw_sources"] = [refs[1]]
            claimed = self.measured(0, "admit", 1, 2, **raw)
            take = replace(self.take([claimed]), path=root / "take.json")
            self.assertEqual(len(render.verified_metric_fields(take, claimed, raw)), 3)
            raw["independent_physical_actions"][0]["raw_sources"] = [refs[0]]
            with self.assertRaisesRegex(render.InputError, "independent evidence"):
                render.verified_metric_fields(take, claimed, raw)
            raw["independent_physical_actions"][0]["raw_sources"] = [{**refs[1], "sha256": "f" * 64}]
            with self.assertRaisesRegex(render.InputError, "digest mismatch"):
                render.verified_metric_fields(take, claimed, raw)

    def test_mixed_untyped_actions_leave_wait_and_gap_accounting_unknown(self):
        events = [self.measured(0, "main", 0, 10),
                  self.measured(1, "action", 1, 2, physical=True),
                  self.measured(2, "action", 4, 6),
                  self.measured(3, "action", 8, 9, physical=True)]
        observed = metrics.TakeMetrics(self.take(events))
        for key in ("model_wait", "gap_mean", "gap_median"):
            self.assertIsNone(observed.final[key]["value"])

    def test_zero_wait_and_zero_gap_require_actual_interval_coverage(self):
        events = [self.measured(0, "main", 2, 5),
                  self.measured(1, "action", 1, 3, physical=True),
                  self.measured(2, "action", 3, 6, physical=True)]
        observed = metrics.TakeMetrics(self.take(events))
        for key in ("model_wait", "gap_mean", "gap_median"):
            self.assertEqual(observed.final[key]["value"], 0)
            self.assertEqual(observed.final[key]["status"], "measured")
            self.assertIsNone(metrics.TakeMetrics(self.take([])).final[key]["value"])


if __name__ == "__main__":
    unittest.main()
