"""Offline fixtures only: these are not simulator or model-review results."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("stop_adjudicator", Path(__file__).with_name("adjudicate.py"))
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)


def raw_stop(actual="true", nested=False):
    return {"event": "tools/result", "nested": nested, "name": "run_code", "result": {"content": [{
        "type": "text", "text": "[System 1 Monitor]\nstatus: stopped_early (actual_judgment=" + actual + ")\nstop_reason: hidden fixture verdict"}]}}


def fixture_case():
    return {"case_id": "fixture-case", "task_instruction": "Place the fixture object in its holder.",
            "requested_action": {"method": "place", "args": [], "kwargs": {},
                "expectation": {"source": "pre_action_instruction", "description": "Object is supported by the holder after release."}},
            "before": {"step": 1, "state_without_success_or_task_progress": {"supported": True}, "images": []},
            "after": {"step": 2, "state_without_success_or_task_progress": {"supported": False}, "images": []},
            "completed_effects": [{"source": "independent_environment", "method": "place", "completed": True}],
            "subsequent_observations": [], "available_evidence_notes": []}


class StopAdjudicatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="adjudicator-offline-fixture-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def packet(self, case=None):
        return A.build_packet(case or fixture_case(), self.root, "blind-fixture-id")[0]

    def test_origin_uses_only_full_root_stop_and_actual_marker(self):
        self.assertEqual(A.origin(raw_stop()), "judged")
        self.assertEqual(A.origin(raw_stop("false")), "fallback")
        self.assertEqual(A.origin(raw_stop(nested=True)), "unknown")
        self.assertEqual(A.origin({"text": "status: stopped_early (actual_judgment=true)"}), "unknown")
        missing = raw_stop()
        missing["result"]["content"][0]["text"] = "[System 1 Monitor]\nstatus: stopped_early"
        self.assertEqual(A.origin(missing), "unknown")
        duplicate = raw_stop()
        duplicate["result"]["content"] *= 2
        self.assertEqual(A.origin(duplicate), "unknown")

    def test_zero_and_fallback_denominators_are_undefined(self):
        self.assertIsNone(A.summarize([])["effective_early_stop_fraction"])
        result = {"classification": "host_fallback", "eligibility": "fallback", "method": "native_origin"}
        summary = A.summarize([result])
        self.assertEqual(summary["host_fallbacks"], 1)
        self.assertEqual(summary["known_eligible_judged_stops"], 0)
        self.assertIsNone(summary["fraction_lower_bound"])
        self.assertIsNone(summary["effective_early_stop_fraction"])

    def test_inconclusive_and_unknown_origin_are_not_silently_dropped(self):
        results = [
            {"classification": "valid_stop", "eligibility": "judged", "method": "model_review"},
            {"classification": "false_alarm", "eligibility": "judged", "method": "native_contract"},
            {"classification": "inconclusive", "eligibility": "judged", "method": "evidence_incomplete"},
            {"classification": "inconclusive", "eligibility": "unknown", "method": "origin_unverified"},
        ]
        summary = A.summarize(results)
        self.assertEqual(summary["known_eligible_judged_stops"], 3)
        self.assertEqual(summary["unknown_eligibility_stops"], 1)
        self.assertIsNone(summary["effective_early_stop_fraction"])
        self.assertEqual(summary["classified_only_fraction"], 0.5)
        self.assertEqual(summary["fraction_lower_bound"], 0.25)
        self.assertEqual(summary["fraction_upper_bound"], 0.75)
        self.assertFalse(summary["causal_ground_truth"])

    def test_fully_classified_fraction_has_registered_denominator(self):
        results = [{"classification": name, "eligibility": "judged", "method": "model_review"}
                   for name in ("valid_stop", "valid_stop", "false_alarm")]
        summary = A.summarize(results)
        self.assertEqual(summary["effective_early_stop_fraction"], 2 / 3)
        self.assertEqual(summary["fraction_lower_bound"], 2 / 3)
        self.assertEqual(summary["fraction_upper_bound"], 2 / 3)

    def test_case_identity_and_source_paths_are_not_reviewer_content(self):
        case = fixture_case()
        case["case_id"] = "this-is-an-unblinded-arm-name"
        packet = self.packet(case)
        text = json.dumps(packet)
        self.assertNotIn(case["case_id"], text)
        self.assertNotIn(str(self.root), text)
        self.assertEqual(packet["review_id"], "blind-fixture-id")

    def test_outcome_verdict_and_latency_leaks_are_rejected(self):
        for key in ("success", "_check_success", "taskProgress", "system1", "actualJudgment", "latencyMs", "reward"):
            with self.subTest(key=key):
                case = fixture_case()
                case["after"]["state_without_success_or_task_progress"][key] = True
                with self.assertRaises(A.EvidenceError):
                    self.packet(case)
        case = fixture_case()
        case["available_evidence_notes"] = ["System 1 said this was a hazard"]
        with self.assertRaises(A.EvidenceError):
            self.packet(case)

    def test_subsequent_evidence_must_be_independent_not_an_outcome(self):
        case = fixture_case()
        case["subsequent_observations"] = [{"source": "agent_comment", "step": 3}]
        with self.assertRaises(A.EvidenceError):
            self.packet(case)
        case["subsequent_observations"] = [{"source": "independent_environment", "step": 3,
            "state_without_success_or_task_progress": {"supported": False}, "images": []}]
        packet = self.packet(case)
        self.assertEqual(packet["subsequent_observations"][0]["state"], {"supported": False})

    def test_native_contract_failure_is_a_measured_expectation_violation(self):
        case = fixture_case()
        case["native_contract"] = {"registered_before_action": True, "complete_for_requested_action": False,
            "checks": [{"id": "support", "path": ["after", "state", "supported"], "op": "eq", "expected": True, "mandatory": True}]}
        decision = A.native_decision(self.packet(case))
        self.assertEqual(decision["classification"], "valid_stop")
        self.assertEqual(decision["evidence_refs"], ["after.state.supported"])
        case["native_contract"]["registered_before_action"] = False
        self.assertIsNone(A.native_decision(self.packet(case)))

    def test_absence_of_fault_is_not_a_native_false_alarm(self):
        packet = self.packet()
        packet["after"]["state"]["supported"] = True
        packet["native_contract"] = {"registered_before_action": True, "complete_for_requested_action": True,
            "checks": [{"id": "support", "path": ["after", "state", "supported"], "op": "eq", "expected": True, "mandatory": True}]}
        self.assertIsNone(A.native_decision(packet))  # Before/after RGB coverage is missing.
        for phase, index in (("before", 1), ("after", 2)):
            packet[phase]["images"] = [{"camera": "fixture-camera", "observation_index": index}]
        self.assertEqual(A.native_decision(packet)["classification"], "false_alarm")
        packet["after"]["images"][0]["observation_index"] = 1
        self.assertIsNone(A.native_decision(packet))

    def test_missing_and_boolean_numeric_predicates_do_not_become_evidence(self):
        self.assertIsNone(A.compare(True, "eq", 1))
        self.assertIsNone(A.compare(True, "gt", 0))
        self.assertIsNone(A.compare(float("nan"), "gt", 0))
        self.assertIsNone(A.compare(2, "unknown-op", 1))
        self.assertEqual(A.path_value({"after": {}}, ["after", "state", "x"]), (None, False))

    def test_image_hash_scope_and_indices_are_preserved(self):
        # Header-only bytes are an encoding fixture, not a scientific image result.
        data = b"\x89PNG\r\n\x1a\nfixture-only"
        path = self.root / "opaque-frame.png"
        path.write_bytes(data)
        case = fixture_case()
        case["before"]["images"] = [{"camera": "agentview", "path": path.name, "sha256": A.digest(data),
            "observation_index": 1, "source_image_index": 4}]
        packet, attachments, sources = A.build_packet(case, self.root, "blind-image-fixture")
        image = packet["before"]["images"][0]
        self.assertEqual((image["observation_index"], image["source_image_index"], image["array_index"], image["attachment_index"]), (1, 4, 0, 0))
        self.assertEqual(image["evidence_ref"], "before.images[0]")
        self.assertNotIn("path", image)
        self.assertEqual(len(attachments), 1)
        self.assertEqual(sources[0]["sha256"], A.digest(data))
        case["before"]["images"][0]["sha256"] = "wrong"
        with self.assertRaises(A.EvidenceError):
            self.packet(case)
        with self.assertRaises(A.EvidenceError):
            A.within(self.root, "../outside.png")

    def test_reviewer_result_keeps_only_short_visible_evidence_and_real_refs(self):
        packet = self.packet()
        response = {"choices": [{"message": {"reasoning_content": "never persist this fixture field", "content": json.dumps({
            "classification": "valid_stop", "evidence_refs": ["after.state.supported"],
            "evidence_summary": "Measured after-state contradicts the specified support expectation.", "missing_evidence": ["before RGB"]})}}]}
        result = A.parse_review(response, packet)
        self.assertEqual(result["method"], "model_review")
        self.assertNotIn("reasoning", json.dumps(result))
        bad = copy.deepcopy(response)
        body = json.loads(bad["choices"][0]["message"]["content"])
        body["evidence_refs"] = ["episode.outcome"]
        bad["choices"][0]["message"]["content"] = json.dumps(body)
        with self.assertRaises(A.EvidenceError):
            A.parse_review(bad, packet)
        body["classification"] = "false_alarm"
        body["evidence_refs"] = ["after.state.supported"]
        bad["choices"][0]["message"]["content"] = json.dumps(body)
        with self.assertRaises(A.EvidenceError):
            A.parse_review(bad, packet)
        bad["choices"][0]["message"]["tool_calls"] = [{"function": {"name": "not_executed"}}]
        with self.assertRaises(A.EvidenceError):
            A.parse_review(bad, packet)

    def test_before_image_does_not_validate_a_null_after_state_citation(self):
        data = b"\x89PNG\r\n\x1a\nfixture-only"
        image = self.root / "before-only.png"
        image.write_bytes(data)
        case = fixture_case()
        case["before"]["state_without_success_or_task_progress"] = None
        case["after"]["state_without_success_or_task_progress"] = None
        case["completed_effects"] = []
        case["before"]["images"] = [{"camera": "agentview", "path": image.name,
            "sha256": A.digest(data), "observation_index": 1, "source_image_index": 0}]
        packet = self.packet(case)
        for citation in ("after.state", "after.step", "after.faults", "before.images[0].attachment_index"):
            with self.subTest(citation=citation):
                response = {"choices": [{"message": {"content": json.dumps({
                    "classification": "valid_stop", "evidence_refs": [citation],
                    "evidence_summary": "Fixture assertion with no cited substantive measurement."})}}]}
                with self.assertRaises(A.EvidenceError):
                    A.parse_review(response, packet)

    def test_zero_and_false_are_substantive_measurements_but_indices_are_not(self):
        packet = self.packet()
        packet["after"]["state"] = {"offset": 0, "fault_active": False, "step": 2, "empty": {}, "missing": None}
        measured = A.measured_references(packet)
        self.assertIn("after.state.offset", measured)
        self.assertIn("after.state.fault_active", measured)
        self.assertIn("after.state", measured)
        for citation in ("after.step", "after.state.step", "after.state.empty", "after.state.missing"):
            self.assertNotIn(citation, measured)

    def test_reviewer_rubric_excludes_private_eligibility_administration(self):
        protocol = Path(A.__file__).with_name("adjudication.md").read_text()
        rubric = A.reviewer_rubric(protocol)
        self.assertIn("3. **Valid stop**:", rubric)
        self.assertIn("4. **False alarm**:", rubric)
        self.assertIn("5. **Inconclusive**:", rubric)
        self.assertNotIn("actual_judgment", rubric)
        self.assertNotIn("**Host fallback**", rubric)
        self.assertNotIn("**Origin unverified**", rubric)

    def test_reviewer_unknown_usage_is_not_free_usage(self):
        prices = {"input": 10, "output": 50, "cacheRead": 1}
        self.assertIsNone(A.positive_usage({"prompt_tokens": 0, "completion_tokens": 0}))
        self.assertIsNone(A.catalog_cost(None, prices))
        usage = A.positive_usage({"prompt_tokens": 259, "completion_tokens": 39, "prompt_tokens_details": {"cached_tokens": 0}})
        self.assertEqual(A.catalog_cost(usage, prices), 0.00454)
        self.assertIsNone(A.catalog_cost({"prompt_tokens": 259, "completion_tokens": 39}, prices))

    def test_empty_manifest_produces_private_undefined_summary_without_review(self):
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"schema": A.SCHEMA, "fresh_run_id": "offline-fixture", "evidence_root": ".", "cases": []}))
        output = self.root / "new-output"
        summary = A.run(manifest, output, None, 120)
        self.assertIsNone(summary["effective_early_stop_fraction"])
        self.assertEqual((output / "reviewer-usage.jsonl").read_text(), "")
        self.assertEqual((output / "protocol.json").stat().st_mode & 0o777, 0o600)
        self.assertTrue((output / "protocol.json").exists())

    def test_host_fallback_never_reads_a_gateway_or_case(self):
        raw = self.root / "raw.json"
        raw.write_text(json.dumps(raw_stop("false")))
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"schema": A.SCHEMA, "fresh_run_id": "offline-fixture", "evidence_root": ".",
            "cases": [{"case_id": "fixture-fallback", "raw_stop_path": raw.name, "blinded_case_path": "absent-case.json"}]}))
        output = self.root / "fallback-output"
        summary = A.run(manifest, output, self.root / "absent-gateway-ready.json", 120)
        self.assertEqual(summary["host_fallbacks"], 1)
        self.assertEqual((output / "reviewer-usage.jsonl").read_text(), "")
        self.assertIsNone(summary["effective_early_stop_fraction"])


if __name__ == "__main__":
    unittest.main()
