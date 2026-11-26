"""Pure replay/evidence-accounting tests, not robot fixtures or performance evidence.

Run from the repository root:
    python -m unittest evaluation.harness2.demo_render_test
No rendering, ffmpeg, model, robot, or private network is invoked by these tests.
"""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import json
import tempfile
import unittest

from evaluation.harness2 import demo_render as render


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
            path.write_text(json.dumps({"events": [base]}) + "\n", encoding="utf-8")
            reference = {"path": path.name, "sha256": render.digest(path), "line": 1, "pointer": "/events/0"}
            matching = render.Event(0, "admit", 10, 20, "bookkeeping-only", 0.2, {"source": reference})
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


if __name__ == "__main__":
    unittest.main()
