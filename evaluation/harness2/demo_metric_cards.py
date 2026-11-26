"""Measured film cards; pure accounting over already source-verified demo events.

All arithmetic stays on a take's node-monotonic clock. Physical continuation
receipts may use a different clock: they identify execution, never supply a
latency. Unknown is None, including absent invalidity, child-wait or token data.
Interval indexes and discrete statistics are built once, not sorted per frame.
"""
from __future__ import annotations

from bisect import bisect_right, insort
from fractions import Fraction

NS = 1_000_000_000

# key: (Chinese label, unit, exact accounting rule)
SPECS = {
    "elapsed": ("本对实测墙钟", "s", "take end minus start; own node clock"),
    "main": ("主模型累计", "s", "union of measured main intervals"),
    "action": ("物理执行累计", "s", "union of measured physical action intervals, including failed work"),
    "stop_latency": ("扰动→确认停机", "s", "confirmed physical stop minus applied disturbance end on the same node clock"),
    "feedback_latency": ("扰动→执行中断反馈", "s", "native stopped_early executor feedback minus applied disturbance end; not physical stopping or detection latency"),
    "invalid_actions": ("已识别无效动作", "actions", "distinct positively identified physical actions overlapping the post-disturbance window; not all invalid work"),
    "invalid_time": ("已识别无效动作时间", "s", "union of positively identified invalid physical action spans after the disturbance; disclosed after identification"),
    "model_wait": ("模型等待·无执行", "s", "main interval union minus its intersection with physical action interval union; unlabelled gaps excluded"),
    "gap_mean": ("动作间隔·均值", "s", "mean max(0, next physical action start minus previous running maximum end); overlap contributes zero"),
    "gap_median": ("动作间隔·中位数", "s", "median of the same adjacent physical action gaps; no leading/trailing idle time"),
    "handoffs": ("已执行接续", "handoffs", "distinct (run_id, call_id) admissions after source-bound host execution_span.end_ns, with independently observed physical continuation; not dispatches or positive judgments"),
    "fork_overlap": ("至少两支分支重叠", "s", "union of times with at least two distinct measured fork identities active; triple overlap counted once"),
    "fork_main_overlap": ("分支∩主模型", "s", "intersection of fork interval union and main interval union"),
    "child_wait": ("子任务等待·直接观测", "s", "union of explicitly measured child_wait_intervals; never fork lifetime or materialization wait"),
    "reuse_hits": ("已完成复用调用", "calls", "source-deduplicated completed_hit invocation counts for this warm take, not attempted calls"),
    "main_output_tokens": ("已知主模型输出", "tokens", "sum of known output-token counts per unique main request; not unmeasured requests or reasoning usage"),
}


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def intersection(left, right):
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) < min(b, d):
            result.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return result


def difference(left, right):
    result, j = [], 0
    for start, end in left:
        while j < len(right) and right[j][1] <= start:
            j += 1
        cursor, k = start, j
        while k < len(right) and right[k][0] < end:
            a, b = right[k]
            if cursor < a:
                result.append((cursor, min(a, end)))
            cursor = max(cursor, b)
            k += 1
        if cursor < end:
            result.append((cursor, end))
    return result


class IntervalIndex:
    def __init__(self, intervals, observed=True):
        self.intervals = merge(intervals)
        self.starts = [a for a, _ in self.intervals]
        self.prefix = [0]
        for a, b in self.intervals:
            self.prefix.append(self.prefix[-1] + b - a)
        self.observed = observed

    def value(self, now):
        if not self.observed:
            return None
        index = bisect_right(self.starts, now) - 1
        if index < 0:
            return 0
        a, b = self.intervals[index]
        return self.prefix[index] + min(now, b) - a


class Steps:
    def __init__(self, checkpoints=()):
        rows = sorted(checkpoints, key=lambda row: row[0])
        self.times = [row[0] for row in rows]
        self.values = [row[1] for row in rows]

    def value(self, now):
        index = bisect_right(self.times, now) - 1
        return self.values[index] if index >= 0 else None


def _has_sources(value):
    return isinstance(value, list) and bool(value) and all(
        isinstance(ref, dict) and isinstance(ref.get("path"), str)
        and isinstance(ref.get("sha256"), str) and ("line" in ref or "pointer" in ref)
        for ref in value)


def executed_handoff(raw):
    """Join identities and host completion; never compare host and bridge time."""
    if not (raw.get("actual_judgment") is True and raw.get("execution_completed") is True
            and raw.get("outcome") == "admitted"
            and all(isinstance(raw.get(k), str) and raw[k] for k in ("run_id", "call_id"))):
        return False
    execution = raw.get("execution_span")
    if not (isinstance(execution, dict) and raw.get("clock") == "host_monotonic_ns"
            and execution.get("clock") == raw["clock"]
            and type(execution.get("start_ns")) is int and type(execution.get("end_ns")) is int
            and 0 <= execution["start_ns"] < execution["end_ns"]
            and _has_sources(execution.get("raw_sources"))):
        return False
    ids = raw.get("action_call_ids")
    spans, physical = raw.get("action_spans"), raw.get("independent_physical_actions")
    if not (isinstance(ids, list) and ids and all(isinstance(i, str) and i for i in ids)
            and len(set(ids)) == len(ids) and isinstance(spans, list) and isinstance(physical, list)):
        return False
    for rows, identity in ((spans, "call_id"), (physical, "action_call_id")):
        if not all(isinstance(row, dict) for row in rows):
            return False
        if (len(rows) != len(ids) or not all(isinstance(row.get(identity), str) for row in rows)
                or {row[identity] for row in rows} != set(ids)):
            return False
        for row in rows:
            if not (row.get("root_call_id") == raw["call_id"]
                    and type(row.get("start_ns")) is int and type(row.get("end_ns")) is int
                    and 0 <= row["start_ns"] < row["end_ns"]
                    and isinstance(row.get("clock"), str) and bool(row["clock"])
                    and _has_sources(row.get("raw_sources"))):
                return False
    return (all(row["clock"] == execution["clock"]
                and execution["start_ns"] <= row["start_ns"] < row["end_ns"] <= execution["end_ns"]
                for row in spans)
            and all(row.get("motion_observed") is True for row in physical))


def _unique_sources(events):
    seen, result = set(), []
    for event in sorted(events, key=lambda e: (e.end_ns, e.index)):
        ref = event.raw.get("source", {})
        identity = (ref.get("sha256"), ref.get("line"), ref.get("pointer", "")) if ref else (event.index,)
        if identity not in seen:
            seen.add(identity)
            result.append(event)
    return result


def _sum_steps(events, amount):
    total, rows = 0, []
    for event in sorted(events, key=lambda e: (e.end_ns, e.index)):
        total += amount(event)
        rows.append((event.end_ns, total))
    return Steps(rows)


def _fork_overlap(events):
    by_id = {}
    for event in events:
        by_id.setdefault(event.raw["fork_id"], []).append((event.start_ns, event.end_ns))
    edges = {}
    for intervals in by_id.values():
        for a, b in merge(intervals):
            edges[a] = edges.get(a, 0) + 1
            edges[b] = edges.get(b, 0) - 1
    active, previous, result = 0, None, []
    for stamp, change in sorted(edges.items()):
        if active >= 2 and previous is not None:
            result.append((previous, stamp))
        active += change
        previous = stamp
    return result


def metric_keys(mode, phase=None):
    if mode == "early_stop":
        return ("elapsed", "stop_latency", "feedback_latency", "invalid_actions", "invalid_time")
    if mode == "async_admission":
        return ("elapsed", "model_wait", "gap_mean", "gap_median", "handoffs")
    if mode == "evolution":
        return (("elapsed", "reuse_hits", "main_output_tokens", "fork_overlap", "fork_main_overlap", "child_wait")
                if phase == "warm" else
                ("elapsed", "fork_overlap", "fork_main_overlap", "child_wait", "main_output_tokens"))
    return ()


def live_keys(mode, phase=None):
    if mode == "early_stop":
        return ("main", "action", "stop_latency", "feedback_latency", "invalid_actions", "invalid_time")
    if mode == "async_admission":
        return ("main", "action", "model_wait", "gap_mean", "gap_median", "handoffs")
    if mode == "evolution":
        return ("fork_overlap", "fork_main_overlap", "child_wait", "main_output_tokens") + (("reuse_hits",) if phase == "warm" else ())
    return ()


def display_value(value, unit, signed=False):
    if value is None:
        return "未知（未测）"
    suffix = {"s": "s", "actions": "次", "handoffs": "次", "calls": "次", "tokens": "token"}[unit]
    if unit == "s":
        return f"{float(value):+.2f} {suffix}" if signed else f"{float(value):.2f} {suffix}"
    return f"{int(value):+d} {suffix}" if signed else f"{int(value):d} {suffix}"


def numeric_record(value, unit, signed=False):
    exact = Fraction(value) if value is not None else None
    return {"value": (exact.numerator if exact.denominator == 1 else float(exact)) if exact is not None else None,
            "unit": unit, "status": "measured" if exact is not None else "unknown",
            "exact_value": {"numerator": exact.numerator, "denominator": exact.denominator} if exact is not None else None,
            "display": display_value(value, unit, signed)}


class TakeMetrics:
    def __init__(self, take):
        self.take = take
        self.start, self.end = take.started_ns, take.raw["ended_ns"]
        self.series, self.evidence = {}, {}
        events = _unique_sources(take.events)
        main = [e for e in events if e.kind == "main" and e.start_ns < e.end_ns]
        actions = [e for e in events if e.kind == "action" and e.raw.get("physical") is True and e.start_ns < e.end_ns]
        action_coverage_known = all(e.raw.get("physical") is True for e in events if e.kind == "action")
        forks = [e for e in events if e.kind == "fork" and isinstance(e.raw.get("fork_id"), str) and e.raw["fork_id"]]
        for key, rows in (("main", main), ("action", actions)):
            self.series[key] = IntervalIndex([(e.start_ns, e.end_ns) for e in rows], bool(rows))
            self.evidence[key] = rows
        main_intervals, action_intervals = self.series["main"].intervals, self.series["action"].intervals
        fork_intervals = merge((e.start_ns, e.end_ns) for e in forks)
        self.series["model_wait"] = IntervalIndex(difference(main_intervals, action_intervals), bool(main and actions and action_coverage_known))
        self.evidence["model_wait"] = main + actions
        self.series["fork_overlap"] = IntervalIndex(_fork_overlap(forks), bool(forks))
        self.series["fork_main_overlap"] = IntervalIndex(intersection(fork_intervals, main_intervals), bool(forks and main))
        self.evidence["fork_overlap"], self.evidence["fork_main_overlap"] = forks, forks + main
        self._gaps(actions if action_coverage_known else [])
        self._stops_and_invalid(events, actions)
        self._counts(events)
        waits = [(e, span) for e in events for span in e.raw.get("child_wait_intervals", [])
                 if span.get("clock") == "node_monotonic_ns" and _has_sources(span.get("raw_sources"))]
        self.series["child_wait"] = IntervalIndex([(span["start_ns"], span["end_ns"]) for _, span in waits], bool(waits))
        self.evidence["child_wait"] = [e for e, _ in waits]
        self.final = self.records(tuple(SPECS), self.end - self.start)

    def _gaps(self, actions):
        ordered = sorted(actions, key=lambda e: (e.start_ns, e.end_ns, e.index))
        mean_rows, median_rows, samples = [], [], []
        total, previous_end = 0, None
        for action in ordered:
            if previous_end is not None:
                gap = max(0, action.start_ns - previous_end)
                insort(samples, gap)
                total += gap
                count = len(samples)
                median = Fraction(samples[count // 2]) if count % 2 else Fraction(samples[count // 2 - 1] + samples[count // 2], 2)
                mean_rows.append((action.start_ns, Fraction(total, count)))
                median_rows.append((action.start_ns, median))
            previous_end = max(previous_end or action.end_ns, action.end_ns)
        self.series["gap_mean"], self.series["gap_median"] = Steps(mean_rows), Steps(median_rows)
        self.evidence["gap_mean"] = self.evidence["gap_median"] = ordered
        self.gap_sample_count = len(samples)

    def _stops_and_invalid(self, events, actions):
        disturbances = [e for e in events if e.kind == "disturbance" and e.raw.get("physical") is True and e.raw.get("outcome") == "applied"]
        disturbance = disturbances[0] if len(disturbances) == 1 else None
        stops = [e for e in events if disturbance is not None and e.kind == "early_stop"
                 and e.raw.get("stop_confirmed") is True and e.raw.get("confirmed_stop_ns") == e.end_ns
                 and e.raw.get("confirmation_clock") == "node_monotonic_ns"
                 and _has_sources(e.raw.get("stop_confirmation_sources")) and e.end_ns >= disturbance.end_ns]
        first = min(stops, key=lambda e: e.end_ns) if stops else None
        self.series["stop_latency"] = Steps([(first.end_ns, first.end_ns - disturbance.end_ns)] if first else [])
        self.evidence["stop_latency"] = [disturbance, first] if first else []
        feedback = [e for e in events if disturbance is not None and e.kind == "early_stop"
                    and e.raw.get("actual_judgment") is True and e.raw.get("stopped_early") is True
                    and e.end_ns >= disturbance.end_ns]
        first_feedback = min(feedback, key=lambda e: e.end_ns) if feedback else None
        self.series["feedback_latency"] = Steps([(first_feedback.end_ns, first_feedback.end_ns - disturbance.end_ns)] if first_feedback else [])
        self.evidence["feedback_latency"] = [disturbance, first_feedback] if first_feedback else []
        invalid = [e for e in actions if disturbance is not None and e.end_ns > disturbance.end_ns
                   and e.raw.get("invalid_action") is True and _has_sources(e.raw.get("invalid_action_evidence"))
                   and isinstance(e.raw.get("call_id"), str) and e.raw["call_id"]]
        by_call = {}
        for event in invalid:
            by_call.setdefault(event.raw["call_id"], []).append(event)
        # One call can have several spans; disclose it only after all identified spans end.
        calls = sorted(by_call.values(), key=lambda rows: max(e.end_ns for e in rows))
        count_rows, time_rows, spans = [], [], []
        for count, rows in enumerate(calls, 1):
            spans.extend((max(e.start_ns, disturbance.end_ns), e.end_ns) for e in rows)
            end = max(e.end_ns for e in rows)
            count_rows.append((end, count))
            time_rows.append((end, sum(b - a for a, b in merge(spans))))
        self.series["invalid_actions"], self.series["invalid_time"] = Steps(count_rows), Steps(time_rows)
        self.evidence["invalid_actions"] = self.evidence["invalid_time"] = ([disturbance] + invalid) if invalid else []

    def _counts(self, events):
        admissions = {}
        for event in events:
            if event.kind == "admit" and executed_handoff(event.raw):
                key = (event.raw["run_id"], event.raw["call_id"])
                previous = admissions.get(key)
                if previous is None or event.raw["execution_span"]["end_ns"] > previous.raw["execution_span"]["end_ns"]:
                    admissions[key] = event
        admitted = sorted(admissions.values(), key=lambda e: (e.raw["execution_span"]["end_ns"], e.index))
        self.series["handoffs"] = Steps((e.raw["execution_span"]["end_ns"], count)
                                        for count, e in enumerate(admitted, 1))
        self.evidence["handoffs"] = admitted
        hits = [e for e in events if e.kind == "reuse" and e.raw.get("outcome") == "completed_hit"
                and e.raw.get("unit") == "calls" and e.raw.get("value_scope") == "completed_function_invocations"
                and type(e.value) is int and e.value > 0]
        self.series["reuse_hits"] = _sum_steps(hits, lambda e: e.value)
        self.evidence["reuse_hits"] = hits
        requests, conflict = {}, False
        for event in events:
            if not (event.kind == "tokens" and event.raw.get("unit") == "tokens"
                    and event.raw.get("token_kind") == "output" and event.raw.get("value_scope") == "main"
                    and type(event.value) is int and event.value >= 0
                    and all(isinstance(event.raw.get(k), str) and event.raw[k] for k in ("run_id", "call_id"))):
                continue
            key = (event.raw["run_id"], event.raw["call_id"])
            if key in requests and requests[key].value != event.value:
                conflict = True
            requests.setdefault(key, event)
        known = list(requests.values()) if not conflict else []
        self.series["main_output_tokens"] = _sum_steps(known, lambda e: e.value)
        self.evidence["main_output_tokens"] = known

    def records(self, keys, elapsed):
        now = min(self.end, self.start + max(0, elapsed))
        result = {}
        for key in keys:
            unit = SPECS[key][1]
            value = now - self.start if key == "elapsed" else self.series[key].value(now)
            if value is not None and unit == "s":
                value = Fraction(value, NS)
            result[key] = numeric_record(value, unit)
        return result

    def receipt(self, keys):
        return {key: {**self.final[key], "label": SPECS[key][0], "method": SPECS[key][2],
                      "scope": "this take; known observations only",
                      "event_refs": [{"event_index": e.index, "source": e.raw.get("source")} for e in self.evidence.get(key, [])],
                      **({"sample_count": self.gap_sample_count} if key in {"gap_mean", "gap_median"} else {})}
                for key in keys}


def pair_card(left, right, mode, phase, title, seed):
    keys = metric_keys(mode, phase)
    left_rows, right_rows = left.receipt(keys), right.receipt(keys)
    deltas = {}
    for key in keys:
        a, b = left_rows[key]["exact_value"], right_rows[key]["exact_value"]
        value = Fraction(b["numerator"], b["denominator"]) - Fraction(a["numerator"], a["denominator"]) if a is not None and b is not None else None
        deltas[key] = {**numeric_record(value, SPECS[key][1], signed=True),
                       "method": "Harness minus Baseline for this single matched pair; no extrapolation"}
    return {"title": title, "seed": seed, "phase": phase, "keys": list(keys),
            "baseline": left_rows, "harness": right_rows, "pair_delta": deltas,
            "scope": "one matched pair only; cold and warm kept separate",
            "unknown_rule": "missing or semantically unidentified measurements are unknown, never zero"}
