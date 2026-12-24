"""One paired probe. Commit each side before taking the next computational step."""

import hashlib
import math
import os
import time
from collections import Counter, deque
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from importlib import import_module
from unittest.mock import patch

from .checkpoint import Journal, decode, digest, encode
from .interface import Adapter, Key, Pair

CAP = 7200


def cpu():
    # VM is POSIX. Include archive interpreter startup, imports and all waited children.
    times = os.times()
    return time.process_time() + times.children_user + times.children_system


def evaluate(adapter: Adapter, key: Key, *, force: bool, trace: bool, native: bool = False):
    """Evaluate a private copy. Trace the actual encoded arrays and arm counts."""
    tmle = import_module("cleverly.estimators.tmle")
    calibration = import_module("cleverly.estimators._propensity_calibration")

    mechanism = tmle.variance_mechanism
    counts = tmle.arm_counts
    calls, selections, encoded = [], [], []

    trace_errors = []

    @contextmanager
    def bookkeeping():
        # Registered readers can count any estimator exception as a loss.
        # A failure of this driver's instrumentation must still stop the run.
        try:
            yield
        except Exception as error:
            trace_errors.append(error)
            raise

    def remember(*args, **kwargs):
        value = original_encode(*args, **kwargs)
        with bookkeeping():
            if len(encoded) < 2:
                encoded.append(value)
        return value

    def traced_mechanism(*args, **kwargs):
        encoded.clear()
        value = mechanism(*args, **kwargs)
        with bookkeeping():
            if native:
                if not kwargs["guard"]:
                    selections.append("ineligible")
                elif len(encoded) == 2 and value is encoded[1]:
                    selections.append("pooled")
                elif encoded and value is encoded[0]:
                    selections.append("fallback")
                else:
                    raise RuntimeError("unknown calibration return path")
            h = hashlib.sha256()
            for array in (value.mean, value.conditional):
                h.update(str((array.shape, array.dtype)).encode())
                h.update(array.tobytes())
            calls.append(["variance", int(args[5]), h.hexdigest(), float(value.max_weight_ratio)])
        return value

    def traced_counts(*args, **kwargs):
        value = counts(*args, **kwargs)
        with bookkeeping():
            # ArmCount is a named tuple of scalars and ArmLeverage dataclasses.
            entries = None if value is None else sorted(value.items())
            calls.append(["counts", float(args[3]), digest(repr(entries))])
        return value

    with ExitStack() as stack:
        if force:
            stack.enter_context(patch.object(tmle.TMLE, "_guard_calibration", lambda *_: False))
        if native:
            original_encode = calibration._encode
            stack.enter_context(patch.object(calibration, "_encode", remember))
        stack.enter_context(patch.object(tmle, "variance_mechanism", traced_mechanism))
        if trace:
            stack.enter_context(patch.object(tmle, "arm_counts", traced_counts))
        result = adapter.evaluate(Key(**decode(encode(asdict(key)))))
    if trace_errors:
        raise trace_errors[0]
    encode(result)
    return {"result": result, "calls": calls, "selections": selections}


def _transitions(before, head):
    a, b = ([call for call in side["calls"] if call[0] == "variance"] for side in (before, head))
    counts = Counter(head["selections"])
    counts["eligible"] = counts["pooled"] + counts["fallback"]
    counts["changed"] = counts["unmatched"] = 0
    if [x[1] for x in a] != [x[1] for x in b]:
        counts["unmatched"] = max(len(a), len(b))
    else:
        counts["changed"] = sum(x[2] != y[2] for x, y in zip(a, b, strict=True))
    return counts


def baseline(adapter, reading):
    view = getattr(adapter, "baseline_view", lambda result: result)
    return digest([view(decode(encode(reading["result"]))), reading["calls"]])


class Replay:
    """Consume a verified prefix in order. Interrupted steps keep their CPU charge."""

    def __init__(self, journal: Journal, clock):
        self.journal = journal
        self.clock = clock
        events = journal.events
        last = events[-1]
        self.spent = last.get("cpu", 0.0)
        if "started" in last:
            # Only an operation left in flight has unmeasured CPU. Bound that
            # loss by wall time. Never charge elapsed downtime at clean boundaries.
            seconds = max(0, time.time() - last["started"])
            self.spent += seconds
            journal.append({"step": last["step"], "interruption": seconds, "cpu": self.spent})
        self.interrupted = [event for event in events if "interruption" in event]
        self.prefix = deque(event for event in events if "value" in event)

    def elapsed(self):
        # Exactly one registration per process. The clock already includes imports,
        # Git checks, adapter construction and journal verification on this launch.
        return self.spent + self.clock()

    def anchors(self, adapter):
        # The reader also initializes adapter state. Journal each revalidation
        # without inserting another copy of the ledger into the replay prefix.
        if self.prefix:
            expected = self.step("anchors", adapter.anchors)
            observed = self._measure("revalidate", lambda: digest(adapter.anchors()), "sha256")
            if not expected or digest(expected) != observed:
                raise ValueError("missing or changed committed readings")
        elif not self.step("anchors", adapter.anchors):
            raise ValueError("missing committed readings")

    def step(self, name, compute):
        if self.prefix:
            event = self.prefix.popleft()
            if event["step"] != name:
                raise ValueError(f"checkpoint out of order at {name}")
            return event["value"]
        return self._measure(name, compute, "value")

    def _measure(self, name, compute, field):
        if self.elapsed() >= CAP:
            raise TimeoutError("CPU cap exhausted")
        self.journal.append({"step": name, "started": time.time(), "cpu": self.elapsed()})
        # Apply the same JSON boundary on a fresh run as on a restored one.
        value = decode(encode(compute()))
        self.journal.append({"step": name, field: value, "cpu": self.elapsed()})
        return value

    def finish(self, report):
        total = self.elapsed()
        report.update(
            cpu_seconds=total, overrun_seconds=max(0, total - CAP), interruptions=self.interrupted
        )
        self.journal.append({"report": report})
        return report


def _schedule(adapter):
    rounds = [tuple(group) for group in adapter.rounds()]
    seen = set()
    for group in rounds:
        if not group:
            raise ValueError("empty round")
        for key in group:
            identity = key.route, key.replicate
            if not key.route or type(key.replicate) is not int or identity in seen:
                raise ValueError(f"bad or duplicate key {identity}")
            seen.add(identity)
    return rounds


def project(adapter: Adapter, archive, journal: Journal, *, clock=cpu):
    """Return a terminal advisory report. Never reopen a completed or blocked run."""
    if "report" in journal.events[-1]:
        return journal.events[-1]["report"]
    replay = Replay(journal, clock)
    costs, pairs, verified = [], [], {}
    mechanism_calls = Counter()
    report = {
        "round_cpu": costs,
        "verified": verified,
        "mechanism_calls": mechanism_calls,
        "completed_pairs": 0,
        "attempted": 0,
        "paired": 0,
    }
    try:
        replay.anchors(adapter)
        preflight = replay.step("preflight", getattr(adapter, "preflight", dict))
        if hasattr(adapter, "configure"):
            adapter.configure(preflight)
        rounds = _schedule(adapter)
        schedule = [[asdict(key) for key in group] for group in rounds]
        if digest(schedule) != digest(replay.step("schedule", lambda: schedule)):
            raise ValueError("changed schedule")
        reserve = float(getattr(adapter, "reserve_seconds", 600))
        if not math.isfinite(reserve) or not 0 < reserve < CAP:
            raise ValueError("invalid summary allowance")
        report.update(
            requested_rounds=len(rounds),
            requested_pairs=sum(map(len, rounds)),
            reserve_seconds=reserve,
        )
        for index, group in enumerate(rounds):
            # Freeze admission before any side runs. Reuse it after an interruption.
            start = replay.step(f"round/{index}", replay.elapsed)
            if start + (costs[-1] if costs else 0) + reserve > CAP:
                break
            for key in group:
                pos = str(len(pairs))
                report["attempted"] += 1
                first = key.route not in verified
                report["incomplete"] = {"key": asdict(key), "stage": "before"}
                before = replay.step(
                    f"{pos}/before",
                    lambda k=key, t=first: evaluate(adapter, k, force=True, trace=t),
                )
                if first:
                    report["incomplete"]["stage"] = "archive"
                    original = replay.step(f"{pos}/archive", lambda k=key: archive(k, preflight))
                    expected = baseline(adapter, original)
                    if expected != baseline(adapter, before):
                        raise ValueError(f"archived baseline mismatch for {key.route}")
                    verified[key.route] = {"replicate": key.replicate, "sha256": expected}
                report["incomplete"]["stage"] = "head"
                head = replay.step(
                    f"{pos}/head",
                    lambda k=key: evaluate(adapter, k, force=False, trace=False, native=True),
                )
                report["paired"] += 1
                mechanism_calls.update(_transitions(before, head))
                pair = Pair(key, before["result"], head["result"])
                report["incomplete"]["stage"] = "check"
                if hasattr(adapter, "check"):
                    adapter.check(pair)
                pairs.append(pair)
                report.pop("incomplete")
            costs.append(replay.step(f"round/{index}/end", replay.elapsed) - start)
            report["completed_pairs"] = len(pairs)
        report["status"] = "complete" if len(costs) == len(rounds) else "budget"
        if pairs or not rounds:
            report["summary"] = replay.step("summary", lambda: adapter.summarize(tuple(pairs)))
    except Exception as error:
        # Computational defects are never relabelled as registered failures.
        report.update(status="blocked", error=f"{type(error).__name__}: {error}")
    return replay.finish(report)
