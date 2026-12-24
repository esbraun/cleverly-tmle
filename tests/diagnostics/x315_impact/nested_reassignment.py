"""S6. One pair is two complete 400-draw reassignment tests."""

import hashlib
import json
from dataclasses import asdict
from unittest.mock import patch

import pandas as pd

from tests.studies import learner_assessment_reassignment as study
from tests.studies import learner_assessment_reassignment_properties as properties
from tests.studies import learner_assessment_reassignment_record as record

from . import nested
from .interface import Key

ARM = study.ARMS_BY_NAME["L1-1000-P-ins"]
MINIMUM = study.detect_minimum(ARM.count)


def _hit(row):
    return not study.withheld(row) and study.se_ratio_below(row)


def _whole(row, index):
    if row["index"] != index or row["arm"] != ARM.name:
        raise ValueError("wrong S6 set")
    if not study.errored(row) and row["draws"] + row["failed_refits"] != study.DRAWS:
        raise ValueError("incomplete S6 inner set")


def _project(history, before, head):
    result = nested.switches(before, head, sum(history), ARM.count)
    low = sum(head)
    high = low + ARM.count - len(head)
    result.update(
        minimum=MINIMUM,
        sensitivity=[
            {
                "below": x,
                "passed": x >= MINIMUM,
                "slack": x - MINIMUM,
                "cp95": list(study.clopper_pearson_bounds(x, ARM.count)),
            }
            for x in result["adjacent"]
            if 0 <= x <= ARM.count
        ],
        projected_slack=result["projected"] - MINIMUM,
        projected_fail=any(x < MINIMUM for x in result["adjacent"]),
        replaced=low + sum(history[len(head) :]),
        completion=[low, high],
        unresolved=low < MINIMUM <= high or not result["feasible"],
    )
    return result


class Reassignment:
    def rounds(self):
        for kind, name, index in study.all_tasks():
            if kind == "sample" and name == ARM.name:
                yield (
                    Key(
                        "S6",
                        index,
                        {
                            "arm": asdict(ARM),
                            "stream": study.DECLARED,
                            "draws": study.DRAWS,
                            "sample_seed": study.sample_seed(ARM.block, index, study.DECLARED),
                            "fit_seed": study.fit_seed(ARM.block, index, study.DECLARED),
                        },
                    ),
                )

    def anchors(self):
        sha = nested.manifest(record.STUDY, 20271308)
        if (ARM.count, MINIMUM, study.DRAWS, study.SEED) != (30, 21, 400, 20271306):
            raise ValueError("changed S6 design")
        root = record.STUDY.artifacts
        raw = (root / "run" / f"{ARM.name}.jsonl").read_bytes()
        rows = sorted((json.loads(line) for line in raw.splitlines()), key=lambda r: r["index"])
        for i, row in enumerate(rows):
            _whole(row, i)
        self.history = [_hit(r) for r in rows]
        verdict = study.verdicts({ARM.name: rows}, {})["S6"]
        registered = json.loads((root / "run/verdicts.json").read_bytes())["rules"]["S6"]
        cell = ARM.name + "__below"
        passed = nested.committed(record.STUDY, record.RULE_FAMILY, cell, ARM.count)
        table = pd.read_parquet(root / "property-replicates.parquet")
        rule = properties._cell(table, record.RULE_FAMILY, cell)
        expected = properties.expected_counts(table, study.RULES_BY_NAME["S6"], {})
        if (
            verdict != registered
            or verdict["passed"] != passed
            or list(rule.replicate) != list(range(ARM.count))
            or list(rule.rejected) != self.history
            or list(expected) != self.history
        ):
            raise ValueError("S6 committed reader mismatch")
        return {
            "manifest": sha,
            "run_manifest": hashlib.sha256((root / "run/manifest.json").read_bytes()).hexdigest(),
            "run_rows": hashlib.sha256(raw).hexdigest(),
            "root": study.SEED,
            "S6": verdict,
            "relation": ">=",
            "slack": verdict["below"] - MINIMUM,
            "initial_pairs": 7,
            "declared_pair_seconds": 2 * study.task_seconds(("sample", ARM.name, 0)),
        }

    def evaluate(self, key):
        read = study.read_test

        def remember(test):
            result["observer_error"] = True
            result["failures"] = [asdict(failure) for failure in test.failures]
            result.pop("observer_error")
            return read(test)

        with nested.capture(study) as result, patch.object(study, "read_test", remember):
            row = study.guarded_sample(ARM, key.replicate)
        row.pop("cpu_seconds", None)
        _whole(row, key.replicate)
        result["row"] = row
        result["uncaptured"] = study.DRAWS - len(result["inner"])
        if study.errored(row):
            return result
        if result["uncaptured"] or not result["outer"]:
            raise ValueError("missing reassignment captures")
        for failure in result["failures"]:
            result["inner"][failure["replicate"]] = None
        if result["inner"].count(None) != row["failed_refits"]:
            raise ValueError("unmatched failed reassignment draws")
        return result

    def check(self, pair):
        list(nested.transitions(pair))
        a, b = pair.before["row"], pair.head["row"]
        if study.withheld(a) and not study.withheld(b):
            raise ValueError("S6 withheld promotion")
        if not study.errored(a) and not study.errored(b) and a["truth"] != b["truth"]:
            raise ValueError("S6 reassignment truth changed")

    def summarize(self, pairs):
        before, head = ([getattr(p, side)["row"] for p in pairs] for side in ("before", "head"))
        for i, (a, b) in enumerate(zip(before, head, strict=True)):
            _whole(a, i)
            _whole(b, i)
        result = _project(self.history, list(map(_hit, before)), list(map(_hit, head)))
        result["support"] = nested.support(pairs)
        # S6 counts a guarded error as a miss, but run_rows cannot register
        # an errored sample because its readings are absent.
        result["registration_refused"] = {}
        result["uncaptured_refits"] = {}
        for label, rows in (("before", before), ("head", head)):
            result["registration_refused"][label] = any(map(study.errored, rows))
            result["uncaptured_refits"][label] = sum(
                study.DRAWS - len(getattr(p, label)["inner"]) for p in pairs
            )
            result[label + "_losses"] = {
                "errors": sum(map(study.errored, rows)),
                "withheld": sum(map(study.withheld, rows)),
                "failed_refits": sum(r.get("failed_refits", 0) for r in rows),
            }
        return result
