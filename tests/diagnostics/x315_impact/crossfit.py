"""The three bounded cross-fit properties, each on its own registered streams."""

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pandas as pd

from cleverly._inference_status import supplies_inference
from tests.studies.evidence import properties as prop
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts as pv
from tests.studies.evidence import replication as rep
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.seeds import stream_seed

from .checkpoint import encode
from .interface import Key

FAMILY = "crossfit_overfitting"
CONTROL = "in_sample_control"
STUDIES = {
    "tmle3_cvtmle": ("stacked", 20240820),
    "cvtmle_fold": ("fold", 20240821),
    "zepid_cvtmle": ("fold_targeted", 20240822),
}


def build(registration):
    name, seed = STUDIES[registration]
    module = import_module(f"tests.studies.{name}_cvtmle_properties")
    if module.STUDY.seed != seed:
        raise ValueError("wrong registered root")
    return Probe(module)


def _read(summary, module):
    rule = pv._paired_rules()[0]
    ctx = pf.module_context(module.STUDY, pd.DataFrame(), summary, {}, module)
    decisions = pf.rule_verdicts(rule, summary, ctx)
    return decisions.set_index("cell")[["passed", "property_passed"]].to_dict("index")


def _ends(summary):
    rows = summary.set_index("role")
    result = {}
    for side in ("lower", "upper"):
        for role in ("positive", "control"):
            result[f"{role}_{side}"] = float(rows.loc[role, f"se_ratio_ci_{side}"])
        gain = rows[f"coverage_gain_ci_{side}"]
        if gain.nunique() != 1:
            raise ValueError("different gains within one pair")
        result[f"gain_{side}"] = float(gain.iloc[0])
    return result


def _clauses(values):
    result = {}
    for name, op, bound in (
        ("positive_lower", ">=", pv.OVERFIT_SE_FLOOR),
        ("positive_upper", "<=", 1.20),
        ("control_upper", "<=", pv.OVERFIT_SE_CONTROL_CEILING),
        ("gain_lower", ">=", pv.OVERFIT_COVERAGE_GAIN),
    ):
        x = values[name]
        slack = x - bound if op == ">=" else bound - x
        result[name] = {
            "value": x,
            "op": op,
            "boundary": bound,
            "slack": slack,
            "passed": slack >= 0,
        }
    return result


class Probe:
    def __init__(self, module):
        self._prefix = {}
        self.module = module
        self.record = module.STUDY
        self.batch = module.sampling_batches()[0]
        self.cells = [c for c in self.batch.cells if c.property == FAMILY]
        self.positive = module.VARIANT + "_cvtmle"
        if [c.cell for c in self.cells] != [self.positive, CONTROL] or any(
            (c.seed, c.n, c.replicates, c.estimand) != (10100, 500, 400, "ate") for c in self.cells
        ):
            raise ValueError("changed overfit declaration")
        budgets = {}
        for c in self.batch.cells:
            budgets[c.seed] = max(c.replicates, budgets.get(c.seed, 0))
        self.seeds = prop.sample_seed_streams(budgets)[10100]
        self.protocol = {}
        for cell in self.cells:
            fit = self.batch.estimator(cell)()
            self.protocol[cell.cell] = {
                "law": cell.dgp.name,
                "n": cell.n,
                "fit": cell.fit_kwargs,
                "outcome": repr(fit.outcome_learner),
                "treatment": repr(fit.treatment_learner),
                "q_bounds": list(fit.q_bounds),
                "g_bounds": list(fit.g_bounds),
                **{
                    k: getattr(fit, k)
                    for k in (
                        "random_state",
                        "cross_fit",
                        "n_folds",
                        "repeats",
                        "targeting_scheme",
                        "cv_evaluation",
                        "stratify_folds",
                        "max_iter",
                        "tol",
                    )
                },
            }

    def seed(self, label):
        return stream_seed(self.record, FAMILY, label)

    def anchors(self):
        path = self.record.artifact("manifest.json")
        raw = path.read_bytes()
        config = json.loads(raw)["configuration"]
        margins = self.record.margins
        if (
            config["seed"] != self.record.seed
            or config["property_failure_bound"] != self.module.FAILURE_BOUND
            or config["margins"]["bootstrap_replicates"] != margins.bootstrap_replicates
            or config["margins"]["confidence_level"] != margins.confidence_level
            or margins.se_ratio_sanity[1] != 1.2
            or self.record.truth_varies_by_replicate
        ):
            raise ValueError("changed overfit reader")
        if (
            hashlib.sha256(self.record.artifact("properties.csv").read_bytes()).hexdigest()
            != json.loads(raw)["sha256"]["properties.csv"]
        ):
            raise ValueError("unregistered properties table")
        frame = pd.read_csv(self.record.artifact("properties.csv"), float_precision="round_trip")
        rows = frame.loc[frame.property == FAMILY]
        if (
            len(rows) != 2
            or set(rows.cell) != set(self.protocol)
            or not rows.n.eq(500).all()
            or not rows.replicates.eq(400).all()
            or rows.failed_replicates.any()
            or rows.truth.nunique() != 1
        ):
            raise ValueError("unexpected registered rows or historical losses")
        decisions = _read(rows, self.module)
        if decisions != rows.set_index("cell")[["passed", "property_passed"]].to_dict("index"):
            raise ValueError("committed overfit decisions disagree")
        endpoints = _ends(rows)
        return {
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "requested": 400,
            "protocol": self.protocol,
            "study_seed": self.record.seed,
            "property_seed": 10100,
            "bootstrap": {name: self.seed(name) for name in (*self.protocol, "coverage_gain")},
            "replicates": margins.bootstrap_replicates,
            "confidence": margins.confidence_level,
            "truth": float(rows.truth.iloc[0]),
            "endpoints": endpoints,
            "clauses": _clauses(endpoints),
            "decisions": decisions,
            "losses": dict.fromkeys(self.protocol, 0),
            "failure_bound": self.module.FAILURE_BOUND,
            "allowed": pf.allowed(self.module.FAILURE_BOUND, 400),
            "coverage_hits": {r.cell: round(r.coverage * 400) for r in rows.itertuples()},
        }

    def preflight(self):
        """Recover the unrounded joint frequencies from the original property rows."""
        path = self.record.artifact("property-replicates.parquet")
        manifest = json.loads(self.record.artifact("manifest.json").read_bytes())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["sha256"][path.name]:
            raise ValueError("unregistered crossfit property replicates")
        rows = read_rows(path)
        frame = rows.loc[rows.property == FAMILY]
        anchor = self.anchors()
        coverage = frame.pivot(index="replicate", columns="cell", values="covered")
        if (
            set(coverage.columns) != set(self.protocol)
            or list(coverage.index) != list(range(400))
            or not coverage.isin([0, 1]).all().all()
            or coverage.sum().to_dict() != anchor["coverage_hits"]
        ):
            raise ValueError("unpaired or inconsistent registered coverage")
        original = self._reading(frame, None)
        if original["complete_decisions"] != anchor["decisions"]:
            raise ValueError("replicate reader disagrees with committed decision")
        counts = Counter(
            f"{int(a)}{int(b)}"
            for a, b in zip(coverage[self.positive], coverage[CONTROL], strict=True)
        )
        return {"sha256": digest, "registered_counts": dict(counts), "replay": original}

    def configure(self, preflight):
        self.registered = Counter(preflight["registered_counts"])

    def _joint(self, sides, loss_cases):
        # Cells XY are positive / control hits (1), misses (0) or losses (x).
        # Positive marginal totals are fixed even when the control loses a draw.
        from .wald_reader import adjacent

        def status(record):
            return "x" if "failure" in record else str(int(record["covered"]))

        before, head = [
            Counter(status(row[self.positive]) + status(row[CONTROL]) for row in side)
            for side in sides
        ]
        cases = []
        for table in adjacent(self.registered, before, head):
            if any(
                sum(table[p + c] for c in "01x")
                != self.registered[p + "0"] + self.registered[p + "1"]
                for p in "01x"
            ):
                continue
            lost = table["1x"] + table["0x"]
            if lost not in {case["count"] for case in loss_cases}:
                continue
            overlap = 400 - lost
            cases.append(
                {
                    "table": dict(table),
                    "overlap": overlap,
                    "win": _exact(table["10"], overlap) if overlap else None,
                    "loss": _exact(table["01"], overlap) if overlap else None,
                    "filled_gain": (table["10"] - table["01"] - table["0x"]) / 400,
                }
            )
        return {
            "before": dict(before),
            "head": dict(head),
            "adjacent": cases,
            "sensitivity": "feasible" if cases else "inconclusive",
        }

    def key(self, i):
        return Key(
            FAMILY + "/" + self.positive,
            i,
            {
                "study_seed": self.record.seed,
                "property_seed": 10100,
                "sample_seed": self.seeds[i],
                "protocol": self.protocol,
            },
        )

    def rounds(self):
        for i in range(240):
            yield (self.key(i),)

    def evaluate(self, key):
        if key != self.key(key.replicate):
            raise ValueError("wrong overfit stream")
        out = {}
        # Use the actual property worker, classifier and row validator. Retain
        # also the original support and CI that _CellFit drops from its row.
        original = prop.CoverageStudy.run_replication
        observed = []

        def capture(study, index, seed):
            result = original(study, index, seed)
            observed.append(result)
            return result

        plan = rep._Plan(
            fit_one=rep._PropertyFit(
                prop._CellFit(self.batch.estimator), 0, prop._CellsOf({}), frozenset()
            ),
            draw=None,
            on_failure=None,
            validate=rep._PropertyRowCheck(0, None),
            label=f"properties/{self.batch.name}",
            implementation=self.record.implementation,
            directory=None,
        )
        for cell in self.cells:
            i, seed = key.replicate, key.payload["sample_seed"]
            payload = (cell, i, seed)
            task = rep._Task(payload, i, i, prop._cell_of(payload), seed, "")
            # The draw is outside the fit classifier. _CellFit redraws from
            # the identical seed, leaving this witness independent of fitting.
            sample = prop._CellDraw(self.batch.estimator)(payload)
            witness = float(self.module.PROPERTY_WITNESS.statistic(sample))
            observed.clear()
            with patch.object(prop.CoverageStudy, "run_replication", capture):
                _, failure = rep._fit(plan, task)
            entry = {"witness": witness}
            if observed and not isinstance(observed[0], prop.ReplicationFailure):
                (record,) = observed[0]
                entry.update(
                    {
                        k: v.item() if isinstance(v, np.generic) else v
                        for k, v in asdict(record).items()
                    }
                )
                entry["shown"] = bool(supplies_inference(record.inference))
            if failure is not None:
                entry["failure"] = failure
            elif "shown" not in entry:
                raise ValueError("missing successful replication")
            out[cell.cell] = entry
        return out

    def check(self, pair):
        # Runtime replays check in key order on resume, including journalled
        # pairs. Summarize also starts at zero and independently checks the prefix.
        i = pair.key.replicate
        if i == 0:
            self._prefix.clear()
        if i < rep.SYSTEMATIC_PREFIX:
            for side in ("before", "head"):
                for cell in self.protocol:
                    failure = getattr(pair, side)[cell].get("failure")
                    if failure is not None:
                        losses = self._prefix.setdefault((side, cell), {})
                        losses[i] = failure
                        if len(losses) == rep.SYSTEMATIC_PREFIX:
                            raise rep.SystematicFailure(
                                f"{side}: first {rep.SYSTEMATIC_PREFIX} replicates of {cell} failed; "
                                f"first: {losses[0]['message']}"
                            )
        if encode(pair.before[self.positive]) != encode(pair.head[self.positive]):
            raise ValueError("unaffected positive changed")
        a, b = pair.before[CONTROL], pair.head[CONTROL]
        if "failure" not in b and (
            (b["support"] == "supported" and a.get("support") != "supported")
            or (b["shown"] and not a.get("shown"))
        ):
            raise ValueError("support promotion")
        if (
            "failure" not in a
            and "failure" not in b
            and any(a[k] != b[k] for k in ("estimate", "seed", "replicate", "truth", "alpha"))
        ):
            raise ValueError("paired point or stream changed")

    def _frame(self, draws):
        rows = []
        failures = []
        witnesses = []
        for c in self.cells:
            for i, draw in enumerate(draws):
                value = draw[c.cell]
                witnesses.append(
                    {
                        "property": FAMILY,
                        "cell": c.cell,
                        "replicate": i,
                        "statistic": self.module.PROPERTY_WITNESS.name,
                        "value": value["witness"],
                    }
                )
                if "failure" in value:
                    failures.append(value["failure"])
                    continue
                if value["alpha"] != self.record.margins.alpha or value["replicate"] != i:
                    raise ValueError("misaligned property record")
                rows.append(
                    {
                        "property": FAMILY,
                        "cell": c.cell,
                        "role": c.role,
                        "n": c.n,
                        "requested_replicates": len(draws),
                        "failed_replicates": 0,
                        **{k: value[k] for k in ("replicate", "truth", "estimate", "std_error")},
                        "covered": int(value["covered"]),
                        "rejected": int(value["rejected"]),
                    }
                )
        records = pd.DataFrame(failures) if failures else None
        return pf.stamp(pd.DataFrame(rows), records), records, pd.DataFrame(witnesses)

    def _reading(self, frame, records, witnesses=None):
        margins = self.record.margins
        summary = prop.summarize_cells(
            frame,
            margin=margins.standardized_bias,
            confidence_level=margins.confidence_level,
            alpha=margins.alpha,
        )
        summary["passed"] = summary["property_passed"] = False
        pv.crossfit_overfitting_verdicts(summary, frame, self.record, positive_cell=self.positive)
        accounting = pf.property_accounting(
            frame, records, summary, record=self.record, module=self.module, witnesses=witnesses
        )
        complete = _ends(summary)
        worst = complete.copy()
        if records is not None:
            # S5 reads every vertex and the mean fill. Keep both extreme ends so
            # the two positive inequalities can be projected separately.
            for c in self.cells:
                arm = frame.loc[frame.cell == c.cell]
                lost = int(arm.failed_replicates.iloc[0])
                if not lost:
                    continue
                sets = pf.se_ratio_sets(arm, lost, truth_varies=False)
                intervals = prop.ratio_intervals_each(
                    [f for _, f in sets],
                    replicates=margins.bootstrap_replicates,
                    confidence_level=margins.confidence_level,
                    seed=self.seed(c.cell),
                )
                worst[c.role + "_lower"] = min(x["se_ratio"].low for x in intervals)
                worst[c.role + "_upper"] = max(x["se_ratio"].high for x in intervals)
            ctx = pf.module_context(self.record, frame, summary, pf.counts(records), self.module)
            gain = pf.aligned_gain_interval(
                ctx,
                ctx.cell(FAMILY, self.positive),
                ctx.cell(FAMILY, CONTROL),
                self.seed("coverage_gain"),
            )
            worst.update(gain_lower=gain.low, gain_upper=gain.high)
        return {
            "complete": complete,
            "filled": worst,
            "accounting": accounting.to_dict("records"),
            "complete_decisions": _read(summary, self.module),
            "corrected_decisions": pf.correct_properties(summary, accounting, module=self.module)
            .set_index("cell")[["passed", "property_passed"]]
            .to_dict("index"),
        }

    def _uncertainty(self, left, right):
        # Smooth shifts only. Never subtract resamples of unaligned survivors.
        result = {}
        m = self.record.margins
        opts = {"replicates": m.bootstrap_replicates, "confidence_level": m.confidence_level}
        hits = []
        for c in self.cells:
            a, b = (f.loc[f.cell == c.cell] for f in (left, right))
            subject, reference = b, a
            a, b = prop.paired(a, b)
            result[c.cell] = {"overlap": len(a), "shift": None}
            if len(a) >= 2:
                iv = prop.se_ratio_deficit_interval(
                    subject, reference, seed=self.seed(c.cell), **opts
                )
                result[c.cell]["shift"] = asdict(iv)
            hits.append(b.set_index("replicate").covered - a.set_index("replicate").covered)
        changes = (hits[0] - hits[1]).dropna().to_numpy(dtype=float)
        result["gain"] = {"overlap": len(changes), "shift": None}
        if len(changes):
            iv = prop.mean_difference_interval(changes, seed=self.seed("coverage_gain"), **opts)
            result["gain"]["shift"] = asdict(iv)
        return result

    def summarize(self, pairs):
        for i, pair in enumerate(pairs):
            if pair.key != self.key(i):
                raise ValueError("not a complete prefix")
            self.check(pair)
        anchor = self.anchors()
        sides = [[getattr(p, side) for p in pairs] for side in ("before", "head")]
        counts = [_counts(x, self.positive) for x in sides]
        n = len(pairs)
        out = {
            "attempted": n,
            "filled_denominator": n,
            "loss_allowance": pf.allowed(self.module.FAILURE_BOUND, n),
            "before_counts": counts[0],
            "head_counts": counts[1],
            "switches": _switches(*sides, self.positive),
            "nonlinear_uncertainty": "unresolved",
        }
        if not n:
            return {**out, "status": "inconclusive"}
        out["loss_cases"] = _loss_cases(counts, n, anchor)
        out["joint_counts"] = self._joint(sides, out["loss_cases"])
        if min(x["overlap"] for x in counts) < 2:
            return {**out, "status": "inconclusive", "reason": "insufficient paired survivors"}
        (a, ra, wa), (b, rb, wb) = [self._frame(side) for side in sides]
        out["before"] = self._reading(a, ra, wa)
        out["head"] = self._reading(b, rb, wb)
        out["smooth_shifts"] = self._uncertainty(a, b)
        passed = set()
        for leg in ("complete", "filled"):
            projected = {
                k: v + (out["head"][leg][k] - out["before"][leg][k])
                for k, v in anchor["endpoints"].items()
            }
            if not all(map(math.isfinite, projected.values())):
                return {**out, "status": "inconclusive", "reason": "undefined interval"}
            clauses = _clauses(projected)
            out[leg] = {"endpoints": projected, "clauses": clauses}
        for case in out["loss_cases"]:
            case["joint"] = case["within_bound"] and all(
                c["passed"] for leg in ("complete", "filled") for c in out[leg]["clauses"].values()
            )
            passed.add(case["joint"])
        out["status"] = (
            "projected failure"
            if passed == {False}
            else "projected pass"
            if passed == {True}
            else "inconclusive"
        )
        return out


def _state(draw, positive):
    pos, control = draw[positive], draw[CONTROL]
    complete = "failure" not in pos and "failure" not in control
    gain = int(pos["covered"]) - int(control["covered"]) if complete else None
    result = {"overlap": complete, "win": gain == 1, "loss": gain == -1, "tie": gain == 0}
    for key, x in draw.items():
        lost = "failure" in x
        result.update(
            {
                key + "/lost": lost,
                key + "/shown": not lost and x["shown"],
                key + "/withheld": not lost and not x["shown"],
                key + "/supported": not lost and x.get("support") == "supported",
                key + "/experimental": not lost and x.get("support") == "experimental",
                key + "/hit": not lost and bool(x.get("covered")),
                key + "/rejected": not lost and bool(x.get("rejected")),
            }
        )
    return result


def _counts(draws, positive):
    total = Counter()
    for draw in draws:
        total.update(_state(draw, positive))
    return dict(total)


def _switches(left, right, positive):
    transitions = [
        (_state(a, positive), _state(b, positive)) for a, b in zip(left, right, strict=True)
    ]
    out = {}
    if transitions:
        for k in transitions[0][0]:
            for label, direction in (("up", 1), ("down", -1)):
                n = sum(int(b[k]) - int(a[k]) == direction for a, b in transitions)
                out[k + "/" + label] = _exact(n, len(left))
    return out


def _exact(k, n):
    return {
        "count": k,
        "trials": n,
        "interval": asdict(prop.clopper_pearson(k, n, confidence_level=0.99)),
    }


def _loss_cases(counts, n, anchor):
    # The positive is fixed and its registered loss count is zero. A loss
    # recovery beyond that possible in the original control is infeasible.
    k = CONTROL + "/lost"
    delta = (counts[1][k] - counts[0][k]) * anchor["requested"]
    lo, rem = divmod(delta, n)
    return [
        {
            **_exact(x, anchor["requested"]),
            "within_bound": x <= anchor["allowed"],
            "slack": anchor["allowed"] - x,
        }
        for x in range(lo, lo + 1 + bool(rem))
        if 0 <= x <= anchor["requested"]
    ]
