"""The three bounded cross-fit properties, each on its own registered streams."""

import hashlib
import json
from dataclasses import asdict
from importlib import import_module

import pandas as pd

from cleverly._inference_status import supplies_inference
from tests.studies.evidence import properties as prop
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts as pv
from tests.studies.evidence.seeds import stream_seed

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
            "allowed": pf.allowed(self.module.FAILURE_BOUND, 400),
            "coverage_hits": {r.cell: round(r.coverage * 400) for r in rows.itertuples()},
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
        for cell in self.cells:
            # Use _CellFit's exact CoverageStudy call, retaining inference and CI
            # fields that the CSV-oriented worker omits.
            study = prop.CoverageStudy(
                dgp=cell.dgp,
                estimator=self.batch.estimator(cell),
                n=cell.n,
                n_replicates=cell.replicates,
                estimands=(cell.estimand,),
                fit_kwargs=dict(cell.fit_kwargs),
                seed=cell.seed,
                n_jobs=1,
            )
            values = study.run_replication(key.replicate, key.payload["sample_seed"])
            if isinstance(values, prop.ReplicationFailure):
                out[cell.cell] = {"failure": asdict(values)}
            else:
                (record,) = values
                out[cell.cell] = {
                    **asdict(record),
                    "shown": bool(supplies_inference(record.inference)),
                }
        return out

    def check(self, pair):
        if pair.before[self.positive] != pair.head[self.positive]:
            raise ValueError("unaffected positive changed")
        a, b = pair.before[CONTROL], pair.head[CONTROL]
        if "failure" not in b and b["support"] == "supported" and a.get("support") != "supported":
            raise ValueError("support promotion")
        if (
            "failure" not in a
            and "failure" not in b
            and any(a[k] != b[k] for k in ("estimate", "seed", "replicate", "truth", "alpha"))
        ):
            raise ValueError("paired point or stream changed")
