"""Advisory impact on sparse-arm support. Preserve the F18 exception and filed readings."""

import hashlib
import json
import math
from dataclasses import asdict

from tests.studies import sparse_arm_support as s

from . import sparse_fit
from .interface import Key
from .wald import artifact

RUN = "0d99f0708cb29cd344fc5cd0d58c24dec888008a"
FILES = {
    "provenance.json": "c34ed542ef0dd421dd26a033c51ec0810391b1a897dcad576e53ecb2d34f4fbd",
    "registered-summary.json": "76e9c5bb0742a25e4fdf2992213fe04a824a7c25dc67a709c2acea1d57d2e3e6",
    "registered-report.txt": "04c338826acf9cdd00d760a46de1229538412bcdef3dac636672dc97bd2c09be",
}
STREAMS = ("A3", "A3_0.12", "IS_S0.03_3", "IS_iid_equal100_noid")
WITNESSES = ("W", "W0.02", "W0.16", "IS_L0.02_noid", "scale_IS", "A3_ATT")
NAMES = STREAMS + WITNESSES


def _key(name, rep):
    _, fit_seed = s.replicate_seeds(name, rep)
    return Key(
        name,
        rep,
        {
            "seed_root": s.seed_root(name),
            "random_state": fit_seed,
            "witness": name in WITNESSES,
        },
    )


def _read():
    files = {name: artifact("sparse_arm_support", name) for name in FILES}
    if {name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()} != FILES:
        raise ValueError("changed sparse registration")
    provenance = json.loads(files["provenance.json"])
    summary = json.loads(files["registered-summary.json"])
    if (
        provenance["run"] != RUN
        or provenance["errored_replicates"]
        or s.COVERAGE_BAR != 0.92
        or s.CONFIDENCE != 0.99
        or s.B != 2000
    ):
        raise ValueError("wrong sparse run or reader")
    rows = {}
    for row in summary["coverage"]:
        name, est = row["cell"], row["est"]
        if name not in NAMES:
            continue
        n = row["n"]
        hits = round(row["coverage"] * n)
        lo, hi = s.cp(hits, n)
        if (
            not row["pass"]
            or lo < s.COVERAGE_BAR
            or row["R"] != s.BY_NAME[name].R
            or row["errors"]
            or row["supported"] != n / row["R"]
            or not all(
                math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-12)
                for x, y in zip((lo, hi), row["cov_ci"], strict=True)
            )
        ):
            raise ValueError("sparse coverage reader disagreement")
        rows[f"{name}/{est}"] = row | {
            "hits": hits,
            "boot_seed": s.boot_seed(name, est),
            "op": ">=",
            "boundary": s.COVERAGE_BAR,
            "slack": row["cov_ci"][0] - s.COVERAGE_BAR,
            "ratio_gated": False,
        }
    expected = {f"{c}/{e}" for c, e in s.COVERAGE if c in NAMES}
    if len(rows) != 14 or expected != rows.keys() or any(c in NAMES for c, _ in s.CALIBRATION):
        raise ValueError("sparse gate inventory mismatch")
    # Preserve the decisions using the entire registered Holm family, never a prefix.
    rule4 = summary["rule4"]
    rejected = s.holm([row["p"] for row in rule4])
    for row, reject in zip(rule4, rejected, strict=True):
        if row["filed"] != (reject and row["coverage"] < s.COVERAGE_BAR):
            raise ValueError("rule 4 filing mismatch")
    specs = {}
    for name in NAMES:
        cell = s.BY_NAME[name]
        if cell.cross_fit or cell.clustered or cell.pair or cell.control:
            raise ValueError("unexpected sparse route")
        specs[name] = s._jsonable(asdict(cell)) | {
            "unit": cell.unit,
            "first": asdict(_key(name, 0)),
            "registered_units": provenance["cells"][name],
            "n": cell.law.get("J", s.laws.J) * cell.law.get("M", s.laws.M),
        }
    return {
        "run": RUN,
        "sha256": FILES,
        "streams": specs,
        "coverage": rows,
        "implementation": summary["implementation"],
        "registered_verdict": provenance["verdict"],
        "rule4_reported": [r for r in rule4 if r["cell"] in NAMES or r["filed"]],
    }


class Sparse:
    evaluate = staticmethod(sparse_fit.evaluate)
    check = staticmethod(sparse_fit.check)

    def anchors(self):
        s.check_pins()
        self.reference = _read()
        return self.reference

    def rounds(self):
        # Unit ranges are [0, R). The fixed witnesses use only their first registered key.
        for rep in range(240):
            yield tuple(_key(name, rep) for name in (NAMES if rep == 0 else STREAMS))

    def summarize(self, pairs):
        from .sparse_reader import summarize

        return summarize(self.reference["coverage"], pairs)


def build(registration):
    if registration != "sparse_arm_support":
        raise ValueError(registration)
    return Sparse()
