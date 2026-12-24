"""Complete outer sets for the two nested P-ins assessment projections."""

import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from itertools import zip_longest
from math import ceil, floor
from unittest.mock import patch

import pandas as pd

from cleverly.estimators.tmle import TMLE
from tests.studies import _learner_assessment_rules as rules

from .ordinary import _estimate, _fingerprint


def build(registration):
    if registration == "learner_assessment_reassignment":
        from .nested_reassignment import Reassignment

        return Reassignment()
    if registration == "learner_assessment_point":
        from .nested_point import Point

        return Point()
    raise KeyError(registration)


def manifest(study, seed):
    raw = (study.artifacts / "manifest.json").read_bytes()
    if study.seed != seed or json.loads(raw)["configuration"]["seed"] != seed:
        raise ValueError("nested registration changed")
    return hashlib.sha256(raw).hexdigest()


def committed(study, family, name, count):
    rows = pd.read_csv(study.artifacts / "properties.csv", float_precision="round_trip")
    row = rows[(rows.property == family) & (rows.cell == name)].iloc[0]
    if row.replicates != count or row.failed_replicates or row.n != 1000:
        raise ValueError("nested committed denominator changed")
    return bool(row.passed)


@contextmanager
def capture(module):
    """Observe the study's own fit and every inner refit, in draw order."""
    fit, refit = module.fit, TMLE.refit
    record = {"inner": [], "outer": None}

    def outer(law, pipeline, frame, seed):
        record["observer_error"] = True
        if "seed" in record:
            raise ValueError("multiple outer fits")
        record.update(sample=_fingerprint(frame), seed=seed)
        record.pop("observer_error")
        result = fit(law, pipeline, frame, seed)
        record["observer_error"] = True
        record["outer"] = _estimate(result["ate"])
        record.pop("observer_error")
        return result

    def inner(self, data, **kwargs):
        index = len(record["inner"])
        record["inner"].append(None)
        result = refit(self, data, **kwargs)
        # A diagnostic capture error must escape even if the registered
        # reassignment tool catches it as a statistical failure.
        record["inner"][index] = {"capture_error": True}
        record["inner"][index] = _estimate(result["ate"])
        return result

    with patch.object(module, "fit", outer), patch.object(TMLE, "refit", inner):
        yield record
    if record.get("observer_error") or any(
        item and item.get("capture_error") for item in record["inner"]
    ):
        raise ValueError("failed nested fit capture")


def transitions(pair):
    a, b = pair.before, pair.head
    for side in (a, b):
        if "sample" not in side:
            if side.get("row", {}).get("status") != "error":
                raise ValueError("missing sample capture")
        elif side["seed"] != pair.key.payload["fit_seed"]:
            raise ValueError("wrong nested fit seed")
    if "sample" in a and "sample" in b and a["sample"] != b["sample"]:
        raise ValueError("unpaired nested samples")
    for label in ("outer", "inner"):
        left, right = ([x[label]] if label == "outer" else x[label] for x in (a, b))
        for x, y in zip_longest(left, right):
            if y and (
                not x
                or (y["shown"] and not x["shown"])
                or (y["support"] == "supported" and x["support"] != "supported")
            ):
                raise ValueError("nested support promotion")
            if x and y and x["estimate"] != y["estimate"]:
                raise ValueError("nested point estimate changed")
            yield label, x, y


def support(pairs):
    def status(item):
        if not item:
            return "lost"
        return item["support"] + ("/shown" if item["shown"] else "/withheld")

    return dict(
        Counter(
            f"{label}/{status(a)} -> {status(b)}"
            for pair in pairs
            for label, a, b in transitions(pair)
        )
    )


def switches(before, head, registered, total):
    n = len(before)
    gains = sum(not a and b for a, b in zip(before, head, strict=True))
    losses = sum(a and not b for a, b in zip(before, head, strict=True))
    projected = registered + Fraction(total * (gains - losses), n)
    adjacent = sorted({floor(projected), ceil(projected)})
    return {
        "attempted": n,
        "requested": total,
        "before": sum(before),
        "head": sum(head),
        "gains": gains,
        "losses": losses,
        "gain_cp95": list(rules.clopper_pearson_bounds(gains, n)),
        "loss_cp95": list(rules.clopper_pearson_bounds(losses, n)),
        "projected": float(projected),
        "adjacent": adjacent,
        "feasible": all(0 <= value <= total for value in adjacent),
    }
