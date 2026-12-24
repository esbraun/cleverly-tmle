"""L1 P-ins subset ladders. Authorize SE rescaling only on a verified prefix."""

from dataclasses import asdict
from math import isclose, isfinite

import pandas as pd
from scipy.stats import chi2

from cleverly.exceptions import CapabilityError
from cleverly.validation._failures import failure_call, recordable
from cleverly.validation._readings import subset_reading
from tests.studies import _learner_assessment_rules as rules
from tests.studies import learner_assessment_point as study
from tests.studies import learner_assessment_point_properties as properties

from . import nested
from .interface import Key

FAMILY = study.LADDER_FAMILY
COUNT = study.LADDER_SETS["P-ins"]
REFITS = study.cells.LADDER_REFITS


def _reading(rho, count):
    if count < 2 or not isfinite(rho) or rho < 0:
        raise ValueError("undefined subset reading")
    df = count - 1
    low = float(chi2.cdf(df * rho**2, df))
    p = min(1.0, 2 * min(low, 1 - low))
    return {"rho": rho, "df": df, "pvalue": p, "upward": rho > 1 and p < study.LEVEL}


def _full(sample, result):
    """The registered subset loop appends one fit per draw or raises."""
    se = result["outer"]["std_error"]
    if sample["std_error"] != se or len(result["inner"]) != 2 * REFITS:
        raise ValueError("ladder SE provenance or refit count mismatch")
    readings = {}
    for j, (name, fraction) in enumerate(study.RUNGS.items()):
        fits = result["inner"][j * REFITS : (j + 1) * REFITS]
        values = [fit["estimate"] for fit in fits if fit is not None]
        actual = subset_reading(values, std_error=se, n=study.N, m=int(fraction * study.N))
        rung = sample["rungs"][f"{fraction:g}"]
        if any(value != getattr(actual, key) for key, value in rung.items()):
            raise ValueError("inconsistent subset reader")
        reading = _reading(actual.rho, len(values))
        if reading["pvalue"] != actual.pvalue:
            raise ValueError("inconsistent chi-square tail")
        readings[name] = reading
    return readings


def _rescaled(history, before, head):
    return {name: _reading(rho * (before / head), REFITS) for name, rho in history.items()}


def _matches(predicted, observed):
    return all(
        observed[name]["df"] == REFITS - 1
        and isclose(observed[name]["rho"], item["rho"], rel_tol=1e-10, abs_tol=1e-12)
        and isclose(observed[name]["pvalue"], item["pvalue"], rel_tol=1e-10, abs_tol=1e-12)
        and observed[name]["upward"] == item["upward"]
        for name, item in predicted.items()
    )


def _endpoints(reading, upper):
    return dict(
        reading,
        rate_slack=reading["estimate"] - rules.SEPARATION_FLOOR,
        separation_slack=reading["lower"] - upper,
        passed=reading["estimate"] >= rules.SEPARATION_FLOOR and reading["lower"] > upper,
    )


def _interval(k, n):
    return asdict(rules.rejection_interval(k, n))


def _project(before, head, registered, ok):
    result = nested.switches(before, head, registered, COUNT)
    n = len(before)
    a, b = (_interval(result[side], n) for side in ("before", "head"))
    anchor = _interval(registered, COUNT)
    translated = {k: x + (b[k] - a[k]) for k, x in anchor.items()}
    result.update(
        before_cp95=a,
        head_cp95=b,
        registered_cp95=anchor,
        translated=translated,
        nonlinear_uncertainty_unresolved=n < COUNT,
    )
    if ok is not None:
        upper = _interval(ok, COUNT)["upper"]
        result["translated"] = _endpoints(translated, upper)
        result["sensitivity"] = [
            dict(
                _endpoints(_interval(x, COUNT), upper),
                count=x,
                passed=rules.separation(ok, COUNT, x, COUNT),
            )
            for x in result["adjacent"]
            if 0 <= x <= COUNT
        ]
        result["projected_fail"] = not result["translated"]["passed"] or any(
            not r["passed"] for r in result["sensitivity"]
        )
    return result


class Point:
    def __init__(self):
        self.checked = 0
        self.validated = True

    def rounds(self):
        for payload in properties.payloads():
            if payload[:2] != (FAMILY, "P-ins"):
                continue
            family, pipeline, index, _, stream = payload
            seed = study.sample_seed(family, pipeline, index, stream=stream)
            yield (
                Key(
                    "learner_ladder/P-ins",
                    index,
                    {
                        "payload": list(payload),
                        "sample_seed": seed,
                        "fit_seed": seed,
                        "refits": REFITS,
                        "fractions": list(study.RUNGS.values()),
                        "n": study.N,
                    },
                ),
            )

    def anchors(self):
        sha = nested.manifest(study.STUDY, 20271301)
        if (COUNT, REFITS, study.N, study.RUNGS) != (200, 120, 1000, {"top": 0.7, "small": 0.2}):
            raise ValueError("changed ladder design")
        table = pd.read_parquet(study.STUDY.artifacts / "property-replicates.parquet")

        def cell(name):
            rows = properties._cell(table, FAMILY, name)
            if (
                list(rows.replicate) != list(range(COUNT))
                or rows.failed_replicates.any()
                or not (rows.requested_replicates == COUNT).all()
            ):
                raise ValueError("incomplete historical ladder")
            return rows

        ok = cell("P-ok__top")
        self.ok = int(((ok.rejected == 1) & (ok.estimate > 1)).sum())
        self.history = [{} for _ in range(COUNT)]
        self.registered = {}
        self.compatible = True
        for name in study.RUNGS:
            rows = cell("P-ins__" + name)
            self.registered[name] = int(((rows.rejected == 1) & (rows.estimate > 1)).sum())
            for row in rows.itertuples():
                self.history[row.replicate][name] = row.estimate
                if (_reading(row.estimate, REFITS)["pvalue"] < study.LEVEL) != bool(row.rejected):
                    self.compatible = False
        passed = nested.committed(study.STUDY, FAMILY, "P-ins__top", COUNT)
        control = nested.committed(study.STUDY, FAMILY, "P-ok__scaled_top", COUNT)
        if (
            properties.separation_holds(table) != passed
            or properties.scaled_holds(table) != control
        ):
            raise ValueError("committed ladder decision mismatch")
        upper = _interval(self.ok, COUNT)["upper"]
        top = _endpoints(_interval(self.registered["top"], COUNT), upper)
        if top["passed"] != passed:
            raise ValueError("ladder clauses changed")
        return {
            "manifest": sha,
            "requested": COUNT,
            "upward": self.registered,
            "top": top,
            "rate_minimum": rules.SEPARATION_FLOOR,
            "rate_relation": ">=",
            "lower_relation": ">",
            "ok_upper": upper,
            "ok_upward": self.ok,
            "scaled_control": control,
            "historical_tails_match": self.compatible,
        }

    def _shortcut(self):
        return self.checked >= 2 and self.validated and self.compatible

    def evaluate(self, key):
        family, pipeline, index, _, stream = key.payload["payload"]
        study.configure()
        frame = study.property_sample(family, pipeline, index, stream=stream)
        with nested.capture(study.laws) as result:
            result["mode"] = "rescale" if self._shortcut() else "full"
            try:
                if self._shortcut():
                    fitted = study.laws.fit(study.LAW, pipeline, frame, key.payload["fit_seed"])
                    public_se = float(fitted["ate"].std_error)
                else:
                    sample = study.ladder_set(pipeline, index, stream, frame=frame)
                    public_se = sample["std_error"]
            except Exception as error:
                # The public SE refusal stops registration. Preserve that
                # distinction from an ordinary recordable property failure.
                refused = (
                    isinstance(error, CapabilityError)
                    and bool(result["outer"])
                    and not result["outer"]["shown"]
                )
                if not refused and not recordable(error):
                    raise
                result["failure"] = {
                    "class": type(error).__name__,
                    "call": failure_call(error),
                    "message": str(error),
                    "registration_refused": refused,
                    "cells": properties._cells_of(key.payload["payload"]),
                }
            else:
                if not result["outer"]["shown"] or result["outer"]["std_error"] != public_se:
                    raise ValueError("inconsistent public ladder SE")
                if not self._shortcut():
                    sample.pop("seconds")
                    result.update(sample_reading=sample, readings=_full(sample, result))
        return result

    def check(self, pair):
        list(nested.transitions(pair))
        a, b = pair.before, pair.head
        index = pair.key.replicate
        mode = "rescale" if self._shortcut() else "full"
        if index != self.checked or a["mode"] != mode or b["mode"] != mode:
            raise ValueError("inconsistent ladder replay")
        if a.get("failure") or b.get("failure"):
            if a.get("failure") and not b.get("failure"):
                raise ValueError("lost ladder promotion")
            self.validated = False
            self.checked += 1
            return
        for side in (a, b):
            se = side["outer"]["std_error"]
            if not isfinite(se) or se <= 0:
                raise ValueError("undefined full-sample SE")
        if index < 2:
            for side in (a, b):
                predicted = _rescaled(
                    self.history[index], a["outer"]["std_error"], side["outer"]["std_error"]
                )
                if not _matches(predicted, side["readings"]):
                    self.validated = False
        self.checked += 1

    def summarize(self, pairs):
        readings = []
        for pair in pairs:
            a, b = pair.before, pair.head
            if a.get("failure") or b.get("failure"):
                if a["mode"] == "full":
                    readings.append([a.get("readings"), b.get("readings")])
                else:
                    readings.append(
                        [
                            None
                            if a.get("failure")
                            else _rescaled(self.history[pair.key.replicate], 1.0, 1.0),
                            None,
                        ]
                    )
            elif a["mode"] == "full":
                readings.append([a["readings"], b["readings"]])
            else:
                readings.append(
                    [
                        _rescaled(
                            self.history[pair.key.replicate],
                            a["outer"]["std_error"],
                            side["outer"]["std_error"],
                        )
                        for side in (a, b)
                    ]
                )
        losses = [[item[i] is None for item in readings] for i in range(2)]
        result = {
            "support": nested.support(pairs),
            "rescaling_verified": self._shortcut(),
            "complete_ladders": sum(
                p.before["mode"] == "full" and not p.head.get("failure") for p in pairs
            ),
            "failed_sets": {"before": sum(losses[0]), "head": sum(losses[1])},
            "failure_projection": nested.switches(*losses, 0, COUNT),
            "failure_bound": properties.FAILURE_BOUND,
            "zero_loss_passed": not any(losses[1]),
            "registration_refused": any(
                side.get("failure", {}).get("registration_refused", False)
                for pair in pairs
                for side in (pair.before, pair.head)
            ),
        }
        for name in study.RUNGS:
            before, head = (
                [item[i] is not None and item[i][name]["upward"] for item in readings]
                for i in range(2)
            )
            result[name] = _project(
                before, head, self.registered[name], self.ok if name == "top" else None
            )
        result["projected_fail"] = not result["zero_loss_passed"] or result["top"]["projected_fail"]
        return result
