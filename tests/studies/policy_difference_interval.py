"""Unregistered paired screen for policy differences. No study verdict."""

from dataclasses import replace
from functools import cache

import numpy as np
import pandas as pd
from scipy.stats import norm

from cleverly.estimators import TMLE, AdaptiveIPTW
from cleverly.interventions import Rule, Static, Stochastic
from tests.studies import adaptive_iptw_laws as laws
from tests.studies import correlated_contrast_interval as c


def fresh(rng, j, thin):
    seed = int(rng.integers(1, 2**30))
    if j < 2:
        n = 4000
        S = rng.binomial(1, (0.5, 0.25, 0.05)[thin], n)
        A = rng.binomial(1, 0.1, n)
        Y = rng.binomial(1, np.where(S, 0.1 if thin else 0.3, 0.2))
        frame = pd.DataFrame({"S": S, "A": A, "Y": Y, "X": rng.normal(size=n)})

        def d(w):
            return np.asarray(w["S"]).astype(int)

        def s(w):
            return np.column_stack([1 - 0.9 * d(w), 0.9 * d(w)])

        return (
            AdaptiveIPTW(
                form=("targeted", "one_step")[j],
                n_folds=5,
                repeats=5,
                cross_fit=True,
                simultaneous=False,
                random_state=seed,
                reduced_outcome_learner=laws.DesignBasisGLM(1),
                interventions=[
                    Static(0, name="never"),
                    Rule(d, name="d", rule_kind="known"),
                    Stochastic(s, name="s", density_kind="known"),
                ],
            )
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=["S", "X"],
                treatment_probabilities=np.tile([0.9, 0.1], (n, 1)),
            )
            .single()
        )
    if j == 2:
        frame, _t, _rev, cov, q, g, kw, known = c._point(
            "hidden_side" if thin else "two_ways", rng, 6000
        )
        if thin == 1:
            frame["Y"] = rng.binomial(1, np.where(frame.S, np.where(frame.A, 0.16, 0.05), 0.2))
        return (
            TMLE(
                outcome_learner=q,
                treatment_learner=g,
                cross_fit=True,
                n_folds=2,
                repeats=3,
                simultaneous=False,
                random_state=seed,
                **kw,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=list(cov), **known)
            .single()
        )
    frame, _t, p, q, l, g = c._longitudinal("two_stochastic" if thin else "policy_pair", rng, 3000)
    if thin == 1:
        frame["Y"] = rng.binomial(1, np.array([[0.56, 0.014], [0.024, 0.22]])[frame.A1, frame.A2])
    return c.LTMLE(
        p,
        reference="zero",
        n_folds=2,
        repeats=3,
        simultaneous=False,
        random_state=seed,
        outcome_learner=q,
        pseudo_learner=l,
        treatment_learner=g,
    ).fit(
        frame,
        outcome="Y",
        treatment=("A1", "A2"),
        baseline=("W",),
        time_varying=((), ("L2",)),
    )


def control(item, parts, skew=False):
    """Reconstruct the pre-supplement interval from the same solves."""
    changes = {"skew_interval": skew}
    if hasattr(item, "_adaptive_pair"):
        changes.update(_adaptive_pair=None, _split_adaptive=False, _split_base=None)
    if len(parts) > 1:
        changes.update(
            variance=float(np.median([p.variance + (p.psi - item.psi) ** 2 for p in parts])),
            _split_added=None,
            _inherited_flag="",
        )
    return replace(item, **changes)


def read(f, j, law):
    for key, e in sorted(f.estimates.items()):
        if not key.startswith("ate"):
            continue
        truth = (
            0.0
            if j < 2
            else ((-0.0114, -0.011, 0.002) if j == 2 else (_truth(), 0.0014, 0.000126))[law]
        )
        parts = [d.estimates[key] for d in f._repeats]
        for stage, item, draws in ([("first", parts[0], parts)] if j < 2 else []) + [
            ("median", e, parts)
        ]:
            subset = draws[:1] if stage == "first" else draws
            shown = bool(item.supplies_inference)
            row = {
                "key": key,
                "stage": stage,
                "truth": truth,
                "shown": shown,
                "point": item.psi,
                "status": item.inference,
                "support": item.support.label,
                "reason": item.support.reason,
                "additions": [x._added for x in subset],
                "caution": None,
                "warning": item._flag,
                "split_statuses": [p.inference for p in subset],
            }
            for name, fit in (
                ("built", item),
                ("main", control(item, subset)),
                ("skew", control(item, subset, True)),
            ):
                assert fit.supplies_inference == shown and fit.inference == item.inference
                if shown:
                    lo, hi = fit.ci
                    if not np.isfinite([fit.std_error, lo, hi]).all():
                        raise ValueError("nonfinite displayed fit")
                    row[name] = {
                        "se": fit.std_error,
                        "lo": lo,
                        "hi": hi,
                        "below": bool(hi < truth),
                        "above": bool(lo > truth),
                        "hit": bool(lo <= truth <= hi),
                    }
            yield row


@cache
def _truth():
    return c._policy_truth()


def names(j, law):
    return (
        ("ate_regime[d vs never]", "ate_regime[s vs never]")
        if j < 2
        else (
            (("ate_regime[rule vs always 1]" if law else "ate_regime[two vs one]"),)
            if j == 2
            else ("ate_regimen[one vs zero]",)
        )
    )


def attempt(i, j, law, smoke=False):
    rng = np.random.default_rng([39638972 if smoke else 39638402, i, j, law])
    try:
        rows = list(read(fresh(rng, j, law), j, law))
        assert len(rows) == (4 if j < 2 else 1) and {r["key"] for r in rows} == set(names(j, law))
        return {"i": i, "j": j, "law": law, "smoke": smoke, "rows": rows, "error": None}
    except Exception as exc:
        return {
            "i": i,
            "j": j,
            "law": law,
            "smoke": smoke,
            "rows": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def classify(lo, hi, lower=-np.inf, upper=np.inf):
    if lower < lo and hi < upper:
        return "clear"
    if hi < lower or lo > upper:
        return "stop"
    return "inconclusive"


def coverage(hits, n, lower=-np.inf, upper=np.inf):
    if not n:
        return {"n": 0, "hits": hits, "result": "inconclusive"}
    z = norm.isf(0.025)
    centre = (hits + z * z / 2) / (n + z * z)
    half = z * np.sqrt(hits * (1 - hits / n) + z * z / 4) / (n + z * z)
    lo, hi = centre - half, centre + half
    return {"n": n, "hits": hits, "lo": lo, "hi": hi, "result": classify(lo, hi, lower, upper)}


def ratio(rows, j, law, coordinate, stage):
    pairs = np.array([(r["point"], r["built"]["se"]) for r in rows])
    if len(pairs) < 2 or not np.std(pairs[:, 0], ddof=1):
        return {"result": "diagnose"}
    rng = np.random.default_rng([39638403, j, law, coordinate, stage])
    ratios = []
    for start in range(0, 9999, 100):
        sample = pairs[rng.integers(len(pairs), size=(min(100, 9999 - start), len(pairs)))]
        spread = sample[:, :, 0].std(axis=1, ddof=1)
        if not np.all(spread):
            return {"result": "diagnose"}
        ratios.extend(sample[:, :, 1].mean(axis=1) / spread)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {
        "value": pairs[:, 1].mean() / pairs[:, 0].std(ddof=1),
        "lo": lo,
        "hi": hi,
        "result": classify(lo, hi, 0.93, 1.07),
    }


def evaluate(records, confirmation=False):
    if any(x["smoke"] for x in records):
        raise ValueError("Development draws cannot enter the screen")
    expected = range(1000, 4000) if confirmation else range(1000)
    j, law = records[0]["j"], records[0]["law"]
    if sorted(x["i"] for x in records) != list(expected) or any(
        (x["j"], x["law"]) != (j, law) for x in records
    ):
        raise ValueError("Need one complete set")
    report = {}
    for coordinate, key in enumerate(sorted(names(j, law))):
        for stage in ("first", "median") if j < 2 else ("median",):
            rows = [r for x in records for r in x["rows"] if (r["key"], r["stage"]) == (key, stage)]
            shown = [r for r in rows if r["shown"]]

            def hits(data, version="built"):
                return sum(r[version]["hit"] for r in data)

            out = {
                "failed": len(records) - len(rows),
                "withheld": len(rows) - len(shown),
                "shown": len(shown),
                "skew_hits": hits(shown, "skew"),
                "missing_cautions": sum(r["caution"] is None for r in shown),
            }
            if law == 0:
                out["coverage"] = coverage(hits(shown), len(records), lower=0.925)
                out["ratio"] = ratio(
                    shown,
                    j,
                    law,
                    coordinate * 2 + int(stage == "median") if j < 2 else coordinate,
                    int(confirmation),
                )
            elif law == 1:
                silent = [r for r in shown if r["caution"] is False]
                out["all_shown"] = coverage(hits(shown), len(shown))
                out["silent"] = coverage(hits(silent), len(silent), lower=0.90)
                if len(silent) < 200 or out["missing_cautions"]:
                    out["silent"]["result"] = "inconclusive"
            else:
                out["coverage"] = coverage(hits(shown), len(shown), lower=0.925)
                out["main"] = coverage(hits(shown, "main"), len(shown), upper=0.90)
            out["diagnose"] = bool(out["failed"] or out["withheld"])
            report[key + " " + stage] = out
    return report
