"""Pointwise static risk ratio interval study. Only --smoke before design review."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.inference import skew_widened_ci
from tests.studies.evidence.seeds import named_seed

LAWS = {
    "primary": (8000, 0.0125, 0.99, 0.95, 5, 1),
    "median": (8000, 0.0125, 0.99, 0.95, 5, 3),
    "fixed": (4000, 0.0125, 0.99, 0.936, 15, 1),
    "ordinary": (1000, 0.10, 0.10, 0.05, 5, 1),
}
R = 4000
ROOT = 395701
SMOKE = 395702


def key(law, role, i, stream, *, smoke):
    if role not in (1, 2) or stream not in (1, 2) or not 1 <= i <= R:
        raise ValueError("invalid stream coordinates")
    return (SMOKE if smoke else ROOT, tuple(LAWS).index(law) + 1, role, i, stream)


def fit(law, role, i, *, smoke):
    n, g, b, a, folds, repeats = LAWS[law]
    rng = np.random.default_rng(named_seed(*key(law, role, i, 1, smoke=smoke)))
    w = rng.binomial(1, 0.5, n)
    arm = rng.binomial(1, g, n)
    if law == "fixed":
        arm = rng.permutation((np.arange(n) < 50).astype(int))
    y = rng.binomial(1, np.where(arm, a, b))

    def lr():
        return LogisticRegression(C=1e6, max_iter=500)

    model = TMLE(
        outcome_learner=lr(),
        treatment_learner=DummyClassifier(strategy="prior") if law == "fixed" else lr(),
        n_folds=folds,
        repeats=repeats,
        simultaneous=False,
        estimands=("rr",),
        random_state=named_seed(*key(law, role, i, 2, smoke=smoke)),
    )
    return model.fit(
        pd.DataFrame({"Y": y, "A": arm, "W": w}), outcome="Y", treatment="A", covariates=["W"]
    ).single()["rr"]


def read(e, truth, force):
    if not e.supplies_inference:
        return {}
    old = replace(e, _static_rr=False)
    l, h = old.ci
    low, high = e.ci
    if force:
        low, high = np.exp(
            skew_widened_ci(
                e.log_psi,
                e.std_error,
                e.alpha,
                df=e.effective_df,
                acceleration=e.acceleration,
                margin=e.residual_margin,
            )
        )
    if not (0 < l < h < np.inf and 0 < low < high < np.inf):
        return {}
    return {
        "shown": 1,
        "switched": int(force or e.reads_skew_t),
        "covered": int(low <= truth <= high),
        "base": int(l <= truth <= h),
        "above": int(low > truth),
        "below": int(high < truth),
        "reject": int(low > 1 or high < 1),
        "log_factor": (np.log(high) - np.log(low)) / (np.log(h) - np.log(l)),
        "rr_factor": (high - low) / (h - l),
        "low": low,
        "high": high,
        "old_low": l,
        "old_high": h,
    }


def attempt(law, role, i, *, smoke):
    row = {
        "law": law,
        "role": role,
        "i": i,
        "smoke": int(smoke),
        "label": "failed",
        "status": "failed",
        "shown": 0,
        "switched": 0,
        "covered": 0,
        "base": 0,
        "above": 0,
        "below": 0,
        "reject": 0,
        "log_factor": np.nan,
        "rr_factor": np.nan,
        "low": np.nan,
        "high": np.nan,
        "old_low": np.nan,
        "old_high": np.nan,
    }
    try:
        e = fit(law, role, i, smoke=smoke)
    except Exception as exc:
        row["status"] = type(exc).__name__
        return row
    row.update(label=e.support.label, status=e.inference)
    b, a = LAWS[law][2:4]
    row.update(read(e, a / b, law == "ordinary" and role == 2))
    return row


def gates(d):
    law, role = d.law.iloc[0], d.role.iloc[0]
    shown = d[d.shown == 1]
    exposure = R - len(shown) + int(d.switched.sum())
    rescues = int((d.covered > d.base).sum())
    reverse = int((d.covered < d.base).sum())
    excess = (shown.log_factor - 1).mean()
    if role == 1:
        checks = {
            "coverage": d.covered.sum() >= 3724,
            "above": d.above.sum() <= 193,
            "below": d.below.sum() <= 193,
        }
        if law == "primary":
            checks["length"] = excess <= 0.25
        if law == "ordinary":
            checks["screen"] = exposure <= 92
    elif law == "ordinary":
        checks = {"universal": exposure > 92}
    else:
        checks = {"rescue": rescues >= 150, "containment": reverse == 0}
    return {
        "law": law,
        "role": role,
        "shown": len(shown),
        "hits": d.covered.sum(),
        "coverage": d.covered.mean(),
        "coverage_by_label": shown.groupby("label").covered.mean().to_dict(),
        "base_hits": d.base.sum(),
        "lost": R - len(shown),
        "exposure": exposure,
        "conditional": shown.covered.mean(),
        "labels": d.label.value_counts().to_dict(),
        "statuses": d.status.value_counts().to_dict(),
        "above": d.above.sum(),
        "below": d.below.sum(),
        "switches": d.switched.sum(),
        "reject": shown.reject.mean(),
        "log_factor": shown.log_factor.mean(),
        "rr_factor": shown.rr_factor.mean(),
        "rescues": rescues,
        "reverse": reverse,
        "failed": " ".join(k for k, v in checks.items() if not v),
        "passed": all(checks.values()),
    }


def score(rows):
    expected = pd.MultiIndex.from_product(
        [LAWS, [1, 2], range(1, R + 1)], names=["law", "role", "i"]
    )
    actual = rows.set_index(["law", "role", "i"]).index
    if (
        not actual.is_unique
        or not expected.sort_values().equals(actual.sort_values())
        or rows.smoke.ne(0).any()
    ):
        raise ValueError("need exactly one production row per key")
    for col in ("shown", "switched", "covered", "base", "above", "below", "reject"):
        if not rows[col].isin([0, 1]).all() or (rows[col] > rows.shown).any():
            raise ValueError(col)
    if (rows.covered + rows.above + rows.below != rows.shown).any() or not np.isfinite(
        rows.loc[rows.shown == 1, ["log_factor", "rr_factor"]]
    ).all().all():
        raise ValueError("invalid interval counts or lengths")
    return pd.DataFrame([gates(d) for _, d in rows.groupby(["law", "role"])])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=int)
    mode.add_argument("--law", choices=LAWS)
    mode.add_argument("--score", nargs="+", type=Path)
    args = parser.parse_args()
    if args.score:
        result = score(pd.concat([pd.read_csv(p) for p in args.score], ignore_index=True))
        result.to_csv(args.output, index=False, mode="x", lineterminator="\n")
        if not result.passed.all():
            raise SystemExit(1)
        return
    smoke = args.smoke is not None
    count = args.smoke if smoke else R
    if not 1 <= count <= R:
        raise ValueError("bad draw count")
    with args.output.open("x", newline="", encoding="utf8") as f:
        first = True
        for law in LAWS if smoke else [args.law]:
            cpu, wall = time.process_time(), time.perf_counter()
            for role in (1, 2):
                for start in range(1, count + 1, 25):
                    batch = [
                        attempt(law, role, i, smoke=smoke)
                        for i in range(start, min(start + 25, count + 1))
                    ]
                    pd.DataFrame(batch).to_csv(f, index=False, header=first, lineterminator="\n")
                    first = False
                    f.flush()
            print(law, 2 * count, time.process_time() - cpu, time.perf_counter() - wall, flush=True)


if __name__ == "__main__":
    main()
