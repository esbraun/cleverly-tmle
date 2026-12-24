"""Deterministic safety checks, including B1 at launch and aggregation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._inference_status import SPARSE_ARM_STATUS
from cleverly.estimators import TMLE
from tests.diagnostics.x315_block_noise.mechanism import Inputs
from tests.diagnostics.x315_block_noise.mechanism_support import veto
from tests.studies import sparse_arm_support as s

from .fits_guard import (
    check_inventory,
    consumed,
    differences,
    intervention,
    keys,
    movement,
    reconstruct,
    tmle,
)
from .fits_laws import require, same


class FixedScores(LogisticRegression):
    def predict_proba(self, X):
        p = np.where(np.asarray(X)[:, 0] < 0, 0.4, 0.6)
        return np.column_stack([1 - p, p])


def b1():
    """Balanced residual signs in each group and arm. Use actual shipped widths."""
    arm = np.repeat([1, 0, 1, 0], [20, 180, 180, 20])
    frame = pd.DataFrame(
        {"x": np.repeat([-1.0, 1.0], 200), "A": arm, "Y": arm + np.tile([-1.0, 1.0], 200)}
    )
    widths = {}
    for version in ("20", "guarded", "160"):
        bypass = version == "160"
        with intervention(version) as calls:
            result = (
                TMLE(
                    outcome_learner=LinearRegression(),
                    treatment_learner=FixedScores(),
                    estimands=s.ID3,
                    q_bounds=(-4.0, 4.0),
                    cross_fit=False,
                    simultaneous=False,
                    random_state=0,
                )
                .fit(frame, outcome="Y", treatment="A", covariates=["x"])
                .single()
            )
        require(
            bool(calls) and all(row[-1] == ("160" if bypass else "20") for row in calls),
            "B1 branch",
        )
        if version == "guarded":
            x = calls[0][0]
            rec, _, _ = reconstruct(
                x, SimpleNamespace(p=x.raw, law=0), "20", tmle._stored_variance(result.fluctuations)
            )
            require(rec["eligible"] and rec["reason"].startswith("sparse:"), "B1 label veto")
        widths[version] = {}
        for name in s.ID3:
            e = result[name]
            require(
                e.inference == ("influence_curve" if bypass else SPARSE_ARM_STATUS), "B1 status"
            )
            same(e.leverage.label_count, 180 if bypass else 24.6575342466, "B1 count")
            norm = (
                20 * (20 / 7) ** 2 + 180 * (40 / 21) ** 2
                if bypass
                else 20 * 10**2 + 180 * (10 / 9) ** 2
            )
            same(
                np.sum(e.influence_curve**2), norm * (2 if name == "ate" else 1), "B1 squared norm"
            )
            lo, hi = s._ci(e)
            widths[version][name] = hi - lo
            if bypass:
                require(hi - lo < widths["20"][name], "B1 shrinkage")
            else:
                same(hi - lo, widths["20"][name], "B1 baseline")
    return widths


def mutations():
    """A positive branch and negative controls on the actual change readers."""
    columns = np.repeat([1, 0, 1, 0], [80, 120, 120, 80])
    p = np.repeat([0.45, 0.55], 200)
    raw = np.column_stack([1 - p, p])
    w = np.ones(len(p))
    x = Inputs(
        raw,
        raw,
        raw,
        columns,
        w,
        0,
        {"auto_bound": 0.01, "mean_bounds": None, "conditional_bounds": None},
    )
    selected = tmle.variance_mechanism(raw, raw, raw, columns, w, 0, 20, guard=True, **x.options)
    rec, blocks, versions = reconstruct(x, SimpleNamespace(p=raw, law=0), "160", selected)
    require(rec["reason"] is None, "positive pooling fixture")
    old = versions["20"]
    moved = differences(x, blocks, old, selected, "160", s.ID3)
    require(all(movement("ate", moved).values()), "changed witness")
    for j in ("mean:0", "mean:1"):
        level = blocks["160"][j][0]
        level.ids = blocks["20"][j][0].ids + 100
    require(
        not differences(x, blocks, old, selected, "160", s.ID3)["mean:1"]["membership_changed"],
        "block numbers are not membership",
    )
    require(
        not differences(x, blocks, old, old, "160", s.ID3)["mean:1"]["weight_changed"],
        "unchanged inverse weight",
    )
    moved["mean:2"] = {"membership_changed": False, "weight_changed": False}
    require(not any(movement(s.A3E[2], moved).values()), "unrelated marginal")
    require(movement(s.A3E[4], moved)["weight_changed"], "signed contrast union")
    require(
        veto(
            {"a": {"sparse": False, "carrier_concentrated": True}},
            {"a": {"sparse": False, "carrier_concentrated": False}},
        )
        == "carrier_concentrated:a",
        "masked concentration crossing",
    )
    asymmetric = np.array([0, 0, 1])
    try:
        consumed("pair:0:1", old, asymmetric, np.ones(3), asymmetric == 1)
    except AssertionError:
        pass
    else:
        raise ValueError("swapped carrier")
    complete = {f"mean:{a}" for a in range(3)} | {
        f"ref:{r}:pair:{a}:{b}" for a in range(3) for b in range(3) if a != b for r in (a, b)
    }
    counts = {k: dict.fromkeys(complete) for k in ("20", "160")}
    check_inventory(dict.fromkeys(keys(3)), counts, 3)
    del counts["160"]["ref:1:pair:2:1"]
    try:
        check_inventory(dict.fromkeys(keys(3)), counts, 3)
    except ValueError:
        return
    raise ValueError("omitted non-reference pair")
