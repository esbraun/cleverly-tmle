"""Fold diagnostics using the *fitted* training models. Never refit a nuisance."""

import warnings
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from cleverly.estimators import _nuisance as nuisance
from cleverly.learners import random_partition

from .fits_laws import require, same


@contextmanager
def fitted_models(sample):
    """Capture inside S's warning filter, without replacing any prediction."""
    records = {"g": [], "q": []}
    original = nuisance.fit_on_rows

    def save(learner, design, target, weights, rows, *args, **kw):
        role = "g" if design.shape[1] == len(sample.cov) else "q"
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ConvergenceWarning)
            model = original(learner, design, target, weights, rows, *args, **kw)
        records[role].append(
            (
                rows,
                model,
                [str(w.message) for w in seen if issubclass(w.category, ConvergenceWarning)],
            )
        )
        frame = sample.frame
        a = frame.A.to_numpy()
        expected = frame[sample.cov].to_numpy()
        if role == "q":
            block = np.column_stack([a == j for j in range(1, sample.p.shape[1])])
            expected = np.column_stack([block, expected])
        same(nuisance._design_rows(design, rows), expected[rows], role + " training design")
        np.testing.assert_array_equal(
            target[rows], (a if role == "g" else frame.Y.to_numpy())[rows]
        )
        w = frame.w.to_numpy()
        same(weights[rows], (w / w.mean())[rows], "learner weights")
        return model

    with patch.object(nuisance, "fit_on_rows", save):
        yield records


def describe(sample, config, w, index, g, q):
    p = sample.p[index]
    expected = sample.q[index]
    weights = w[index]
    a = sample.frame.A.to_numpy()[index]
    y = sample.frame.Y.to_numpy()[index]
    group = sample.frame.cl.to_numpy()[index]
    prop = nuisance.Propensity(g, tuple(range(g.shape[1])))
    trunc = prop.truncate(config.g_bounds)
    cond = prop.truncate(config.g_bounds_conditional)
    require(np.isfinite(g).all() and np.isfinite(q).all(), "nonfinite prediction")

    def summary(mask):
        ww = weights[mask]
        out = {"n": len(ww), "groups": len(np.unique(group[mask])), "events": int(y[mask].sum())}
        if ww.size:
            out.update(
                weight_min=float(ww.min()),
                weight_max=float(ww.max()),
                weight_ess=float(ww.sum() ** 2 / (ww @ ww)),
            )
        return out

    def errors(mask, j):
        if not mask.any():
            return {}
        col = slice(None) if j is None else j

        def rms(diff):
            values = diff[mask, col] ** 2
            return float(np.sqrt(np.average(values, axis=0, weights=weights[mask]).mean()))

        return {
            "g_rmse": rms(g - p),
            "bounded_rmse": rms(trunc.values - p),
            "conditional_rmse": rms(cond.values - p),
            "q_rmse": rms(q - expected),
            "g_min": float(g[mask, col].min()),
            "g_max": float(g[mask, col].max()),
            "q_min": float(q[mask, col].min()),
            "q_max": float(q[mask, col].max()),
            "truncated_rows": int(
                (trunc.units if j is None else trunc.values[:, j] != g[:, j])[mask].sum()
            ),
            "conditional_truncated_rows": int(
                (cond.units if j is None else cond.values[:, j] != g[:, j])[mask].sum()
            ),
        }

    all_rows = np.ones(len(a), bool)
    regions = {"all": all_rows}
    if sample.law != 22:
        high = sample.frame.v.to_numpy()[index] == 1
        regions.update(low=~high, high=high)
    cells = {}
    for key, mask in regions.items():
        for j in range(p.shape[1]):
            carrier = mask & (a == j)
            cells[f"{key}:{j}"] = {
                **summary(carrier),
                **errors(mask, j),
                "carrier_errors": errors(carrier, j),
            }
    return {
        **summary(all_rows),
        **errors(all_rows, None),
        "cells": cells,
        "empty_cells": sum(cell["n"] == 0 for cell in cells.values()),
    }


def diagnostics(sample, result, models, stable):
    data = result.data
    config = result.config
    nu = result.nuisance
    prop = nu.propensity
    raw = prop.values
    w = np.asarray(data.weights)
    initial = nu.scaler.unscale_levels(np.column_stack([nu.outcome.arms[a] for a in prop.arms]))
    np.testing.assert_array_equal(data.treatment, sample.frame.A.to_numpy())
    require(tuple(data.arm_label(a) for a in prop.arms) == tuple(range(raw.shape[1])), "arm coding")
    weights = sample.frame.w.to_numpy()
    same(w, weights / weights.mean(), "normalized weights")
    folds = nu.folds
    require(folds.n_folds == (10 if sample.law <= 15 else 1), "fold count")
    if not folds.is_single:
        origin = folds.origin
        require(origin and origin.scheme == ("grouped" if sample.law == 15 else "vfold"), "split")
        replay = random_partition(len(w), 10, cluster=data.cluster, seed=origin.seed)
        np.testing.assert_array_equal(folds.assignment, replay.assignment)
    for name, value in (("raw", raw), ("q", initial), ("weights", w), ("folds", folds.assignment)):
        same(value, stable.setdefault(name, value.copy()), "paired " + name)
    every = np.arange(len(w))
    out = describe(sample, config, w, every, raw, initial)
    out["targeting"] = {k: bool(v.converged) for k, v in result.repeats[0].fluctuations.items()}
    out["converged"] = all(out["targeting"].values())
    out["folds"] = []
    out["arm_design_columns"] = raw.shape[1] - 1
    require(
        all(len(values) == folds.n_folds for values in models.values()), "missing fitted nuisance"
    )
    for j, (train, test) in enumerate(folds):
        if folds.is_single:
            train = every
        else:
            require(len(test) * 10 == len(w), "fold sizes")
        record = {}
        for role in ("g", "q"):
            rows, model, messages = models[role][j]
            np.testing.assert_array_equal(rows, train)
            lr = model[-1] if isinstance(model, Pipeline) else model
            require(
                isinstance(lr, LogisticRegression)
                and lr.max_iter == 2000
                and lr.fit_intercept
                and lr.solver == "lbfgs"
                and (np.inf if sample.law == 22 else 1) == lr.C,
                role + " learner",
            )
            record[role] = {
                "iterations": lr.n_iter_.tolist(),
                "errors": messages,
                "features": int(lr.n_features_in_),
            }
            if messages:
                out["converged"] = False
        record["validation"] = describe(sample, config, w, test, raw[test], initial[test])
        if folds.is_single:
            record["training"] = record["validation"]
        else:
            g = nuisance.predict_probabilities(
                models["g"][j][1], data.mechanism_covariates[train], prop.arms
            )
            q = np.column_stack(
                [
                    nuisance.predict_mean(
                        models["q"][j][1], data.counterfactual_design(a)[train], "classification"
                    )
                    for a in prop.arms
                ]
            )
            record["training"] = describe(sample, config, w, train, g, nu.scaler.unscale_levels(q))
        out["folds"].append(record)
        out["empty_cells"] += (
            record["validation"]["empty_cells"] + record["training"]["empty_cells"]
        )
    return out
