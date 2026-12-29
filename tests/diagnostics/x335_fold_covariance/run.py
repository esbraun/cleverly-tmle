"""Provisional X335 driver. Use separate folders for smoke, sizing and study draws.

python -m tests.diagnostics.x335_fold_covariance.run study OUT --smoke
python -m tests.diagnostics.x335_fold_covariance.run sizing OUT --smoke

``--jobs`` spreads the draws of one cell over processes, each of which restores the law after
each fit. The draws do not depend on it. Run the same command again to resume. The sizing mode
writes recommendations only. Final counts need a separate declaration.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from joblib import Parallel, delayed
from scipy.special import logit
from scipy.stats import binom
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.exceptions import CapabilityError, DataError, LongitudinalError
from cleverly.longitudinal import LTMLE, LearnedRegimen
from cleverly.longitudinal.learned import learn_fold_rules, learned_plan
from tests.studies import _learned_regimen_k3_law as three
from tests.studies import _learned_regimen_law as two
from tests.studies.evidence.seeds import stream_seed
from tests.studies.learned_regimen_fold_covariance import CELLS, GATED, STUDY, counts, summarize


class RestrictedOutcome(LogisticRegression):
    """A submodel with coefficients in the full coordinates used by grid_pair."""

    def __init__(self, kind):
        super().__init__(C=1e6, max_iter=1000)
        self.kind = kind

    def fit(self, X, y, sample_weight=None):
        x = np.array(X, copy=True)
        if self.kind == "binary":
            x[:, [0, 2]] = 0
        if self.kind == "mean":
            x[:] = 0
        super().fit(x, y, sample_weight=sample_weight)
        if self.kind == "bic":
            eta = self.decision_function(x)
            null = logit(np.mean(y))
            gain = 2 * np.sum(y * (eta - null) - np.logaddexp(0, eta) + np.logaddexp(0, null))
            if gain <= x.shape[1] * np.log(len(y)):
                self.coef_[:] = 0
                self.intercept_[:] = null
        return self


class RestrictedFirst(RegressorMixin, BaseEstimator):
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y, sample_weight=None):
        self.mean_ = float(np.mean(y))
        self.model_ = None
        if self.kind == "binary":
            self.model_ = LinearRegression().fit(X[:, 1:2], y)
        if self.kind == "bic":
            full = two.declared_node1().fit(X, y)
            n = len(y)
            loss = n * np.log(max(np.mean((y - full.predict(X)) ** 2), 1e-300))
            if loss + full[0].n_output_features_ * np.log(n) < n * np.log(max(np.var(y), 1e-300)):
                self.model_ = full
        return self

    def predict(self, X):
        if self.model_ is None:
            return np.full(len(X), self.mean_)
        return self.model_.predict(X[:, 1:2] if self.kind == "binary" else X)


def configure(name, stack):
    """Install a cell's coefficients for both the sampler and the quadrature."""
    cell = CELLS[name]
    if name in ("P2", "U6", "U9"):
        if name != "P2":
            b = 0.05 if name == "U9" else 0.0
            stack.enter_context(
                patch.multiple(
                    three,
                    L2_LOGIT=(0.4, 0.3, 0),
                    L3_LOGIT=(-0.2, 0.5, 0.6, 0, 0),
                    Y_BLIP1=(b, 0, 0),
                    Y_BLIP2=(b, 0, 0, 0),
                    Y_BLIP3=(b, 0, 0, 0, 0),
                )
            )
        return three
    if name != "P1":
        stack.enter_context(
            patch.multiple(two, Y_BLIP1=cell.first, Y_BLIP2=cell.second, L2_MEAN=(0.5, 0.2, 0))
        )
    if name in ("R1", "S7"):
        stack.enter_context(patch.multiple(two, G1=(0.8, -2.5), G2=(-2, 0.3, 0.4)))
    if name == "O3":
        stack.enter_context(
            patch.multiple(two, c1=lambda x: np.ones_like(x), c2=lambda x: np.ones_like(x))
        )
    if cell.learner in ("mean", "binary", "bic"):
        stack.enter_context(
            patch.object(two, "outcome_learner", lambda: RestrictedOutcome(cell.learner))
        )
        stack.enter_context(
            patch.dict(two.NODE1_LEARNERS, declared=lambda: RestrictedFirst(cell.learner))
        )
    return two


def fit(name, law, sample, split, continuous):
    cell = CELLS[name]
    frame = law.draw(cell.n, sample)
    if law is three:
        return frame, three.fit(frame, "declared", split)
    outcome = two.outcome_learner()
    pseudo = two.NODE1_LEARNERS["declared"]()
    options = {}
    columns = dict(two.COLUMNS)
    if name == "O1":
        q = two.qbar0(frame.A1, frame.A2, frame.L2, frame.W1, frame.W2)
        frame["Y"] = np.where(
            frame.Y.notna(), 10 * np.random.default_rng(continuous).beta(4 * q, 4 * (1 - q)), np.nan
        )
        options["q_bounds"] = (0.0, 10.0)
        outcome = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression())
    if name == "O3":
        columns.pop("censoring")
    if name in ("O2", "S7"):
        columns.update(
            treatment_probabilities=np.column_stack(
                [two.g1(frame.W1, frame.W2), two.g2(frame.L2, frame.A1)]
            ),
            censoring_probabilities=np.column_stack([two.c1(frame.W1), two.c2(frame.L2)]),
        )
    if name == "S7":
        options["g_bounds"] = (0.00001, 1.0)
    if name == "S6":
        settings = {"n_estimators": 50, "max_depth": 2, "learning_rate": 0.1, "random_state": 0}
        outcome = GradientBoostingClassifier(**settings)
        pseudo = GradientBoostingRegressor(**settings)
    result = LTMLE(
        LearnedRegimen(fold_covariance=name != "N1"),
        n_folds=cell.folds,
        random_state=split,
        outcome_learner=outcome,
        pseudo_learner=pseudo,
        treatment_learner=two.nuisance_learner(),
        censoring_learner=two.nuisance_learner(),
        **options,
    ).fit(frame, **columns)
    if name in ("O1", "S6"):
        rules = learn_fold_rules(
            result.data,
            learned_plan(LearnedRegimen(), result.data),
            folds=result.folds,
            scaler=result.scaler,
            outcome_learner=outcome,
            pseudo_learner=pseudo,
        )
        np.testing.assert_array_equal(rules.assignments, result.learned_regimen.fold_rules)
    return frame, result


def draw(name, mode, index):
    seeds = [
        stream_seed(STUDY, mode, name, index, part) for part in ("sample", "folds", "continuous")
    ]
    row = {
        "cell": name,
        "mode": mode,
        "replicate": index,
        "seeds": seeds,
        "shown": False,
        "fallback": False,
        "corrected": False,
        "plugin": None,
        "covered": None,
    }
    with ExitStack() as stack:
        law = configure(name, stack)
        try:
            frame, result = fit(name, law, *seeds)
        except (CapabilityError, DataError, LongitudinalError) as exc:
            return dict(
                row,
                status="refused",
                cause=f"{type(exc).__name__}: {getattr(exc, 'reason', str(exc))}",
            )
        e = result[law.ESTIMAND]
        if name in ("O1", "S6"):
            # All rules have one value. Bypass the cached static values of the study law.
            truth = two.static_values.__wrapped__()[0.0, 0.0] * (10 if name == "O1" else 1)
            np.testing.assert_allclose(
                two.curve_variance(result), e.curve_std_error**2, rtol=1e-8, atol=0
            )
        else:
            harness = law.harness(result, frame, "declared")
            truth = harness.truth
            row["oracle_se"] = harness.oracle_se
        row.update(corrected=e.folds is not None, fallback=e.folds is None and name != "N1")
        if name == "N2" and e.folds is not None:
            squared = float(np.sum(e.folds.transfers[0] ** 2))
            e = replace(e, folds=None, variance=e.curve_std_error**2 + squared)
        lo, hi = e.plugin_interval
        shown = e.supplies_inference
        return dict(
            row,
            status=e.inference,
            cause="" if shown else e.inference,
            shown=shown,
            estimate=e.psi,
            truth=truth,
            se=e.plugin_std_error,
            low=lo,
            high=hi,
            plugin=bool(lo <= truth <= hi),
            covered=bool(e.ci[0] <= truth <= e.ci[1]) if shown else None,
        )


def chance(name, rows, size, *, smoke=False):
    """Average sizing error into both legs as in the design simulation."""
    shown = [r for r in rows if r["shown"]]
    error = np.array([r["estimate"] - r["truth"] for r in shown])
    se = np.array([r["se"] for r in shown])
    m = len(shown)
    if m < 2 or np.ptp(error) == 0:
        return 0.0, 0.0
    c = np.mean([r["covered"] for r in shown])
    ratio = se.mean() / error.std(ddof=1)
    influence = se / se.mean() - (error - error.mean()) ** 2 / (2 * error.var())
    relative = influence.std(ddof=1)
    rng = np.random.default_rng(335)
    draws = 400 if smoke else 400000
    r = ratio * (1 + relative / np.sqrt(m) * rng.standard_normal(draws))
    p = np.clip(c + np.sqrt(c * (1 - c) / m) * rng.standard_normal(draws), 0, 1)
    hits = rng.binomial(size, p)
    # Invert the same two exact binomial tails without a size-long grid.
    cover = binom.sf(hits - 1, size, 0.92) <= 0.005
    seen = r * (1 + relative / np.sqrt(size) * rng.standard_normal(draws))
    half = 2.5758 * relative / np.sqrt(size) * seen
    inside = (seen - half >= 0.93) & (seen + half <= 1.07)
    if name.startswith("P"):
        cover &= binom.cdf(hits, size, 0.98) <= 0.005
        inside |= (seen - half > 1) & (seen - half <= 1.07)
    return float(np.mean(cover & (inside | (name == "U8")))), float(relative)


#: The step of a recommended size and its largest value, the largest pilot of a cell as well.
STEP, MOST = 1000, 64000


def recommend(name, rows, size, *, share):
    """The smallest size, in steps of ``STEP``, whose chance to miss is at most ``share``.

    A pilot whose reading leaves no such size gets ``MOST``. More pilot draws, not more study
    draws, then raise the chance.
    """
    grid = range(size, MOST + 1, STEP)
    low, high = 0, len(grid) - 1
    probability = chance(name, rows, grid[high])[0]
    if 1 - probability > share:
        return grid[high], probability
    while low < high:
        middle = (low + high) // 2
        if 1 - chance(name, rows, grid[middle])[0] <= share:
            high = middle
        else:
            low = middle + 1
    return grid[high], chance(name, rows, grid[high])[0]


def run_cell(folder, name, mode, smoke, jobs=1):
    sizing = mode == "sizing"
    stream = f"smoke-{mode}" if smoke else mode
    path = folder / f"{stream}-{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if any((r["cell"], r["mode"], r["replicate"]) != (name, stream, i) for i, r in enumerate(rows)):
        raise ValueError("inconsistent replication stream")
    size = CELLS[name].provisional
    target = 2 if smoke else size // 2 if sizing else size
    while True:
        # A chunk is written whole, so a stopped run resumes after its last full chunk.
        with path.open("a", encoding="utf-8") as file, Parallel(n_jobs=jobs) as pool:
            while len(rows) < target:
                chunk = range(len(rows), min(len(rows) + 16 * jobs, target))
                new = pool(delayed(draw)(name, stream, i) for i in chunk)
                file.write("".join(json.dumps(row, default=float) + "\n" for row in new))
                file.flush()
                rows.extend(new)
        if not sizing:
            return summarize(name, rows) if not smoke else dict(counts(rows), smoke=True)
        report = counts(rows)
        readings = [r["covered"] for r in rows if r["shown"]]
        if not smoke and (not readings or np.mean(readings) < 0.927):
            return dict(report, diagnose_first=True)
        size = CELLS[name].provisional
        probability, spread = chance(name, rows, size, smoke=smoke)
        # Split the aggregate miss budget evenly for sizing.
        share = 0.10 / len(GATED)
        if not smoke:
            size, probability = recommend(name, rows, size, share=share)
        if smoke or 1 - probability <= share or target >= MOST:
            return dict(
                report,
                provisional=size,
                pass_chance=probability,
                relative_spread=spread,
                smoke=smoke,
            )
        target = min(2 * target, MOST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sizing", "study"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cell", choices=CELLS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="processes over the draws of a cell")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    names = GATED if args.mode == "sizing" else tuple(CELLS)
    if args.cell:
        if args.cell not in names:
            parser.error("cell outside sizing pilot")
        names = (args.cell,)
    results = {}
    for name in names:
        result = run_cell(args.folder, name, args.mode, args.smoke, args.jobs)
        results[name] = result
        print(name, result, flush=True)
        stem = ("smoke-" if args.smoke else "") + args.mode + "-" + name
        (args.folder / f"{stem}.json").write_text(json.dumps(result, default=float, indent=2))
    if names == GATED and all("pass_chance" in r for r in results.values()):
        print("sum of misses", sum(1 - r["pass_chance"] for r in results.values()))


if __name__ == "__main__":
    # Worker processes import ``draw`` by name, which ``__main__`` does not have.
    from tests.diagnostics.x335_fold_covariance import run

    run.main()
