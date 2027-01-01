"""Simulate interval coverage in populations built from a fitted point analysis."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field, replace
from numbers import Integral
from time import perf_counter
from typing import Any

import numpy as np
from joblib import effective_n_jobs

from .._cost_check import _user_stacklevel
from .._refusal import Refusal, RefusalReason
from .._summary import Cell, Summary, SummaryTable, check_detail, note, short_repr
from .._summary import vocabulary as v
from .._summary._estimates import plain_status_reason
from .._warnings import muted, warn
from ..exceptions import CapabilityError, CostWarning
from ..utils.frames import emit_frame
from ..utils.parallel import map_parallel
from ..utils.quantiles import beta_quantile
from ..utils.random import resolve_assessment_seed
from ._failures import recordable
from ._point_generated import PointTarget
from ._seeds import sample_seed_streams


def _target(result: Any, name: str) -> PointTarget | None:
    from ..study import _point_parameter_keys
    from .refute import _contrast_codes, _level_arm_code

    keys = result.parameter_keys or _point_parameter_keys(result, "arm", result.config.estimands)
    key = keys[name]
    stem = key.estimand
    if stem in ("ey", "ey0", "ey1"):
        return PointTarget("level", "all", _level_arm_code(result.data, key, name), None)
    if stem not in ("ate", "att", "atc", "rr", "or"):
        return None
    value, reference = _contrast_codes(result, key, name)
    return PointTarget(
        "rr" if stem == "rr" else "or" if stem == "or" else "difference",
        "value" if stem == "att" else "reference" if stem == "atc" else "all",
        value,
        reference,
    )


def _predictions(result: Any) -> tuple[np.ndarray, np.ndarray]:
    """Remove fold membership as a common cause of treatment and outcome."""
    data, nuisance = result.data, result.nuisance
    g = np.asarray(
        nuisance.propensity.values if data.known_treatment is None else data.known_treatment.values,
        dtype=float,
    )
    m = np.column_stack([nuisance.outcome.arms[a] for a in data.arm_codes])
    keys = data.covariates
    if data.known_treatment is not None:
        keys = np.column_stack((keys, g))
    _, first, inverse, counts = np.unique(
        keys, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    cell = inverse.ravel()

    def average(values: np.ndarray) -> np.ndarray:
        # Center first so equal predictions stay tied even in cells of different sizes.
        baseline = values[first]
        residual = values - baseline[cell]
        totals = np.column_stack([np.bincount(cell, column) for column in residual.T])
        return (baseline + totals / counts[:, None])[cell]

    return (average(g) if data.known_treatment is None else g), average(m)


def _weights(target: PointTarget, g: np.ndarray) -> np.ndarray:
    code = target.population_code()
    return np.ones(len(g)) if code is None else g[:, int(code)]


def _truth(target: PointTarget, m: np.ndarray, weights: np.ndarray) -> float | None:
    means = {code: m[:, int(code)] for code in target.codes}
    if target.ratio and any(
        risk <= 0 or (target.kind == "or" and risk >= 1) for risk in target.levels(means, weights)
    ):
        return None
    return target.truth(means, weights)


def _draw(data: Any, g: np.ndarray, m: np.ndarray, rng: np.random.Generator) -> Any:
    rows = rng.integers(len(g), size=len(g))
    cumulative = np.cumsum(g[rows, :-1], axis=1)
    arms = (rng.random((len(rows), 1)) >= cumulative).sum(axis=1)
    outcomes = rng.random(len(rows)) < m[rows, arms]
    sample = data.subset(rows)
    sample = replace(
        sample.with_treatment(arms.astype(float)), known_treatment=sample.known_treatment
    )
    return sample.with_outcome(outcomes.astype(float), family="binomial")


@dataclass(frozen=True)
class ThinGroup:
    """People whose risk changes together in one arm.

    Parameters
    ----------
    arm : object
        Original treatment label.
    people : int
        Number of people.
    expected : float
        Expected number receiving the arm.
    followers : int
        Number who received it.
    events : int
        Events among those recipients.
    limits : tuple of float
        Lower and upper 95% binomial limits for the scenario.
    positions : tuple of int
        Zero-based positions in the fitted sample.
    """

    arm: Any
    people: int
    expected: float
    followers: int
    events: int
    limits: tuple[float, float]
    positions: tuple[int, ...] = field(repr=False)


def _limits(events: np.ndarray, total: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    other = total - events
    lower = np.where(events > 0, beta_quantile(0.025, np.maximum(events, 1), other + 1), 0.0)
    upper = np.where(other > 0, beta_quantile(0.975, events + 1, np.maximum(other, 1)), 1.0)
    return lower, upper


@dataclass(frozen=True)
class _Move:
    group: ThinGroup
    down: float
    up: float


def _group(data: Any, arm: int, p: np.ndarray, risk: np.ndarray, weights: np.ndarray) -> _Move:
    order = np.argsort(p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]

    def total(values: np.ndarray) -> np.ndarray:
        return np.cumsum(values[order])[ends]

    took = data.treatment == arm
    followers = total(took)
    events = total(took * data.outcome)
    lower, upper = _limits(events, followers)
    expected = total(p)
    cases = total(p * risk)
    now = np.divide(cases, expected, out=total(risk) / (ends + 1), where=expected > 0)
    down = np.clip((now - lower) / np.where(now > 0, now, 1), 0, 1)
    up = np.clip((upper - now) / np.where(now < 1, 1 - now, 1), 0, 1)
    # The total target weight is common to all candidates.
    change = np.maximum(down * total(weights * risk), up * total(weights * (1 - risk)))
    rare = np.minimum(cases, total(p * (1 - risk)))
    best = int(np.argmax(change / np.sqrt(1 + rare)))
    size = int(ends[best] + 1)
    group = ThinGroup(
        data.arm_label(arm),
        size,
        float(expected[best]),
        int(followers[best]),
        int(events[best]),
        (float(lower[best]), float(upper[best])),
        tuple(order[:size].tolist()),
    )
    return _Move(group, float(down[best]), float(up[best]))


@dataclass(frozen=True)
class _Population:
    name: str
    risks: np.ndarray
    truth: float
    group_risks: tuple[float, ...]


_SCENARIOS = ("lowest", "halfway lower", "as fitted", "halfway higher", "highest")


def _populations(
    data: Any, target: PointTarget, g: np.ndarray, m: np.ndarray
) -> tuple[tuple[ThinGroup, ...], list[_Population], tuple[str, ...]]:
    weights = _weights(target, g)
    arms = [int(code) for code in target.codes]
    moves = [_group(data, a, g[:, a], m[:, a], weights) for a in arms]
    populations = []
    omitted = []
    for name, step in zip(_SCENARIOS, (-1.0, -0.5, 0.0, 0.5, 1.0), strict=True):
        moved = m.copy()
        risks = []
        for arm, move in zip(arms, moves, strict=True):
            direction = step if arm == arms[0] else -step
            share = move.up if direction > 0 else move.down
            positions = list(move.group.positions)
            initial = m[positions, arm]
            final = initial + abs(direction) * share * (float(direction > 0) - initial)
            moved[positions, arm] = final
            risks.append(float(final.mean()))
        if step and np.array_equal(moved, m):
            omitted.append(f"{name} (no change in risk)")
            continue
        truth = _truth(target, moved, weights)
        if truth is None:
            omitted.append(f"{name} (undefined ratio)")
            continue
        populations.append(_Population(name, moved, truth, tuple(risks)))
    return tuple(move.group for move in moves), populations, tuple(omitted)


@dataclass(frozen=True)
class IntervalCheckRow:
    """Coverage in one simulated population.

    Parameters
    ----------
    population : str
        Scenario name.
    group_risks : tuple of float
        Mean risk among the people in each group.
    truth : float
        Parameter of the simulated population.
    requested : int
        Samples drawn.
    failed : int
        Samples whose fit failed.
    withheld : int
        Fits that supplied no interval.
    shown : int
        Intervals reported.
    covered : int
        Intervals containing the truth.
    too_low : int
        Intervals below the truth.
    too_high : int
        Intervals above the truth.
    """

    population: str
    group_risks: tuple[float, ...]
    truth: float
    requested: int
    failed: int
    withheld: int
    shown: int
    covered: int
    too_low: int
    too_high: int

    @property
    def coverage(self) -> float:
        """Fraction covering among intervals shown."""
        return self.covered / self.shown if self.shown else np.nan

    @property
    def coverage_range(self) -> tuple[float, float]:
        """95% binomial range among intervals shown."""
        if not self.shown:
            return np.nan, np.nan
        lo, hi = _limits(np.asarray(self.covered), np.asarray(self.shown))
        return float(lo), float(hi)

    @property
    def coverage_all(self) -> float:
        """Fraction of all draws giving an interval that covers."""
        return self.covered / self.requested

    def _cells(self, include_all: bool) -> tuple[Cell, ...]:
        lo, hi = self.coverage_range
        text = (
            f"{self.coverage:.1%} ({100 * lo:.1f} to {100 * hi:.1f})"
            if self.shown
            else v.INTERVAL_NONE
        )
        cells = [Cell.of(self.population)]
        cells.extend(Cell(x, f"{x:.2f}") for x in self.group_risks)
        cells.extend(
            [
                Cell(self.truth, f"{self.truth:.3f}"),
                Cell(self.coverage, text),
                Cell.of(self.shown),
                Cell.of(self.failed),
                Cell.of(self.withheld),
            ]
        )
        if include_all:
            cells.append(Cell(self.coverage_all, f"{self.coverage_all:.1%}"))
        return tuple(cells)


@dataclass(frozen=True, repr=False)
class IntervalCheck:
    """Simulation of one interval under fitted and alternative risks.

    Parameters
    ----------
    estimand : str
        Reported name.
    estimate : float
        Original estimate.
    interval : tuple of float
        Original confidence limits.
    groups : tuple of ThinGroup
        People whose risks change in each arm.
    rows : tuple of IntervalCheckRow
        Results in order of population truth.
    seed : int
        Root seed for the samples.
    n_draws : int
        Samples per row.
    level : float
        Nominal coverage of the fitted interval.
    omitted : tuple of str
        Scenarios left out and why.
    treatment : str
        Treatment column.
    backend : str or None
        Dataframe library of the fit.
    """

    estimand: str
    estimate: float
    interval: tuple[float, float]
    groups: tuple[ThinGroup, ...]
    rows: tuple[IntervalCheckRow, ...]
    seed: int
    n_draws: int
    level: float
    omitted: tuple[str, ...]
    treatment: str
    backend: str | None

    def to_frame(self) -> Any:
        """Return the simulation results.

        Returns
        -------
        dataframe
            One row per population in the input dataframe library.
        """
        payload = {
            key: [getattr(row, key) for row in self.rows]
            for key in (
                "population",
                "truth",
                "requested",
                "failed",
                "withheld",
                "shown",
                "covered",
                "too_low",
                "too_high",
                "coverage",
                "coverage_all",
            )
        }
        for i in range(len(self.groups)):
            payload[f"group_risk_{i + 1}"] = [row.group_risks[i] for row in self.rows]
        for i, key in enumerate(("coverage_lower", "coverage_upper")):
            payload[key] = [row.coverage_range[i] for row in self.rows]
        return emit_frame(payload, backend=self.backend)

    def summary(self, *, detail: str = "short") -> Summary:
        """Show the populations and how often the interval covered.

        Parameters
        ----------
        detail : str
            Both "short" and "full" show every population.

        Returns
        -------
        Summary
            Counts, risks, coverage and assumptions.
        """
        check_detail(detail)
        labels = [f"{self.treatment} = {group.arm}" for group in self.groups]
        counts = SummaryTable(
            v.INTERVAL_COUNTS,
            tuple(
                (
                    Cell.of(label),
                    Cell.of(group.people),
                    Cell(group.expected, f"{group.expected:.2f}"),
                    Cell.of(group.followers),
                    Cell.of(group.events),
                )
                for label, group in zip(labels, self.groups, strict=True)
            ),
        )
        include_all = any(row.shown < row.requested for row in self.rows)
        columns = (
            v.INTERVAL_SCENARIO,
            *(v.INTERVAL_RISK.format(arm=label) for label in labels),
            *v.INTERVAL_COLUMNS,
        )
        if include_all:
            columns += (v.INTERVAL_ALL,)
        table = SummaryTable(columns, tuple(row._cells(include_all) for row in self.rows))
        notes = [
            note(
                "interval_scenarios",
                v.NOTE_TEXTS["interval_scenarios"].format(
                    level=f"{100 * self.level:g}", range_level=95
                ),
            ),
            note("interval_assumptions", v.NOTE_TEXTS["interval_assumptions"]),
        ]
        if self.omitted:
            notes.append(
                note(
                    "interval_omitted",
                    v.NOTE_TEXTS["interval_omitted"].format(rows=", ".join(self.omitted)),
                )
            )
        lower, upper = self.interval
        return Summary.build(
            title=v.INTERVAL_TITLE.format(name=self.estimand),
            header=(
                (v.INTERVAL_HEADER[0], f"{self.estimate:.3f} ({lower:.3f} to {upper:.3f})"),
                (v.INTERVAL_HEADER[1], str(self.n_draws)),
            ),
            tables=(counts, table),
            reading=v.INTERVAL_GROUPS,
            notes=notes,
        )

    def __repr__(self) -> str:
        return short_repr("IntervalCheck", {"estimand": self.estimand, "n_draws": self.n_draws})

    def _repr_html_(self) -> str:
        return self.summary().as_html()


_ALTERNATIVE = (
    "Write a simulation of data like yours and run CoverageStudy "
    "(user guide, Inference, 'Run a coverage study of your own setup')."
)


def _gap(condition: str) -> Refusal:
    return Refusal(RefusalReason.IMPLEMENTATION_GAP, condition, _ALTERNATIVE, roadmap="X82")


def _invalid(condition: str) -> Refusal:
    return Refusal(RefusalReason.INVALID_DECLARATION, condition, _ALTERNATIVE)


def interval_check_call(result: Any, name: str) -> str:
    """Write the call for a particular estimate.

    Parameters
    ----------
    result : object
        Fitted result.
    name : str
        Name of the estimate.

    Returns
    -------
    str
        Call using the variable result.
    """
    argument = "" if len(result.estimates) == 1 else json.dumps(name, ensure_ascii=False)
    return f"result.check_interval({argument})"


def interval_check_refusal(result: Any, estimand: str | None = None) -> Refusal | None:
    """Explain whether this fit can supply the simulation, without drawing anything.

    Parameters
    ----------
    result : object
        Fitted result.
    estimand : str or None
        Name of the estimate when several are present.

    Returns
    -------
    Refusal or None
        First unmet condition, or None when the check can run.
    """
    from ..estimators.base import TMLEResult

    def other(kind: str) -> Refusal:
        return _gap(
            "The check covers means and comparisons of treatment groups at one visit. "
            f"This analysis involves {kind}."
        )

    if not isinstance(result, TMLEResult):
        kinds = {
            "LongitudinalResult": "several visits",
            "StructuralNestedMeanResult": "treatment effects across visits",
            "BlipProjectionResult": "how treatment effects vary across visits",
            "EffectCurveResult": "an effect curve",
            "DoseResponseResult": "a dose-response curve",
            "AdaptiveTMLEResult": "external data",
            "ContinuousSurvivalResult": "time to an event",
            "ContinuousLongitudinalResult": "time to an event across visits",
            "MediationResult": "mediation",
            "ExposureRankingResult": "a ranking of exposures",
        }
        return other(kinds.get(type(result).__name__, "a different kind of result"))
    data = result.data
    if data.family != "binomial":
        return _gap(
            "The check moves the risk of a few people to a limit computed from their data. "
            "For a cost or a score there is no such limit."
        )
    if data.has_strata or any(key.stratum is not None for key in result.parameter_keys.values()):
        return _gap("The check does not yet choose its group inside a stratum.")
    if data.cluster is not None:
        return _gap(
            "The check draws independent rows. Rows in a cluster depend on each other, "
            "and the fit has no model of that dependence."
        )
    if (
        data.weights_name is not None
        or data.is_weighted
        or data.replicates is not None
        or data.two_phase is not None
        or data.case_control is not None
    ):
        return _gap("The check has no model of how the weights or the sample arise.")
    if data.has_missing_outcome or data.has_missing_treatment or data.has_intermediate:
        return _gap("The check does not yet draw which values are missing or the intermediate.")
    method = result.fitted_method
    if method not in ("tmle", "drtmle", "collaborative_tmle", "adaptive_iptw"):
        methods = {"riesz_tmle": "a Riesz fit", "ep": "an efficient plug-in fit"}
        return other(methods.get(method, "a different estimation method"))
    if result.config.parameter_axis != "arm" or not data.has_arms:
        axes = {
            "arm": "a continuous dose",
            "regime": "a treatment rule",
            "learned_rule": "a learned treatment rule",
            "policy": "a treatment policy",
            "rr_tilt": "a change in the probability of treatment",
            "ipsi": "a change in the odds of treatment",
            "msm": "a working model",
            "effect_modification": "how treatment effects vary across people",
        }
        return other(axes.get(result.config.parameter_axis, "a different treatment design"))
    names = list(result.estimates)
    if estimand is None and len(names) == 1:
        estimand = names[0]
    if estimand not in names:
        return _invalid(
            f"Choose one estimate from {names}. Use {interval_check_call(result, names[0])}."
        )
    missing = _invalid("The result does not hold the settings needed to refit.")
    assert estimand is not None
    target = _target(result, estimand)
    if target is None:
        key = result.parameter_keys.get(estimand)
        targets = {
            "ey_obs": "the observed mean",
            "par": "the population attributable risk",
            "paf": "the population attributable fraction",
        }
        return other(targets.get(key.estimand if key else estimand, "a different target"))
    if data.n_arms > 2 and not np.allclose(
        result.nuisance.propensity.values.sum(axis=1), 1.0, rtol=0, atol=1e-8
    ):
        return _gap(
            "The fitted chances of the treatments do not add to one, "
            "so no treatment can be drawn from them."
        )
    if method == "collaborative_tmle":
        return _gap(
            "The treatment model is chosen for the estimate "
            "and does not describe how treatment was given."
        )
    if method == "adaptive_iptw":
        return _gap("The fit has no outcome model to simulate from.")
    if target.ratio or target.population_code() is not None:
        g, m = _predictions(result)
        weights = _weights(target, g)
        if not weights.sum():
            return _invalid(
                "The treatment model gives everyone a chance of 0 of being in the group "
                "this estimate is about, so the simulated data have no such group."
            )
        if _truth(target, m, weights) is None:
            return _invalid(
                "The outcome model gives everyone in one treatment group a risk of 0 "
                "(or 1 for odds), so the simulated data have no ratio to compare with."
            )
    estimate = result.estimates[estimand]
    if not estimate.supplies_inference:
        return _invalid(f"There is no interval to check. {plain_status_reason(estimate)}")
    if any(
        getattr(result.estimator, key, None) is not None
        for key in ("split_plan", "_frozen_folds", "_frozen_seeds")
    ):
        return _invalid(
            "The folds are fixed to the rows of the data, and the check draws new rows. "
            "Refit without them."
        )
    if result.estimator is None:
        return missing
    configuration = result.estimator._refit_configuration_refusal(data)
    return replace(configuration, alternative=_ALTERNATIVE) if configuration else None


def _one(estimator: Any, data: Any, name: str, g: np.ndarray, world: _Population, seed: int) -> str:
    sample_seed, fit_seed = np.random.SeedSequence(seed).spawn(2)
    try:
        sample = _draw(data, g, world.risks, np.random.default_rng(sample_seed))
        with muted():
            estimate = estimator.refit(sample, random_state=int(fit_seed.generate_state(1)[0]))[
                name
            ]
    except Exception as error:
        if not recordable(error):
            raise
        return "failed"
    if not estimate.supplies_inference:
        return "withheld"
    low, high = estimate.ci
    if high < world.truth:
        return "too_low"
    if low > world.truth:
        return "too_high"
    return "covered"


def check_interval(
    result: Any,
    estimand: str | None = None,
    *,
    n_draws: int = 400,
    n_jobs: int = 1,
    random_state: int | None = None,
) -> IntervalCheck:
    """Refit the analysis on independent samples from each population.

    Parameters
    ----------
    result : object
        Fitted result.
    estimand : str or None
        Estimate name when several are present.
    n_draws : int
        Samples per population.
    n_jobs : int
        Number of parallel refits.
    random_state : int or None
        Seed for the simulation.

    Returns
    -------
    IntervalCheck
        Coverage and draw counts for each scenario.

    Raises
    ------
    CapabilityError
        If the result cannot supply the simulation.
    """
    from .refute import _bandless

    refusal = interval_check_refusal(result, estimand)
    if refusal:
        raise CapabilityError.from_refusal(refusal)
    if isinstance(n_draws, bool) or not isinstance(n_draws, Integral) or n_draws < 1:
        raise ValueError("n_draws must be a positive integer")
    jobs = effective_n_jobs(n_jobs)
    name = next(iter(result.estimates)) if estimand is None else estimand
    estimate = result.estimates[name]
    target = _target(result, name)
    assert target is not None
    g, m = _predictions(result)
    groups, worlds, omitted = _populations(result.data, target, g, m)
    seed = resolve_assessment_seed(result, random_state)
    seeds = sample_seed_streams({seed: n_draws})[seed]
    engine = deepcopy(_bandless(result))
    engine.n_bootstrap = 0
    engine.simultaneous = False
    rows = []
    for world in worlds:
        tasks = [(engine, result.data, name, g, world, s) for s in seeds]
        outcomes = []
        if not rows:
            start = perf_counter()
            outcomes.append(_one(*tasks.pop(0)))
            seconds = (perf_counter() - start) * len(worlds) * n_draws / jobs
            if seconds > 600:
                warn(
                    f"This interval check may take {seconds / 60:.0f} minutes. "
                    "Consider increasing n_jobs= or reducing n_draws=.",
                    CostWarning,
                    stacklevel=_user_stacklevel(),
                )
        outcomes.extend(map_parallel(_one, tasks, n_jobs=n_jobs))
        failed, withheld = outcomes.count("failed"), outcomes.count("withheld")
        rows.append(
            IntervalCheckRow(
                world.name,
                world.group_risks,
                world.truth,
                n_draws,
                failed,
                withheld,
                n_draws - failed - withheld,
                outcomes.count("covered"),
                outcomes.count("too_low"),
                outcomes.count("too_high"),
            )
        )
    return IntervalCheck(
        name,
        estimate.psi,
        estimate.ci,
        groups,
        tuple(rows),
        seed,
        n_draws,
        1 - estimate.alpha,
        omitted,
        result.data.treatment_name,
        result.data.backend,
    )
