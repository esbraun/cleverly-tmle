"""The width of each in-sample regression of a longitudinal fit, and the labels it moves.

A spy learner records every design, target and weight that the fit hands it, and each recorded
regression is compared with the ratio the fit reported. The labels are then read from whole fits
whose width is a round number.
"""

from __future__ import annotations

import ast
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

import cleverly
from cleverly import _support, _support_rows
from cleverly._design_width import (
    StudiedDesign,
    event_units,
    states_unread_width,
    states_wide_design,
)
from cleverly.estimators import _arm_leverage
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    DynamicRegimen,
    LongitudinalData,
    LongitudinalResult,
    ParametricGFormula,
    Regimen,
    SequentialGComputation,
    SequentialIPW,
)
from cleverly.longitudinal import _node_widths as widths_module
from cleverly.longitudinal import estimator as estimator_module
from cleverly.longitudinal._node_widths import NodeRatio, NodeWidths, WidthLog
from cleverly.longitudinal.estimator import _refit_bound
from cleverly.msm import MSM

# ---------------------------------------------------------------------------------- the loss


def linear_maps(
    x: np.ndarray, masks: Sequence[np.ndarray], shares: Sequence[float], *, sdr: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The influence curve and the estimate as linear maps of the errors of the last node.

    ``Y = Q(W) + e``. Every regression is least squares on the followers of its node, and the
    share that follows is known, so both are exact.
    """
    n = len(x)
    design = np.column_stack([np.ones(n), x])
    before = [np.ones(n, bool), *masks[:-1]]
    target = np.eye(n) * masks[-1]
    curve = np.zeros((n, n))
    for node in range(len(masks) - 1, -1, -1):
        mask = masks[node]
        hat = np.zeros((n, n))
        hat[:, mask] = design @ np.linalg.pinv(design[mask])
        fitted = hat @ target * before[node][:, None]
        if sdr:
            step = mask[:, None] / (mask.sum() / before[node].sum())
            target = fitted + step * (target - fitted)
        else:
            curve += mask[:, None] / shares[node] * (target - fitted)
            target = fitted
    full = target if sdr else curve + target
    return full - full.mean(axis=0), full.mean(axis=0)


def nested(rng: np.random.Generator, n: int, follow: Sequence[float]) -> list[np.ndarray]:
    masks, mask = [], np.ones(n, bool)
    for share in follow:
        rows = np.flatnonzero(mask)
        mask = np.zeros(n, bool)
        mask[rng.permutation(rows)[: round(share * len(rows))]] = True
        masks.append(mask)
    return masks


class TestTheLoss:
    """The standard error is short by about ``(1 - F) d / m`` of the last regression read."""

    @pytest.mark.parametrize("sdr", [False, True], ids=["ltmle", "sdr"])
    @pytest.mark.parametrize(
        ("follow", "columns"),
        [((0.5, 0.5), 6), ((0.5, 0.5), 60), ((0.7, 0.7, 0.7), 40)],
    )
    def test_the_formula_matches_the_exact_maps(
        self, follow: tuple[float, ...], columns: int, sdr: bool
    ) -> None:
        rng = np.random.default_rng(5)
        n, squares, variances = 1_200, [], []
        for _ in range(3):
            x = rng.normal(size=(n, columns))
            masks = nested(rng, n, follow)
            shares = [mask.mean() for mask in masks]
            curve, estimate = linear_maps(x, masks, shares, sdr=sdr)
            squares.append(np.sum(curve**2) / n**2)
            variances.append(np.sum(estimate**2))
        last, share = masks[-1].sum(), shares[-1]
        ratio = columns / last
        exact = np.sqrt(np.mean(squares) / np.mean(variances))
        formula = np.sqrt(
            (1.0 - ratio + share * ratio) / (1.0 + (1.0 - share) * ratio / (1.0 - ratio))
        )
        # The formula leaves out terms of the ratio's square.
        assert exact == pytest.approx(formula, abs=max(0.005, ratio**2 / 2.0))
        # The rows of the sample would hide the loss of a wide design.
        if columns == 60:
            assert abs(exact - (1.0 - (1.0 - share) * columns / n)) > 0.05

    def test_the_library_reports_the_error_of_the_maps(self) -> None:
        """The curve of the maps is that of a fit, so the loss is the library's own."""
        n = 600
        frame, roles = panel(n, visits=2, baseline=20, varying=0, kind="gaussian")
        fit = fitted(
            frame,
            roles,
            static(2),
            outcome_learner=LinearRegression(),
            pseudo_learner=LinearRegression(),
        )
        first, second = (frame[name].to_numpy() == 1.0 for name in ("a1", "a2"))
        masks = [first, first & second]
        shares = [first.mean(), first.mean() * second.mean()]
        x, y = frame[roles["baseline"]].to_numpy(), frame["y"].to_numpy()
        curve, estimate = linear_maps(x, masks, shares, sdr=False)
        shown = fit.result.estimates["ey_regimen[always]"]
        assert shown.psi == pytest.approx(estimate @ y)
        assert shown.std_error == pytest.approx(np.std(curve @ y, ddof=1) / math.sqrt(n))

    def test_true_errors_would_hide_the_loss(self) -> None:
        """The control: with known regressions the curve keeps its size at any width."""
        rng = np.random.default_rng(6)
        n = 1_200
        x = rng.normal(size=(n, 60))
        masks = nested(rng, n, (0.5, 0.5))
        shares = [mask.mean() for mask in masks]
        curve, estimate = linear_maps(x, masks, shares, sdr=False)
        trained = np.sqrt(np.sum(curve**2) / n**2 / np.sum(estimate**2))
        true = np.sqrt(masks[-1].sum() / shares[-1] ** 2 / n**2 / np.sum(estimate**2))
        assert trained < 0.85
        assert true - trained > 0.05

    def test_a_growing_design_loses_no_more_than_its_last_ratio(self) -> None:
        """The losses of the nodes add to at most the widest ratio."""
        rng = np.random.default_rng(7)
        n = 1_200
        x = rng.normal(size=(n, 60))
        masks = nested(rng, n, (0.7, 0.7))
        design = np.column_stack([np.ones(n), x])
        before, target, curve = np.ones(n, bool), np.eye(n) * masks[1], np.zeros((n, n))
        for node, columns, prior in ((1, 60, masks[0]), (0, 20, before)):
            mask, used = masks[node], design[:, : columns + 1]
            hat = np.zeros((n, n))
            hat[:, mask] = used @ np.linalg.pinv(used[mask])
            fitted = hat @ target * prior[:, None]
            curve += mask[:, None] / mask.mean() * (target - fitted)
            target = fitted
        full = curve + target
        centred, estimate = full - full.mean(axis=0), full.mean(axis=0)
        ratio = np.sqrt(np.sum(centred**2) / n**2 / np.sum(estimate**2))
        assert 1.0 - 60 / masks[1].sum() - 0.01 <= ratio < 1.0

    @pytest.mark.parametrize(
        ("intercept", "spread"),
        [(0.0, 1.0), (-3.5, 1.5), (-5.0, 2.5)],
        ids=["even", "rare", "uneven"],
    )
    def test_the_logistic_share_follows_the_leverages(
        self, intercept: float, spread: float
    ) -> None:
        """The share of the residual variance that a logistic fit absorbs is ``Σ w v h / Σ w v``.

        A least-squares count of rows misses it when the risk is uneven.
        """
        rng = np.random.default_rng(8)
        n, columns = 3_000, 30
        x = rng.normal(size=(n, columns))
        risk = expit(intercept + spread * x.sum(axis=1) / np.sqrt(columns))
        v = risk * (1.0 - risk)
        design = np.column_stack([np.ones(n), x])
        information = np.linalg.inv((design * v[:, None]).T @ design)
        leverage = v * np.einsum("ij,jk,ik->i", design, information, design)
        # (I - H) e, whose variance in the metric of the fit is v (1 - h).
        maker = np.eye(n) - (v[:, None] * design) @ information @ design.T
        kept = np.sum((maker**2) @ v) / v.sum()
        absorbed = 1.0 - kept
        assert absorbed == pytest.approx(np.sum(v * leverage) / v.sum(), abs=0.01)
        if spread == 2.5:
            assert absorbed > 1.5 * (columns + 1) / n
        # The rows that hold the variance are never fewer than four times the expected events
        # (or non-events), because no variance is above a quarter.
        assert v.sum() ** 2 / np.sum(v**2) >= 4.0 * v.sum()
        assert v.sum() <= min(risk.sum(), n - risk.sum())


# ----------------------------------------------------------------------------------- panels


class _Spy:
    """Least squares that keeps what it was handed, which is all that a count reads."""

    cleverly_learner_family = "donsker"
    calls: ClassVar[list[tuple[int, np.ndarray, np.ndarray]]] = []
    #: The design of each call of :attr:`calls`.
    designs: ClassVar[list[np.ndarray]] = []

    def cleverly_design_columns(self, columns: int) -> int:
        return columns

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        x, target = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        weights = np.ones(len(x)) if sample_weight is None else np.asarray(sample_weight)
        _Spy.calls.append((x.shape[1], target, np.asarray(weights, dtype=float)))
        _Spy.designs.append(x)
        root = np.sqrt(weights)[:, None]
        design = np.column_stack([np.ones(len(x)), x])
        self.beta_ = np.linalg.lstsq(design * root, target * root[:, 0], rcond=None)[0]
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        value = np.column_stack([np.ones(len(x)), x]) @ self.beta_
        return np.clip(value, 0.001, 0.999)

    def predict_proba(self, X: Any) -> np.ndarray:
        one = self.predict(X)
        return np.column_stack([1.0 - one, one])


class Spy(_Spy, ClassifierMixin, BaseEstimator):
    """The learner of an observed outcome."""


class PseudoSpy(_Spy, RegressorMixin, BaseEstimator):
    """The learner of a carried prediction."""


def panel(
    n: int,
    *,
    visits: int = 3,
    baseline: int = 2,
    varying: int = 1,
    kind: str = "end",
    risk: float = 0.2,
    risks: tuple[float, float] = (0.05, 0.2),
    held: bool = False,
    censored: bool = False,
    weights: str | None = None,
    arms: int = 2,
    dose: bool = False,
    clusters: str | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A randomized panel and the roles that ``fit`` takes.

    ``kind`` is ``"end"``, ``"gaussian"``, ``"survival"`` or ``"competing"``.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, baseline)), columns=[f"w{i}" for i in range(baseline)])
    roles: dict[str, Any] = {"baseline": list(frame), "time_varying": [], "treatment": []}
    here = np.ones(n, bool)
    groups = np.arange(n)
    if clusters == "whole":
        groups = np.arange(n) // 5
    elif clusters in ("within", "closing"):
        groups = np.arange(n) // 40
    if clusters is not None:
        frame["site"] = groups
        roles["id"] = "site"
    outcomes: dict[str, list[str]] = {}
    for t in range(1, visits + 1):
        names = [f"l{t}_{i}" for i in range(varying if t > 1 else 0)]
        for name in names:
            frame[name] = np.where(here, rng.normal(size=n), np.nan)
        roles["time_varying"].append(names)
        if t == 1 or not held:
            if dose:
                drawn = rng.normal(size=n)
            elif clusters == "whole":
                drawn = rng.integers(0, arms, groups.max() + 1)[groups].astype(float)
            else:
                drawn = rng.integers(0, arms, n).astype(float)
            frame[f"a{t}"] = np.where(here, drawn, np.nan)
            roles["treatment"].append(f"a{t}")
        if censored or clusters == "closing":
            stays = rng.random(n) < 0.95 if censored else np.ones(n, bool)
            if clusters == "closing" and t == visits:
                stays = groups % 2 == 0
            frame[f"c{t}"] = np.where(here, stays.astype(float), np.nan)
            roles.setdefault("censoring", []).append(f"c{t}")
            here &= stays
        if kind in ("survival", "competing"):
            events = {"y": rng.random(n) < risk}
            if kind == "competing":
                draw = rng.random(n)
                events = {
                    "rare": draw < risks[0],
                    "common": (draw >= risks[0]) & (draw < sum(risks)),
                }
            any_event = np.zeros(n, bool)
            for cause, event in events.items():
                frame[f"{cause}{t}"] = np.where(here, event.astype(float), np.nan)
                outcomes.setdefault(cause, []).append(f"{cause}{t}")
                any_event |= event
            here &= ~any_event
    if kind in ("survival", "competing"):
        roles["outcome"] = outcomes["y"] if kind == "survival" else outcomes
    else:
        value = rng.normal(size=n) if kind == "gaussian" else (rng.random(n) < risk).astype(float)
        frame["y"] = np.where(here, value, np.nan)
        roles["outcome"] = "y"
    if held:
        roles["treatment"] = "a1"
    if weights is not None:
        frame["weight"] = rng.gamma(2.0, size=n) if weights == "gamma" else 1.0
        roles["weights"] = "weight"
    if dose:
        roles["continuous_treatment"] = roles["treatment"]
    return frame, roles


def static(visits: int = 3, *, held: bool = False) -> dict[str, Any]:
    if held:
        return {"always": 1, "never": 0}
    return {"always": (1,) * visits, "never": (0,) * visits}


@dataclass
class Fitted:
    """A fit, the widths it reported and the regressions its outcome learner saw."""

    result: LongitudinalResult
    log: WidthLog
    calls: list[tuple[int, np.ndarray, np.ndarray]]
    designs: list[np.ndarray] = field(default_factory=list)

    @property
    def ratios(self) -> tuple[NodeRatio, ...]:
        return self.log.widths.ratios


def fitted(
    frame: Any,
    roles: dict[str, Any],
    regimens: Any,
    *,
    estimator: Callable[..., Any] = LTMLE,
    reference: Any = "never",
    markov: int | None = None,
    **settings: Any,
) -> Fitted:
    """An in-sample fit with constant mechanisms."""
    logs: list[WidthLog] = []

    class Kept(WidthLog):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            logs.append(self)

    options: dict[str, Any] = {
        "outcome_learner": Spy(),
        "pseudo_learner": PseudoSpy(),
        "n_folds": 1,
        "simultaneous": False,
        "random_state": 0,
    }
    if estimator is not SequentialGComputation:
        options["treatment_learner"] = DummyClassifier(strategy="prior")
        if "censoring" in roles:
            options["censoring_learner"] = DummyClassifier(strategy="prior")
    options.update(settings)
    _Spy.calls, _Spy.designs = [], []
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patch.setattr(estimator_module, "WidthLog", Kept)
        data: Any = frame
        if markov is not None:
            data, roles = LongitudinalData.from_frame(frame, **roles).with_markov_order(markov), {}
        result = estimator(regimens, reference=reference, **options).fit(data, **roles)
    return Fitted(result, logs[0], list(_Spy.calls), list(_Spy.designs))


def kish(weights: np.ndarray) -> float:
    return float(weights.sum() ** 2 / np.sum(weights**2))


def seen(fit: Fitted, *, events: bool = True) -> set[tuple[int, float, float | None]]:
    """Each regression as the learner saw it: its columns, effective rows and rarer class."""
    out = set()
    for columns, target, weights in fit.calls:
        rarest = None
        if events:
            rarest = min(event_units(weights * part, weights) for part in (target, 1.0 - target))
        out.add((columns, round(kish(weights), 6), rarest and round(4.0 * rarest, 6)))
    return out


def by_person(fit: Fitted, call: int, people: int) -> tuple[int, float, float]:
    """A stacked regression as the learner saw it, with one count a person.

    A person's rows share the covariates in the first ``people`` columns, which are continuous.
    The columns are the rank beside the intercept, so a repeated intercept adds none.
    """
    _, target, weights = fit.calls[call]
    design = fit.designs[call][weights > 0.0]
    target, weights = target[weights > 0.0], weights[weights > 0.0]
    _, person = np.unique(design[:, :people], axis=0, return_inverse=True)
    person = person.reshape(-1)
    heaviest = np.zeros(person.max() + 1)
    np.maximum.at(heaviest, person, weights)
    counts = []
    for part in (target, 1.0 - target):
        mass = np.bincount(person, weights=weights * part)
        counts.append(mass.sum() ** 2 / np.sum(mass * np.maximum(heaviest, mass)))
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(design)), design])) - 1
    return int(rank), kish(np.bincount(person, weights=weights)), 4.0 * min(counts)


def reported(fit: Fitted) -> set[tuple[int, float, float | None]]:
    """Each regression as the fit reported it."""
    grouped: dict[Any, dict[str, NodeRatio]] = {}
    for item in fit.ratios:
        key = (item.role, item.plan, item.cause, item.horizon, item.visit)
        grouped.setdefault(key, {})[item.ratio.unit] = item
    out = set()
    for units in grouped.values():
        rows = next(
            item for unit, item in units.items() if unit.endswith("_rows") or unit == "persons"
        )
        rare = units.get("events")
        out.add(
            (
                rows.ratio.columns,
                round(rows.ratio.units, 6),
                None if rare is None else round(rare.ratio.units, 6),
            )
        )
    return out


RULE = DynamicRegimen("rule", (0, lambda h: h["l2_0"] > 0, 1), rule_kind="known")
MIX = cleverly.interventions.Stochastic(
    lambda h: np.tile([0.4, 0.6], (len(h), 1)), "mix", density_kind="known"
)
#: Each panel, its plans and the settings of the fit.
READINGS: dict[str, tuple[dict[str, Any], Any, dict[str, Any]]] = {
    "static": ({}, static(), {}),
    "rule": ({}, [RULE, Regimen("never", (0, 0, 0))], {}),
    "policy_beside_static": (
        {},
        [DynamicRegimen("mix", (MIX, 1, MIX)), Regimen("never", (0, 0, 0))],
        {},
    ),
    "censored": ({"censored": True}, static(), {}),
    "weighted": ({"weights": "gamma"}, static(), {}),
    "survival": ({"kind": "survival"}, static(), {}),
    "competing": ({"kind": "competing"}, static(), {}),
    "held": ({"kind": "survival", "held": True, "varying": 0}, static(held=True), {}),
    "markov": ({"kind": "survival"}, static(), {"markov": 1}),
    "markov_rule": ({}, [RULE, Regimen("never", (0, 0, 0))], {"markov": 1}),
    "gcomp": ({}, static(), {"estimator": SequentialGComputation}),
}


class TestTheReading:
    """The rows, the columns and the events are those of the learner's own inputs."""

    @pytest.mark.parametrize("name", READINGS)
    def test_iterated_means_match_the_learners_inputs(self, name: str) -> None:
        options, plans, settings = READINGS[name]
        frame, roles = panel(600, **options)
        fit = fitted(frame, roles, plans, **settings)
        assert fit.log.widths.unread is None
        assert reported(fit) == seen(fit)
        assert not any(item.lower_bound for item in fit.ratios)

    @pytest.mark.parametrize("name", ["survival", "competing", "held", "markov", "weighted_hazard"])
    def test_hazards_match_the_learners_inputs(self, name: str) -> None:
        """Each hazard reads the rows at risk, with its continuations on a time-varying panel."""
        options, plans, settings = READINGS.get(
            name, ({"kind": "survival", "weights": "gamma"}, static(), {})
        )
        frame, roles = panel(900, **options)
        targeting = "iterative" if name == "held" else "one_step"
        fit = fitted(
            frame,
            roles,
            plans,
            survival_model="hazard",
            targeting=targeting,
            pseudo_learner=None if name == "held" else PseudoSpy(),
            **settings,
        )
        hazards = replace_ratios(fit, lambda item: item.role == "hazard")
        assert hazards <= seen(fit)
        assert len(hazards) == 3 * (2 if name == "competing" else 1)
        assert not any(item.lower_bound for item in fit.ratios)
        later = [item for item in fit.ratios if item.role == "continuation"]
        assert bool(later) == (name != "held")
        if later:
            assert {item.visit for item in later} == {1, 2}

    def test_a_pooled_hazard_counts_people(self) -> None:
        """The spy is handed one row a visit. The people at risk are the units."""
        frame, roles = panel(900, kind="survival", held=True, varying=0, weights="gamma")
        fit = fitted(
            frame,
            roles,
            static(held=True),
            survival_model="hazard",
            hazard_pooling="pooled",
            pseudo_learner=None,
        )
        (people,) = [item for item in fit.ratios if item.ratio.unit == "persons"]
        (columns, _, stacked), *_ = fit.calls
        assert people.ratio.columns == columns
        assert people.visit is None
        risk = np.column_stack([fit.log.data.event_free_through(t) for t in range(3)])
        mass = np.asarray(frame["weight"]) / frame["weight"].mean() * risk.sum(axis=1)
        assert people.ratio.units == pytest.approx(kish(mass))
        assert kish(stacked) > 1.5 * people.ratio.units

    @pytest.mark.parametrize("risk", [0.2, 0.6], ids=["events", "non_events"])
    def test_a_pooled_hazard_counts_each_class_once_a_person(self, risk: float) -> None:
        """A person at risk at three visits has up to three non-events, and they count once."""
        frame, roles = panel(900, kind="survival", held=True, varying=0, weights="gamma", risk=risk)
        fit = fitted(
            frame,
            roles,
            static(held=True),
            survival_model="hazard",
            hazard_pooling="pooled",
            pseudo_learner=None,
        )
        found = {item.ratio.unit: item.ratio for item in fit.ratios}
        shown = (found["persons"].columns, found["persons"].units, found["events"].units)
        assert shown == pytest.approx(by_person(fit, 0, 2))

    def test_a_continuation_matches_the_learners_inputs(self) -> None:
        """One person counts once, by the risk left at each later visit, in every unit."""
        frame, roles = panel(900, visits=4, kind="survival", weights="gamma", risk=0.3)
        fit = fitted(
            frame,
            roles,
            static(4),
            survival_model="hazard",
            targeting="one_step",
        )
        found: dict[Any, dict[str, Any]] = {}
        for item in fit.ratios:
            if item.role == "continuation":
                units = found.setdefault((item.plan, item.visit), {})
                units[item.ratio.unit] = item.ratio
        assert set(found) == {(plan, visit) for plan in static(4) for visit in (1, 2, 3)}
        calls = {tuple(np.round(by_person(fit, index, 2), 6)) for index in range(len(fit.calls))}
        for units in found.values():
            people = units["persons" if "persons" in units else "plan_rows"]
            assert (
                tuple(np.round((people.columns, people.units, units["events"].units), 6)) in calls
            )

    def test_a_transformed_target_has_no_events(self) -> None:
        """Before its last node the doubly robust recursion regresses a transformed outcome."""
        frame, roles = panel(600)
        fit = fitted(frame, roles, static(), estimator=SDR)
        with_events = {item.visit for item in fit.ratios if item.ratio.unit == "events"}
        assert with_events == {3}
        assert {item.visit for item in fit.ratios} == {1, 2, 3}

    def test_a_continuous_outcome_has_no_events(self) -> None:
        frame, roles = panel(600, kind="gaussian")
        fit = fitted(frame, roles, static(), outcome_learner=PseudoSpy())
        assert {item.ratio.unit for item in fit.ratios} == {"plan_rows"}
        assert {(c, u) for c, u, _ in reported(fit)} == {
            (c, u) for c, u, _ in seen(fit, events=False)
        }

    def test_a_mostly_events_outcome_counts_the_non_events(self) -> None:
        frame, roles = panel(600, risk=0.95)
        fit = fitted(frame, roles, static())
        assert reported(fit) == seen(fit)
        last = [i for i in fit.ratios if i.ratio.unit == "events" and i.visit == 3]
        assert all(item.ratio.units < 4 * 0.15 * 600 / 8 * 2 for item in last)

    def test_a_shifted_dose_reads_every_row_that_stayed(self) -> None:
        frame, roles = panel(500, visits=2, dose=True)
        shift, more = (cleverly.interventions.Shift(size, cap=5.0) for size in (0.2, 0.4))
        fit = fitted(
            frame,
            roles,
            [DynamicRegimen("up", (shift, shift)), DynamicRegimen("more", (more, more))],
            reference="up",
            treatment_learner=LinearRegression(),
        )
        assert reported(fit) == seen(fit)
        assert {i.ratio.units for i in fit.ratios if i.ratio.unit == "plan_rows"} == {500.0}


def replace_ratios(
    fit: Fitted, keep: Callable[[NodeRatio], bool]
) -> set[tuple[int, float, float | None]]:
    """:func:`reported` of some of the ratios."""
    log = _Ratios(NodeWidths(tuple(item for item in fit.ratios if keep(item))))
    return reported(Fitted(fit.result, log, fit.calls))  # type: ignore[arg-type]


@dataclass
class _Ratios:
    widths: NodeWidths


# ----------------------------------------------------------------------------------- labels

LIMIT = _support_rows.DESIGN_WIDTH_LIMIT
STATIC_LEARNERS: dict[str, Any] = {
    "outcome_learner": LogisticRegression(),
    "pseudo_learner": LinearRegression(),
    "treatment_learner": LogisticRegression(),
    "censoring_learner": DummyClassifier(strategy="prior"),
}


def counted(columns: int, visits: int, arm: int, *, held: bool = False) -> tuple[Any, Any]:
    """A survival panel whose every count is exact: ``arm`` people follow each of two plans.

    One in ``visits + 1`` of them has the event at each visit, so ``arm`` times
    ``(visits + 2 - t) / (visits + 1)`` are at risk at visit ``t``. Nobody is censored.
    """
    n = 2 * arm
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(n, columns)), columns=[f"w{i}" for i in range(columns)])
    roles: dict[str, Any] = {
        "baseline": list(frame),
        "outcome": [f"y{t}" for t in range(1, visits + 1)],
        "censoring": [f"c{t}" for t in range(1, visits + 1)],
        "treatment": "a1" if held else [f"a{t}" for t in range(1, visits + 1)],
        "family": "binomial",
    }
    leaves = (rng.permutation(arm) % (visits + 1))[np.arange(n) // 2]
    for t in range(1, visits + 1):
        here = leaves >= t - 1
        frame[f"a{t}"] = np.where(here, np.arange(n) % 2, np.nan)
        frame[f"c{t}"] = np.where(here, 1.0, np.nan)
        frame[f"y{t}"] = np.where(here, (leaves == t - 1).astype(float), np.nan)
    return frame, roles


def two_visits(columns: int, **settings: Any) -> LongitudinalResult:
    """1,500 followers of each plan at visit 1 and 1,000 at visit 2, on row ``G11``."""
    frame, roles = counted(columns, 2, 1_500)
    options = {"simultaneous": True, **STATIC_LEARNERS, **settings}
    return fitted(frame, roles, static(2), **options).result


def five_visits(columns: int, **settings: Any) -> LongitudinalResult:
    """3,000 followers falling by 500 a visit to 1,000, on row ``G14.survival``."""
    frame, roles = counted(columns, 5, 3_000, held=True)
    options = {"simultaneous": True, **STATIC_LEARNERS, **settings}
    return fitted(frame, roles, static(held=True), **options).result


def few_events(events: int, **settings: Any) -> LongitudinalResult:
    """1,500 followers of each of two plans, of whom ``events`` on "always" have the outcome."""
    n = 6_000
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(n, 4)), columns=[f"w{i}" for i in range(4)])
    order = rng.permutation(n)
    frame["a1"], frame["a2"] = (order % 2).astype(float), (order // 2 % 2).astype(float)
    # Every plan of two visits holds one person in four, and place counts within a plan.
    place = order // 4
    frame["y"] = (place < np.where(order % 4 == 3, events, 300)).astype(float)
    roles = {"baseline": list(frame)[:4], "treatment": ["a1", "a2"], "outcome": "y"}
    options = {**STATIC_LEARNERS, "outcome_learner": LogisticRegression(), **settings}
    options.pop("censoring_learner")
    return fitted(frame, roles | {"time_varying": [[], []]}, static(2), **options).result


@pytest.fixture(scope="module")
def narrow() -> LongitudinalResult:
    return two_visits(20)


@pytest.fixture(scope="module")
def wide() -> LongitudinalResult:
    return two_visits(21)


@pytest.fixture(scope="module")
def curve() -> LongitudinalResult:
    """Past the limit at visits 4 and 5: 31 columns on 1,500 and 1,000 followers."""
    return five_visits(31)


def labels(result: LongitudinalResult) -> dict[str, str]:
    return {name: item.support.label for name, item in result.estimates.items()}


def past_names(result: LongitudinalResult) -> set[str]:
    return {
        name for name, item in result.estimates.items() if states_wide_design(item.support.reason)
    }


class TestTheLabel:
    def test_the_edge_decides_the_label(
        self, narrow: LongitudinalResult, wide: LongitudinalResult
    ) -> None:
        """Twenty columns on the 1,000 followers of visit 2 are inside, and 21 are not."""
        assert set(labels(narrow).values()) == {"supported"}
        assert past_names(narrow) == set()
        assert past_names(wide) == {name for name in wide.estimates if name.endswith("t=2]")}
        for name, label in labels(wide).items():
            assert (label == "experimental") == (name in past_names(wide))
        assert narrow.simultaneous.support.label == "supported"
        assert wide.simultaneous.support.label == "experimental"

    def test_the_edge_of_the_events_decides_the_label(self) -> None:
        """Four columns need 50 events among the followers of each plan."""
        shown = {events: past_names(few_events(events)) for events in (50, 49)}
        assert shown[50] == set()
        assert shown[49] == {"ate_regimen[always vs never]", "ey_regimen[always]"}

    def test_no_node_bound_moves_the_label(self) -> None:
        """The events are read before any bound, so a declared bound changes no count."""
        frame, roles = counted(21, 2, 1_500)
        found, events = [], []
        for upper in (None, 1.0, 0.6):
            settings = {} if upper is None else {"node_bounds": {1: (0.0, upper), 2: (0.0, upper)}}
            fit = fitted(frame, roles, static(2), **STATIC_LEARNERS, **settings)
            # A bound moves the predictions that an earlier visit regresses, by next to nothing.
            last = replace_ratios(fit, lambda item: item.visit == item.horizon)
            found.append((past_names(fit.result), last))
            earlier = [i for i in fit.ratios if i.ratio.unit == "events" and i.visit != i.horizon]
            events.append([item.ratio.units for item in earlier])
        assert found[0][0]
        assert found[0] == found[1] == found[2]
        # The bound (0, .6) rescales the target of visit 1, and would divide its count by three.
        assert events[0]
        assert events[1] == pytest.approx(events[0], rel=0.01)
        assert events[2] == pytest.approx(events[0], rel=0.01)

    def test_no_outcome_bound_moves_the_label(self) -> None:
        frame, roles = panel(600, visits=2, baseline=12, varying=0, kind="gaussian")
        found = []
        for bounds in (None, (-6.0, 6.0), (-9.0, 9.0)):
            fit = fitted(frame, roles, static(2), outcome_learner=PseudoSpy(), q_bounds=bounds)
            found.append((past_names(fit.result), reported(fit)))
        assert found[0][0]
        assert found[0] == found[1] == found[2]

    def test_the_sentence_names_the_regression(self, wide: LongitudinalResult) -> None:
        reason = wide.estimates["ate_regimen[always vs never @ t=2]"].support.reason
        assert (
            'At visit 2 the outcome model of plan "always" fits 21 columns to 1,000 effective rows'
            in reason
        )
        assert "reads 1 other regression past the limit too" in reason
        assert "Cross-fit (n_folds of two or more" in reason

    def test_a_restricted_mean_reads_the_risks_it_sums(self, curve: LongitudinalResult) -> None:
        """At visit 5 it sums the risks of visits 1 to 4, and at visit 4 those of 1 to 3."""
        assert past_names(curve) == {
            name for name in curve.estimates if name.endswith(("t=4]", "t=5]"))
        }
        at_five = curve.rmst("always", 5, versus="never").support
        assert states_wide_design(at_five.reason)
        assert at_five.reason.count("At visit 4") == 1
        assert not states_wide_design(curve.rmst("always", 4, versus="never").support.reason)
        band = curve.simultaneous.support.reason
        assert band.count("At visit") == 1
        assert "31 columns to 1,000" in band

    def test_a_contrast_reads_its_members(self, wide: LongitudinalResult) -> None:
        def between(names: Sequence[str]) -> str:
            return wide.contrast(lambda value: value[0] - value[1], list(names)).support.reason

        assert states_wide_design(
            between(["risk_regimen[always @ t=1]", "risk_regimen[never @ t=2]"])
        )
        early = between(["risk_regimen[always @ t=1]", "risk_regimen[never @ t=1]"])
        assert not states_wide_design(early)

    def test_a_rare_plan_keeps_the_other_level(self) -> None:
        """The level of the common plan is supported beside a rare plan past the limit."""
        frame, roles = counted(16, 2, 1_500)
        # Two in three followers of the plan "never" leave it at the second visit.
        moves = (np.arange(len(frame)) % 2 == 0) & (np.arange(len(frame)) % 3 != 0)
        frame.loc[moves & frame["a2"].notna(), "a2"] = 1.0
        options = {"simultaneous": True, **STATIC_LEARNERS}
        fit = fitted(frame, roles, static(2), **options).result
        assert past_names(fit) == {
            "risk_regimen[never @ t=2]",
            "ate_regimen[always vs never @ t=2]",
        }
        assert labels(fit)["risk_regimen[always @ t=2]"] == "supported"

    def test_a_coefficient_reads_every_plan(self) -> None:
        """A rare plan moves the coefficients, wherever it stands among the plans."""
        frame, roles = counted(16, 2, 1_500)
        frame["y2"] = np.where(frame["y1"] == 1.0, 1.0, frame["y2"])
        plans = static(2)
        model = MSM(
            design=lambda plan, horizon, rows: np.column_stack(
                [np.ones(len(rows)), np.full(len(rows), float(plan == "always"))]
            ),
            terms=("(intercept)", "always"),
            design_kind="known",
        )
        options = {**STATIC_LEARNERS, "msm": model, "reference": None}
        level = fitted(frame, roles, plans, **options).result
        assert past_names(level) == set()
        moves = (np.arange(len(frame)) % 2 == 0) & (np.arange(len(frame)) % 3 != 0)
        frame.loc[moves & frame["a2"].notna(), "a2"] = 1.0
        for order in (plans, dict(reversed(plans.items()))):
            rare = fitted(frame, roles, order, **options).result
            names = {name for name in rare.estimates if name.startswith("msm_regimen[")}
            assert len(names) == 2
            assert past_names(rare) >= names

    def test_the_wider_learner_of_its_node_governs(self) -> None:
        """The learner of carried predictions fits the visits before the horizon only."""
        squares = make_pipeline(PolynomialFeatures(2, interaction_only=True), LinearRegression())
        early = two_visits(8, pseudo_learner=squares)
        assert past_names(early) == {name for name in early.estimates if name.endswith("t=2]")}
        reason = early.estimates["risk_regimen[always @ t=2]"].support.reason
        assert "At visit 1 the outcome model" in reason
        both = make_pipeline(PolynomialFeatures(2, interaction_only=True), LogisticRegression())
        late = two_visits(8, outcome_learner=both)
        assert past_names(late) == set(late.estimates)
        assert "At visit 2" in late.estimates["risk_regimen[always @ t=2]"].support.reason

    def test_a_common_event_and_a_rare_one(self) -> None:
        """Under iterated means only the rare cause moves; its hazard is read by both."""
        frame, roles = panel(
            4_000, visits=2, baseline=4, varying=0, kind="competing", risks=(0.02, 0.3)
        )
        means = fitted(frame, roles, static(2)).result
        moved = past_names(means)
        assert moved
        assert all("rare" in name for name in moved)
        hazard = fitted(
            frame,
            roles,
            static(2),
            survival_model="hazard",
            targeting="one_step",
            pseudo_learner=None,
        ).result
        assert {"rare" in name for name in past_names(hazard)} == {True, False}

    def test_the_last_continuation_moves_the_last_horizon_only(self) -> None:
        """An estimate at horizon ``h`` reads the continuations of visits before ``h``."""
        frame, roles = panel(3_000, visits=3, baseline=2, varying=2, kind="survival", risk=0.3)
        fit = fitted(
            frame,
            roles,
            static(),
            survival_model="hazard",
            targeting="one_step",
            pseudo_learner=Declared(40),
        )
        later = [item for item in fit.ratios if item.role == "continuation"]
        assert {item.visit for item in later if item.past} == {1, 2}
        assert past_names(fit.result) == {
            name for name in fit.result.estimates if not name.endswith("t=1]")
        }


class Declared(PseudoSpy):
    """A continuation learner that says how many columns it fits."""

    def __init__(self, count: int = 40) -> None:
        self.count = count

    def cleverly_design_columns(self, columns: int) -> int:
        return self.count


class TestTheUnits:
    def test_products_with_the_policy_nodes_split_the_rows(self) -> None:
        """With products across three nodes the count is the rank of what the learner builds."""
        mixes = DynamicRegimen("mix", (MIX, MIX, MIX))
        frame, roles = panel(800)
        learner = make_pipeline(
            PolynomialFeatures(2, interaction_only=True, include_bias=False), Spy()
        )
        fit = fitted(
            frame,
            roles,
            [mixes, Regimen("never", (0, 0, 0))],
            outcome_learner=learner,
            pseudo_learner=make_pipeline(
                PolynomialFeatures(2, interaction_only=True, include_bias=False), PseudoSpy()
            ),
        )
        last = {
            item.ratio.unit: item.ratio
            for item in fit.ratios
            if item.plan == "mix" and item.visit == 3
        }
        # Four covariates and three arms: 7 terms and 21 products of two distinct ones.
        assert last["plan_rows"].columns == 28 == max(columns for columns, _, _ in fit.calls)
        # Within one combination of the arms, the covariates and their products remain.
        assert last["level_rows"].columns == 10
        cells = frame.groupby(["a1", "a2", "a3"]).size()
        assert last["level_rows"].units == pytest.approx(cells.min())

    @pytest.mark.parametrize(
        ("clusters", "units"),
        [
            ("whole", {"plan_clusters"}),
            ("within", {"plan_equal_clusters", "plan_rows"}),
            ("closing", {"plan_clusters"}),
        ],
    )
    def test_clusters_are_the_units_of_shares_that_differ(
        self, clusters: str, units: set[str]
    ) -> None:
        """Half of the sites close at the last visit, where the clusters become the units.

        The fitted rows alone all come from open sites, so they would show equal shares.
        """
        frame, roles = panel(8_000, visits=2, clusters=clusters, varying=0)
        fit = fitted(frame, roles, static(2))
        found = {item.ratio.unit for item in fit.ratios if item.visit == 2}
        assert found - {"events"} == units
        limits = {item.ratio.unit: item.ratio.limit for item in fit.ratios}
        assert limits.get("plan_equal_clusters", _support_rows.CLUSTER_WIDTH_CAP) == 0.20
        assert limits.get("plan_clusters", LIMIT) == LIMIT
        if clusters == "closing":
            first = {item.ratio.unit for item in fit.ratios if item.visit == 1}
            assert "plan_equal_clusters" in first
            (last, *_) = [i.ratio for i in fit.ratios if i.ratio.unit == "plan_clusters"]
            assert last.units == pytest.approx(100, rel=0.1)

    @pytest.mark.parametrize(
        ("clusters", "units"),
        [("whole", {"risk_clusters"}), ("within", {"risk_equal_clusters", "risk_rows"})],
    )
    def test_a_hazard_reads_the_shares_of_its_levels(self, clusters: str, units: set[str]) -> None:
        """A hazard has no plan, so the arms at each visit through its own show the shares."""
        frame, roles = panel(8_000, visits=2, clusters=clusters, varying=0, kind="survival")
        fit = fitted(
            frame,
            roles,
            static(2),
            survival_model="hazard",
            targeting="one_step",
            pseudo_learner=None,
        )
        found = {item.ratio.unit for item in fit.ratios if item.role == "hazard"}
        assert found - {"events"} == units

    def test_weights_that_follow_the_events_use_their_own_kish_size(self) -> None:
        """The effective count of events is of the events' weights, not of the sample's."""
        frame, roles = panel(2_000, visits=2, varying=0, weights="gamma", risk=0.1)
        frame["weight"] = np.where(frame["w0"] > 1.0, 5.0, 1.0)
        frame["y"] = ((frame["w0"] > 1.0) & (np.arange(2_000) % 3 != 0)).astype(float) + (
            (frame["w0"] <= 1.0) & (np.arange(2_000) % 100 == 0)
        )
        fit = fitted(frame, roles, static(2))
        assert reported(fit) == seen(fit)
        last = max(
            i.ratio.units / 4 for i in fit.ratios if i.ratio.unit == "events" and i.visit == 2
        )
        w, y = np.asarray(frame["weight"]), np.asarray(frame["y"])
        shortcut = (w * y).sum() * w.sum() / np.sum(w**2)
        follow = (frame["a1"] == frame["a2"]).mean() / 2
        assert abs(last - shortcut * follow) > 0.1 * last

    def test_the_g_formula_counts_its_rarest_class(self) -> None:
        """A rare binary covariate moves the label of a common outcome."""
        frame, roles = panel(2_000, visits=2, risk=0.4)
        rare = frame.assign(l2_0=(np.random.default_rng(1).random(2_000) < 0.01).astype(float))
        common = frame.assign(l2_0=(np.random.default_rng(1).random(2_000) < 0.4).astype(float))
        settings = {
            "estimator": ParametricGFormula,
            "outcome_learner": None,
            "pseudo_learner": None,
            "treatment_learner": None,
            "n_draws": 1,
        }
        moved = fitted(rare, roles, static(2), **settings)
        kept = fitted(common, roles, static(2), **settings)
        assert {i.role for i in moved.ratios if i.past} == {"covariate"}
        assert not any(item.past for item in kept.ratios)
        reason = moved.result.estimates["ey_regimen[always]"].support.reason
        assert "effective rows in its smallest class" in reason
        assert "fit LTMLE with n_folds of two or more" in reason


class TestKindsAndRoutes:
    def test_a_percentile_interval_says_how_far_the_label_extends(self) -> None:
        """Its refits read no training residual, so the sentence blames none."""
        fit = two_visits(21, n_bootstrap=20)
        shown = fit.estimates["risk_regimen[always @ t=2]"].support.reason
        percentile = fit.estimates["risk_regimen[always @ t=2]"].bootstrap.support.reason
        assert "can be too small" in shown
        assert "can be too small" not in percentile
        assert "for this kind of interval" in percentile

    def test_a_bca_interval_has_a_kind_of_its_own(self) -> None:
        fit = two_visits(21, n_bootstrap=20, bootstrap_interval="bca")
        layer = fit.estimates[AT_TWO].bootstrap.support.width
        assert (layer.kind, layer.interval) == ("bootstrap_bca", "bca")
        assert states_wide_design(fit.estimates[AT_TWO].bootstrap.support.reason)

    @pytest.mark.parametrize(
        "settings",
        [
            {"n_folds": 2},
            {"outcome_learner": RandomForestClassifier(5), "pseudo_learner": LinearRegression()},
            {"outcome_learner": DummyClassifier(), "pseudo_learner": DummyRegressor()},
        ],
        ids=["cross_fitted", "adaptive", "constant"],
    )
    def test_no_width_is_stated(self, settings: dict[str, Any]) -> None:
        frame, roles = counted(21, 2, 1_500)
        options = {**STATIC_LEARNERS, "n_folds": 1, "simultaneous": False, "random_state": 0}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = LTMLE(static(2), reference="never", **{**options, **settings}).fit(frame, **roles)
        assert past_names(fit) == set()

    def test_a_weighted_mean_has_no_outcome_model(self) -> None:
        frame, roles = counted(21, 2, 1_500)
        for name in ("y1",):
            frame = frame.drop(columns=name)
        roles = {**roles, "outcome": "y2"}
        frame["a2"], frame["c2"] = frame["a1"], 1.0
        frame["y2"] = (np.arange(len(frame)) % 3 == 0).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = SequentialIPW(
                static(2),
                reference="never",
                treatment_learner=LogisticRegression(),
                censoring_learner=DummyClassifier(strategy="prior"),
            ).fit(frame, **roles)
        assert past_names(fit) == set()

    def test_an_incremental_fit_is_read(self) -> None:
        frame, roles = panel(500, visits=2, baseline=12, varying=0)
        tilt = cleverly.interventions.Incremental
        fit = fitted(
            frame,
            roles,
            {"three": tilt(3.0), "one": tilt(1.0)},
            estimator=IPSI,
            reference="one",
        )
        assert {item.ratio.columns for item in fit.ratios if item.visit == 2} == {14}
        assert past_names(fit.result) == set(fit.result.estimates)

    @pytest.mark.parametrize("route", ["linearized", "refit", "jackknife"])
    def test_a_variance_from_refits_reads_no_training_residual(self, route: str) -> None:
        """Only the influence curve is built from the residuals of the rows that fitted it."""
        shown = clustered_visits(route).estimates[AT_TWO].support.reason
        assert states_wide_design(shown)
        assert ("can be too small" in shown) == (route == "linearized")
        assert ("for this kind of interval" in shown) == (route != "linearized")

    def test_a_policy_weighted_variance_has_a_kind_of_its_own(self) -> None:
        frame, roles = panel(500, visits=2, baseline=12, varying=0)
        fit = fitted(frame, roles, static(2), variance="policy_weighted").result
        layers = [item.support.width for item in fit.estimates.values()]
        kinds = {(item.kind, item.interval) for item in layers if item is not None}
        assert kinds == {("wald_policy", "policy")}


def clustered_visits(route: str) -> LongitudinalResult:
    """The panel of :func:`two_visits` in 125 sites of 24, whose variance takes one route."""
    frame, roles = counted(21, 2, 1_500)
    sites = 125
    site = np.arange(len(frame)) // 2 % sites
    frame["weight"] = 1.0
    roles.pop("censoring")
    settings: dict[str, Any] = {}
    if route == "jackknife":
        frame["site"] = site
        roles |= {"id": "site"}
        settings["cluster_variance"] = "jackknife"
    else:
        names = [f"r{group}" for group in range(sites)]
        kept = site[:, None] != np.arange(sites)
        frame[names] = kept * sites / (sites - 1)
        design = cleverly.ReplicateDesign(columns=tuple(names), type="JK1")
        roles |= {"weights": "weight", "replicates": design}
        if route == "refit":
            settings["replicate_variance"] = "refit"
    data = LongitudinalData.from_frame(frame, **roles)
    return fitted(data, {}, static(2), **{**STATIC_LEARNERS, **settings}).result


# --------------------------------------------------------------------------------- surfaces

SENTENCE = "At visit 2 the outcome model"
AT_TWO = "risk_regimen[always @ t=2]"


class TestSurfaces:
    def test_a_summary_prints_one_note(self, wide: LongitudinalResult) -> None:
        summary = wide.summary()
        assert summary.note_codes.count("wide_design") == 1
        text = summary.note("wide_design").text
        assert all(name in text for name in past_names(wide))
        assert "Cross-fit (n_folds of two or more" in text

    def test_exported_rows_the_assessment_and_the_curve_carry_it(
        self, wide: LongitudinalResult
    ) -> None:
        exported = wide.to_frame()
        assert exported["support_reason"].astype(str).str.count(SENTENCE).sum() == 3
        report = wide.assess()
        items = [*report.validation.items, *report.diagnostics.items, *report.sensitivity.items]
        assert sum(SENTENCE in item.detail for item in items) >= 1
        curve = wide.curve()
        assert set(curve.loc[curve["time"] == 2, "support"]) == {"experimental"}
        assert set(curve.loc[curve["time"] == 1, "support"]) == {"supported"}

    def test_a_loaded_result_answers_as_the_fit(
        self, wide: LongitudinalResult, tmp_path: Any
    ) -> None:
        loaded = cleverly.load(wide.save(tmp_path / "fit.cleverly"))
        names = [AT_TWO, "risk_regimen[never @ t=2]"]
        for name in wide.estimates:
            assert loaded.estimates[name].support == wide.estimates[name].support
            assert loaded.estimates[name].support.width == wide.estimates[name].support.width
        gap = [
            result.contrast(lambda value: value[0] - value[1], names).support
            for result in (wide, loaded)
        ]
        assert gap[0] == gap[1]
        assert gap[0].reason.count("At visit") == 1
        assert loaded.summary().note_codes == wide.summary().note_codes

    def test_a_replay_at_the_fitted_bound_returns_the_record(
        self, wide: LongitudinalResult
    ) -> None:
        replayed = _refit_bound(wide, wide.repeats[0], wide.config.g_bounds).estimates
        for name, estimate in replayed.items():
            assert estimate.support == wide.estimates[name].support
        loose = _refit_bound(wide, wide.repeats[0], (0.2, 1.0)).estimates
        assert loose[AT_TWO].support.reason.count(SENTENCE) == 1

    def test_a_replay_keeps_the_kind_of_a_wide_restricted_mean(self) -> None:
        """The exact comparison of a replay reads the width layer, which ``==`` skips."""
        frame, roles = panel(
            400, visits=3, baseline=6, varying=0, kind="survival", risk=0.2, held=True
        )
        fit = fitted(frame, roles, static(held=True), restricted_horizons=(3,)).result
        means = [name for name in fit.restricted_weights if " vs " in name]
        assert means
        assert all(
            fit.estimates[name].support.width.kind == "restricted_mean_difference"  # type: ignore[union-attr]
            for name in means
        )
        replayed = _refit_bound(fit, fit.repeats[0], fit.config.g_bounds).estimates
        for name, estimate in replayed.items():
            assert estimate.support.width == fit.estimates[name].support.width
        loose = _refit_bound(fit, fit.repeats[0], (0.05, 1.0)).estimates
        for name in means:
            assert loose[name].support.width.kind == "restricted_mean_difference"  # type: ignore[union-attr]
        curve = fit.diagnostics.truncation_curve(bounds=[fit.config.g_bounds, (0.05, 1.0)])
        assert len(curve)

    def test_the_total_risk_names_the_wide_horizon(self) -> None:
        frame, roles = panel(
            4_000, visits=2, baseline=4, varying=0, kind="competing", risks=(0.02, 0.3)
        )
        fit = fitted(frame, roles, static(2)).result
        wide_at = {
            (plan, time)
            for plan in ("always", "never")
            for time in (1, 2)
            if any(
                plan in name and " vs " not in name and name.endswith(f"t={time}]")
                for name in past_names(fit)
            )
        }
        assert wide_at
        totals = fit.incidence_total()
        for row in totals.itertuples():
            if (row.regimen, row.time) in wide_at:
                assert row.support == "experimental"

    def test_a_reader_that_fails_leaves_the_fit(
        self, narrow: LongitudinalResult, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unreadable(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("no width")

        monkeypatch.setattr(widths_module, "design_columns", unreadable)
        fit = two_visits(20)
        for name, estimate in fit.estimates.items():
            assert estimate.psi == narrow.estimates[name].psi
            assert states_unread_width(estimate.support.reason)
            assert "RuntimeError" in estimate.support.reason
            assert not states_wide_design(estimate.support.reason)
        text = fit.summary().note("wide_design").text
        assert "could not count the columns" in text


# ------------------------------------------------------------------------- the studied designs


def studied(row: str, *designs: StudiedDesign) -> dict[str, tuple[StudiedDesign, ...]]:
    return {**_support_rows.STUDIED_DESIGNS, row: designs}


PAIR = StudiedDesign(21, 1_000.0, "plan_rows", "wald", "wald", "outcome", 2, 2)


class TestStudiedDesigns:
    def labels_with(self, *designs: StudiedDesign, **settings: Any) -> LongitudinalResult:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_support_rows, "STUDIED_DESIGNS", studied("G11", *designs))
            return two_visits(21, **settings)

    def test_a_pair_answers_its_kind_alone(self, wide: LongitudinalResult) -> None:
        """A Wald pair licenses the levels and the contrasts of the fit, and no band of them."""
        fit = self.labels_with(PAIR)
        assert set(labels(fit).values()) == {"supported"}
        assert fit.simultaneous.support.label == "experimental"
        assert "21 columns" in fit.simultaneous.support.reason
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_support_rows, "STUDIED_DESIGNS", studied("G11", PAIR))
            ratio = fit.contrast(
                lambda value: value[0] / value[1], [AT_TWO, "risk_regimen[never @ t=2]"]
            )
        assert states_wide_design(ratio.support.reason)

    @pytest.mark.parametrize(
        "change",
        [
            {"columns": 20},
            {"units": 1_001.0},
            {"unit": "risk_rows"},
            {"kind": "restricted_mean"},
            {"interval": "percentile"},
            {"role": "continuation"},
            {"visit": 3},
            {"horizon": 5},
        ],
        ids=lambda change: next(iter(change)),
    )
    def test_each_field_of_a_pair_is_read(self, change: dict[str, Any]) -> None:
        fit = self.labels_with(replace(PAIR, **change))
        assert past_names(fit) == {name for name in fit.estimates if name.endswith("t=2]")}

    def test_an_earlier_pair_answers_a_later_regression(self) -> None:
        fit = self.labels_with(replace(PAIR, visit=1, horizon=1))
        assert past_names(fit) == set()

    def test_the_regression_without_a_pair_is_named(self) -> None:
        """At 31 columns visits 1 and 2 are past, and a pair for the larger leaves the other."""
        frame, roles = counted(31, 2, 1_500)
        with pytest.MonkeyPatch.context() as patch:
            pair = replace(PAIR, columns=31)
            patch.setattr(_support_rows, "STUDIED_DESIGNS", studied("G11", pair))
            fit = fitted(frame, roles, static(2), **STATIC_LEARNERS).result
        reason = fit.estimates[AT_TWO].support.reason
        assert "At visit 1" in reason
        assert "At visit 2" not in reason
        assert "other regression" not in reason

    def test_a_restricted_mean_has_a_pair_of_its_own(self, curve: LongitudinalResult) -> None:
        """It answers the average and not the levels that the average reads."""
        pair = StudiedDesign(
            31, 1_500.0, "plan_rows", "restricted_mean_difference", "wald", "outcome", 4, 4
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_support_rows, "STUDIED_DESIGNS", studied("G14.survival", pair))
            mean = curve.rmst("always", 5, versus="never").support
            level = five_visits(31).estimates["risk_regimen[always @ t=4]"].support
        assert mean.label == "supported"
        assert level.label == "experimental"

    def test_incomplete_and_thin_pairs_are_refused(self) -> None:
        with pytest.raises(ValueError, match="names all of its kind"):
            replace(PAIR, horizon=None)
        with pytest.raises(ValueError, match="names none of its kind"):
            replace(PAIR, unit="rows")
        with pytest.raises(ValueError, match="at least one event per column"):
            replace(PAIR, unit="events", units=80.0)

    def test_every_registered_pair_belongs_to_an_in_sample_row(self) -> None:
        rows = {row.id: row for row in _support_rows.LONGITUDINAL_ROWS}
        for name, designs in _support_rows.STUDIED_DESIGNS.items():
            for pair in designs:
                assert (pair.kind is None) == (name not in rows)
                if name in rows:
                    assert "in_sample" in rows[name].key.splitting


# ----------------------------------------------------------------------------- the width rule


class TestTheWidthRule:
    """The width is written last, over a record that holds every other condition."""

    def test_a_narrow_fit_holds_no_layer(self, narrow: LongitudinalResult) -> None:
        assert all(item.support.width is None for item in narrow.estimates.values())
        assert narrow.simultaneous.support.width is None

    def test_a_step_works_beneath_the_width(self, wide: LongitudinalResult) -> None:
        """A combination checks the bases, so a member that only the width moved stays usable."""
        record = wide.estimates[AT_TWO].support
        base = _support.without_width(record)
        assert base.label == "supported"
        assert SENTENCE not in base.reason
        layer = record.width
        assert layer is not None
        again = _support.with_width(base, layer.ratios, layer.kind, layer.interval)
        assert again == record
        noted = _support.experimental_for(record, "Another condition fails.")
        assert "Another condition fails." in noted.reason
        assert noted.reason.count(SENTENCE) == 1
        assert _support.without_width(noted).reason == (
            _support.experimental_for(base, "Another condition fails.").reason
        )

    @pytest.mark.parametrize("text", [_support.CLUSTER_POPULATION, *_support.RULE_CONDITIONS])
    def test_a_standing_condition_is_written_beneath_the_width(
        self, wide: LongitudinalResult, text: str
    ) -> None:
        record = wide.estimates[AT_TWO].support
        noted = _support._with_condition(record, text)
        assert noted.reason.count(SENTENCE) == noted.reason.count(text) == 1
        assert _support.without_width(noted) == _support._with_condition(
            _support.without_width(record), text
        )

    def test_a_sparse_history_keeps_its_note_beside_the_width(
        self, wide: LongitudinalResult
    ) -> None:
        record = wide.estimates[AT_TWO].support
        noted = _arm_leverage._noted(record, "Few people follow the plan.", True)
        assert noted.reason.count(SENTENCE) == 1
        assert "Few people follow the plan." in noted.reason
        assert _support.without_width(noted) == _arm_leverage._noted(
            _support.without_width(record), "Few people follow the plan.", True
        )

    def test_the_counts_of_a_percentile_summary_come_first(self) -> None:
        """Too few refits is a condition of its own, and the width is written after it."""
        fit = two_visits(21, n_bootstrap=20)
        summary = fit.estimates[AT_TWO].bootstrap
        assert summary is not None
        ratio = fit.contrast(
            lambda value: value[0] / value[1], [AT_TWO, "risk_regimen[never @ t=2]"]
        ).bootstrap
        assert ratio is not None
        reason = ratio.support.reason
        assert reason.count(SENTENCE) == 1
        assert reason.index("20 usable refits") < reason.index("failed refits")
        assert reason.index("failed refits") < reason.index(SENTENCE)

    def test_a_percentile_restricted_mean_reads_its_own_pairs(self) -> None:
        """The pair moves the percentile interval of the average, and neither its Wald interval
        nor the percentile interval of a risk.
        """
        pair = StudiedDesign(
            31, 1_500.0, "plan_rows", "restricted_mean", "percentile", "outcome", 4, 4
        )
        fit = five_visits(31, n_bootstrap=4, simultaneous=False)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_support_rows, "STUDIED_DESIGNS", studied("G14.survival", pair))
            mean = fit.rmst("always", 5)
        assert mean.bootstrap is not None
        assert not states_wide_design(mean.bootstrap.support.reason)
        assert states_wide_design(mean.support.reason)
        level = fit.estimates["risk_regimen[always @ t=4]"].bootstrap
        assert level is not None
        assert states_wide_design(level.support.reason)

    def test_a_point_takes_no_sentence_and_keeps_the_ratios(self, wide: LongitudinalResult) -> None:
        record = wide.estimates[AT_TWO].support
        layer = record.width
        assert layer is not None
        base = _support.without_width(record)
        shown = _support.with_width(base, layer.ratios, "point", "point")
        assert shown.label == "supported"
        assert shown.width is not None
        assert shown.width.ratios == layer.ratios

    def test_every_step_that_writes_a_record_is_known(self) -> None:
        """A new step must work beneath the width, or write its record before the width is read."""
        root = Path(cleverly.__file__).parent
        found = {
            (path.relative_to(root).as_posix(), step)
            for name in REACHED
            for path in (sorted((root / name).rglob("*.py")) or [root / name])
            for step in record_writers(ast.parse(path.read_text(encoding="utf-8")))
        }
        known = [
            (path, step)
            for part in (BENEATH, BEFORE, POINT)
            for path in part
            for step in part[path]
        ]
        assert found == set(known)
        assert len(known) == len(set(known))


#: The modules whose functions can write the record of a longitudinal estimate.
REACHED = (
    "_support.py",
    "inference/results.py",
    "estimators/_arm_leverage.py",
    "longitudinal",
    "study.py",
)
#: The steps that read a record without its width, by :func:`~cleverly._support.under_width` or by
#: :func:`~cleverly._support.without_width`, and write the width last.
BENEATH = {
    "_support.py": {
        "with_width",
        "_with_condition",
        "_combined",
        "_combine",
        "experimental_for",
        "_unmeasured",
        "_qualify_point",
        "replay_support",
        "band_support",
    },
    "inference/results.py": {"derived_bootstrap"},
    "estimators/_arm_leverage.py": {"_noted"},
    "longitudinal/estimator.py": {"LongitudinalResult._qualify_restricted.qualify"},
}
#: The steps that run before any width is read, and constants.
BEFORE = {
    "_support.py": {"", "_configuration_support"},
    "inference/results.py": {"_finalize_bootstrap", "attach_bootstrap.summary"},
    "estimators/_arm_leverage.py": {"_sparse_support.noted"},
    "study.py": {""},
}
#: The steps that change the record of a point estimate alone, which carries no width of its own.
POINT = {"_support.py": {"point_contrast_gap", "with_reference_advice"}}


def record_writers(tree: ast.Module) -> set[str]:
    """The functions that build a support record, or replace its label or its reason."""
    found: set[str] = set()

    def walk(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            named = isinstance(child, ast.FunctionDef | ast.ClassDef)
            if isinstance(child, ast.Call):
                called = getattr(child.func, "id", getattr(child.func, "attr", ""))
                changed = {item.arg for item in child.keywords}
                if called == "Support" or (called == "replace" and "reason" in changed):
                    found.add(".".join(scope))
            walk(child, (*scope, child.name) if named else scope)

    walk(tree, ())
    return found


# ---------------------------------------------------------------------------- broken readings


def _sample_rows(self: Any, rows: np.ndarray) -> np.ndarray:
    return np.ones_like(rows)


Report = Callable[..., Any]


def _reports(change: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    """``WidthLog.outcome_node`` handed something else than the learner."""
    original = WidthLog.outcome_node

    def patched(self: WidthLog, plan: Any, cause: Any, horizon: int, visit: int, **kw: Any) -> None:
        original(self, plan, cause, horizon, visit, **{**kw, **change(self, plan, visit, **kw)})

    return {"outcome_node": patched}


BROKEN: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
    "rows_of_the_sample": (
        "static",
        lambda: _reports(lambda log, plan, visit, **kw: {"rows": np.ones(log.data.n, bool)}),
    ),
    "rows_at_risk_for_followers": (
        "static",
        lambda: _reports(
            lambda log, plan, visit, **kw: {
                "rows": log.data.uncensored_through(visit) & log.data.event_free_through(visit - 1)
            }
        ),
    ),
    "the_first_node_for_the_last": (
        "static",
        lambda: _reports(
            lambda log, plan, visit, **kw: {"rows": plan.masks(log.data).following(1)}
        ),
    ),
    "events_of_the_sample": (
        "static",
        lambda: _reports(lambda log, plan, visit, **kw: {"target": np.full(log.data.n, 0.5)}),
    ),
    "covariates_of_the_visit": (
        "static",
        lambda: _reports(lambda log, plan, visit, **kw: {"columns": 3}),
    ),
    "no_policy_blocks": (
        "policy_beside_static",
        lambda: _reports(
            lambda log, plan, visit, **kw: {
                "columns": kw["columns"] - log._block_columns(log._outcome_blocks(plan, visit))
            }
        ),
    ),
}


class TestBrokenReadings:
    """Each broken rule must fail the comparison with the learner's own inputs."""

    @pytest.mark.parametrize("name", BROKEN)
    def test_a_wrong_input_is_seen(self, name: str) -> None:
        case, broken = BROKEN[name]
        options, plans, settings = READINGS[case]
        frame, roles = panel(600, **options)
        with pytest.MonkeyPatch.context() as patch:
            for method, value in broken().items():
                patch.setattr(WidthLog, method, value)
            fit = fitted(frame, roles, plans, **settings)
        assert reported(fit) != seen(fit)

    def test_raw_rows_for_the_kish_size_are_seen(self) -> None:
        options, plans, settings = READINGS["weighted"]
        frame, roles = panel(600, **options)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(widths_module, "_kish", lambda weights: float(np.sum(weights > 0.0)))
            fit = fitted(frame, roles, plans, **settings)
        assert reported(fit) != seen(fit)

    def test_events_without_non_events_are_seen(self) -> None:
        def events_only(target: Any, weights: Any, person: Any, *, codes: bool) -> float:
            return event_units((weights * np.clip(target, 0.0, 1.0)).sum(axis=1), person)

        frame, roles = panel(600, risk=0.95)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(widths_module, "_rarest", events_only)
            fit = fitted(frame, roles, static())
        assert reported(fit) != seen(fit)

    @pytest.mark.parametrize("dropped", ["plan", "horizon", "continuation"])
    def test_an_estimate_that_reads_too_much_is_seen(self, dropped: str) -> None:
        """Without the plan, the horizon or the visits before it, more labels move."""

        def loose(self: NodeRatio, plans: Any, causes: Any, horizon: int) -> bool:
            if dropped == "plan":
                return self.horizon in (None, horizon)
            if dropped == "horizon":
                return self.plan in (None, *plans)
            return self.plan in (None, *plans) and (self.visit or 1) <= horizon

        if dropped == "continuation":
            frame, roles = panel(3_000, visits=3, varying=2, kind="survival", risk=0.3)
            settings: dict[str, Any] = {
                "survival_model": "hazard",
                "targeting": "one_step",
                "pseudo_learner": Declared(40),
            }
            plans: Any = static()
        else:
            frame, roles = counted(16, 2, 1_500)
            moves = (np.arange(len(frame)) % 2 == 0) & (np.arange(len(frame)) % 3 != 0)
            frame.loc[moves & frame["a2"].notna(), "a2"] = 1.0
            settings, plans = STATIC_LEARNERS, static(2)
        right = past_names(fitted(frame, roles, plans, **settings).result)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(NodeRatio, "read_by", loose)
            wrong = past_names(fitted(frame, roles, plans, **settings).result)
        assert right < wrong
