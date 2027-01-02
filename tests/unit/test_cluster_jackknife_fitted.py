"""The cluster jackknife of a policy fitted on each fold (X369).

``LTMLE(cluster_variance="jackknife")`` with a :class:`~cleverly.interventions.FittedPolicy`
estimates the average over folds at the policies that the folds got. Each refit keeps them, and
the comparisons below are with refits made by hand on the path that holds nothing. The module
also holds the limit near a tie of two policies, which every such interval states, and the
refusals of several splits given to ``refit``, which the jackknife and a fold-average target read
as repeats.
"""

from __future__ import annotations

import importlib
import warnings
from functools import cache, partial
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast
from cleverly._support import POLICY_TIE
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, DataWarning, RefusalReason
from cleverly.inference import cluster_jackknife
from cleverly.interventions import (
    FittedPolicy,
    Incremental,
    JointPolicy,
    ModifiedPolicy,
    Shift,
    Stochastic,
)
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen, Repeated
from tests.unit.test_cluster_jackknife import RaisingLearner

estimator_module = importlib.import_module("cleverly.longitudinal.estimator")

#: The clusters, the rows of each and the folds of the fitted-policy frames.
FITTED_CLUSTERS, FITTED_SIZE, FITTED_FOLDS = 15, 20, 5
#: Regimen, visit and fold to an arm. The pattern differs by all three and is no palindrome, so
#: a refit that reads another regimen, visit or fold moves a value.
SCRIPT = {"p": ((1, 0, 0, 0, 0), (2, 0, 1, 1, 0)), "q": ((0, 0, 0, 1, 0), (1, 1, 0, 2, 1))}


def to_arm(arm: Any) -> ModifiedPolicy:
    """The policy that gives every row the one arm, a float or the tuple of a vector node."""

    def apply(treatment: Any, history: Any) -> Any:
        return np.full(len(treatment), float(arm))

    return ModifiedPolicy(f"to {arm}", apply=apply, policy_kind="known")


def scripted(policies: Any, *, refits: bool = False) -> tuple[FittedPolicy, list[int]]:
    """A step that returns fold ``k``'s policy at call ``k``, and the sizes of what it read.

    With ``refits`` the script starts again after every fold has its policy, so a fit that calls
    the step in each refit gets the same policies: this is the fit that holds nothing. Without it
    a call beyond the folds of one fit raises.
    """
    calls: list[int] = []

    def step(frame: Any) -> Any:
        calls.append(len(frame))
        if len(calls) > FITTED_FOLDS and not refits:
            raise AssertionError("the fitting step ran in a refit")
        return policies[(len(calls) - 1) % FITTED_FOLDS]

    return FittedPolicy("rule", fit=step, target="fold_average"), calls


def scripted_regimens(script: Any = SCRIPT, *, refits: bool = False) -> list[DynamicRegimen]:
    """One regimen per entry, a scripted step at each visit that lists arms."""
    return [
        DynamicRegimen(
            label,
            tuple(
                scripted([to_arm(arm) for arm in node], refits=refits)[0]
                if isinstance(node, tuple)
                else node
                for node in nodes
            ),
        )
        for label, nodes in script.items()
    ]


@cache
def fitted_frame(size: int = FITTED_SIZE) -> pd.DataFrame:
    """Two visits, of two and three arms, over 15 clusters, with an event at each visit."""
    rng = np.random.default_rng(3)
    cluster = np.repeat(np.arange(FITTED_CLUSTERS), size)
    n = cluster.size
    w = rng.normal(size=n)
    a1, a2 = rng.integers(0, 2, n), rng.integers(0, 3, n)
    effect = rng.normal(scale=0.3, size=FITTED_CLUSTERS)[cluster]
    y1 = 0.3 * a1 + 0.5 * w + effect + rng.normal(size=n)
    y2 = 0.4 * (a2 == 1) + 0.8 * (a2 == 2) + 0.3 * a1 + 0.5 * w + effect + rng.normal(size=n)
    event1 = rng.random(n) < 0.35
    event2 = event1 | (rng.random(n) < 0.4 + 0.15 * (a2 == 1))
    first = rng.random(n) < 0.5
    return pd.DataFrame(
        {
            "id": cluster,
            "W": w,
            "A1": a1,
            "A2": a2,
            "Y1": y1,
            "Y": y2,
            "E1": event1.astype(float),
            "E2": event2.astype(float),
            "R1": (event1 & first).astype(float),
            "R2": (event2 & first).astype(float),
            "D1": (event1 & ~first).astype(float),
            "D2": (event2 & ~first).astype(float),
            "V1": rng.integers(0, 2, n),
            "V2": rng.integers(0, 2, n),
            # One cluster has no weight, so it gets no refit.
            "weight": np.where(cluster == 5, 0.0, 1.0 + cluster % 3),
        }
    )


FITTED_COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "id": "id",
}
CONTINUOUS: dict[str, Any] = {
    "outcome_learner": LinearRegression(),
    "pseudo_learner": LinearRegression(),
    "q_bounds": (-9.0, 9.0),
}


def fitted_policy_fit(
    regimens: Any, *, columns: Any = FITTED_COLUMNS, frame: Any = None, **settings: Any
) -> Any:
    """A cross-fitted LTMLE fit over the frame, with the jackknife unless a setting says not."""
    options = {
        **CONTINUOUS,
        "treatment_learner": LogisticRegression(),
        "n_folds": FITTED_FOLDS,
        "random_state": 0,
        "simultaneous": False,
        "cluster_variance": "jackknife",
        **settings,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(regimens, **options).fit(fitted_frame() if frame is None else frame, **columns)


def spread_of(refits: Any) -> Any:
    """The delete-one-cluster covariance written out here, so an error in the library's shows."""
    values = np.asarray(refits, dtype=float)
    centred = values - values.mean(axis=0)
    count = len(values)
    return (count - 1) / count * sum(np.multiply.outer(row, row) for row in centred)


def complete(result: Any) -> Any:
    """The jackknife covariance of a fit in which every refit gave every estimate."""
    record = record_of(result)
    assert not record.failures
    assert np.isfinite(record.covariance.leave_one_out).all()
    return record.covariance


def record_of(result: Any) -> Any:
    return next(iter(result.estimates.values())).jackknife


def refits_by_hand(regimens: Any, **settings: Any) -> pd.DataFrame:
    """Each cluster's refit on the path that holds nothing: a fit whose steps run again.

    ``regimens`` makes fresh regimens, whose steps return the script from its start in each
    refit. The split of each refit is the full fit's labels at the kept rows.
    """
    full = fitted_policy_fit(regimens(), cluster_variance="influence_curve", **settings)
    folds, seed = full.repeats[0].folds, full.repeats[0].seed
    data = full.data
    rows = {}
    for code in np.unique(data.cluster[data.weights > 0]):
        keep = np.flatnonzero(data.cluster != code)
        split = Folds(np.asarray(folds.assignment)[keep], FITTED_FOLDS)
        shipped = cluster_jackknife.refit_folds(folds, keep)
        np.testing.assert_array_equal(split.assignment, shipped.assignment)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = full.estimator.refit(
                data.subset(keep), frozen_folds=(split,), frozen_seeds=(seed,)
            )
        rows[code] = {name: estimate.psi for name, estimate in refit.estimates.items()}
    return pd.DataFrame(rows).T


def same_refits(result: Any, by_hand: pd.DataFrame) -> bool:
    """Whether every refit value of the jackknife is the one made by hand, in every bit."""
    covariance = record_of(result).covariance
    return np.array_equal(
        covariance.leave_one_out, by_hand[list(covariance.names)].to_numpy()
    ) and list(covariance.clusters) == list(by_hand.index)


def assert_held(regimens: Any, **settings: Any) -> Any:
    """The jackknife of ``regimens(refits=False)`` equals the refits by hand; returns the fit."""
    by_hand = refits_by_hand(lambda: regimens(refits=True), **settings)
    result = fitted_policy_fit(regimens(refits=False), **settings)
    assert same_refits(result, by_hand)
    covariance = record_of(result).covariance
    np.testing.assert_allclose(
        covariance.matrix,
        spread_of(by_hand[list(covariance.names)]),
        rtol=1e-12,
        atol=0,
    )
    for name in covariance.names:
        index = covariance.names.index(name)
        assert result[name].jackknife is not None
        assert result[name].std_error == pytest.approx(
            np.sqrt(covariance.matrix[index, index]), rel=1e-12
        )
    return result


def _module_step(frame: Any) -> Any:
    """A step at module level, so that a fit with it pickles."""
    return ModifiedPolicy("same", apply=_same, policy_kind="known")


def _same(treatment: Any, history: Any) -> Any:
    return np.asarray(treatment)


class TestAFittedPolicy:
    """Each refit keeps the policy that each fold of the full fit got (X369).

    The target is the average over folds at those policies. A refit that ran the fitting step
    again would estimate the target of another policy, and the jackknife would count the gap
    between the targets as sampling error. The steps here return a script and raise at a call
    beyond the folds of one fit. The other side of each comparison is a fit without the
    jackknife, refitted by hand, whose steps run again and return the same script: it shares no
    holding code.
    """

    def test_the_refits_equal_refits_that_call_the_step(self) -> None:
        result = assert_held(partial(scripted_regimens, SCRIPT))
        assert not record_of(result).failures

    @pytest.mark.parametrize("mutation", ["first fold", "folds", "visits", "regimens"])
    def test_mutation_another_index_of_the_held_policies_fails(
        self, mutation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Two arms at each visit, so that swapped visits still name arms the data hold.
        script = {
            "p": ((1, 0, 0, 0, 0), (0, 0, 1, 1, 0)),
            "q": ((0, 0, 0, 1, 0), (1, 1, 0, 1, 0)),
        }
        by_hand = refits_by_hand(lambda: scripted_regimens(script, refits=True))
        original = estimator_module.resolve_tuned_plans

        def wrong(regimens: Any, data: Any, folds: Any, held: Any = None) -> Any:
            if held is not None:
                held = {
                    "first fold": lambda: [(plan[0],) * FITTED_FOLDS for plan in held],
                    "folds": lambda: [plan[::-1] for plan in held],
                    "visits": lambda: [tuple(fold[::-1] for fold in plan) for plan in held],
                    "regimens": lambda: held[::-1],
                }[mutation]()
            return original(regimens, data, folds, held)

        monkeypatch.setattr(estimator_module, "resolve_tuned_plans", wrong)
        result = fitted_policy_fit(scripted_regimens(script))
        assert not record_of(result).failures  # The mutant refits run, and give other values.
        assert not same_refits(result, by_hand)

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("reference", ["fixed", "p", "q"])
    def test_contrasts_read_the_refits_of_their_own_plans(
        self, reverse: bool, reference: str
    ) -> None:
        script = {**SCRIPT, "fixed": (1, 2)}

        def regimens(refits: bool) -> Any:
            made = scripted_regimens(script, refits=refits)
            return made[::-1] if reverse else made

        result = assert_held(regimens, reference=reference)
        covariance = record_of(result).covariance
        loo = dict(zip(covariance.names, covariance.leave_one_out.T, strict=True))
        # The fixed plan's refits are those of its fit alone.
        alone = record_of(fitted_policy_fit(scripted_regimens({"fixed": (1, 2)}))).covariance
        np.testing.assert_allclose(
            loo["ey_regimen[fixed]"],
            alone.leave_one_out[:, alone.names.index("ey_regimen[fixed]")],
            rtol=1e-12,
        )
        pairs = [name for name in result.estimates if name.startswith("ate_regimen")]
        assert len(pairs) == 2
        for pair in pairs:
            left, right = (f"ey_regimen[{x}]" for x in pair[len("ate_regimen[") : -1].split(" vs "))
            spread = loo[left] - loo[right]
            by_hand = float(spread_of(spread))
            assert result[pair].std_error == pytest.approx(np.sqrt(by_hand), rel=1e-10)
            smooth = result.contrast(lambda x: x[0] - x[1], [left, right])
            assert smooth.std_error == pytest.approx(result[pair].std_error, rel=1e-6)

    @pytest.mark.parametrize(
        "route",
        ["weights", "survival", "competing", "repeated", "held decision", "vector"],
    )
    def test_each_route_keeps_the_policies(self, route: str) -> None:
        script: Any = SCRIPT
        columns: dict[str, Any] = dict(FITTED_COLUMNS)
        settings: dict[str, Any] = {}
        binary = {
            "outcome_learner": LogisticRegression(),
            "q_bounds": None,
        }
        frame = fitted_frame()
        made: Any = partial(scripted_regimens, script)
        if route == "weights":
            columns |= {"weights": "weight", "weights_type": "sampling"}
        elif route in ("survival", "competing"):
            names = ["E1", "E2"]
            columns["outcome"] = (
                names if route == "survival" else {"r": ["R1", "R2"], "d": ["D1", "D2"]}
            )
            settings = binary | {"competing_learner": LogisticRegression()}
            if route == "survival":
                settings = binary
            # Enough rows that no arm of a refit has a constant event at a visit.
            frame = fitted_frame(100)
            frame = frame.assign(A2=frame["A2"].where(frame["E1"] == 0))
        elif route == "repeated":
            columns["outcome"] = Repeated(["Y1", "Y"])
        elif route == "held decision":
            columns |= {"treatment": "A2", "outcome": ["E1", "E2"]}
            settings = binary
            made = partial(scripted_regimens, {"p": ((2, 0, 1, 1, 0),), "q": ((1, 1, 0, 2, 1),)})
        else:
            columns["treatment"] = ["A1", ["V1", "V2"]]

            def joint(refits: bool) -> Any:
                off, on = to_arm(0), to_arm(1)
                nodes = [
                    JointPolicy(str(k), {"V1": x, "V2": y}, policy_kind="known")
                    for k, (x, y) in enumerate(
                        [(on, off), (off, off), (off, on), (on, on), (off, off)]
                    )
                ]
                return [DynamicRegimen("p", (1, scripted(nodes, refits=refits)[0]))]

            made = joint
        result = assert_held(made, columns=columns, frame=frame, **settings)
        record = record_of(result)
        assert not record.failures
        assert len(record.covariance.clusters) == FITTED_CLUSTERS - (route == "weights")
        assert len(result.estimates) >= {"survival": 4, "competing": 8, "repeated": 4}.get(route, 1)

    def test_threads_give_the_serial_fit(self) -> None:
        serial = complete(fitted_policy_fit(scripted_regimens()))
        threads = complete(fitted_policy_fit(scripted_regimens(), n_jobs=2))
        np.testing.assert_array_equal(threads.leave_one_out, serial.leave_one_out)

    def test_a_study_gives_the_fit_of_the_estimator(self) -> None:
        study = CausalStudy(
            fitted_frame(),
            design=LongitudinalTreatment(
                outcome="Y", treatment=("A1", "A2"), baseline=("W",), cluster="id"
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = study.estimate(
                RegimeContrast(scripted_regimens(), reference="p"),
                **CONTINUOUS,
                treatment_learner=LogisticRegression(),
                n_folds=FITTED_FOLDS,
                random_state=0,
                simultaneous=False,
                cluster_variance="jackknife",
            )
        serial = complete(fitted_policy_fit(scripted_regimens()))
        np.testing.assert_array_equal(complete(result).leave_one_out, serial.leave_one_out)

    def test_a_step_that_always_returns_one_policy_moves_nothing(self) -> None:
        script = {"p": ((1,) * FITTED_FOLDS, (2,) * FITTED_FOLDS), "fixed": (1, 2)}
        result = assert_held(partial(scripted_regimens, script))
        covariance = record_of(result).covariance
        # The refits of a constant step and of the plan it equals differ in the average over
        # folds alone, so the check against a fit that calls the step is not of a zero spread.
        assert np.ptp(covariance.leave_one_out, axis=0).min() > 0.01

    def test_a_policy_with_one_value_per_row_withholds_the_interval(self) -> None:
        def step(frame: Any) -> Any:
            values = np.ones(len(fitted_frame()))
            return ModifiedPolicy("rows", apply=lambda a, h: a * 0 + values, policy_kind="known")

        rows = FittedPolicy("rule", fit=step, target="fold_average")
        with pytest.warns(DataWarning, match="raised or withheld an estimate"):
            result = LTMLE(
                [DynamicRegimen("p", (1, rows))],
                **CONTINUOUS,
                treatment_learner=LogisticRegression(),
                n_folds=FITTED_FOLDS,
                random_state=0,
                simultaneous=False,
                cluster_variance="jackknife",
            ).fit(fitted_frame(), **FITTED_COLUMNS)
        estimate = next(iter(result.estimates.values()))
        assert estimate.inference == "jackknife_refit_plugin"
        assert np.isfinite(estimate.psi)
        assert len(estimate.jackknife.failures) == FITTED_CLUSTERS
        assert POLICY_TIE not in estimate.support.reason  # No interval, so nothing to qualify.

    def test_the_held_policies_never_reach_the_stored_estimator(self) -> None:
        node, calls = scripted([to_arm(arm) for arm in (2, 0, 1, 1, 0)])
        result = fitted_policy_fit([DynamicRegimen("p", (1, node))])
        assert result.estimator._held_policies is None
        # The step ran once per fold for the fit and all its refits.
        assert len(calls) == FITTED_FOLDS
        calls.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = result.estimator.refit(result.data)
        assert len(calls) == FITTED_FOLDS
        name = next(iter(result.estimates))
        assert again[name].psi == result[name].psi
        assert again[name].std_error == result[name].std_error

    def test_a_round_trip_keeps_the_refits_and_no_held_policies(self) -> None:
        step = FittedPolicy("rule", fit=_module_step, target="fold_average")
        result = fitted_policy_fit([DynamicRegimen("p", (1, step))])
        back = loads(dumps(result))
        assert back.estimator._held_policies is None
        np.testing.assert_array_equal(complete(back).leave_one_out, complete(result).leave_one_out)
        assert POLICY_TIE in next(iter(back.estimates.values())).support.reason

    def test_the_preview_counts_the_calls_of_the_step(self) -> None:
        made = [scripted([to_arm(a) for a in arms]) for arms in ((1, 0, 0, 0, 0), (2, 0, 1, 1, 0))]
        regimen = [DynamicRegimen("p", tuple(node for node, _ in made))]
        preview = LTMLE(
            regimen,
            **CONTINUOUS,
            treatment_learner=LogisticRegression(),
            n_folds=FITTED_FOLDS,
            random_state=0,
            simultaneous=False,
            cluster_variance="jackknife",
        )._planned_fits(fitted_frame(), **FITTED_COLUMNS)
        assert not any(calls for _, calls in made)
        fitted_policy_fit(regimen)
        assert sum(len(calls) for _, calls in made) == 2 * FITTED_FOLDS
        (row,) = [row for row in preview.rows if row.role == "fitted policy"]
        assert row.fits == 2 * FITTED_FOLDS


class TestTheLimitNearATie:
    """The sentence on policies that are about equally good, by estimate and not by fit."""

    @pytest.mark.parametrize("variance", ["influence_curve", "jackknife"])
    def test_it_follows_the_plans_that_an_estimate_reads(self, variance: str) -> None:
        script = {"p": (1, (2, 0, 1, 1, 0)), "a": (0, 0), "b": (1, 1)}
        result = fitted_policy_fit(
            scripted_regimens(script, refits=True), reference="a", cluster_variance=variance
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = result.estimator.refit(result.data)
        want = {
            "ey_regimen[p, fold average]": True,
            "ey_regimen[a]": False,
            "ey_regimen[b]": False,
            "ate_regimen[p, fold average vs a]": True,
            "ate_regimen[b vs a]": False,
        }
        for report in (result, again, result.repeats[0], again.repeats[0]):
            for name, estimate in report.estimates.items():
                assert estimate.support.reason.count(POLICY_TIE) == want[name], name
                assert estimate.support.label == "experimental"
                for part in estimate.components or ():
                    assert part.support == report.estimates[part.name].support
        fitted, fixed = "ey_regimen[p, fold average]", "ey_regimen[b]"
        after = result.contrast(lambda x: x[0] - x[1], [fitted, fixed])
        assert after.support.reason.count(POLICY_TIE) == 1
        other = result.contrast(lambda x: x[0] - x[1], [fixed, "ey_regimen[a]"])
        assert POLICY_TIE not in other.support.reason
        assert "experimental" not in repr(result[fitted])
        note = result.summary().note("policy_tie")
        assert note.text.count(POLICY_TIE) == 1
        assert fitted in note.text and "ey_regimen[b]" not in note.text
        assert "policy_tie" in result[fitted].summary().note_codes
        assert "policy_tie" not in result[fixed].summary().note_codes

    @pytest.mark.parametrize("engine", [LTMLE, SDR])
    def test_a_risk_before_the_fitted_visit_does_not_take_it(self, engine: Any) -> None:
        frame = fitted_frame(60)
        frame = frame.assign(A2=frame["A2"].where(frame["E1"] == 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = engine(
                scripted_regimens({"p": (1, (2, 0, 1, 1, 0)), "a": (0, 0)}),
                outcome_learner=LogisticRegression(),
                pseudo_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                n_folds=FITTED_FOLDS,
                random_state=0,
                reference="a",
                restricted_horizons=[2],
                simultaneous=False,
            ).fit(frame, **{**FITTED_COLUMNS, "outcome": ["E1", "E2"]})
        assert all(estimate.supplies_inference for estimate in result.estimates.values())
        fitted = "p, fold average"
        for time in (1, 2):
            level, base = (f"risk_regimen[{x} @ t={time}]" for x in (fitted, "a"))
            contrast = result[f"ate_regimen[{fitted} vs a @ t={time}]"]
            made = [result[level], contrast, contrast.components[0], result.ratio(level, base)]
            assert [x.support.reason.count(POLICY_TIE) for x in made] == [time - 1] * 4
            assert POLICY_TIE not in result[base].support.reason
        # The mean time without the event through visit 2 reads the risk at visit 1 alone.
        assert POLICY_TIE not in result.rmst(fitted, 2).support.reason
        stored = [x for name, x in result.estimates.items() if name.startswith("rmst")]
        assert stored and not any(POLICY_TIE in x.support.reason for x in stored)

    def test_a_pooled_early_risk_reads_the_later_policy(self) -> None:
        # The covariates drive the events and the treatment so that the unprojected risk of "p"
        # falls from visit 1 to visit 2 with arm 0, and rises with arm 1.
        rng = np.random.default_rng(369)
        frame = fitted_frame(300).copy()
        sign = np.sign(frame["W"])
        frame["A1"] = rng.binomial(1, 0.5 + 0.38 * sign)
        frame["E1"] = rng.binomial(1, 0.5 - 0.4 * sign)
        frame["E2"] = np.maximum(frame["E1"], rng.binomial(1, 0.1 + 0.45 * (frame["V1"] == 1)))
        frame["A2"] = frame["V1"].where(frame["E1"] == 0)
        early = {}
        for arm in (0, 1):
            result = fitted_policy_fit(
                scripted_regimens({"p": (0, (arm,) * FITTED_FOLDS), "a": (1, 1)}),
                # Without clusters, since only such a fit has bands here.
                columns={**FITTED_COLUMNS, "outcome": ["E1", "E2"], "id": None},
                frame=frame,
                outcome_learner=LogisticRegression(),
                pseudo_learner=DummyRegressor(),
                q_bounds=None,
                g_bounds=(1e-6, 1.0),
                isotonic=True,
                reference="a",
                restricted_horizons=[2],
                simultaneous=True,
                cluster_variance="influence_curve",
            )
            moved = {label for label, *_ in result.isotonic_moves}
            pooled = arm == 0
            assert ("p, fold average" in moved) is pooled
            replay = estimator_module._refit_bound(
                result, result.repeats[0], result.config.g_bounds
            )
            level, later = (f"risk_regimen[p, fold average @ t={time}]" for time in (1, 2))
            contrast = "ate_regimen[p, fold average vs a @ t=1]"
            for report in (result.estimates, result.repeats[0].estimates, replay.estimates):
                read = [report[level], report[contrast], report[contrast].components[0]]
                assert [x.support.reason.count(POLICY_TIE) for x in read] == [int(pooled)] * 3
                assert report[later].support.reason.count(POLICY_TIE) == 1
                assert POLICY_TIE not in report["risk_regimen[a @ t=1]"].support.reason
            restricted = result.rmst("p, fold average", 2)
            assert restricted.support.reason.count(POLICY_TIE) == int(pooled)
            assert POLICY_TIE in result.simultaneous.support.reason
            early[arm] = result[level].psi
        assert early[0] != early[1]

    @pytest.mark.parametrize("bounds", [(0.25, 0.01), (0.01, 0.25)])
    def test_a_truncation_replay_takes_it_with_its_own_interval(self, bounds: Any) -> None:
        own, other = bounds
        script = {"p": (1, (1, 0, 2, 1, 0)), "a": (0, 0)}
        result = fitted_policy_fit(
            scripted_regimens(script),
            g_bounds=(own, 1.0),
            reference="a",
            cluster_variance="influence_curve",
        )
        shown = {}
        for bound in (own, other):
            replay = estimator_module._refit_bound(result, result.repeats[0], (bound, 1.0))
            for name, estimate in replay.estimates.items():
                want = "fold average" in name and estimate.supplies_inference
                assert (POLICY_TIE in estimate.support.reason) is want, name
            shown[bound] = replay.estimates["ey_regimen[p, fold average]"].supplies_inference
        assert shown == {0.25: False, 0.01: True}
        replay = estimator_module._refit_bound(result, result.repeats[0], (own, 1.0))
        for name, estimate in result.estimates.items():
            assert replay.estimates[name].support == estimate.support

    @pytest.mark.parametrize("mixed", [False, True])
    def test_a_visit_takes_it_when_it_holds_categories(self, mixed: bool) -> None:
        # A fitted dose beside a categorical visit has nothing to switch. A fitted joint policy
        # of a category and a dose has.
        rng = np.random.default_rng(4)
        frame = fitted_frame().assign(D=rng.normal(size=len(fitted_frame())))
        shift = Shift(0.2, cap=None)
        arms = iter([1, 0, 1, 1, 0])

        def step(rows: Any) -> Any:
            if not mixed:
                return shift
            return JointPolicy("up", {"V1": to_arm(next(arms)), "D": shift}, policy_kind="known")

        fitted = FittedPolicy("rule", fit=step, target="fold_average")
        result = fitted_policy_fit(
            [DynamicRegimen("p", (to_arm(1), fitted))],
            frame=frame,
            columns={
                **FITTED_COLUMNS,
                "treatment": ["A1", ["V1", "D"] if mixed else "D"],
                "continuous_treatment": ["D"],
            },
            cluster_variance="influence_curve",
        )
        (estimate,) = result.estimates.values()
        assert estimate.supplies_inference
        assert (POLICY_TIE in estimate.support.reason) is mixed

    def test_a_copy_that_keeps_its_interval_takes_it_where_the_level_is_withheld(self) -> None:
        # One value per row: every refit of the fitted plan fails, so the level is withheld.
        def step(rows: Any) -> Any:
            values = np.ones(len(fitted_frame()))
            return ModifiedPolicy("rows", apply=lambda a, h: a * 0 + values, policy_kind="known")

        fitted = FittedPolicy("rule", fit=step, target="fold_average")
        result = fitted_policy_fit(
            [DynamicRegimen("p", (1, fitted)), DynamicRegimen("a", (0, 0))],
            reference="a",
            # A binary outcome: its contrast keeps a copy of each level.
            columns={**FITTED_COLUMNS, "outcome": "E2"},
            outcome_learner=LogisticRegression(),
            q_bounds=None,
        )
        level = result["ey_regimen[p, fold average]"]
        copy, base = result["ate_regimen[p, fold average vs a]"].components
        assert not level.supplies_inference and copy.supplies_inference
        assert copy.support.reason.count(POLICY_TIE) == 1
        assert POLICY_TIE not in base.support.reason


class TestSeveralSuppliedSplits:
    """Several splits given to ``refit`` are repeats that ``repeats=`` does not count."""

    @pytest.fixture(params=["folds", "seeds"])
    def splits(self, request: pytest.FixtureRequest) -> dict[str, Any]:
        if request.param == "seeds":
            return {"frozen_seeds": (1, 2)}
        labels = np.arange(FITTED_CLUSTERS) % FITTED_FOLDS
        drawn = (np.random.default_rng(s).permutation(labels) for s in (1, 2))
        return {"frozen_folds": tuple(Folds(x.repeat(FITTED_SIZE), FITTED_FOLDS) for x in drawn)}

    @pytest.mark.parametrize("variance", ["influence_curve", "jackknife"])
    def test_a_fitted_policy_refuses_before_its_step(self, splits: Any, variance: str) -> None:
        node, calls = scripted([to_arm(arm) for arm in (2, 0, 1, 1, 0)])
        result = fitted_policy_fit([DynamicRegimen("p", (1, node))], cluster_variance=variance)
        calls.clear()
        with pytest.raises(CapabilityError, match="2 supplied splits are not combined") as error:
            result.estimator.refit(result.data, **splits)
        assert error.value.refusal.reason is RefusalReason.DIFFERENT_ESTIMAND
        assert not calls

    def test_the_jackknife_of_a_fixed_plan_refuses(self, splits: Any) -> None:
        result = fitted_policy_fit({"p": (1, 2)}, cluster_variance="influence_curve")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # The default variance keeps the median over the splits.
            assert len(result.estimator.refit(result.data, **splits).repeats) == 2
        raising = LTMLE(
            {"p": (1, 2)},
            outcome_learner=LinearRegression(),
            treatment_learner=RaisingLearner(),
            q_bounds=(-9.0, 9.0),
            n_folds=FITTED_FOLDS,
            simultaneous=False,
            cluster_variance="jackknife",
        )
        with pytest.raises(CapabilityError) as error:
            raising.refit(result.data, **splits)
        assert error.value.refusal.reason is RefusalReason.INFERENCE_GAP
        assert "cluster_variance='jackknife'" in str(error.value)
        assert cluster_jackknife.REPEATED_SPLIT in str(error.value)
        assert error.value.refusal.alternative == cluster_jackknife.ONE_SPLIT


def tilt_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    w = rng.normal(size=400)
    a, b = rng.integers(0, 2, (2, 400))
    return pd.DataFrame(
        {
            "W": w,
            "A1": a,
            "A2": b,
            "P": 0.5,
            "Y": a + b + w + rng.normal(size=400),
            "id": np.arange(400) // 40,
        }
    )


def known_policy(*mass: float) -> Stochastic:
    return Stochastic(lambda h: np.tile(mass, (len(h), 1)), "q", density_kind="known")


def check_estimate(a: Any, b: Any) -> None:
    assert (a.inference, a.supplies_inference, a.support.label) == (
        b.inference,
        b.supplies_inference,
        b.support.label,
    )
    for field in ("psi", "influence_curve", "variance", "std_error", "ci"):
        if not a.supplies_inference and field in ("std_error", "ci"):
            continue
        x, y = getattr(a, field), getattr(b, field)
        if a.supplies_inference:
            assert np.all(np.isfinite(x))
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-11, equal_nan=False)


def check_reports(a: Any, b: Any) -> None:
    assert list(a.estimates) == list(b.estimates)
    for name in a.estimates:
        check_estimate(a.estimates[name], b.estimates[name])


ARMS = (1, 0, 1, 0, 1)


def check_plans(data: Any, a: Any, b: Any) -> None:
    for left, right in zip(a.replay_recipe.plans, b.replay_recipe.plans, strict=True):
        if left.folds is not None:
            np.testing.assert_array_equal(left.folds.assignment, a.folds.assignment)
        for p, q in zip((left, *left.fold_plans), (right, *right.fold_plans), strict=True):
            assert not p.node_factors
            assert p.point_mass_nodes == q.point_mass_nodes
            np.testing.assert_array_equal(p.values, q.values)
            pm, qm = p.masks(data), q.masks(data)
            for t in range(1, data.n_times + 1):
                np.testing.assert_array_equal(pm.at_risk(t), qm.at_risk(t))
                np.testing.assert_array_equal(pm.following(t), qm.following(t))
                assert p.is_policy_node(t) == q.is_policy_node(t)
                if q.is_policy_node(t):
                    rows = data.uncensored_through(t - 1) & data.event_free_through(t - 1)
                    np.testing.assert_allclose(
                        p.policy_at(t)[rows], q.policy_at(t)[rows], rtol=0, atol=1e-12
                    )


def tilt_pair(
    frame: Any, nodes: Any, *, columns: Any = None, variance: Any = None, **settings: Any
) -> Any:
    options = dict(
        **CONTINUOUS,
        treatment_learner=LogisticRegression(),
        n_folds=5,
        random_state=0,
        simultaneous=False,
        cluster_variance=variance or "influence_curve",
    )
    cols = {
        **FITTED_COLUMNS,
        "id": "id" if variance else None,
        "treatment_probabilities": {a: {0: "P", 1: "P"} for a in ("A1", "A2")},
        **(columns or {}),
    }
    results = []
    categories = []
    for tilt in (True, False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = LTMLE(nodes(tilt), **(options | settings)).fit(frame, **cols)
        categories.append([w.category for w in caught])
        results.append(result)
    assert categories[0] == categories[1]
    check_reports(*results)
    for a, b in zip(*(r._repeats for r in results), strict=True):
        np.testing.assert_array_equal(a.folds.assignment, b.folds.assignment)
        check_reports(a, b)
        check_plans(results[0].data, a, b)
    return results[0], results[1], categories[0]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("variance", [None, "influence_curve", "jackknife"])
def test_tilt_with_fitted_policy(reverse: bool, variance: Any) -> None:
    def nodes(tilt: bool, refits: bool = False) -> Any:
        t = Incremental(2.0) if tilt else known_policy(1 / 3, 2 / 3)
        return scripted_regimens({"p": (ARMS, t) if reverse else (t, ARMS)}, refits=refits)

    result, oracle, _ = tilt_pair(tilt_frame(), nodes, variance=variance)
    estimate = next(iter(result.estimates.values()))
    assert estimate.supplies_inference and estimate.support.label == "experimental"

    plan = result._repeats[0].replay_recipe.plans[0]
    for child, arm in zip(plan.fold_plans, ARMS, strict=True):
        np.testing.assert_array_equal(child.policy_at(1 if reverse else 2)[:, arm], 1)
    if variance == "jackknife":
        check_deletions(
            result,
            oracle,
            nodes,
            tilt_frame(),
            {
                **FITTED_COLUMNS,
                "treatment_probabilities": {a: {0: "P", 1: "P"} for a in ("A1", "A2")},
            },
        )
    else:
        check_replay(result, oracle)


def check_replay(result: Any, oracle: Any) -> None:
    saved = loads(dumps(result))
    check_reports(saved, result)
    for a, b in zip(saved._repeats, oracle._repeats, strict=True):
        for bounds in (saved.config.g_bounds, (0.025, 1.0)):
            left = estimator_module._refit_bound(saved, a, bounds)
            right = estimator_module._refit_bound(oracle, b, bounds)
            check_reports(left, right)
            if bounds == saved.config.g_bounds:
                check_reports(left, a)


def check_deletions(
    result: Any, oracle: Any, nodes: Any, frame: Any, columns: Any, **settings: Any
) -> None:
    manual = refits_by_hand(lambda: nodes(False, True), frame=frame, columns=columns, **settings)
    expected = complete(oracle)
    for fit in (result, loads(dumps(result))):
        check_reports(fit, oracle)
        got = complete(fit)
        assert got.names == expected.names
        np.testing.assert_array_equal(got.clusters, expected.clusters)
        np.testing.assert_array_equal(got.clusters, manual.index)
        values = manual[list(got.names)].to_numpy()
        for field in ("leave_one_out", "matrix"):
            np.testing.assert_allclose(
                getattr(got, field), getattr(expected, field), rtol=1e-10, atol=1e-11
            )
        np.testing.assert_allclose(got.leave_one_out, values, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(got.matrix, spread_of(values), rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("case", ["weighted", "first", "last", "survival"])
def test_tilt_deletions(case: str) -> None:
    frame = tilt_frame()
    columns = dict(FITTED_COLUMNS)
    settings = {}
    reverse = case != "first"
    visit = "A2" if reverse else "A1"
    if case in ("first", "last"):
        p = (frame.W > 0).astype(float)
        frame["Y"] += p - frame[visit]
        frame[visit] = p
        frame = frame.assign(G=p, B=1 - p)
        columns["treatment_probabilities"] = {visit: {0: "B", 1: "G"}}

        def density(h: Any) -> Any:
            return np.column_stack([h["W"] <= 0, h["W"] > 0]).astype(float)

        known = Stochastic(density, "q", density_kind="known")
    else:
        known = known_policy(1 / 3, 2 / 3)
        columns["treatment_probabilities"] = {a: {0: "P", 1: "P"} for a in ("A1", "A2")}
    if case == "weighted":
        frame["id"] = np.arange(400) // 25
        frame["wt"] = np.where(frame.id == 3, 0.0, 1.0 + frame.id % 3)
        columns.update(weights="wt", mechanism_law="target")
        settings["reference"] = "control"
    if case == "survival":
        rng = np.random.default_rng(369)
        frame["E1"] = rng.binomial(1, 0.25, len(frame))
        frame["E2"] = np.maximum(frame.E1, rng.binomial(1, 0.4, len(frame)))
        frame["A2"] = frame.A2.where(frame.E1 == 0)
        columns["outcome"] = ["E1", "E2"]
        settings.update(outcome_learner=LogisticRegression(), q_bounds=None)

    def nodes(tilt: bool, refits: bool = False) -> Any:
        t = Incremental(2.0) if tilt else known
        script = {"p": (ARMS, t) if reverse else (t, ARMS)}
        if case == "weighted":
            script["control"] = (1, 1)
        return scripted_regimens(script, refits=refits)

    result, oracle, _ = tilt_pair(frame, nodes, columns=columns, variance="jackknife", **settings)
    check_deletions(result, oracle, nodes, frame, columns, **settings)
    if case == "survival":
        assert len(result.estimates) == 2
    if case == "weighted":
        names = list(result.estimates)[:2]

        def difference(r: Any, keys: Any) -> Any:
            return r.contrast(lambda x: x[0] - x[1], keys, gradient=lambda x: np.array([1.0, -1.0]))

        for order in (names, names[::-1]):
            for r in (result, loads(dumps(result))):
                check_estimate(difference(r, order), difference(oracle, order))
