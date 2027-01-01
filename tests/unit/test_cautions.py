"""Interval annotations carried independently of public inference."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cleverly._cautions import Caution
from cleverly._typing import EstimandName
from cleverly.inference.influence import ParameterEstimate, median_estimates
from cleverly.inference.multiplier import simultaneous_bands
from cleverly.inference.results import ratio_contrast, smooth_contrast
from cleverly.longitudinal.estimator import _exact_replay_equal


def level(name: str = "one") -> ParameterEstimate:
    curve = np.tile([-0.3, 0.3, -0.2, 0.2], 50)
    return ParameterEstimate(name, 0.4, curve, 0.0004, 200, 200, scale="level")


def test_identity_and_repeated_crossings() -> None:
    a = level()
    mark = Caution("thin_data", "few_events", 9, 10, "one")
    b = replace(a, cautions=(mark,), assumptions=("rate",))
    assert _exact_replay_equal(a._cache_token(), b._cache_token()) and _exact_replay_equal(a, b)
    assert "cautions" not in b._cache_token() and "assumptions" not in b._cache_token()
    assert not _exact_replay_equal(a, replace(b, variance=np.nextafter(b.variance, 1)))
    assert repr(a) == repr(b) and str(a.summary()) == str(b.summary())
    np.testing.assert_equal(a.to_dict(), b.to_dict())

    def median(*parts: ParameterEstimate) -> ParameterEstimate:
        return median_estimates([{"one": part} for part in parts])["one"]

    assert median(a, a, b).cautions == ()
    c = replace(b, cautions=(replace(mark, count=6),))
    assert median(a, a, b, c).cautions == c.cautions
    assert median(a, a, b, a).cautions == ()
    with pytest.raises(ValueError, match="different support"):
        median(a, replace(b, support=replace(b.support, reason="different")))


def test_reach_boundary() -> None:
    a = replace(level(), bound_ratio=0.96, omission_reach=0.65)
    assert a.supplies_inference and a.cautions == (
        Caution("fit_setting", "limits_bind", 0.65, 0.65, "stored omission reach"),
    )
    assert replace(a, omission_reach=np.nextafter(0.65, 0)).cautions == ()
    undefined = replace(a, omission_error=np.inf, omission_reach=np.inf)
    assert undefined.supplies_inference and not undefined.cautions
    assert undefined.assumptions == ("limits_bind not checked for one.",)
    assert replace(undefined, omission_error=None, omission_reach=0.65).assumptions == ()


def test_joint_inputs() -> None:
    a = level()
    b = replace(level("zero"), influence_curve=np.roll(a.influence_curve, 1), psi=0.3)
    x = Caution("thin_data", "few_events", 9, 10, "one")
    y = Caution("thin_data", "few_rows", 15, 20, "zero")
    for marks in [(x, y), (x,)]:
        parts = {"one": replace(a, cautions=(x,)), "zero": replace(b, cautions=marks)}
        contrast = smooth_contrast(parts, lambda u: u[0] - u[1], list(parts), n=200)
        ratio = ratio_contrast(parts, "one", "zero", n=200, name="ratio")
        bands = simultaneous_bands(parts, random_state=71304987)
        assert contrast.cautions == ratio.cautions == bands.cautions == marks


@pytest.mark.parametrize("missing", [9, 10])
def test_event_ratio_routes(missing: int) -> None:
    """The control has 200 events and the treatment arm has nine or ten non-events."""
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    from cleverly.estimators import TMLE

    x = np.arange(800)
    a = x % 2
    y = np.where(a == 1, x // 2 >= missing, (x // 2) % 2)
    frame = pd.DataFrame({"A": a, "Y": y, "X": x % 7})
    model = TMLE(
        cross_fit=False,
        simultaneous=False,
        estimands=("ey1", "ey0", "ate", "rr"),
        outcome_learner=DummyClassifier(strategy="prior"),
    )
    fit = model.fit(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["X"],
        treatment_probabilities=np.full(len(x), 0.5),
    ).single()
    expected = (Caution("thin_data", "few_events", 9, 10, "arm 1"),) if missing == 9 else ()
    for result in (
        fit["ey1"],
        fit["ate"],
        fit["rr"],
        fit.ratio("ey1", "ey0"),
        fit.ratio("ey0", "ey1"),
    ):
        assert tuple(item for item in result.cautions if item.code == "few_events") == expected
    assert not fit["ey0"].cautions


def test_fold_counts() -> None:
    from cleverly.inference._readings import fold_findings

    groups = np.arange(200).reshape(2, 100)
    weights = np.ones(200)

    def reading(k: list[int], update: bool = True) -> list[Caution]:
        arm = np.arange(200) % 100 < np.repeat(k, 100)
        return fold_findings("arm 1", list(groups), weights, None, arm, update=update)

    weights[0] = 0
    assert Caution("thin_data", "few_rows", 9, 10, "arm 1, fold 1") in reading([10, 10], False)
    weights[0] = 1
    assert not reading([10, 10], False)
    assert reading([20, 80]) == [
        Caution(
            "thin_data",
            "few_rows",
            (19 / 10000 + 79 / 10000) / (0.25 * (1 / 20 + 1 / 80)),
            0.8649,
            "arm 1, fold split",
        )
    ]
    assert not reading([40, 60])
    weights[::10] = 11
    bias = weights.std() / weights.mean() * np.sqrt(2 / 10)
    assert reading([10, 10], False)[-1] == Caution(
        "thin_data", "few_rows", float(bias), 0.65, "arm 1, fold bias"
    )
    weights[:] = 1
    assert not reading([10, 10], False)


@pytest.mark.parametrize("rare", [6, 60])
def test_longitudinal_policy_half(rare: int) -> None:
    """Read the rare policy cell even when the pooled follower count is large."""
    import pandas as pd

    from cleverly.interventions import Stochastic
    from cleverly.longitudinal import LTMLE, DynamicRegimen
    from tests.discrete_law_longitudinal import CellMeans
    from tests.discrete_law_longitudinal_multivalue import CellProbabilities

    def mix(frame: pd.DataFrame) -> np.ndarray:
        return np.tile([0.5, 0.3, 0.2], (len(frame), 1))

    plan = DynamicRegimen("mix", (Stochastic(mix, "q", density_kind="known"),))
    frame = pd.DataFrame(
        {
            "X": np.arange(2000) % 2,
            "A": np.repeat([0, 1, 2], [1200, 800 - rare, rare]),
            "Y": np.arange(2000) // 2 % 2,
        }
    )
    fit = LTMLE(
        {"mix": plan, "never": 0},
        reference="never",
        n_folds=1,
        outcome_learner=CellMeans(),
        pseudo_learner=CellMeans(),
        treatment_learner=CellProbabilities(),
        g_bounds=(0.0001, 1.0),
        simultaneous=False,
    ).fit(frame, outcome="Y", baseline=["X"], treatment=["A"], time_varying=[[]])
    for name, item in fit.estimates.items():
        found = [v for v in item.cautions if v.code == "poor_overlap"]
        if rare == 6 and "mix" in name:
            expected = 3 * (1 + (0.25 / 0.6 + 0.09 / 0.397) / (0.04 / 0.003))
            assert len(found) == 1
            assert found[0].where == "ey_regimen[mix], visit 1" and found[0].line == 12
            assert found[0].count == pytest.approx(expected)
        else:
            assert not found


def test_bootstrap_losses_by_source() -> None:
    from cleverly.inference.bootstrap import BootstrapResult
    from cleverly.inference.results import _finalize_bootstrap

    a = level()

    def marks(failed: int, incomplete: int, nonfinite: int) -> tuple[Caution, ...]:
        kept = np.linspace(0.2, 0.6, 20)
        boot = BootstrapResult(
            {"one": kept}, len(kept) + failed + incomplete + nonfinite, failed, "iid"
        )
        drawn = boot.interval("one", 0.05)
        summary = _finalize_bootstrap(
            a.support, "percentile", 0.05, boot, drawn, "one", incomplete=incomplete
        )
        assert not a.with_bootstrap(summary).cautions
        return summary.cautions

    x = Caution("not_solved", "not_solved", 1, 0, "failed refits")
    y = Caution("not_solved", "not_solved", 2, 0, "incomplete inputs")
    z = Caution("not_solved", "not_solved", 3, 0, "nonfinite draws")
    assert marks(1, 2, 3) == (x, y, z)
    assert marks(0, 2, 3) == (y, z)
    assert marks(1, 0, 3) == (x, z)
    assert marks(1, 2, 0) == (x, y)
    assert not marks(0, 0, 0)


def test_longitudinal_rule_half() -> None:
    """At 1% treatment in the rare group a rule and its contrast read the rare cell."""
    import pandas as pd

    from cleverly.longitudinal import LTMLE, DynamicRegimen
    from tests.discrete_law_longitudinal import CellMeans
    from tests.discrete_law_longitudinal_multivalue import CellProbabilities

    def rule(frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(frame["X"])

    plan = DynamicRegimen("rule", (rule,), rule_kind="known")
    for rare in (2, 100):
        x = np.arange(2000)
        frame = pd.DataFrame(
            {
                "X": (x < 200).astype(int),
                "A": np.repeat([1, 0, 1, 0], [rare, 200 - rare, 900, 900]),
                "Y": x % 2,
            }
        )
        fit = LTMLE(
            {"rule": plan, "never": 0},
            reference="never",
            n_folds=1,
            outcome_learner=CellMeans(),
            pseudo_learner=CellMeans(),
            treatment_learner=CellProbabilities(),
            g_bounds=(0.0001, 1.0),
            simultaneous=False,
        ).fit(frame, outcome="Y", baseline=["X"], treatment=["A"], time_varying=[[]])
        for item in fit.estimates.values():
            found = [v for v in item.cautions if v.code == "poor_overlap"]
            if rare == 2 and "rule" in item.name:
                assert len(found) == 1 and found[0].where == "ey_regimen[rule], visit 1"
                assert found[0].line == 12 and found[0].count == pytest.approx(1.18)
            else:
                assert not found


def test_annotations_survive_rebuild_and_narrowing() -> None:
    from types import SimpleNamespace

    from cleverly.estimators.two_phase import _mapped
    from cleverly.longitudinal.estimator import _with_level_findings
    from cleverly.study import _narrow_bands

    x = Caution("thin_data", "few_rows", 9, 10, "one")
    y = Caution("thin_data", "few_events", 7, 10, "two")
    z = Caution("thin_data", "few_rows", 6, 10, "three")
    for mark in ((), (x,)):
        one = replace(level(), cautions=mark)
        two = replace(level("two"), cautions=(y,), influence_curve=np.roll(one.influence_curve, 1))
        three = replace(level("three"), cautions=(z,))
        contrast = _with_level_findings(replace(level("difference"), scale="difference"), one, two)
        assert contrast.components is None
        assert contrast.cautions == (*mark, y)
        parts = {"one": one, "two": two, "three": three}
        rebuilt = _mapped(parts, lambda curve: curve * 2, 200, None)
        assert rebuilt["one"].cautions == mark
        band = simultaneous_bands(parts, random_state=71304987)
        assert band is not None and band.cautions == (*mark, y, z)
        narrowed = _narrow_bands(
            SimpleNamespace(simultaneous=band, data=SimpleNamespace(cluster=None)),
            {"one": one, "two": two},
            SimpleNamespace(),
        )
        assert narrowed is not None and narrowed.cautions == (*mark, y)


def test_bootstrap_annotations_are_not_cache_inputs() -> None:
    from cleverly._assessment_cache import _exact
    from cleverly.inference.bootstrap import BootstrapResult

    draws = np.linspace(0.2, 0.6, 20)
    raw = BootstrapResult({"one": draws}, 20, 0, "iid")
    original = raw.interval("one", 0.05)
    mark = Caution("not_solved", "not_solved", 1, 0, "failed refits")
    a = raw._with_marks({"one": original})
    b = raw._with_marks({"one": replace(original, cautions=(mark,), assumptions=("rate",))})
    assert not a.interval("one", 0.05).cautions
    assert b.interval("one", 0.05).cautions == (mark,)
    assert _exact(a, frozenset()) == _exact(b, frozenset())
    assert _exact_replay_equal(a, b) and repr(a) == repr(b)
    assert not _exact_replay_equal(a, replace(b, n_failed=1))


def test_retarget_persistence_and_refit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    import cleverly
    from cleverly.estimators import TMLE
    from cleverly.inference import thin_data

    n = 2000
    x = np.arange(n)
    a = x % 2
    frame = pd.DataFrame({"A": a, "X": x % 7, "Y": np.where(a == 1, x // 2 >= 9, x // 2 % 2)})
    model = TMLE(
        cross_fit=False,
        simultaneous=False,
        estimands=("ey1", "ey0", "ate"),
        outcome_learner=DummyClassifier(strategy="prior"),
        treatment_learner=DummyClassifier(strategy="prior"),
        missingness_learner=DummyClassifier(strategy="prior"),
        random_state=71304987,
    )
    fit = model.fit(
        frame, outcome="Y", treatment="A", covariates=["X"], treatment_probabilities=np.full(n, 0.5)
    ).single()
    mark = Caution("thin_data", "few_events", 9, 10, "arm 1")
    saved = cleverly.load(fit.save(tmp_path / "fit.joblib"))
    assert mark in saved.estimates["ey1"].cautions
    assert mark not in saved.estimates["ey0"].cautions
    names = ("ey1", "ey0", "ate")

    def target() -> dict[str, ParameterEstimate]:
        return model.retarget(fit.data, fit.nuisance, estimands=names)[0]

    assert mark in target()["ey1"].cautions
    monkeypatch.setattr(thin_data, "rarer_events", lambda y: 10)
    assert mark not in target()["ey1"].cautions

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("bootstrap counts")

    monkeypatch.setattr(thin_data, "rarer_events", forbidden)
    assert set(model._bootstrap_point_estimates(fit.data, None, names)) == set(names)


@pytest.mark.parametrize("option", ["weights", "strata", "cluster", "missing", "multi"])
def test_observed_arm_counts_across_designs(option: str) -> None:
    """Ten versus nine observed failures in the last arm, before and after retargeting."""
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    from cleverly.estimators import TMLE

    k = 3 if option == "multi" else 2
    x = np.arange(k * 800)
    a = x % k
    row = x // k
    names: tuple[EstimandName, ...] = ("ey",) if k == 3 else ("ey0", "ey1", "ate")
    model = TMLE(
        cross_fit=False,
        simultaneous=False,
        estimands=names,
        outcome_learner=DummyClassifier(strategy="prior"),
        treatment_learner=DummyClassifier(strategy="prior"),
        missingness_learner=DummyClassifier(strategy="prior"),
        random_state=71304987,
    )
    for failures in (9, 10):
        y = np.where(a == k - 1, row >= failures, row % 2).astype(float)
        if option == "strata":
            y[row >= 400] = row[row >= 400] % 2
        observed = (row % 10 != 9) | (row < 20)
        if option == "missing":
            y[~observed] = np.nan
        frame = pd.DataFrame(
            {
                "A": a,
                "X": row % 7,
                "Y": y,
                "W": 1 + row % 3,
                "S": row // 400,
                "D": observed.astype(int),
                "J": row // 4,
            }
        )
        options: dict[str, dict[str, Any]] = {
            "weights": {"weights": "W"},
            "strata": {"strata": ["S"]},
            "cluster": {"id": "J"},
            "missing": {"delta": "D"},
            "multi": {},
        }
        kwargs = options[option]
        fit = model.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["X", "S"] if option == "strata" else ["X"],
            **kwargs,
        ).single()
        retargeted = model.retarget(fit.data, fit.nuisance, estimands=names)[0]
        for report in (fit.estimates, retargeted):
            events = {
                v
                for est in report.values()
                for v in est.cautions
                if v.code == "few_events" and v.where == f"arm {k - 1}"
            }
            mark = Caution("thin_data", "few_events", 9, 10, f"arm {k - 1}")
            assert (mark in events) == (failures == 9)


def test_isolated_weighted_fold_bias() -> None:
    from cleverly.inference._readings import fold_findings

    groups = list(np.arange(400).reshape(10, 40))
    arm = np.ones(400, bool)
    w = np.ones(400)
    w[::10] = 11
    # Each Kish count is 40/3.25 > 10. No fold is smaller than any other.
    assert fold_findings("control", groups, w, None, arm, update=True) == [
        Caution("thin_data", "few_rows", 0.75, 0.65, "control, fold bias")
    ]
    assert not fold_findings("control", groups, np.ones(400), None, arm, update=True)


def test_record_checks_are_distinct() -> None:
    from cleverly.inference._hidden import Node, PolicyRecord, Population
    from cleverly.inference._readings import read_record

    def check(raw: np.ndarray, bound: float, se: float) -> tuple[list[Caution], list[str]]:
        n = len(raw)
        g = raw[:, None]
        node = Node(np.zeros(n, int), np.maximum(g, bound), g, np.ones(n, bool))
        pop = Population(
            np.arange(n), np.ones(n), np.arange(n, dtype=float) % 2.0, (1, None), (node,)
        )
        rec = PolicyRecord(pop, (np.ones_like(g),), (np.full_like(g, 0.5),), ())
        return read_record(rec, "treatment", se, 1.0, True, None)

    equal = np.full(100, 0.5)
    items, notes = check(equal, 0.0, 0.01)
    assert not notes and len(items) == 1
    assert items[0] == Caution("thin_data", "poor_overlap", 2.0, 1, "treatment", 0.02)
    assert check(equal, 0.0, 0.02) == ([], [])
    raw = np.repeat([0.01, 0.5], [120, 880])
    assert check(raw, 0.0, 0.2) == (
        [Caution("thin_data", "poor_overlap", 0.688, 12, "treatment")],
        [],
    )
    assert check(np.full(1000, 0.5), 0.0, 0.2) == ([], [])
    items, notes = check(np.full(400, 0.1), 0.3, 0.1)
    assert not notes and len(items) == 1
    assert (items[0].code, items[0].where, items[0].line) == ("limits_bind", "treatment", 0.65)
    assert items[0].count == pytest.approx(10 / 3)
    assert check(np.full(400, 0.1), 0.1, 0.1) == ([], [])
    assert "poor_overlap not checked in full for treatment." in check(equal, 0.0, 0.0)[1]


def test_tail_and_unread_arm() -> None:
    from cleverly.inference._readings import design, rows

    a = level()
    curve = np.zeros(a.n)
    curve[:4] = [1.0, -1.0, 1.0, -1.0]
    thin = design(replace(a, influence_curve=curve), None, False)
    assert thin.cautions == (Caution("thin_data", "heavy_tail", 4, 10, "one"),)
    assert not design(a, None, False).cautions
    unread = rows(a, float("nan"), 160, "arm 0")
    assert not unread.cautions and unread.assumptions == ("few_rows not checked for arm 0.",)
    assert not rows(a, 160, 160, "arm 0").assumptions


def test_derived_inside_each_draw() -> None:
    from cleverly.inference.results import median_derived

    x = Caution("thin_data", "few_events", 9, 10, "one")
    y = Caution("thin_data", "few_events", 8, 10, "zero")
    one = level()
    zero = replace(level("zero"), psi=0.3, influence_curve=np.roll(one.influence_curve, 1))
    plain = {"one": one, "zero": zero}
    left = {**plain, "one": replace(one, cautions=(x,))}
    right = {**plain, "zero": replace(zero, cautions=(y,))}

    # No input median crosses. A contrast within each draw crosses in two of four.
    def read(draws: list[dict[str, ParameterEstimate]]) -> tuple[Caution, ...]:
        return median_derived(
            draws, lambda parts: smooth_contrast(parts, lambda p: p[0] - p[1], list(parts), n=200)
        ).cautions

    assert read([plain, plain, left, right]) == (y,)
    assert not read([plain, plain, left, plain])
    assert not read([plain, plain, right])


def test_bootstrap_band_reads_only_its_members() -> None:
    from cleverly.inference.bootstrap import BootstrapResult, bootstrap_band

    x = Caution("not_solved", "not_solved", 1, 0, "failed refits")
    y = Caution("thin_data", "few_events", 9, 10, "three")
    draws = {name: np.linspace(0.2, 0.6, 100) for name in ("one", "two", "three")}
    boot = BootstrapResult(draws, 100, 0, "iid", {key: np.full(100, 0.02) for key in draws})
    for expected in ((x,), ()):
        marked = boot._with_marks(
            {
                "one": replace(boot.interval("one", 0.05), cautions=expected),
                "three": replace(boot.interval("three", 0.05), cautions=(y,)),
            }
        )
        band = bootstrap_band(
            marked, {"one": 0.4, "two": 0.4}, {"one": 0.02, "two": 0.02}, alpha=0.05
        )
        assert band is not None and band.cautions == expected


@pytest.mark.parametrize(("name", "arm"), [("att", 1), ("atc", 0)])
def test_conditional_fold_centring(name: str, arm: int) -> None:
    import pandas as pd

    from cleverly.data import CausalData
    from cleverly.estimators.tmle import _conditional_centring
    from cleverly.inference._readings import fold_findings

    x = np.arange(80)
    a = np.where(x % 40 < 9, arm, 1 - arm)
    frame = pd.DataFrame({"A": a, "Y": x % 2, "X": x % 7})
    data = CausalData.from_frame(frame, treatment="A", outcome="Y", covariates=["X"])
    scores = {0.0: np.full(len(x), 0.5), 1.0: np.full(len(x), 0.5)}
    for known in (False, True):
        mass = _conditional_centring(data, [name], 0.0, scores if known else None)[name]
        marks = fold_findings(
            name, list(x.reshape(2, 40)), mass, None, np.ones(len(x), bool), update=False
        )
        assert marks == (
            []
            if known
            else [Caution("thin_data", "few_rows", 9, 10, f"{name}, fold {j}") for j in (1, 2)]
        )


def test_bootstrap_worker_omits_counts_on_each_draw() -> None:
    from cleverly.inference._readings import rows
    from cleverly.inference.bootstrap import _BootstrapDesign, _BootstrapDraw, _run_draws

    original = level()

    def refit(draw: _BootstrapDraw) -> dict[str, tuple[float, float]]:
        fitted = rows(original, 9, 10, "arm 1")
        return {"one": (float(len(fitted.cautions)), fitted.std_error)}

    draws = tuple(
        _BootstrapDraw(j, 71304987, np.random.SeedSequence([71304987, j])) for j in range(2)
    )
    result = _run_draws(_BootstrapDesign(draws, "iid", None, None), refit, 2, 1, None)
    np.testing.assert_array_equal(result.draws["one"], np.zeros(2))
    assert rows(original, 9, 10, "arm 1").cautions == (
        Caution("thin_data", "few_rows", 9, 10, "arm 1"),
    )


def _rare_group():
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(1)
    x = rng.binomial(1, 0.04, 6000)
    a = rng.binomial(1, np.where(x, 0.01, 0.5))
    frame = pd.DataFrame({"X": x * 1.0, "A": a, "Y": rng.binomial(1, 0.1 + 0.55 * x * a)})
    return frame, {
        "outcome_learner": LogisticRegression(C=1e6),
        "treatment_learner": LogisticRegression(C=1e6),
        "random_state": 1,
        "g_bounds": (0.05, 0.95),
    }


def _plan_counts(c, g):
    """Interpolate cumulative sums at the ends of complete tie blocks."""

    def upto(key, used, wanted, cut):
        order = np.argsort(-key, kind="stable")
        ranked = key[order]
        end = np.r_[np.flatnonzero(ranked[1:] < ranked[:-1] * (1 - 1e-9)), len(g) - 1]
        return np.interp(
            cut, np.r_[0, used[order].cumsum()[end]], np.r_[0, wanted[order].cumsum()[end]]
        )

    mass = c * c * g
    return upto(mass, mass, g, mass.sum() / 2), upto(c, g, np.ones(len(g)), 1) / len(g)


@pytest.mark.parametrize("route", ["tmle", "uncalibrated", "adaptive", "one_step", "dr", "long"])
def test_fitted_counts_follow_targeting(route, monkeypatch):
    """The variance calibration can merge away the whole rarely treated group."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.estimators import DRTMLE, TMLE, AdaptiveIPTW
    from cleverly.inference import _readings
    from cleverly.learners import GLM
    from cleverly.longitudinal import LTMLE

    frame, options = _rare_group()
    raw = (
        LogisticRegression(C=1e6)
        .fit(frame[["X"]].to_numpy(), frame.A)
        .predict_proba(frame[["X"]].to_numpy())[:, 1]
    )
    limited = np.clip(raw, 0.05, 0.95)
    observed = {}
    original = _readings.overlap_cautions

    def capture(where, f, s, share=None):
        if f is not None:
            observed[where] = (f, s)
        return original(where, f, s, share)

    monkeypatch.setattr(_readings, "overlap_cautions", capture)
    name, diff, place = "ey1", "ate", "arm 1"
    if route == "long":
        fit = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            n_folds=1,
            pseudo_learner=GLM(),
            simultaneous=False,
            **{**options, "g_bounds": (0.05, 1.0)},
        ).fit(frame, outcome="Y", baseline=["X"], treatment=["A"], time_varying=[[]])
        name, diff = "ey_regimen[always]", "ate_regimen[always vs never]"
        place = name + ", visit 1"
    else:
        options.update(cross_fit=False, estimands=("ey1", "ey0", "ate"))
        if route in ("adaptive", "one_step"):
            solve = AdaptiveIPTW._solve_key

            def record(self, *args, **kwargs):
                part = solve(self, *args, **kwargs)
                if part.spec.owner == 1 and route == "adaptive":
                    limited[:] = part.mechanism
                return part

            monkeypatch.setattr(AdaptiveIPTW, "_solve_key", record)
            method = AdaptiveIPTW(
                **options, **({"form": "one_step"} if route == "one_step" else {})
            )
        elif route == "dr":
            method = DRTMLE(
                reduced_outcome_learner=LinearRegression(),
                reduced_mechanism_residual_learner=LinearRegression(),
                **options,
            )
        else:
            method = TMLE(calibrate_propensity=route != "uncalibrated", **options)
        fit = method.fit(frame, outcome="Y", covariates=["X"], treatment="A").single()
    mean = fit.estimates[name]
    half, share = _plan_counts(1 / limited, raw)
    shift = share / mean.plugin_std_error
    assert observed[place] == pytest.approx((half, shift), rel=0.005)
    for key in (name, diff):
        marks = {v.code: v for v in fit.estimates[key].cautions if v.where in (place, name)}
        assert marks["poor_overlap"].count == pytest.approx(shift, rel=0.005)
        assert marks["limits_bind"].count > 0.65


def test_retention_under_requested_arm():
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    from cleverly.learners import GLM
    from cleverly.longitudinal import LTMLE

    class Cells(LogisticRegression):
        def features(self, x):
            x = np.asarray(x, float)
            return np.c_[x, x[:, 0] * x[:, 1]] if x.shape[1] > 1 else x

        def fit(self, x, y, sample_weight=None):
            return super().fit(self.features(x), y, sample_weight)

        def predict_proba(self, x):
            return super().predict_proba(self.features(x))

    r = np.random.default_rng(5)
    x = r.binomial(1, 0.05, 2000)
    a = r.binomial(1, 0.1, len(x))
    seen = r.binomial(1, np.where(a, np.where(x, 0.3, 0.9), 0.95))
    frame = pd.DataFrame(
        {
            "X": x * 1.0,
            "A": a,
            "C": seen,
            "Y": np.where(seen, r.binomial(1, 0.2 + 0.2 * x * a), np.nan),
        }
    )
    fit = LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        n_folds=1,
        outcome_learner=Cells(C=1e6),
        pseudo_learner=GLM(),
        treatment_learner=LogisticRegression(C=1e6),
        censoring_learner=Cells(C=1e6),
        simultaneous=False,
        random_state=1,
        g_bounds=(1e-4, 1.0),
    ).fit(frame, outcome="Y", baseline=["X"], treatment=["A"], censoring=["C"], time_varying=[[]])
    plan = next(p for p in fit.fits.values() if p.regimen.label == "always")
    mean = fit.estimates["ey_regimen[always]"]
    half, share = _plan_counts(1 / plan.cumulative[:, 0], plan.cumulative_unbounded[:, 0])
    mark = next(m for m in mean.cautions if m.code == "poor_overlap")
    assert mark.where == mean.name + ", visit 1"
    assert mark.count == pytest.approx(share / mean.plugin_std_error)
    assert half > 12


def test_natural_policy_stays(monkeypatch):
    import pandas as pd

    from cleverly.inference import thin_data
    from cleverly.interventions import Stochastic
    from cleverly.learners import GLM
    from cleverly.longitudinal import LTMLE, DynamicRegimen

    rng = np.random.default_rng(3)
    n = 2000
    frame = pd.DataFrame(
        {
            "X": rng.normal(size=n),
            "A": rng.binomial(1, 0.5, n),
            "B": rng.binomial(1, 0.5, n),
            "Y": rng.binomial(1, 0.3, n),
        }
    )
    choice = Stochastic(lambda f: np.tile([0.5, 0.5], (len(f), 1)), "q", density_kind="known")
    plan = DynamicRegimen("nat", (choice, choice))
    measured = []
    original = thin_data.stay_chance

    def record(h, g, later=1.0):
        value = original(h, g, later)
        measured.append((len(h), value))
        return value

    monkeypatch.setattr(thin_data, "stay_chance", record)
    LTMLE(
        {"nat": plan, "never": 0},
        reference="never",
        n_folds=1,
        outcome_learner=GLM(),
        pseudo_learner=GLM(),
        treatment_learner=GLM(),
        simultaneous=False,
        random_state=1,
    ).fit(frame, outcome="Y", baseline=["X"], treatment=["A", "B"], time_varying=[[], []])
    assert sum(size == n and np.isclose(value, 1) for size, value in measured) == 2


def test_cluster_order_and_weighted_chances():
    import pandas as pd

    from cleverly.estimators import TMLE
    from cleverly.inference._readings import _cluster_cells

    _, options = _rare_group()
    options["g_bounds"] = (0.01, 0.99)
    r = np.random.default_rng(8)
    cluster = np.repeat(np.arange(80), 12)
    a = np.repeat(r.binomial(1, 0.5, 80), 12)
    x = r.normal(size=len(a))
    frame = pd.DataFrame(
        {"X": x, "A": a, "id": cluster, "Y": r.binomial(1, 1 / (1 + np.exp(-x + 0.3 * a)))}
    )

    def read(data):
        mean = (
            TMLE(cross_fit=False, estimands=("ey1", "ey0", "ate"), **options)
            .fit(data, id="id", outcome="Y", treatment="A", covariates=["X"])
            .single()["ey1"]
        )
        return next(
            v.count for v in mean.cautions if v.code == "poor_overlap" and v.where == "arm 1"
        )

    assert read(frame) == pytest.approx(read(frame.sample(frac=1, random_state=1)))
    codes = np.zeros(2, dtype=int)
    _, g, _ = _cluster_cells(
        codes, codes, codes, np.array([1.0, 3.0]), np.array([0.2, 0.6]), np.ones(2)
    )
    assert g == pytest.approx([0.5])


def _arm_marks(item):
    return {
        m
        for m in item.cautions
        if m.code in ("poor_overlap", "limits_bind") and m.where.startswith("arm ")
    }


def test_weighted_contrast_final_marks():
    from cleverly.estimators import TMLE

    data, options = _rare_group()
    data["w"] = np.where(data.X, 3.0, 1.0)
    f = (
        TMLE(cross_fit=False, estimands=("ey1", "ey0", "ate"), **options)
        .fit(data, outcome="Y", treatment="A", covariates=["X"], weights="w")
        .single()
    )
    assert _arm_marks(f["ey1"])
    assert _arm_marks(f["ate"]) == _arm_marks(f["ey1"]) | _arm_marks(f["ey0"])


def test_variance_replacement_without_labels():
    from cleverly.estimators import TMLE
    from cleverly.inference.cluster_jackknife import jackknife_estimates

    data, options = _rare_group()
    data["id"] = np.arange(len(data)) // 10
    mean = (
        TMLE(cross_fit=False, estimands=("ey1",), **options)
        .fit(data, id="id", outcome="Y", treatment="A", covariates=["X"])
        .single()["ey1"]
    )
    for scale in (1e-6, 0.05):
        draws = [(i, {"ey1": replace(mean, psi=mean.psi + scale * i)}, "") for i in range(4)]
        item = jackknife_estimates({"ey1": mean}, draws)["ey1"]
        if scale == 0.05:
            assert not _arm_marks(item)
        else:
            for mark in _arm_marks(mean):
                updated = next(m for m in _arm_marks(item) if m.code == mark.code)
                assert updated.count == pytest.approx(
                    mark.count * mean.plugin_std_error / item.plugin_std_error
                )
            assert len(_arm_marks(item)) == 2


def test_score_distance():
    from cleverly._cautions import merge

    for code in ("not_solved", "few_rows"):
        a, b = [
            Caution("not_solved" if code == "not_solved" else "thin_data", code, v, 0.01, "fit")
            for v in (0.02, 0.5)
        ]
        assert merge((a, b)) == merge((b, a)) == (b,)


def test_one_score_and_one_count_per_arm(monkeypatch):
    import importlib
    from types import SimpleNamespace
    from unittest.mock import Mock

    from cleverly.inference import thin_data

    tmle = importlib.import_module("cleverly.estimators.tmle")
    rows = [
        SimpleNamespace(name=str(j), score=v, threshold=0.01, kind="score", passed=False)
        for j, v in enumerate((0.02, 0.5))
    ]
    monkeypatch.setattr(tmle, "_score_equations", lambda *_: SimpleNamespace(rows=rows))
    monkeypatch.setattr(tmle, "score_reason", lambda *_: "failed")
    count = Mock(wraps=thin_data.half_weight_followers)
    monkeypatch.setattr(thin_data, "half_weight_followers", count)
    data, options = _rare_group()
    fit = (
        tmle.TMLE(cross_fit=False, estimands=("ey1", "ey0", "ate"), **options)
        .fit(data, outcome="Y", treatment="A", covariates=["X"])
        .single()
    )
    assert count.call_count == 2
    for item in fit.estimates.values():
        assert [(m.where, m.count) for m in item.cautions if m.code == "not_solved"] == [("1", 0.5)]
