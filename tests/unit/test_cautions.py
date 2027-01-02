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
    assert repr(a) != repr(b) and "†" in repr(b) and "few_events" not in repr(b)
    assert str(a.summary()) != str(b.summary()) and "†" in str(b.summary())
    assert b.to_dict()["caution_counts"][0]["count"] == 9
    assert b.to_dict()["assumptions"] == ["rate"]

    def numbers(item: ParameterEstimate) -> dict:
        return {
            k: v
            for k, v in item.to_dict().items()
            if k not in {"cautions", "caution_counts", "assumptions"}
        }

    np.testing.assert_equal(numbers(a), numbers(b))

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
    expected = (
        (Caution("thin_data", "few_events", 9, 10, "arm 1", non_events=True),)
        if missing == 9
        else ()
    )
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
            assert found[0].where == "plan mix up to visit 1" and found[0].line == 12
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
                assert len(found) == 1 and found[0].where == "plan rule up to visit 1"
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
    mark = Caution("thin_data", "few_events", 9, 10, "arm 1", non_events=True)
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
            mark = Caution("thin_data", "few_events", 9, 10, f"arm {k - 1}", non_events=True)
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


@pytest.mark.parametrize("longitudinal", [False, True])
def test_final_divisor_in_both_directions(longitudinal: bool) -> None:
    from cleverly._cautions import _Reading
    from cleverly.inference.cluster_jackknife import jackknife_estimates
    from cleverly.interventions.learned import mean_over_splits

    where = "always, visit 1" if longitudinal else "arm 1"
    place = "always" if longitudinal else where
    r = _Reading(where, 25, 0.02, 1.0, 0.015, place)
    a = replace(level(), n_clusters=20, _readings=(r,))
    b = replace(level("diff"), scale="difference", n_clusters=20, _readings=(r,))
    raw = {"one": a, "diff": b}
    assert {m.code for m in a.cautions} == {"limits_bind"}
    assert _exact_replay_equal(a, replace(a, _readings=(), cautions=()))
    assert a._cache_token().keys() == level()._cache_token().keys()
    reports = []
    for se in (0.01, 0.04, 0.01):
        draws = [
            (
                i,
                {k: replace(v, psi=v.psi + (-1) ** i * se / np.sqrt(19)) for k, v in raw.items()},
                "",
            )
            for i in range(20)
        ]
        report = jackknife_estimates(raw, draws)
        for item in report.values():
            assert item.std_error == pytest.approx(se)
            marks = {m.code: m.count for m in item.cautions}
            assert marks == (
                pytest.approx({"limits_bind": 1.5, "poor_overlap": 2}) if se < 0.02 else {}
            )
        reports.append({"one": report["one"]})
    for order in (reports, reports[1:] + reports[:1]):
        expected = tuple(sorted(reports[0]["one"].cautions, key=lambda item: item.code))
        assert median_estimates(order)["one"].cautions == expected
        assert mean_over_splits(order, variance=lambda curve: 0.04**2)["one"].cautions == expected
    assert not replace(a, variance=0).cautions
    assert len(replace(a, variance=0).assumptions) == 2
    assert replace(replace(a, variance=0), variance=a.variance).assumptions == ()


@pytest.mark.parametrize("structural", [False, True])
def test_fitted_band_members(structural: bool) -> None:
    from tests.unit.test_band_exports import _blip, _structural, _with_band

    result = _with_band(_structural() if structural else _blip())
    members = list(result.simultaneous.bands)
    marks = [Caution("thin_data", "few_events", 5 + j, 10, k) for j, k in enumerate(members)]
    for omit in (False, True):
        parts = {
            k: replace(result.estimates[k], cautions=() if omit and j == 0 else (marks[j],))
            for j, k in enumerate(members)
        }
        band = simultaneous_bands(
            parts, n_replicates=200, random_state=71304987, band_reference="t"
        )
        assert band.cautions == tuple(marks[int(omit) :])


def test_side_reports_are_independent() -> None:
    from cleverly.datasets import make_binary_outcome
    from cleverly.estimators.tmle import _carry_cell_status
    from tests.conftest import fast_tmle

    frame = make_binary_outcome(n=501, seed=71304987)[0]
    fit = (
        fast_tmle(n_folds=5, cv_evaluation=True, estimands=("ey0", "ey1", "ate"))
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )
    detail = fit.cv_targeting
    pooled, folded = detail.pooled["ey1"], detail.fold_evaluated["ey1"]
    assert pooled._readings and folded._readings
    for x, y in ((pooled, folded), (folded, pooled)):
        mark = Caution("thin_data", "few_events", 3, 10, "side only")
        changed = replace(
            x, cautions=(*x.cautions, mark), assumptions=(*x.assumptions, "side only")
        )
        result = _carry_cell_status({"ey1": y}, {"ey1": changed})["ey1"]
        assert result.cautions == y.cautions and result.assumptions == y.assumptions
        assert result._readings == y._readings


def test_adjustments_are_column_local() -> None:
    from tests.unit.summary_fixtures.point_methods import exposure_ranking

    for method in ("bh", "max_t"):
        fit = exposure_ranking(adjustment=method)
        assert any(v.code == "experimental" for v in fit.adjusted_cautions) == (method == "bh")
        assert any("0.08" in text for text in fit.adjusted_assumptions) == (method == "max_t")
        assert not any(v.code == "experimental" for e in fit.entries for v in e.estimate.cautions)
        for n in (3999, 4000):
            adjusted = replace(fit, facts=replace(fit.facts, n=n))
            assert any("0.08" in note for note in adjusted.adjusted_assumptions) == (
                method == "max_t" and n < 4000
            )


def test_top_counts_and_block_edges() -> None:
    from cleverly.targeting_curves import targeting_fit
    from tests.unit.test_targeting_curves import _exact

    fit, data, score = _exact()
    for tied in (True, False):
        s = score if tied else np.arange(len(score), dtype=float)
        curve = targeting_fit(
            fit,
            data,
            {"S": s},
            pair=(1.0, 0.0),
            grid=[0.1, 0.15, 0.2, 0.5],
            groups=2,
            n_half_samples=20,
            random_state=71304987,
        )
        assert [m.count for m in curve.cautions if m.code == "few_rows"] == pytest.approx([60, 80])
        assert any("0.75" in s for s in curve.assumptions) == tied
        assert any("edge" in s for s in curve.assumptions) == tied


def test_hidden_variance_rebuild() -> None:
    from tests.unit.test_correlated_contrast_interval import _pair
    from tests.unit.test_hidden_flag import _two

    for factor in (1.2, 1.5):
        item = _two(factor)
        assert any(v.where == "hidden variance" for v in item.cautions) == (factor > 1.3)
        removed = replace(item, components=None)
        assert not any(v.where == "hidden variance" for v in removed.cautions)
        assert not any("unseen outcomes" in s for s in removed.assumptions)
    a, b = _pair().components
    for missing in (False, True):
        ratio = ratio_contrast(
            {"a": a, "b": replace(b, _record=None) if missing else b}, "a", "b", n=100, name="ratio"
        )
        assert any("few_events not checked" in s for s in ratio.assumptions) == missing
        assert any(v.where == "hidden variance" for v in ratio.cautions) != missing


@pytest.mark.parametrize("changed", [23, 24])
def test_adaptive_policy_deciding_rows(changed: int) -> None:
    import pandas as pd

    from cleverly.interventions import Rule, Static
    from tests.unit._capability_sweep_support import _iptw

    x = np.arange(800)
    frame = pd.DataFrame({"W": (x < changed).astype(float), "A": x % 2, "Y": (x // 2) % 2})
    rule = Rule(lambda d: np.asarray(d["W"]), name="rule", rule_kind="known")
    fit = (
        _iptw(interventions=(Static(0.0, name="never"), rule))
        .fit(frame, outcome="Y", treatment="A", covariates=("W",))
        .single()
    )
    name = "ate_regime[rule vs never]"
    marks = [
        m.count
        for m in fit.estimates[name].cautions
        if m.code == "few_rows" and m.where == name and m.line == 24
    ]
    assert marks == ([23] if changed == 23 else [])


def test_score_span_has_its_own_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly import effect_curves as ec
    from tests.unit.test_score_assessment_tmle import six, six_scores

    fit, data, frame = six()
    real = ec._target_scores

    def target(*args: Any, **kwargs: Any) -> Any:
        result = real(*args, **kwargs)
        return replace(result, span={**result.span, "out_of_span": gap})

    monkeypatch.setattr(ec, "_target_scores", target)
    for gap in (0.0, 2 * ec._SPAN_NEGLIGIBLE):
        report = ec.score_assessment(fit, data, six_scores(frame), scale="log_ratio")
        for item in report.estimates.values():
            assert [
                v.count for v in item.cautions if v.code == "not_solved" and v.where == "score span"
            ] == ([gap] if gap else [])


def test_missing_exposure_check_and_mediation_setting() -> None:
    from cleverly.data.mediation_data import MediationData
    from cleverly.estimators import MediationTMLE
    from tests.unit._capability_sweep_support import _mediation_frame, _mediation_learners
    from tests.unit.test_mediation_incremental import _cached

    data = MediationData.from_design(
        _mediation_frame(confounder=False),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder=None,
    )
    for cross in (False, True):
        fit = MediationTMLE(
            functional="natural",
            cross_fit=cross,
            n_folds=5,
            random_state=71304987,
            **_mediation_learners(),
        ).fit(data)
        for e in fit.estimates.values():
            assert any(m.code == "same_rows" for m in e.cautions) != cross
            assert not any("incremental" in n for n in e.assumptions)
    for bound in (0.001, 0.49):
        fit = MediationTMLE(
            functional="natural",
            cross_fit=False,
            g_bounds=bound,
            random_state=71304987,
            **_mediation_learners(),
        ).fit(data)
        assert any(m.code == "limits_bind" for e in fit.estimates.values() for m in e.cautions) == (
            bound == 0.49
        )
    for e in _cached("with_z").estimates.values():
        assert any("poor_overlap" in n for n in e.assumptions)
        assert any(m.code == "same_rows" for m in e.cautions)


def test_unread_width_only_in_sample() -> None:
    from tests.unit.test_design_width import BrokenDeclaration, plain, quiet, tmle

    for cross in (False, True):
        item = quiet(
            tmle(cross_fit=cross, n_folds=5, outcome_learner=BrokenDeclaration()), plain(2000, 2)
        )["ate"]
        assert [m.count for m in item.cautions if m.code == "same_rows"] == (
            [] if cross else [None]
        )


def test_weight_declaration_on_a_fit() -> None:
    from cleverly.datasets import make_binary_outcome
    from tests.unit.test_estimated_weight_status import fit

    frame = make_binary_outcome(n=3000, seed=71304987)[0]
    frame["w"] = 1 + np.arange(len(frame)) % 2
    for estimated in (True, False):
        result = fit(frame, estimated=estimated)
        for item in result.estimates.values():
            assert any(m.code == "fixed_weights" for m in item.cautions) == estimated


def test_rule_assumption_is_local() -> None:
    from cleverly._support import RULE_ONE_TREATMENT, RULE_SELECTION
    from tests.unit._learned_rule_support import CovariatesOnly, fit, law_frame, outcome_learner

    for one_sided in (False, True):
        df = law_frame(2000, 71304987)
        report = fit(df, outcome_learner=CovariatesOnly() if one_sided else outcome_learner())
        assert bool(np.unique(report.nuisance.regimes.values[:, 1, 0]).size == 1) == one_sided
        for e in report.estimates.values():
            assert any(m.code == "experimental" for m in e.cautions)
            assert (
                bool({RULE_ONE_TREATMENT, RULE_SELECTION}.intersection(e.assumptions)) == one_sided
            )


def test_structural_sparse_and_dense() -> None:
    from tests.unit.test_structural_leverage import _fit, _frame

    for thin, folds, floor in ((8, 5, 0), (8, 5, 24), (8, 1, 40), (None, 5, 24)):
        frame = _frame(thin)
        settings: dict[str, Any] = {}
        if floor:
            frame["w"] = 1.0 + (np.arange(len(frame)) % 2) * 0.01
            settings["weights"] = "w"
        fit = _fit(frame, n_folds=folds, **settings)
        rows = [v for e in fit.estimates.values() for v in e.cautions if v.code == "few_rows"]
        assert bool(rows) == (thin is not None and floor > 0)
        assert all(v.count is not None and v.line == floor and v.count < floor for v in rows)


@pytest.mark.parametrize("method", ["linearized", "refit"])
def test_replicate_divisor(method: str) -> None:
    from cleverly.estimators import TMLE
    from tests.unit._capability_sweep_support import _linear_frame, _replicate_fit, linear_in_sample

    estimator = TMLE(
        **linear_in_sample(
            estimands=("ey0", "ey1", "ate"), replicate_variance=method, g_bounds=(0.4, 0.6)
        )
    )
    fit = _replicate_fit(estimator, _linear_frame(), "BRR")
    for name in ("ey0", "ey1"):
        e = fit[name]
        assert e.replicate is not None and e.supplies_inference
        (r,) = e._readings
        assert r.bias and r.bias > 0
        for part in (e, replace(e, variance=(r.bias / 0.5) ** 2), replace(e, variance=r.bias**2)):
            assert [m.count for m in part.cautions if m.code == "limits_bind"] == pytest.approx(
                [r.bias / part.std_error] if r.bias / part.std_error >= 0.65 else []
            )
        assert all(m in fit["ate"].cautions for m in e.cautions if m.code == "limits_bind")


def _ratio_witnesses(tmp_path: Path) -> Any:
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    import cleverly
    from cleverly.estimators import TMLE

    x = np.arange(800)
    a = x % 2
    data = pd.DataFrame({"W": x % 7, "A": a, "Y": np.where(a == 1, x // 2 >= 9, x // 2 % 2)})
    names: tuple[EstimandName, ...] = ("ey0", "ey1", "ey_obs", "rr", "paf")
    model = TMLE(
        cross_fit=False,
        simultaneous=False,
        outcome_learner=DummyClassifier(strategy="prior"),
        treatment_learner=DummyClassifier(strategy="prior"),
        estimands=names,
        random_state=71304987,
    )
    fitted = model.fit(data, outcome="Y", treatment="A", covariates=["W"]).single()
    loaded = cleverly.load(fitted.save(tmp_path / "ratios.joblib"))
    replay, _ = model.retarget(loaded.data, loaded.nuisance, estimands=names)
    for stage, report in (
        ("fit", fitted),
        ("loaded", loaded),
        ("retarget", replace(loaded, estimates=replay)),
    ):
        yield (
            stage,
            {
                "direct": report["rr"],
                "derived": report.ratio("ey1", "ey0"),
                "reversed": report.ratio("ey0", "ey1"),
                "shared": report.ratio("ey1", "ey_obs"),
                "shared reverse": report.ratio("ey_obs", "ey1"),
            },
        )


def test_interval_aliases_and_widening_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly.inference import skew_widened_ci
    from cleverly.inference.delta import reference_quantile

    def verify(e: ParameterEstimate) -> None:
        assert e.ci == e.plugin_interval
        assert any(m.code == "few_events" and m.count == 9 for m in e.cautions)

    saved = {}
    for stage, rows in _ratio_witnesses(tmp_path):
        assert rows["direct"].ci == pytest.approx(rows["derived"].ci)
        for name, e in rows.items():
            verify(e)
            if stage == "fit":
                saved[name] = (e.ci, e.cautions)
            if stage == "loaded":
                assert saved[name] == (e.ci, e.cautions)
            assert [(m.code, m.count) for m in saved[name][1] if m.code == "few_events"] == [
                (m.code, m.count) for m in e.cautions if m.code == "few_events"
            ]
            plain = tuple(
                np.exp(
                    e.inference_value
                    + np.array([-1.0, 1.0])
                    * (
                        reference_quantile(
                            e.alpha, e.effective_df if e.reads_skew_t else e._test_df()
                        )
                        * e.std_error
                        + e.residual_margin
                    )
                )
            )
            if name.startswith("shared"):
                assert e.interval_scale == "log_skew_t"
                assert e.ci == pytest.approx(
                    np.exp(
                        skew_widened_ci(
                            e.inference_value,
                            e.std_error,
                            e.alpha,
                            df=e.effective_df,
                            acceleration=e.acceleration,
                            margin=e.residual_margin,
                        )
                    )
                )
                assert not np.allclose(plain, e.ci)
                with monkeypatch.context() as patch:
                    patch.setattr(
                        ParameterEstimate,
                        "plugin_interval",
                        property(lambda self, value=plain: value),
                    )
                    with pytest.raises(AssertionError):
                        verify(e)
            else:
                assert e.interval_scale == "log" and e.ci == pytest.approx(plain)


def test_quadrature_on_a_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.test_continuous_msm_integral import WrongOutcome, fit, rule

    for nodes in (2, 32):
        with monkeypatch.context() as patch:
            result = fit(patch, the_rule=rule(nodes), outcome=WrongOutcome(wiggle=0.3))
        record = result.extra["msm_quadrature"]
        assert (record["shift"] > record["limit"]) == (nodes == 2)
        for item in result.estimates.values():
            assert [m.count for m in item.cautions if m.where == "quadrature"] == (
                [record["shift"]] if nodes == 2 else []
            )


def test_outcome_floor_on_a_fit() -> None:
    import pandas as pd

    from tests.unit.test_outcome_floor_fits import KnownClass, fit

    x = np.arange(20000)
    w = x % 2
    for k in (2, 100):
        flip = x // 2 < k
        data = pd.DataFrame({"y": w ^ flip, "a": (x // 2) % 2, "w": w})
        learner = KnownClass(lambda z: np.where(z[:, 1] > 0.5, 1 - 5e-5, 5e-5))
        result = fit(data, outcome_learner=learner, cross_fit=False)
        floor = result.fluctuations["mean"].outcome_floor
        assert bool(floor.few_events) == (k == 2)
        assert [m.count for m in result["ate"].cautions if m.where.endswith("outcome floor")] == (
            [floor.events] if k == 2 else []
        )


def test_learned_covariance_gap() -> None:
    from cleverly._support import NO_FOLD_COVARIANCE_REASON
    from tests.unit.test_learned_rule_fold_covariance_readers import NAME, _pair

    for i, result in enumerate(_pair()):
        item = result[NAME]
        assert any(m.code == "experimental" for m in item.cautions)
        assert (NO_FOLD_COVARIANCE_REASON in item.assumptions) == bool(i)


@pytest.mark.parametrize("name", ["learned_rule+strata", "optimal_rule+strata"])
def test_stratum_mixture_keeps_the_learning_gap(name: str) -> None:
    from tests.unit._capability_sweep_support import KINDS

    result = KINDS[name].fit()
    for item in result.estimates.values():
        if item.name.startswith(("ey_learned_rule", "ey_optimal_rule")):
            assert any(m.code == "experimental" for m in item.cautions)


def test_in_sample_reduced_dimension() -> None:
    from tests.unit.test_drtmle_flexible import Means, data, estimator

    for dimension in (4, 5):
        result = estimator(reduced_outcome_learner=Means(dimension)).fit(data(False)).single()
        for e in result.estimates.values():
            assert [m.count for m in e.cautions if m.where == "reduced regression qr"] == (
                [5] if dimension == 5 else []
            )


def test_policy_identity_and_missing_record() -> None:
    from tests.unit.test_correlated_contrast_interval import _pair

    fit = _pair()
    a, b = fit.components
    for same in (True, False):
        e = replace(fit, components=(a, replace(b, _record=a._record if same else b._record)))
        assert [m.count for m in e.cautions if m.where == "policy contrast"] == (
            [0] if same else []
        )
        assert not any("few_events not checked" in note for note in e.assumptions)
        missing = replace(e, components=(a, replace(b, _record=None)))
        assert not any(v.where == "policy contrast" for v in missing.cautions)
        assert sum("few_events not checked" in note for note in missing.assumptions) == 1


def test_concentrated_arm_leverage() -> None:
    from tests.unit.test_arm_leverage_derived import ArmLeverage, _count, _run

    for n in (1.5, 2.5):
        item = _run("ey1", _count(ArmLeverage.unit(n)))
        assert [m.count for m in item.cautions if m.where == "ey1 leverage"] == (
            [n] if n < 2 else []
        )


@pytest.mark.parametrize("cross", [False, True])
def test_continuous_bootstrap_gap(cross: bool) -> None:
    from tests.unit.test_continuous_survival_bootstrap import _engine, _fit, _frame

    result = _fit(_frame(), _engine(cross_fit=cross, n_bootstrap=4, simultaneous=True))
    gap = Caution("experimental", "experimental", None, None, "continuous-time bootstrap")
    for name, e in result.estimates.items():
        assert gap not in e.cautions and gap in e.bootstrap.cautions
        assert gap in result.bootstrap.interval(name, e.alpha).cautions
        assert not (
            {"cautions", "caution_counts", "assumptions"}
            & result.bootstrap._marks.get(name, {}).keys()
        )
    assert gap in result.bootstrap_band.cautions


def test_continuous_limits_by_regime(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.survival import longitudinal as engine
    from cleverly.survival import longitudinal_result as lr
    from tests.unit._capability_sweep_support import fit_continuous_longitudinal

    real = engine.build_result
    cap = lr.LONGITUDINAL_PAST_CAP_SHARE
    floor = lr.LONGITUDINAL_BOUNDED_SHARE

    def build(fit: Any, psis: Any, curves: Any, record: Any, **kwargs: Any) -> Any:
        updated = replace(
            record,
            past_cap_share=tuple(
                tuple(cap + (step if i == 0 else 0) for _ in shares)
                for i, shares in enumerate(record.past_cap_share)
            ),
            bounded_share=floor + step,
            visit_bound_share=step,
        )
        return real(fit, psis, curves, updated, jump_bounded=bool(step))

    monkeypatch.setattr(engine, "build_result", build)
    for step in (0.0, 0.001):
        result = fit_continuous_longitudinal()
        for name, e in result.estimates.items():
            places = {m.where for m in e.cautions if m.code in ("limits_bind", "not_solved")}
            expected = {"weight floor", "visit bound", "extrapolated jumps"} if step else set()
            if step and (e.scale != "level" or result.record.regimes[0] in name):
                expected.add(result.record.regimes[0] + " cap")
            assert places == expected


def test_analytic_riesz_clipped_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit import test_riesz_longitudinal as r

    study = r._nested_study(2000, 11)
    target = r._estimand("static")
    maxima = []
    for clipped in (False, True):
        if clipped:
            monkeypatch.setattr(
                r.estimator_module, "resolve_cumulative_g_bounds", lambda *_: (0.2, 1.0)
            )
        ordinary = r._fit(study, target, "tmle", n_folds=5, **r.MECHANISMS)
        analytic = r._fit(
            study,
            target,
            "riesz_tmle",
            n_folds=5,
            representer=r.AnalyticRepresenter(),
            submodel="weighted",
            **r.MECHANISMS,
        )
        bias = []
        for name, e in analytic.estimates.items():
            if e.scale != "level":
                continue
            (reading,) = e._readings
            assert not reading.check_overlap
            assert any("No expected count" in note for note in e.assumptions)
            assert reading.bias is not None
            bias.append(reading.bias)
            assert reading.bias == pytest.approx(ordinary.estimates[name]._readings[-1].bias)
            if reading.bias > 0:
                for factor in (1.0, 2.0):
                    changed = replace(e, variance=(factor * reading.bias) ** 2)
                    assert [
                        m.count
                        for m in changed.cautions
                        if m.where == reading.bias_place and m.code == "limits_bind"
                    ] == (pytest.approx([1.0]) if factor == 1 else [])
        maxima.append(max(bias))
    assert maxima[0] < maxima[1]


def test_rate_conditions_without_a_covered_row() -> None:
    from cleverly._support import RATE_CONDITION_SENTENCE
    from tests.unit._capability_sweep_support import (
        fit_gcomp,
        fit_learned_rule_ep_learner,
        fit_learned_rule_ep_sieve,
    )

    for make in (fit_gcomp, fit_learned_rule_ep_sieve, fit_learned_rule_ep_learner):
        fit = make()
        assert fit.estimates
        for item in fit.estimates.values():
            assert item.assumptions.count(RATE_CONDITION_SENTENCE) == 1
            if make is fit_gcomp:
                assert not item._readings
                assert not any(m.code == "poor_overlap" for m in item.cautions)


def test_psu_concentration_with_large_design_df() -> None:
    from cleverly.inference.cluster import effective_clusters
    from cleverly.inference.replicate import with_linearized
    from tests.unit.test_effective_clusters import TestTheConcentratedPsuStatus

    for dominant in (False, True):
        groups = np.r_[np.zeros(400 if dominant else 10, int), np.repeat(np.arange(1, 41), 10)]
        weights = np.ones(len(groups))
        rw = TestTheConcentratedPsuStatus.jk1(groups, weights)
        curve = np.where(groups % 2, -1.0, 1.0)
        e = ParameterEstimate("one", 0.4, curve, 0.001, len(groups), len(groups), scale="level")
        fitted = with_linearized(e, rw, weights=weights)
        assert fitted.replicate.df >= 15
        assert [m.count for m in fitted.cautions if m.where == "effective PSUs"] == (
            [effective_clusters(groups).effective] if dominant else []
        )


def test_fixed_values_beside_rules() -> None:
    from tests.unit._capability_sweep_support import (
        fit_learned_rule_contrast_study,
        fit_optimal_rule_known_regimes,
    )

    for make in (fit_learned_rule_contrast_study, fit_optimal_rule_known_regimes):
        readings = {
            name: any(mark.code == "experimental" for mark in e.cautions)
            for name, e in make().estimates.items()
        }
        assert set(readings.values()) == {False, True}
        assert all(flag != name.startswith("ey_known_regime") for name, flag in readings.items())


def test_score_assessment_configuration_alone() -> None:
    from cleverly.effect_curves import score_assessment
    from tests.unit.test_score_assessment_tmle import six_fit, six_frame, six_scores

    weighted = six_frame(weights=True)
    duplicated = weighted.loc[weighted.index.repeat(weighted["wt"])].reset_index(drop=True)
    for frame, column in ((weighted, "wt"), (duplicated, None)):
        fit, data = six_fit(frame, weights=column)
        for names in (("S",), ("S", "SB")):
            report = score_assessment(fit, data, six_scores(frame, names), scale="difference")
            assert ("observation weights" in report.status_reason) == bool(column)
            assert report.estimates
            assert not any(
                m.code in ("experimental", "fixed_weights")
                for e in report.estimates.values()
                for m in e.cautions
            )


def test_unstudied_band_configuration() -> None:
    from tests.unit.test_band_exports import _point

    for options in ({}, {"band_scale": "identity"}, {"multiplier_kind": "rademacher"}):
        report = _point(cross_fit=True, **options)
        band = report.simultaneous
        assert (band.support.label == "experimental") == bool(options)
        assert not any(m.code == "experimental" for m in band.cautions)


def test_declared_outcome_range() -> None:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly._support import BINARY_ASSUMPTION, BOUNDS_ASSUMPTION
    from cleverly.estimators import TMLE
    from tests.unit.test_band_exports import _point_data

    frame = _point_data()
    frame["Y"] = 0.2 + 0.4 * frame["Y"] + 0.1 * np.tanh(frame["W"])
    for bounds in (None, (0.0, 1.0)):
        fit = (
            TMLE(
                cross_fit=False,
                simultaneous=False,
                q_bounds=bounds,
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                random_state=71304987,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["W"])
            .single()
        )
        for item in fit.estimates.values():
            assert BINARY_ASSUMPTION not in item.assumptions
            assert (BOUNDS_ASSUMPTION in item.assumptions) == bool(bounds)
            assert any("No outcome bounds" in text for text in item.assumptions) != bool(bounds)


def test_dose_windows_on_each_setting() -> None:
    from tests.unit.test_dose_response import FIT_CURVE, _fit, _sample

    frame = _sample(500, 0)
    for cross, kernel in ((False, "epanechnikov"), (True, "epanechnikov"), (True, "triweight")):
        result = _fit(frame, replace(FIT_CURVE, kernel=kernel), cross_fit=cross)
        observed = []
        for pair in result.pair_support:
            e = result.estimates[pair.name]
            size = min(pair.kish, pair.rows)
            observed.append(size < 60)
            assert [m.count for m in e.cautions if m.code == "few_rows" and m.where == e.name] == (
                [size] if size < 60 else []
            )
            assert not any(m.code == "experimental" for m in e.cautions)
        assert set(observed) == {True, False}


def test_hidden_variance_compatibility_and_median() -> None:
    from tests.unit.test_correlated_contrast_interval import _pair
    from tests.unit.test_hidden_flag import _median, _two

    e = _pair()
    one, zero = e.components
    p = zero._record.population
    changed = replace(zero._record, population=replace(p, rows=p.rows[::-1]))
    bad = replace(e, components=(one, replace(zero, _record=changed)))
    for item, available in ((e, True), (bad, False), (replace(bad, components=e.components), True)):
        assert any("few_events not checked" in note for note in item.assumptions) != available
    high, low = _two(1.347), _two(1.2175)
    single = replace(high, components=e.components)
    assert _median(high, high)._split_added and _median(low, high)._split_added
    assert _median(high, high)._inherited_flag and not _median(low, high)._inherited_flag
    for item, action in (
        (high, "added"),
        (_median(high, high), "added"),
        (_median(low, high), ""),
        (_median(low, high, low), ""),
        (_median(high, low, high), "added"),
        (_median(single, single), "added"),
    ):
        assert [note for note in item.assumptions if "Variance for unseen outcomes" in note] == (
            [f"Variance for unseen outcomes was {action}."] if action else []
        )
        assert [m.count for m in item.cautions if m.where == "hidden variance"] == (
            [0] if action else []
        )


def test_evalue_and_percentile_columns() -> None:
    from cleverly.inference.bootstrap import BootstrapResult
    from cleverly.inference.results import attach_bootstrap
    from cleverly.sensitivity.evalue import evalue
    from tests.unit.test_band_exports import _point

    for cross in (False, True):
        fit = _point(cross_fit=cross, estimands=("rr", "ate", "ey1", "ey0"))
        mark = Caution("thin_data", "few_rows", 4, 24, "input")
        for target in ("rr", "ate"):
            changed = replace(
                fit, estimates={**fit.estimates, target: replace(fit[target], cautions=(mark,))}
            )
            assert (mark in evalue(changed, "rr").cautions) == (target == "rr")
        draws = {
            name: item.psi + np.linspace(-0.01, 0.01, 20) for name, item in fit.estimates.items()
        }
        result = attach_bootstrap(fit, BootstrapResult(draws, 20, 0, "iid"))
        for key in ("ate", "ey1", "rr"):
            item = result[key]
            assert not any(m.code == "experimental" for m in item.cautions)
            assert any(m.code == "experimental" for m in item.bootstrap.cautions) == cross


def test_continuous_restricted_inputs() -> None:
    from tests.unit._capability_sweep_support import fit_continuous_survival_restricted

    fit = fit_continuous_survival_restricted()
    both = fit.rmst("1", 1.0, versus="0")
    reverse = fit.rmst("0", 1.0, versus="1")
    assert both.cautions == reverse.cautions
    assert both.assumptions == reverse.assumptions
    for arm in ("0", "1"):
        own = fit.rmst(arm, 1.0)
        for label in fit.causes:
            part = fit.rmtl(arm, 1.0, cause=label)
            marks = {m for m in part.cautions if m.where == part.name}
            assert marks and marks.issubset(own.cautions) and marks.issubset(both.cautions)
            other = fit.rmst(str(1 - int(arm)), 1.0)
            assert marks.isdisjoint(other.cautions)


def test_collaborative_option_alone() -> None:
    from tests.unit.test_patience import STRATEGIES, fit

    for patience in (None, 2):
        report = fit(**STRATEGIES["ordered"], patience=patience)
        assert report.estimates
        for item in report.estimates.values():
            assert not any(m.code == "experimental" for m in item.cautions)
            assert ("pre-ordered candidate path" in item.support.reason) == bool(patience)


def test_uncorrected_arm_at_its_floor() -> None:
    from cleverly.estimators._arm_leverage import label_sparse_arms, sparse_arm_floor
    from tests.unit._capability_sweep_support import fit_learned_rule

    fit = fit_learned_rule()
    floor = sparse_arm_floor(True)
    for count in (floor - 1, floor):
        report = label_sparse_arms(
            fit.estimates, fit.estimates, count, floor, None, what="test arm"
        )
        assert report
        for item in report.values():
            assert [m.count for m in item.cautions if m.where == "test arm"] == (
                [count] if count < floor else []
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
        place = "plan always up to visit 1"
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
        marks = {
            v.code: v
            for v in fit.estimates[key].cautions
            if v.where in (place, "plan always" if route == "long" else name)
        }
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
    assert mark.where == "plan always up to visit 1"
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


@pytest.mark.parametrize("form", [{}, {"form": "one_step"}])
def test_adaptive_limits_exclude_targeting(form):
    from cleverly.estimators import AdaptiveIPTW

    data, options = _rare_group()
    options["g_bounds"] = (0.0001, 0.9999)
    fit = (
        AdaptiveIPTW(cross_fit=False, estimands=("ey1", "ey0", "ate"), **options, **form)
        .fit(data, outcome="Y", treatment="A", covariates=["X"])
        .single()
    )
    assert fit.nuisance.propensity.values.min() > 0.0001
    for name in ("ey1", "ey0"):
        (reading,) = fit[name]._readings
        assert reading.bias == 0
        assert not any(m.code == "limits_bind" for m in fit[name].cautions)


@pytest.mark.parametrize("missing", [False, True])
def test_continuous_incremental_counts(missing, monkeypatch):
    from unittest.mock import Mock

    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.estimators import TMLE
    from cleverly.inference import _readings
    from cleverly.inference.thin_data import half_weight_followers, one_follower_shift
    from cleverly.interventions import Incremental

    capture = Mock(wraps=_readings.read_record)
    monkeypatch.setattr(_readings, "read_record", capture)
    frame, options = _rare_group()
    del options["g_bounds"]
    frame["Y"] = 4 * frame.Y + np.arange(len(frame)) % 7
    if missing:
        frame["C"] = (frame.index % 11 != 0).astype(int)
        frame.loc[frame.C == 0, "Y"] = np.nan
    options["outcome_learner"] = LinearRegression()
    fit = (
        TMLE(
            cross_fit=False,
            incremental=[Incremental(2.0)],
            missingness_learner=LogisticRegression(C=1e6),
            **options,
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["X"],
            **({"delta": "C"} if missing else {}),
        )
        .single()
    )
    (mean,) = fit.estimates.values()
    (reading,) = mean._readings
    g = fit.nuisance.propensity.values
    capture.assert_called_once()
    record = capture.call_args.args[0]
    h = record.chances[0]
    limited = record.population.nodes[0].bounded
    np.testing.assert_allclose(h.sum(axis=1), 1)
    assert (h > 0).all()
    if missing:
        g = g * fit.nuisance.missingness
    np.testing.assert_array_equal(record.population.nodes[0].raw, g)
    c = (h / limited).ravel()
    assert reading.followers == pytest.approx(half_weight_followers(c, g.ravel()))
    share = one_follower_shift(c, g.ravel(), h.ravel(), 1, len(frame), 1)
    assert reading.shift == pytest.approx(share * 2 * frame.Y.std(ddof=0))
    assert reading.bias == pytest.approx(
        2 * frame.Y.std(ddof=0) * np.sum(h * abs(1 - g / limited)) / len(frame)
    )
    assert not any("poor_overlap" in note for note in mean.assumptions)


def test_mapping_separated_fold():
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    from cleverly.estimators import TMLE
    from tests.unit.test_outcome_floor_witnesses import half

    rng = np.random.default_rng(0)
    a, y = rng.binomial(1, 0.5, 800), rng.binomial(1, 0.3, 800)
    frame = pd.DataFrame({"y": y, "a": a, "w": rng.normal(size=800)})
    for separated in (False, True):
        if separated:
            frame.loc[a == 0, "y"] = 0
            frame.loc[np.flatnonzero(a == 0)[0], "y"] = 1
        fit = (
            TMLE(
                targeting_scheme="fold",
                n_folds=5,
                estimands=("ey", "ate"),
                outcome_learner=LogisticRegression(),
                treatment_learner=half(),
                random_state=0,
            )
            .fit(frame, outcome="y", treatment="a", covariates=["w"])
            .single()
        )
        item = fit["ey[0]"]
        assert (item.inference == "separated_score_plugin") == separated
        assert (
            any(m.code == "not_solved" and m.where == "separation" for m in item.cautions)
            == separated
        )


def test_mapping_history():
    from tests.unit import test_longitudinal_truncation_refit as panel

    frame, _ = panel.make_longitudinal(n=140, seed=17)
    for options in ({}, {"g_bounds": (0.25, 1.0)}):
        fit = panel.LTMLE({"always": 1, "never": 0}, **panel.SETTINGS, **options).fit(
            frame, **panel.COLUMNS
        )
        item = fit.estimates["ey_regimen[never]"]
        marks = [
            m
            for m in item.cautions
            if m.code == "few_rows" and m.where == "the followers of the plan"
        ]
        assert bool(marks) == (not options)
        if marks:
            assert 18 < marks[0].count < marks[0].line == 20


def test_mapping_unmeasured_contrast():
    from tests.unit.test_point_contrast_support import PAIR, _fit

    fit = _fit()
    other = fit.contrast(
        lambda p: (p[0] - p[1]) * (2 - p[0] - p[1]), PAIR, name="rr", scale="difference"
    )
    assert other.support.label != fit["rr"].support.label
    for item in (other, fit["rr"]):
        assert not any(m.code == "experimental" for m in item.cautions)


def test_mapping_options():
    from tests.unit._capability_sweep_support import fit_shift
    from tests.unit.test_patience import STRATEGIES, fit

    for pair in (
        [fit_shift(density_bins=bins) for bins in (None, 7)],
        [fit(**STRATEGIES["ordered"], selection_folds=k) for k in (3, 5)],
    ):
        for result in pair:
            assert result.estimates
            assert not any(
                m.code == "experimental" for e in result.estimates.values() for m in e.cautions
            )
        if "ctmle" in pair[0].extra:
            assert [r.extra["ctmle"].folds.n_folds for r in pair] == [3, 5]
        else:
            assert pair[0].config != pair[1].config


def test_mapping_score_clusters():
    from tests.unit.test_score_assessment_tmle import _clustered
    from tests.unit.test_targeting_curves import _clustered_curve

    for n in (20, 80):
        curve = _clustered_curve(n)
        assert np.isfinite(curve.critical_value) == (n >= 40)
        report, _ = _clustered(n, cross_fit=True)
        item = report.estimates["risk_difference"]
        assert any(
            m.code == "few_clusters" and m.count == n and m.line == 40 for m in item.cautions
        ) == (n < 40)
        assert not any(m.code == "experimental" for m in item.cautions)


def test_mapping_causes():
    from tests.unit.test_continuous_survival_causes import _fit

    for j in (1, 4):
        result = _fit(j)
        assert len(result.causes) == j
        for item in result.estimates.values():
            assert any("No study measures four causes" in s for s in item.support.limits) == (
                j == 4
            )
            assert not any(m.code == "experimental" for m in item.cautions)


def test_mapping_family():
    from cleverly import rank_exposures
    from tests.unit._capability_sweep_support import TMLE, _exposure_ranking_frame, linear_in_sample

    frame = _exposure_ranking_frame()
    rng = np.random.default_rng(13)
    for j in range(3, 14):
        frame[f"X{j}"] = rng.binomial(1, 0.5, len(frame))
    for size in (12, 13):
        fit = rank_exposures(
            frame,
            outcome="Y",
            candidates=tuple(f"X{j}" for j in range(1, size + 1)),
            covariates=("W",),
            estimator=TMLE(**linear_in_sample()),
            adjustment="max_t",
        )
        assert ("adjusts 13 rows" in fit.adjustment_support.reason) == (size == 13)
        assert any("0.08" in text for text in fit.adjusted_assumptions)
        assert not any(m.code == "experimental" for m in fit.adjusted_cautions)


@pytest.mark.parametrize("bounds", [(0.2, 0.8), (0.3, 0.7)])
def test_score_limit_readings(bounds: tuple[float, float]) -> None:
    from cleverly.effect_curves import score_assessment
    from tests.unit.test_score_assessment_tmle import six, six_scores

    fit, data, frame = six(g_bounds=bounds)
    report = score_assessment(fit, data, six_scores(frame, ("S", "SB")))
    assert (
        " ".join(str(report.summary()).split()).count(
            "overlap between treatment groups could not be checked"
        )
        == 1
    )
    risk, _, slope, pair = report.estimates.values()
    for e, expected in ((risk, [1.06, 1.29]), (pair, [1.39, 0.92]), (slope, [1.0, 1.08])):
        actual = [r.bias / e.std_error for r in e._readings]
        print(bounds, e.name, actual)
        assert [round(v, 2) for v in actual] == (expected if bounds[0] == 0.3 else [0, 0])
        if bounds[0] == 0.2:
            assert actual == [0, 0]
        assert sum(c.code == "limits_bind" for c in e.cautions) == sum(v >= 0.65 for v in actual)
        assert any("poor_overlap not checked" in n for n in e.assumptions)


def test_score_slope_caution_ignores_the_units_of_the_score() -> None:
    from cleverly.effect_curves import score_assessment
    from tests.unit.test_score_assessment_tmle import six, six_scores

    fit, data, frame = six(g_bounds=(0.3, 0.7))
    scores = six_scores(frame, ("S", "SB"))
    read = {}
    for factor in (0.1, 1.0, 10.0):
        report = score_assessment(fit, data, {k: factor * v for k, v in scores.items()})
        slope = report.estimates["calibration[S]"]
        read[factor] = [r.bias / slope.std_error for r in slope._readings]
        assert sum(c.code == "limits_bind" for c in slope.cautions) == 2
    np.testing.assert_allclose(read[0.1], read[1.0], rtol=1e-6)
    np.testing.assert_allclose(read[10.0], read[1.0], rtol=1e-6)


def test_window_and_curve_df() -> None:
    from tests.unit.test_dose_response import FIT_CURVE, _fit, _sample

    result = _fit(_sample(1500, 0), FIT_CURVE)
    first, _, thin, *_ = result.estimates.values()
    assert round(first.effective_df) == 186 and not first.cautions
    assert "186" in str(result.summary()) and first.name not in result.few_rows_pairs
    assert thin.name in result.few_rows_pairs
    # The kernel library of the machine moves the learners' stopping point, and this count with it.
    few = next(c for c in thin.cautions if c.code == "few_rows")
    assert few.count == pytest.approx(36.5, abs=1)


def test_unavailable_reach_explanation() -> None:
    from cleverly.exceptions import CapabilityError
    from tests.unit.test_cumulative_bound_omission_reach import ALWAYS, _upper_bound

    fit = _upper_bound()
    e = fit[ALWAYS]
    assert np.isinf(e.omission_reach) and not e.supplies_inference
    for summary in (e.summary(), fit.summary()):
        assert "cannot be computed" in " ".join(str(summary).split())
    with pytest.raises(CapabilityError, match="cannot be computed"):
        _ = e.ci


def test_interval_export_preserves_every_refusal():
    from cleverly._inference_status import STATUS_RECORDS, display_status

    for raw, record in STATUS_RECORDS.items():
        e = replace(level(), inference=raw)
        expected = "influence_curve" if record.interval == "shown" else raw
        assert display_status(raw) == expected
        assert e.inference == raw and e.to_dict()["inference"] == expected
        if record.interval == "shown":
            assert raw not in repr(e) and raw not in str(e.summary())


@pytest.mark.parametrize("clusters", [8, 10, 14, 20, 39])
def test_point_bootstrap_line(clusters):
    from tests.unit.test_support_review_fixes import drtmle_estimated_weights

    result = drtmle_estimated_weights(clusters)
    for name, e in result.estimates.items():
        count = e.effective_clusters if e.effective_clusters is not None else e.n_clusters
        for b in (e.bootstrap, result.bootstrap.interval(name)):
            assert b.below_floor == (count < 10)
            assert b.cluster_floor == (10 if count < 10 else None)
        assert e.to_dict()["inference"] == "influence_curve"
    assert set(result.to_frame()["inference"]) == {"influence_curve"}


def test_overlap_divisor_excludes_unseen_variance():
    from cleverly._cautions import _Reading

    reading = _Reading("arm", 30, 0.03, 1, 0.03, "arm")
    e = replace(level(), _readings=(reading,))
    assert e._overlap_se == pytest.approx(0.02)
    # A variance supplement enters the limits comparison only.
    marks, _ = reading.evaluate(0.1, e._overlap_se)
    assert [(m.code, m.count) for m in marks] == [("poor_overlap", 1.5)]
    assert not replace(e, variance=0.01).cautions


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_two_places_share_one_line_and_keep_both_readings(backend: str) -> None:
    import json

    from cleverly._summary._estimates import estimates_table
    from cleverly.utils.frames import as_frame

    a = Caution("fit_setting", "limits_bind", 1.08, 1, "stored omission reach")
    b = replace(a, where="arm 1", count=1.12)
    estimate = replace(level(), cautions=(b,), omission_reach=1.08)
    table, notes = estimates_table({"one": estimate, "two": level("two")}, level=0.95)
    assert ["†" in row[3].text for row in table.rows] == [True, False]
    text = next(n.text for n in notes if n.code == "interval_assumptions")
    assert text.count("one:") == 1
    assert (
        "limits over follow-up could shift this estimate by up to about 1.1 standard errors" in text
    )
    assert (
        "treatment chances for arm 1 could shift this estimate by up to about 1.1 standard errors"
        in text
        and "stored omission" not in text
    )
    assert estimate.to_dict()["cautions"] == ["limits_bind"]
    records = estimate.to_dict()["caution_counts"]
    assert {(r["where"], r["count"]) for r in records} == {
        ("limits over follow-up", 1.08),
        ("arm 1", 1.12),
    }
    row = next(as_frame(estimate.to_frame(backend=backend)).iter_rows(named=True))
    assert row["cautions"] == "limits_bind"
    assert json.loads(row["caution_counts"]) == records
    assert not set(row).intersection(
        {"support", "support_reason", "support_evidence", "support_limits"}
    )
    assert "treatment chances for arm 1" not in str(replace(estimate, cautions=(a,)).summary())
    assert "†" not in str(replace(estimate, cautions=(), omission_reach=None).summary())


@pytest.mark.parametrize(
    "code,count,line,place,words",
    [
        ("few_rows", 152.27, 200, "one", "152 effective rows"),
        ("few_events", 9, 10, "arm 1", "arm 1 has 9 events"),
        ("poor_overlap", 6, 12, "arm 0", "about 6 of them"),
        ("few_clusters", 10, 20, "one", "10 effective clusters"),
        ("heavy_tail", 1.8, 10, "one", "carry most of the variance"),
        ("same_rows", None, None, "in-sample learner", "evaluated on the same rows"),
        ("limits_bind", 1.08, 0.65, "arm 1", "1.1 standard errors"),
        ("fixed_weights", None, None, "estimated weights", "estimated weights as known"),
        ("not_solved", None, None, "targeting", "targeting step did not finish"),
        ("experimental", None, None, "learned rule", "value of a learned rule"),
    ],
)
def test_caution_in_print(code, count, line, place, words):
    import re

    from cleverly._cautions import CODES

    mark = Caution(CODES[code][0], code, count, line, place)
    item = (
        replace(level(), inference="estimated_weight_plugin")
        if code == "fixed_weights"
        else replace(level(), cautions=(mark,))
    )
    text = " ".join(str(item.summary()).split())
    assert words in text and "one:" in text
    assert not any(key in text for key in (*CODES, mark.name, "measured"))
    caution = text.split("one: ", 1)[1].split("Assumptions:")[0]
    assert not re.search(
        r"(?<!arm )(?<!below )\b\d+(?:\.\d+)?\b(?! effective| events| of them| standard|\.\d)",
        caution,
    )
    if code in {"few_clusters", "few_rows", "few_events"}:
        assert f"below {line})" in text


def test_eight_estimates_one_sentence():
    from cleverly._summary._estimates import estimates_table

    estimates = {
        name: replace(
            level(name), cautions=(Caution("thin_data", "few_rows", 16.25 - i, 20, name),)
        )
        for i, name in enumerate("abcdefgh")
    }
    _, notes = estimates_table(estimates, level=0.95)
    text = next(n.text for n in notes if n.code == "interval_assumptions")
    assert text.count("effective rows") == 1
    assert "and 5 more:" in text and "9 effective rows" in text
    assert [x.to_dict()["caution_counts"][0]["count"] for x in estimates.values()] == [
        16.25 - i for i in range(8)
    ]


def test_dose_note_uses_the_default_count_line() -> None:
    from cleverly.dose_response import DEFAULT_SUPPORT_FLOOR
    from tests.unit.test_dose_response import FIT_CURVE, _fit, _sample

    result = _fit(_sample(1500, 0), FIT_CURVE)
    # A caller can declare a different plug-in floor. It is not the caution line.
    changed = replace(result, curve=replace(result.curve, support_floor=0))
    for fit in (result, changed):
        assert fit.few_rows_pairs
        note = fit.summary().note("interval_assumptions").text
        assert f"this note appears below {DEFAULT_SUPPORT_FLOOR:g}" in note
        for name in fit.few_rows_pairs:
            assert any(
                c.code == "few_rows" and c.line == DEFAULT_SUPPORT_FLOOR for c in fit[name].cautions
            )


def test_binary_custom_half_ate_uses_resolved_fold_family(monkeypatch):
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    from cleverly.estimators import TMLE
    from cleverly.inference import thin_data
    from cleverly.targets import TARGETS, Target
    from cleverly.targets.builtin import BUILTIN_TARGETS

    def half(ctx):
        one, zero = ctx.means[1.0], ctx.means[0.0]
        return [
            ctx.finish(
                "half_ate",
                (one.psi - zero.psi) / 2,
                (one.influence_curve - zero.influence_curve) / 2,
                "difference",
            )
        ]

    ate = next(t for t in BUILTIN_TARGETS if t.name == "ate")
    monkeypatch.setitem(
        TARGETS,
        "half_ate",
        Target(
            name="half_ate",
            group="mean",
            scale="difference",
            build=half,
            identification=ate.identification,
        ),
    )
    i = np.arange(400)
    frame = pd.DataFrame({"W": i % 7, "A": i % 2, "Y": (i < 6).astype(int)})
    fit = (
        TMLE(
            estimands=["ate", "half_ate"],
            outcome_learner=DummyClassifier(),
            treatment_learner=DummyClassifier(),
            targeting_scheme="fold",
            cv_evaluation=True,
            n_folds=2,
            random_state=0,
            simultaneous=False,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W"])
        .single()
    )
    for report in (fit.estimates, fit.cv_targeting.fold_evaluated):
        custom = report["half_ate"]
        assert custom.psi == pytest.approx(report["ate"].psi / 2)
        assert thin_data.tail_rows(custom.influence_curve, None) < 10
        for name in ("ate", "half_ate"):
            assert not any(c.code == "heavy_tail" for c in report[name].cautions)


def test_actual_fit_summaries_cover_the_vocabulary():
    """Read the public text of real fits, including a continuous extreme outcome."""
    import re

    import pandas as pd
    from sklearn.dummy import DummyRegressor

    from cleverly._cautions import CODES
    from cleverly.estimators import TMLE
    from tests.unit._capability_sweep_support import KINDS
    from tests.unit.test_arm_leverage import _replay_fit
    from tests.unit.test_mediation_exact import _cached
    from tests.unit.test_support_review_fixes import drtmle_estimated_weights
    from tests.unit.test_truncation_label import _fit

    i = np.arange(400)
    frame = pd.DataFrame({"A": i % 2, "W": i % 5, "Y": np.where(i == 0, 100.0, (i % 7) / 10)})
    extreme = (
        TMLE(
            cross_fit=False,
            estimands=("ate",),
            outcome_learner=DummyRegressor(),
            simultaneous=False,
            random_state=0,
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W"],
            treatment_probabilities=np.full(len(i), 0.5),
        )
        .single()
    )
    seen = set()
    for fit in (
        _replay_fit(cross_fit=False),
        drtmle_estimated_weights(12),
        _cached("with_z"),
        _fit(max_iter=0),
        KINDS["atmle"].fit(),
        extreme,
    ):
        text = " ".join(str(fit.summary()).split())
        for key in (*CODES, "thin_data", "fit_setting", "measured"):
            assert not re.search(r"\b" + key + r"\b", text)
        for item in fit.estimates.values():
            for c in item.cautions:
                seen.add(c.code)
                # The width warning carries the advice of an estimate that it names.
                assert c.advice() in text or (
                    c.code == "same_rows" and "too many columns for the rows" in text
                )
        note = fit.summary().note("interval_assumptions").text
        for sentence in note.splitlines():
            if ":" not in sentence or sentence.startswith("Assumptions:"):
                continue
            detail = sentence.split(": ", 1)[-1].split("result.check_interval")[0]
            assert not re.search(
                r"(?<!arm )(?<!below )(?<!level )(?<!visit )\b\d+(?:\.\d+)?\b"
                r"(?!\.\d|%| effective| events?| non-events?| of them| standard|"
                r" treated| untreated| people| degrees)",
                detail,
            ), detail
    assert seen == set(CODES)


def test_an_assumption_of_the_estimate_and_its_bootstrap_prints_once() -> None:
    from types import SimpleNamespace

    shared, own = "No outcome bounds were declared.", "Refits were few."
    estimate = replace(level("one"), assumptions=(shared,))
    draws = SimpleNamespace(cautions=(), assumptions=(shared, own))
    from cleverly._cautions import display_notes

    kept = display_notes({"one bootstrap": draws}, omit=estimate.assumptions)
    assert [n.text for n in kept] == [f"Assumptions: {own}"]


def test_allowance_for_missing_outcomes_is_no_caution_by_itself():
    """A group without observed outcomes widens the interval and leaves overlap to speak."""
    import pandas as pd
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    from cleverly.estimators import TMLE
    from cleverly.learners._sklearn_logistic import logistic_regression

    rng = np.random.default_rng(4)
    w, a = rng.binomial(1, [[0.25], [0.4]], (2, 2000))
    r = rng.binomial(1, np.where((w == 1) & (a == 1), 0.01, 0.9))
    y = np.where(r, rng.binomial(1, 0.05 + 0.17 * w * a), np.nan)
    frame = pd.DataFrame({"W": w, "A": a, "R": r, "Y": y})

    def learner():
        return make_pipeline(
            PolynomialFeatures(2, interaction_only=True), logistic_regression(C=1e6)
        )

    def fit_for(repeats, names):
        return (
            TMLE(
                outcome_learner=learner(),
                treatment_learner=logistic_regression(C=1e6),
                missingness_learner=learner(),
                cross_fit=repeats > 1,
                n_folds=5,
                repeats=repeats,
                random_state=1,
                simultaneous=False,
                estimands=names,
            )
            .fit(frame, outcome="Y", treatment="A", delta="R", covariates=["W"])
            .single()
        )

    names = ("ate", "rr", "or", "par", "paf")
    for repeats in (1, 3):
        fit = fit_for(repeats, ("ey0", "ey1", "ey_obs", *names))
        wide = fit["ey1"]
        assert wide.std_error > 1.2 * wide._overlap_se
        for name in ("ey1", "ate", "rr"):
            codes = {c.code for c in fit[name].cautions}
            assert "poor_overlap" in codes and "few_events" not in codes
        for estimate in fit.estimates.values():
            assert "hidden variance" not in {c.where for c in estimate.cautions}
            assert not any("unseen outcomes" in note for note in estimate.assumptions)
        if repeats == 1:
            # The limits are measured against the error shown, overlap against the one before.
            (reading,) = wide._readings
            assert reading.bias / wide._overlap_se > 0.65 > reading.bias / wide.std_error
            assert "limits_bind" not in {c.code for c in wide.cautions}

        difference = fit.contrast(lambda x: x[0] - x[1], ["ey_obs", "ey0"])
        assert difference.std_error == pytest.approx(fit["par"].std_error)
        for item in (
            difference,
            fit.contrast(lambda x: x[0] - x[1], ["ey_obs", "ey1"]),
            fit.ratio("ey_obs", "ey0"),
            fit.ratio("ey0", "ey_obs", kind="or"),
        ):
            assert not any(c.where == "hidden variance" for c in item.cautions)
            assert not any("unseen outcomes" in note for note in item.assumptions)

        only = fit_for(repeats, names)
        for name in names:
            assert set(only[name].cautions) == set(fit[name].cautions)
            assert only[name].assumptions == fit[name].assumptions


@pytest.mark.parametrize("repeats", [1, 2, 3])
def test_restored_ratio_keeps_both_arm_counts(repeats):
    from cleverly.estimators import TMLE
    from cleverly.interventions import Rule, Static
    from cleverly.learners._sklearn_logistic import logistic_regression
    from tests.unit.test_level_mean import data

    fit = (
        TMLE(
            interventions=[
                Rule(lambda d: (d["W"] > 0.7).astype(int), "rule", rule_kind="known"),
                Static(0),
            ],
            outcome_learner=logistic_regression(),
            treatment_learner=logistic_regression(),
            cross_fit=repeats > 1,
            n_folds=2,
            repeats=repeats,
            simultaneous=False,
            random_state=918267,
        )
        .fit(
            data(np.random.default_rng(43), 100 if repeats == 1 else 35, 0.3, 0),
            outcome="Y",
            treatment="A",
            covariates=["W"],
        )
        .single()
    )
    names = ("ey_regime[rule]", "ey_regime[always 0]")
    if repeats > 1:
        native = fit["ate_regime[always 0 vs rule]"]
        (count,) = [m.count for m in native.cautions if m.code == "few_rows"]
        for order in (names, names[::-1]):
            for item in (
                fit[names[0]],
                fit.contrast(lambda x: x[0] - x[1], order),
                fit.ratio(*order),
                fit.ratio(*order, kind="or"),
            ):
                assert not item.supplies_inference
                assert [m.count for m in item.cautions if m.code == "few_rows"] == [count]
        return
    for order in (names, names[::-1]):
        gap = fit.contrast(lambda x: x[0] - x[1], order)
        assert gap._restored
        assert [m for m in gap.cautions if m.code == "few_rows"] == [
            m for name in order for m in fit[name].cautions if m.code == "few_rows"
        ]
    for kind in ("rr", "or"):
        for order in (names, names[::-1]):
            ratio = fit.ratio(*order, kind=kind)
            assert ratio._restored
            counts = [m for m in ratio.cautions if m.code == "few_rows"]
            assert [m.where for m in counts] == [f"{name} arm" for name in order]
            assert all(m in fit[name].cautions for m, name in zip(counts, order, strict=True))


def test_longitudinal_contrasts_carry_the_findings_of_both_plans():
    """A difference or ratio of two plans misses no kind of finding, in either order."""
    from tests.unit import test_longitudinal_truncation_refit as panel

    frame, _ = panel.make_longitudinal(n=140, seed=17)
    for options in ({"n_folds": 1}, {"n_folds": 2, "repeats": 3}):
        fit = panel.LTMLE({"always": 1, "never": 0}, **{**panel.SETTINGS, **options}).fit(
            frame, **panel.COLUMNS
        )
        pair = ("ey_regimen[always]", "ey_regimen[never]")
        # Several splits keep one reading of each kind, so places may differ there.
        each = (lambda m: (m.code, m.where)) if options["n_folds"] == 1 else (lambda m: m.code)
        expected = {each(m) for name in pair for m in fit[name].cautions}
        assert "poor_overlap" in {m.code for name in pair for m in fit[name].cautions}
        notes = {note for name in pair for note in fit[name].assumptions}
        contrasts = [fit["ate_regimen[always vs never]"]] + [
            fit.ratio(*order, kind=kind) for kind in ("rr", "or") for order in (pair, pair[::-1])
        ]
        rows = [m for name in pair for m in fit[name].cautions if m.code == "few_rows"]
        for contrast in contrasts:
            if fit.n_repeats > 1:
                assert [m for m in contrast.cautions if m.code == "few_rows"] == [
                    min(rows, key=lambda m: m.count)
                ]
            assert {each(m) for m in contrast.cautions} == expected
            assert notes <= set(contrast.assumptions)


def test_a_contrast_over_several_splits_keeps_the_count_over_all_splits():
    """The report counts an arm after pooling, and a contrast taken later reads that count."""
    import pandas as pd

    from cleverly.estimators import TMLE
    from cleverly.learners._sklearn_logistic import logistic_regression

    rng = np.random.default_rng(900)
    w, a = rng.normal(size=160), rng.binomial(1, 0.09, 160)
    frame = pd.DataFrame({"W": w, "A": a, "Y": rng.binomial(1, 0.4, 160)})
    fit = (
        TMLE(
            outcome_learner=logistic_regression(),
            treatment_learner=logistic_regression(),
            n_folds=2,
            repeats=3,
            random_state=1,
            simultaneous=False,
            estimands=("ey0", "ey1", "ate", "rr"),
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W"])
        .single()
    )

    def counts(estimate):
        return [m.count for m in estimate.cautions if m.code == "few_rows"]

    (count,) = counts(fit["ey1"])
    assert not any(counts(draw.estimates["ey1"]) for draw in fit._repeats)
    assert counts(fit["ey0"]) == []
    pair = ("ey1", "ey0")
    for item in (
        fit["ate"],
        fit["rr"],
        fit.contrast(lambda x: x[0] - x[1], pair),
        *(fit.ratio(*order, kind=kind) for order in (pair, pair[::-1]) for kind in ("rr", "or")),
    ):
        assert counts(item) == [count]


def test_a_single_outcome_floor_does_not_bypass_the_split_rule():
    import pandas as pd

    from cleverly.estimators import TMLE
    from cleverly.learners._sklearn_logistic import logistic_regression
    from cleverly.validation.score import score_check

    rng = np.random.default_rng(16)
    w = rng.normal(size=160)
    a = rng.binomial(1, 0.5, 160)
    y = rng.binomial(1, 1 / (1 + np.exp(-3.6 * w + 0.3)))
    fit = (
        TMLE(
            outcome_learner=logistic_regression(C=10),
            treatment_learner=logistic_regression(),
            n_folds=2,
            repeats=3,
            random_state=1,
            simultaneous=False,
            estimands=("ey1", "ey0", "ate", "rr"),
        )
        .fit(pd.DataFrame({"W": w, "A": a, "Y": y}), outcome="Y", treatment="A", covariates=["W"])
        .single()
    )
    floors = [r.outcome_floor for r in score_check(fit).rows if r.outcome_floor]
    assert len(floors) == 3 and sum(f.few_events for f in floors) == 1
    pair = ("ey1", "ey0")
    for item in (fit.contrast(lambda x: x[0] - x[1], pair), fit.ratio(*pair)):
        assert not any(m.code == "few_events" for m in item.cautions)
