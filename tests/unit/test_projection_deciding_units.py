"""What a projection fit reports when few rows or clusters decide a coefficient (X319).

The arithmetic of the correction is in ``test_projection_leverage.py`` and the joint reference in
``test_joint_reference.py``.  These tests read whole fits: which coefficients, contrasts, curve
points, tests and bands keep their inference beside one that a few units decide.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import (
    CausalStudy,
    ConditionalContrast,
    ControlledDirectEffect,
    PointTreatment,
)
from cleverly.bases import Linear, Modifiers
from cleverly.estimators import TMLE
from cleverly.estimators._arm_leverage import label_sparse_arms
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.inference._projection_leverage import Unread, empty_cells
from cleverly.inference.influence import restamp_parameter_statuses, with_precedent_status
from cleverly.inference.multiplier import simultaneous_bands
from cleverly.inference.results import derived_bootstrap
from cleverly.msm import MSM, working_model_means

ROWS = 400
THIN = (3, 9, 14, 20, 31, 42)
V = "cate_projection[V]"
X = "cate_projection[X]"
ONE = "cate_projection[(intercept)]"


def draw(thin: tuple[int, ...] = THIN, *, treated: int | None = None, rows: int = ROWS) -> Any:
    """A randomized draw whose modifier ``V`` is 1 on the rows of ``thin`` alone."""
    rng = np.random.default_rng(0)
    w, x = rng.normal(size=rows), rng.uniform(-1.0, 1.0, rows)
    a, v = np.tile([0, 1], rows // 2), np.zeros(rows)
    v[list(thin)] = 1.0
    if treated is not None:
        a[list(thin)] = treated
    y = 0.5 * w + a * (0.8 + 0.6 * v + 1.2 * w + 0.3 * x) + 0.5 * v + rng.normal(size=rows)
    return pd.DataFrame({"W": w, "X": x, "V": v, "A": a, "Y": y, "C": np.arange(rows) // 4})


def fit(frame: Any, terms: Any = ("V", "X"), **settings: Any) -> Any:
    design = {k: settings.pop(k) for k in ("cluster", "weights") if k in settings}
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W", *dict.fromkeys(("X", *terms))), **design
        ),
    )
    scale = settings.pop("scale", "difference")
    contrast = ConditionalContrast(Modifiers(list(terms)), model=Linear(list(terms)), scale=scale)
    options = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(tol=1e-10, max_iter=1000),
        "n_folds": 2,
        "q_bounds": (-12.0, 14.0),
        "random_state": 0,
    }
    return study.identify(contrast).estimate(**(options | settings))


FORMS = {
    "rows": {},
    "clusters": {"cluster": "C"},
    "rows, three splits": {"repeats": 3},
    "clusters, three splits": {"cluster": "C", "repeats": 3},
}


@pytest.fixture(scope="module", params=FORMS)
def mixed(request: pytest.FixtureRequest) -> Any:
    """A fit with one coefficient that about five units decide and two that hundreds do."""
    return fit(draw(), **FORMS[request.param])


@pytest.fixture(scope="module")
def single() -> Any:
    return fit(draw())


def test_the_thin_coefficient_alone_reads_its_own_df(mixed: Any) -> None:
    thin = mixed.estimates[V]
    assert thin.inference == "sparse_arm_plugin"
    assert thin.support.label == "experimental" and "Few rows decide" in thin.support.reason
    assert 2.0 <= thin.stamped_df < 6.0
    half = (thin.ci[1] - thin.ci[0]) / 2.0
    expected = stats.t.ppf(0.975, thin.stamped_df) * thin.std_error
    assert half >= expected * (1.0 - 1e-9)
    for name in (ONE, X):
        dense = mixed.estimates[name]
        assert dense.stamped_df is None and dense.inference == "influence_curve"
        assert "Few rows decide" not in dense.support.reason


@pytest.mark.usefixtures("first_order_projection")
def test_the_correction_moves_only_the_thin_width(single: Any) -> None:
    plain = fit(draw())
    assert single.estimates[V].std_error > 1.08 * plain.estimates[V].std_error
    assert all(single.estimates[n].psi == plain.estimates[n].psi for n in (ONE, V, X))


def test_a_dense_width_moves_by_less_than_half_a_percent(
    request: pytest.FixtureRequest,
) -> None:
    frame = draw(rows=2_000)
    corrected = fit(frame)
    request.getfixturevalue("first_order_projection")
    plain = fit(frame)
    for name in (ONE, X):
        width, first = (
            float(np.diff(fitted.estimates[name].ci)[0]) for fitted in (corrected, plain)
        )
        assert width != first and width == pytest.approx(first, rel=0.005)


def test_a_contrast_a_point_and_a_hand_combination_agree(mixed: Any) -> None:
    contrast = mixed.contrast(lambda t: t[0] + t[1], [V, ONE])
    curve = mixed.effect_curve()
    grid = {"V": [1.0], "X": [0.0]}
    point = curve.predict(grid, interval=True).iloc[0]
    if len(mixed.estimates[V].deciding) == 1:
        assert contrast.psi == pytest.approx(point["estimate"], rel=1e-9)
    assert contrast.std_error == pytest.approx(point["std_err"], rel=1e-9)
    # On several splits the two read the skewness of different summaries of the split curves.
    repeated = len(mixed.estimates[V].deciding) > 1
    for limit, column in zip(contrast.ci, ("ci_lower", "ci_upper"), strict=True):
        assert (limit - contrast.psi) / contrast.std_error == pytest.approx(
            (point[column] - point["estimate"]) / point["std_err"], rel=2e-3 if repeated else 1e-9
        )
    read = float(curve.model.references(grid).df[0])
    assert contrast.stamped_df == pytest.approx(read, rel=1e-9)
    by_hand = []
    for split in range(len(mixed.estimates[V].deciding)):
        parts = [mixed.estimates[name].deciding[split] for name in (V, ONE)]
        assert parts[0].design is parts[1].design
        by_hand.append(
            float(parts[0].design.deciding_dfs(parts[0].coefficients + parts[1].coefficients)[0])
        )
    assert read == pytest.approx(min(by_hand), rel=1e-12)
    # The smallest df of the inputs is another number.
    assert abs(read - mixed.estimates[V].stamped_df) > 1e-3


def test_a_dense_point_keeps_its_reference_beside_a_thin_coefficient(mixed: Any) -> None:
    grid = {"V": [0.0, 1.0], "X": [0.2, 0.2]}
    model = mixed.effect_curve().model
    read = model.references(grid)
    assert np.isinf(read.df[0]) and 2.0 <= read.df[1] < 6.0
    assert not read.withheld.any()
    dense, thin = model.point_supports(grid)
    assert "Few rows decide" not in dense.reason
    assert "Few rows decide" in thin.reason


def test_a_band_needs_every_point_dense(mixed: Any) -> None:
    assert mixed.simultaneous is None
    dense = mixed.effect_curve(grid={"V": [0.0, 0.0], "X": [-0.5, 0.5]}, n_replicates=200)
    assert dense.band is not None and dense.band_reason == ""
    assert "Few rows decide" not in dense.band.support.reason
    thin = mixed.effect_curve(grid={"V": [0.0, 1.0], "X": [0.0, 0.0]}, n_replicates=200)
    assert thin.band is None and "grid point 1" in thin.band_reason


def test_the_summary_names_the_rows_that_decide(single: Any) -> None:
    text = " ".join(str(single.summary(detail="full")).split())
    assert "When fewer than 40 rows decide it" in text
    assert "No simultaneous bands" in text


def test_a_t_band_is_reported_and_capped_at_the_deciding_df(single: Any) -> None:
    with pytest.raises(CapabilityError) as caught:
        simultaneous_bands(single.estimates, n_replicates=200, random_state=0)
    assert caught.value.refusal.reason is RefusalReason.INFERENCE_GAP
    asked = fit(draw(), band_reference="t")
    band = asked.simultaneous
    assert band is not None and band.reference == "t"
    assert band.reference_df[V] == asked.estimates[V].deciding_df
    assert band.reference_df[X] > 40.0
    for name, (low, high) in band.bands.items():
        inner = asked.estimates[name].ci
        assert low <= inner[0] and inner[1] <= high, name
    clustered = fit(draw(), cluster="C", band_reference="t")
    assert clustered.simultaneous is None


def test_a_dense_fit_keeps_its_band() -> None:
    result = fit(draw(tuple(range(0, ROWS, 3))))
    assert result.simultaneous is not None
    assert all(estimate.stamped_df is None for estimate in result.estimates.values())


@pytest.mark.parametrize(
    "form",
    ["rows", "clusters", "24 clusters", "rows, three splits", "24 clusters, three splits"],
)
@pytest.mark.parametrize("coding", ["level", "turned"])
def test_a_level_of_one_unit_withholds_its_own_coefficient(form: str, coding: str) -> None:
    """One row or one cluster holds the level, whichever way the basis codes it."""
    few = form.startswith("24")
    settings = dict(FORMS[form.replace("24 ", "")])
    size = ROWS // 24 if few else 4
    frame = draw(
        tuple(range(size)) if "cluster" in settings else (9,), rows=24 * size if few else ROWS
    )
    frame["C"] = np.arange(len(frame)) // size
    frame["U"] = 1.0 - 2.0 * frame["V"]
    column = "V" if coding == "level" else "U"
    result = fit(frame, (column, "X"), **settings)
    lone = result.estimates[f"cate_projection[{column}]"]
    assert np.isfinite(lone.psi)
    assert lone.inference == "few_deciding_units_plugin" and not lone.supplies_inference
    assert result.estimates[X].supplies_inference
    # Under the second coding the intercept is the mean of the two levels.
    assert result.estimates[ONE].supplies_inference is (coding == "level")

    held = -1.0 if coding == "turned" else 1.0
    other = 1.0 if coding == "turned" else 0.0
    grid = {column: [other, held], "X": [0.2, 0.2]}
    model = result.effect_curve().model
    assert model.references(grid).withheld.tolist() == [False, True]
    frame_out = result.effect_curve().predict(grid, interval=True)
    assert np.isfinite(frame_out["ci_lower"].iloc[0]) and np.isnan(frame_out["ci_lower"].iloc[1])
    assert np.isfinite(frame_out["estimate"]).all()

    with pytest.raises(CapabilityError):
        result.heterogeneity_test()
    # The dense level's own effect is a contrast of two withheld inputs under that coding.
    if coding == "turned":
        dense = result.contrast(lambda t: t[0] + t[1], [ONE, lone.name])
        # On 24 clusters the contrast keeps the status and the t reference of the fit.
        shown = result.estimates[X]
        assert dense.supplies_inference and dense.inference == shown.inference
        assert 21.5 < dense.stamped_df < 22.0 if few else dense.stamped_df is None
        point = result.effect_curve().predict({column: [other], "X": [0.0]}, interval=True)
        assert dense.ci == pytest.approx(
            (point["ci_lower"].iloc[0], point["ci_upper"].iloc[0]), rel=2e-3
        )


EMPTY = {
    "a continuous outcome": {},
    "a yes/no outcome": {"binary": True},
    "clusters": {"cluster": "C"},
    "three splits": {"repeats": 3},
    "in sample": {"cross_fit": False},
    "a log ratio": {"binary": True, "scale": "log_ratio"},
}


@pytest.mark.parametrize("form", EMPTY)
@pytest.mark.parametrize("treated", [0, 1, None])
def test_an_empty_cell_of_a_saturated_projection_withholds_what_reads_it(
    form: str, treated: int | None
) -> None:
    """Sixty rows hold the level.  With one arm among them nothing shows its fitted contrast."""
    settings = dict(EMPTY[form])
    frame = draw(tuple(range(60)), treated=treated)
    if settings.pop("binary", False):
        frame["Y"] = (frame["Y"] > 0.3).astype(float)
        settings |= {"outcome_learner": LogisticRegression(), "q_bounds": None}
    prefix = "log_crr_projection" if "scale" in settings else "cate_projection"
    result = fit(frame, ("V",), **settings)
    one, level = (result.estimates[f"{prefix}[{term}]"] for term in ("(intercept)", "V"))
    assert one.supplies_inference and np.isfinite(level.psi)
    if treated is None:
        assert level.supplies_inference
        return
    assert level.inference == "few_deciding_units_plugin"
    read = result.effect_curve().model.references({"V": [0.0, 1.0]})
    assert read.withheld.tolist() == [False, True]
    with pytest.raises(CapabilityError):
        result.heterogeneity_test()


def test_a_small_loading_on_an_empty_cell_withholds_the_coefficient() -> None:
    """Centring puts 0.3% of the intercept's variance on the level, and all of its bias."""
    frame = draw(tuple(range(20)), treated=1)
    share = float(frame["V"].mean())
    result = fit(frame.assign(U=frame["V"] - share), ("U",))
    for name in (ONE, "cate_projection[U]"):
        assert result.estimates[name].inference == "few_deciding_units_plugin"
    read = result.effect_curve().model.references({"U": [-share, 1.0 - share]})
    assert read.withheld.tolist() == [False, True]


@pytest.mark.parametrize("coding", ["quadratic", "indicators"])
@pytest.mark.parametrize("treated", [None, 1])
def test_the_joint_test_does_not_rebuild_an_empty_cell(coding: str, treated: int | None) -> None:
    """On levels 0, 1 and 10 each quadratic slope loads less than 1% on the third level."""
    frame = draw(tuple(range(40)), treated=treated).drop(columns="V")
    level = np.r_[np.full(40, 10.0), np.arange(ROWS - 40) // 2 % 2]
    if coding == "quadratic":
        frame["D"], frame["E"] = level, level**2
    else:
        frame["D"], frame["E"] = (level == 1.0).astype(float), (level == 10.0).astype(float)
    result = fit(frame, ("D", "E"))
    if treated is None:
        assert 0.0 <= result.heterogeneity_test().p_value <= 1.0
        return
    with pytest.raises(CapabilityError):
        result.heterogeneity_test()


@pytest.mark.parametrize("treated", [None, 1])
def test_the_joint_test_does_not_rebuild_a_cell_from_terms_of_unlike_sizes(
    treated: int | None,
) -> None:
    """Each slope has 7e-11 of its variance on the third level, and three times their difference
    is that level's effect less the mean of the others."""
    frame = draw(tuple(range(20)), treated=treated).drop(columns="V")
    level = np.r_[np.full(20, 2), np.arange(ROWS - 20) // 2 % 2]
    frame["D"] = np.array([-1.8e-5, 1.8e-5, 3.0])[level]
    frame["E"] = np.array([-1.8e-5, 1.8e-5, -3.0])[level]
    result = fit(frame, ("D", "E"))
    if treated is None:
        assert 0.0 <= result.heterogeneity_test().p_value <= 1.0
        return
    with pytest.raises(CapabilityError):
        result.heterogeneity_test()


def test_the_noise_of_a_numerical_gradient_is_no_loading() -> None:
    """The second slope alone, written so that the first cancels up to a difference quotient."""
    frame = draw(tuple(range(0, ROWS, 4)), treated=1)
    frame["E"] = ((frame["V"] == 0.0) & (np.arange(ROWS) % 5 < 2)).astype(float)
    result = fit(frame, ("V", "E"))
    names = [ONE, V, "cate_projection[E]"]
    assert [result.estimates[name].supplies_inference for name in names] == [True, False, True]

    def read(slope: float) -> bool:
        gradient = np.array([0.0, slope, 1.0])
        return bool(
            result.contrast(lambda t: t[2], names, gradient=lambda t: gradient).supplies_inference
        )

    assert read(1e-10) and not read(1e-6)


def test_a_design_that_rounding_can_hide_withholds() -> None:
    """The error of a solve excuses a loading of at most 1e-4, however large it is."""
    entry = Unread(np.array([[0.0], [5e-5], [2e-4]]), np.eye(3), np.inf)
    assert entry.loads(np.eye(3)).tolist() == [False, False, True]


NEAR = {"a scale of 1": (1.1, 1.1001), "pH": (7.40, 7.41), "years in thousands": (2.019, 2.020)}


@pytest.mark.parametrize("name", NEAR)
def test_a_level_that_both_arms_hold_stays_where_the_terms_cancel(name: str) -> None:
    low, high = NEAR[name]
    frame = draw(tuple(range(0, ROWS, 4)), treated=1)
    frame["U"] = np.where(frame["V"] == 1.0, high, low)
    result = fit(frame, ("U",))
    names = [ONE, "cate_projection[U]"]
    assert not any(result.estimates[name].supplies_inference for name in names)
    read = result.effect_curve().model.references({"U": [low, high]})
    assert read.withheld.tolist() == [False, True]
    assert result.contrast(lambda t: t[0] + low * t[1], names).supplies_inference
    assert not result.contrast(lambda t: t[0] + high * t[1], names).supplies_inference


@pytest.mark.parametrize("levels", [(36.6, 36.7), (7.40, 7.41), (120.0, 121.0), (2.019, 2.020)])
def test_a_working_model_finds_the_empty_cell_of_a_modifier_far_from_zero(
    levels: tuple[float, float],
) -> None:
    low, high = levels
    frame = draw(tuple(range(0, ROWS, 4)), treated=1)
    frame["V"] = np.where(frame["V"] == 1.0, high, low)
    result = working_model(frame)
    names = list(result.estimates)
    assert not any(estimate.supplies_inference for estimate in result.estimates.values())

    def mean(arm: float, level: float) -> Any:
        return result.contrast(
            lambda t: t[0] + arm * t[1] + level * (t[2] + arm * t[3]), names
        ).supplies_inference

    assert [mean(0.0, low), mean(1.0, low), mean(1.0, high)] == [True, True, True]
    assert not mean(0.0, high)


@pytest.mark.parametrize("levels", [(36.6, 36.7), (7.40, 7.41), (120.0, 121.0), (2.019, 2.024)])
@pytest.mark.parametrize("cross_fit", [False, True])
def test_many_equal_rows_do_not_hide_an_empty_cell(
    levels: tuple[float, float], cross_fit: bool
) -> None:
    """Rows of a cell that are alike add up their rounding error in the sums of squares."""
    rows = 15_400
    rng = np.random.default_rng(0)
    level = np.repeat([0, 1], rows // 2)
    a = np.where(level == 1, 1, np.arange(rows) % 2)
    frame = pd.DataFrame({"V": np.array(levels)[level], "A": a})
    frame["Y"] = a * (0.5 + 0.6 * level) + rng.normal(size=rows)
    frame = frame.sort_values(["V", "A"], ignore_index=True)
    # Forty untreated rows at the higher level fill the cell again.
    for filled in (0, 40):
        frame.loc[rows - filled : rows, "A"] = 0
        result = TMLE(
            msm=MSM.linear(modifiers=("V",)),
            outcome_learner=LinearRegression(),
            treatment_learner=DummyClassifier(),
            q_bounds=(-12.0, 14.0),
            random_state=0,
            **({"n_folds": 2} if cross_fit else {"cross_fit": False}),
        ).fit(frame, outcome="Y", treatment="A", covariates=["V"])[None]

        def shown(arm: float, level: float, result: Any = result) -> bool:
            slopes = np.array([1.0, arm, level, arm * level])
            return bool(
                result.contrast(
                    lambda t: float(slopes @ t), list(result.estimates), gradient=lambda t: slopes
                ).supplies_inference
            )

        assert shown(0.0, levels[0]) and shown(1.0, levels[0]) and shown(1.0, levels[1])
        assert shown(0.0, levels[1]) is bool(filled)


def test_an_interpolated_mean_reads_the_empty_cell_of_close_levels() -> None:
    """The mean a fifth of the way to the empty cell has a fifth of its bias."""
    gap = 1.0 / 8192.0
    frame = draw(tuple(range(0, ROWS, 2)), treated=1).assign(W=0.0)
    frame.loc[::4, "V"], frame.loc[::4, "A"] = 0.0, 0
    frame["V"] = 1.0 + gap * frame["V"]
    result = working_model(frame)

    def shown(level: float) -> bool:
        slopes = np.array([1.0, 0.0, level, 0.0])
        return bool(
            result.contrast(
                lambda t: float(slopes @ t), list(result.estimates), gradient=lambda t: slopes
            ).supplies_inference
        )

    assert shown(1.0) and not shown(1.0 + 0.2 * gap)


def test_a_cell_that_one_stratum_leaves_empty_withholds_the_marginal_coefficient() -> None:
    """Each stratum solves its own equations, and the marginal slope averages the two."""
    frame = draw(tuple(range(60)))
    frame["S"] = (np.arange(ROWS) % 4 < 2).astype(float)
    study = CausalStudy(
        frame.assign(A=np.where((frame["V"] == 1.0) & (frame["S"] == 1.0), 1, frame["A"])),
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W", "X", "V", "S"), strata=("S",)
        ),
    )
    contrast = ConditionalContrast(Modifiers(["V"]), model=Linear(["V"]))
    result = study.identify(contrast).estimate(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=2,
        random_state=0,
        q_bounds=(-12.0, 14.0),
    )
    shown = {name for name, item in result.estimates.items() if item.supplies_inference}
    assert set(result.estimates) - shown == {V, f"{V}[S=1.0]"}


def test_an_arm_that_one_targeting_fold_lacks_leaves_no_cell_empty() -> None:
    """The folds are random, so the other folds show the residuals of the arm."""
    frame = draw(tuple(range(100)))
    result = fit(frame, ("V",), n_folds=20, targeting_scheme="fold")
    folds = np.asarray(result.nuisance.folds.assignment)
    held = frame[frame["V"] == 1.0].groupby(folds[:100])["A"].nunique()
    assert held.size == 20 and held.min() == 1
    assert result.estimates[V].supplies_inference


def test_a_direct_effect_reads_the_arms_at_its_own_level() -> None:
    """Both arms hold the feature, but at ``Z = 1`` the treated alone do."""
    frame = draw(tuple(range(120)))
    frame["Z"] = np.arange(ROWS) % 4 // 2.0
    frame.loc[(frame["V"] == 1.0) & (frame["A"] == 0), "Z"] = 0.0
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W", "V"), intermediate="Z"),
    )
    contrast = ConditionalContrast(Modifiers(["V"]), model=Linear(["V"]))
    for level in (0.0, 1.0):
        effect = study.identify(ControlledDirectEffect(intermediate=level, contrast=contrast))
        result = effect.estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            intermediate_learner=LogisticRegression(),
            n_folds=2,
            random_state=0,
            q_bounds=(-12.0, 14.0),
        )
        assert result.estimates[V].supplies_inference is (level == 0.0)
        assert result.estimates[ONE].supplies_inference


@pytest.mark.parametrize("held", ["one draw", "two draws"])
def test_a_contrast_stays_when_some_draws_alone_withhold_its_inputs(held: str) -> None:
    """The draws of a repeated fit can disagree on whether three units decide a coefficient."""
    frame = draw((8, 9, 10, 11))
    frame["U"] = 1.0 - 2.0 * frame["V"]
    result = fit(frame, ("U", "X"), repeats=3)
    slope = "cate_projection[U]"
    assert all(item.supplies_inference for item in result.estimates.values())
    dense = result.contrast(lambda t: t[0] + t[1], [ONE, slope])
    few = {"one draw": (1,), "two draws": (0, 2)}[held]
    repeats = tuple(
        replace(
            repeat,
            estimates={
                name: replace(
                    item,
                    inference="few_deciding_units_plugin",
                    design_status=item.inference,
                    deciding_df=None,
                )
                if index in few and name != X
                else item
                for name, item in repeat.estimates.items()
            },
        )
        for index, repeat in enumerate(result.repeats)
    )
    stamped = {
        name: replace(
            item, inference="few_deciding_units_plugin", design_status="influence_curve",
            deciding_df=None,
        )
        if name != X
        else item
        for name, item in result.estimates.items()
    }  # fmt: skip
    mixed_draws = replace(result, estimates=stamped, repeats=repeats)
    again = mixed_draws.contrast(lambda t: t[0] + t[1], [ONE, slope])
    assert again.supplies_inference and again.ci == dense.ci
    (one, *_), (other, *_) = (
        restamp([repeat.estimates for repeat in repeats])
        for restamp in (with_precedent_status, restamp_parameter_statuses)
    )
    assert {name: one[name].design_status for name in (ONE, slope)} == {
        name: other[name].design_status for name in (ONE, slope)
    }
    assert "few_deciding_units_plugin" not in {item.design_status for item in one.values()}


@pytest.mark.parametrize("repeats", [1, 3])
@pytest.mark.parametrize("arm", [30.0, 300.0])
def test_a_contrast_of_withheld_coefficients_reads_the_arm_label_of_the_fit(
    arm: float, repeats: int
) -> None:
    frame = draw((9,))
    frame["U"] = 1.0 - 2.0 * frame["V"]
    result = fit(frame, ("U", "X"), repeats=repeats)
    names = [ONE, "cate_projection[U]"]
    labelled = label_sparse_arms(result.estimates, result.estimates, arm, 160.0, None, what="rows")
    assert all(not labelled[name].supplies_inference for name in names)
    dense = replace(result, estimates=labelled).contrast(lambda t: t[0] + t[1], names)
    assert dense.inference == labelled[X].inference
    assert dense.inference == ("sparse_arm_plugin" if arm < 160.0 else "influence_curve")


def test_the_bootstrap_of_a_withheld_coefficient_is_a_diagnostic_on_its_own() -> None:
    frame = draw((9,))
    frame["U"] = 1.0 - 2.0 * frame["V"]
    result = fit(frame, ("U", "X"), n_bootstrap=20)
    names = [ONE, "cate_projection[U]"]
    for name, estimate in result.estimates.items():
        held = name in names
        assert estimate.supplies_inference is not held
        assert (estimate.bootstrap.diagnostic, estimate.bootstrap.withheld) == (held, held)
        assert ("the fit withholds that interval" in str(estimate.bootstrap.summary())) is held
    # A summary attached by hand is marked too.
    held = result.estimates[ONE]
    plain = replace(held.bootstrap, diagnostic=False, withheld=False)
    attached = held.with_bootstrap(plain).bootstrap
    assert attached.diagnostic and attached.withheld
    # Without the derived estimate, its withheld inputs decide.
    drawn = derived_bootstrap(result.estimates, result.bootstrap, names, sum, alpha=0.05)
    assert drawn.diagnostic and drawn.withheld
    # The dense level's own effect does not take over the flag of its two withheld inputs.
    dense = result.contrast(lambda t: t[0] + t[1], names)
    assert dense.supplies_inference and not dense.bootstrap.diagnostic
    # A reason of its own, such as a boundary node, stays.
    node = {
        name: replace(item, bootstrap=replace(item.bootstrap, boundary_node=name == ONE))
        for name, item in result.estimates.items()
    }
    read = derived_bootstrap(node, result.bootstrap, names, sum, alpha=0.05, derived=dense)
    assert read.diagnostic and not read.withheld


def test_the_empty_cell_check_needs_a_saturated_basis() -> None:
    basis = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    positive, pair = np.ones(4, dtype=bool), (0.0, 1.0)
    full = np.array([0.0, 0.0, 1.0, 1.0])
    assert empty_cells(basis, positive, full, pair) == ()
    (entry,) = empty_cells(basis, positive, np.array([0.0, np.nan, 1.0, 1.0]), pair)
    # The intercept reads the first level alone, and the slope is the second less the first.
    assert entry.read == pytest.approx(np.array([[0.0], [1.0]]))
    assert entry.whole == pytest.approx(np.array([[1.0, 0.0], [-1.0, 1.0]]))
    # A row of a third arm does not fill a cell, and a row of weight 0 defines none.
    assert empty_cells(basis, positive, np.array([0.0, 2.0, 1.0, 1.0]), pair)
    assert empty_cells(basis, np.array([True, False, True, False]), full, pair) == ()
    # Every cell has a row, and the second block leaves the arm 0 of the second level empty.
    twice, arms = np.vstack([basis, basis]), np.r_[full, 0.0, 1.0, 1.0, 1.0]
    every, block = np.ones(8, dtype=bool), np.repeat([0, 1], 4)
    assert empty_cells(twice, every, arms, pair) == ()
    (entry,) = empty_cells(twice, every, arms, pair, block=block)
    assert entry.read == pytest.approx(np.array([[0.0], [1.0]]))
    # A block without a row of a level leaves nothing of it empty.
    assert empty_cells(twice[:7], every[:7], np.r_[full, 0.0, 9.0, 1.0], pair,
                       block=np.r_[0, 0, 0, 0, 1, 0, 1]) == ()  # fmt: skip
    trend = np.column_stack([np.ones(3), np.arange(3.0)])
    assert empty_cells(trend, np.ones(3, dtype=bool), np.zeros(3), pair) == ()


def working_model(frame: Any, **settings: Any) -> Any:
    options = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "n_folds": 2,
        "q_bounds": (-12.0, 14.0),
        "random_state": 0,
    }
    results = TMLE(msm=MSM.linear(modifiers=("V",)), **(options | settings)).fit(
        frame, outcome="Y", treatment="A", covariates=["W", "X", "V"]
    )
    return results[None]


@pytest.mark.parametrize("repeats", [1, 3])
def test_a_thin_cell_of_one_arm_withholds_what_reads_the_empty_cell(repeats: int) -> None:
    """Every row with ``V = 1`` is treated: arm 0 has no row there, so its slope is not read."""
    result = working_model(draw(tuple(range(1, 61, 2))), repeats=repeats)
    read = {name: estimate.supplies_inference for name, estimate in result.estimates.items()}
    assert read == {
        "msm[(intercept)]": True,
        "msm[a]": True,
        "msm[V]": False,
        "msm[a:V]": False,
    }
    assert all(estimate.stamped_df is None for estimate in result.estimates.values())
    # The sum of the two withheld slopes is the slope of arm 1, which 30 rows decide.
    both = result.contrast(lambda t: t[0] + t[1], ["msm[V]", "msm[a:V]"])
    assert both.supplies_inference


def dose_frame(rare: int) -> Any:
    """Three arms, the last on ``rare`` rows."""
    rng = np.random.default_rng(2)
    arm = np.r_[np.full(rare, 2.0), np.tile([0.0, 1.0], (ROWS - rare) // 2)]
    rng.shuffle(arm)
    w = rng.normal(size=ROWS)
    return pd.DataFrame({"W": w, "A": arm, "Y": 0.4 * arm + 0.5 * w + rng.normal(size=ROWS)})


def level_basis() -> MSM:
    """A working model of three arms: the mean of the first, and the others less it."""
    return MSM(
        lambda level, data: np.column_stack(
            [np.full(len(data), float(level == k)) + (k == 0) * (level != 0) for k in range(3)]
        ),
        terms=("one", "first", "second"),
        design_kind="known",
    )


def level_model(frame: Any, repeats: int = 1) -> Any:
    return TMLE(
        msm=level_basis(),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        cross_fit=repeats > 1,
        n_folds=2,
        repeats=repeats,
        q_bounds=(-12.0, 14.0),
        random_state=0,
    ).fit(frame, outcome="Y", treatment="A", covariates=["W"])[None]


@pytest.mark.parametrize(("rare", "repeats"), [(2, 1), (12, 1), (12, 3)])
def test_each_level_of_a_working_model_reads_its_own_rows(rare: int, repeats: int) -> None:
    result = level_model(dose_frame(rare), repeats)
    means = working_model_means(result)
    assert means.reference_df[:2] == (None, None)
    assert all(np.isfinite(means.lower[:2])) and np.isfinite(means.estimate).all()
    whole = result.contrast(lambda t: t[0] + t[1], ["msm[one]", "msm[second]"])
    if rare == 2:
        assert np.isnan(means.lower[2]) and not whole.supplies_inference
    else:
        assert means.reference_df[2] == pytest.approx(whole.stamped_df, rel=1e-9)
        assert whole.stamped_df < 24.0
        assert means.lower[2] == pytest.approx(whole.ci[0], abs=1e-8)


def test_zero_weights_and_a_weight_scale_change_nothing() -> None:
    frame = draw()
    extra = pd.concat([frame, frame.head(20).assign(Y=9.0)], ignore_index=True)
    extra["w"] = np.r_[np.ones(ROWS), np.zeros(20)]
    frame["w"] = 1.0
    # A penalty would weigh the rows against a sum that counts the added ones.
    learner = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000)
    options = {"weights": "w", "cross_fit": False, "treatment_learner": learner}
    plain = fit(frame, **options)
    for other in (fit(extra, **options), fit(frame.assign(w=7.0), **options)):
        for name, estimate in plain.estimates.items():
            twin = other.estimates[name]
            assert twin.psi == pytest.approx(estimate.psi, rel=1e-6)
            # The unclustered variance divides by the row count less one, added rows included.
            assert twin.std_error == pytest.approx(estimate.std_error, rel=1e-4)
            read = [(e.stamped_df or np.inf) for e in (estimate, twin)]
            assert read[0] == pytest.approx(read[1], rel=1e-6)


def test_labels_and_order_of_the_clusters_change_nothing() -> None:
    frame = draw()
    plain = fit(frame, cluster="C", cross_fit=False)
    order = np.random.default_rng(5).permutation(ROWS)
    names = np.random.default_rng(6).permutation(ROWS // 4)
    moved = frame.assign(C=names[frame["C"].to_numpy()]).iloc[order].reset_index(drop=True)
    other = fit(moved, cluster="C", cross_fit=False)
    for name, estimate in plain.estimates.items():
        twin = other.estimates[name]
        assert twin.std_error == pytest.approx(estimate.std_error, rel=1e-7)
        assert (twin.stamped_df or 0.0) == pytest.approx(estimate.stamped_df or 0.0, rel=1e-7)


def test_one_row_in_each_cluster_gives_the_unclustered_interval() -> None:
    frame = draw().assign(C=np.arange(ROWS))
    rows, units = fit(frame, cross_fit=False), fit(frame, cluster="C", cross_fit=False)
    for name, estimate in rows.estimates.items():
        twin = units.estimates[name]
        # The clustered variance has no ``n / (n - 1)`` left: the correction cancels its divisor.
        expected = estimate.std_error * np.sqrt((ROWS - 1) / ROWS)
        assert twin.std_error == pytest.approx(expected, rel=1e-9)
        assert (twin.stamped_df or 0.0) == pytest.approx(estimate.stamped_df or 0.0, rel=1e-9)


def test_a_loaded_fit_reads_the_same_numbers(mixed: Any, tmp_path: Any) -> None:
    path = tmp_path / "fit.cleverly"
    mixed.save(path)
    loaded = cleverly.load(path)
    assert loaded.to_frame().equals(mixed.to_frame())
    assert loaded.heterogeneity_test() == mixed.heterogeneity_test()
    grid = {"V": [0.0, 1.0], "X": [0.0, 0.3]}
    one, two = (r.effect_curve().predict(grid, interval=True) for r in (loaded, mixed))
    pd.testing.assert_frame_equal(one, two)


def test_the_reports_run_on_a_mixed_fit(mixed: Any) -> None:
    frame = mixed.to_frame()
    assert np.isfinite(frame["ci_lower"]).all()
    assert mixed.assess() is not None
    test = mixed.heterogeneity_test()
    assert test.reference == "simulated covariance" and test.reference_df is None
    assert test.p_value > stats.chi2.sf(test.statistic, 2)
    assert "about 5 of them" in str(test) or "about 4 of them" in str(test)


def test_the_design_df_and_the_deciding_df_are_separate() -> None:
    """24 clusters give the design 22 df, and a term on five of them its own smaller df."""
    frame = draw(tuple(range(0, 40, 2)), rows=240)
    frame["C"] = np.arange(240) // 10
    frame["X2"] = np.random.default_rng(8).normal(size=240)
    for repeats in (1, 3):
        thin = fit(frame, cluster="C", repeats=repeats)
        assert thin.estimates[V].design_df == thin.estimates[X].design_df
        assert thin.estimates[V].stamped_df < 5.0 < thin.estimates[X].stamped_df <= 22.0
        test = thin.heterogeneity_test()
        assert test.reference_df == thin.estimates[X].design_df
    many = fit(draw(), cluster="C")
    assert {estimate.design_df for estimate in many.estimates.values()} == {None}


def test_the_test_of_one_term_is_the_terms_own(single: Any) -> None:
    alone = fit(draw(), ("V",))
    test = alone.heterogeneity_test()
    assert test.reference == "coefficient"
    assert test.p_value == alone.estimates[V].pvalue
    assert replace(alone.estimates[V], deciding_df=None).pvalue < test.p_value
