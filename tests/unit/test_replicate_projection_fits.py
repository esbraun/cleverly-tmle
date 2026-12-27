"""What a projection fit reports under replicate weights when few units decide a term (X336).

The arithmetic is in ``test_replicate_projection_leverage.py``.  These tests read whole fits: each
route keeps what decides its coefficients under every variance, and the contrasts, curve points,
tests and bands agree with the coefficients.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import ReplicateDesign
from cleverly._inference_status import REPLICATE_DF_FLOOR
from cleverly.bases import Linear, Modifiers, UserBasis
from cleverly.data import CausalData
from cleverly.effect_modification import EffectModification
from cleverly.estimators import DRTMLE, TMLE
from cleverly.exceptions import CapabilityError
from cleverly.inference import cluster_jackknife, simultaneous_bands
from cleverly.inference.influence import make_estimate
from cleverly.inference.multiplier import median_bands
from cleverly.inference.replicate import (
    replicate_centring_warning,
    replicate_variance,
    with_linearized,
)
from cleverly.interventions import Incremental
from cleverly.longitudinal import IPSI, LTMLE, SDR, BlipProjection, LongitudinalData
from cleverly.longitudinal import estimator as longitudinal_module
from cleverly.msm import MSM
from tests.unit.test_replicate_weights import _brr, _jk1, _jkn

PAIRS = 20
PER = 10
THIN = (0, 3, 6, 9, 12, 15, 18, 21)
FEW = "few_deciding_units_plugin"


def units(thin: tuple[int, ...] = THIN, *, per: Any = PER, seed: int = 0) -> pd.DataFrame:
    """Sampling units of ``per`` rows in pairs, with ``V`` 1 in the units ``thin`` alone."""
    rng = np.random.default_rng(seed)
    psu = np.repeat(np.arange(2 * PAIRS), per)
    n = psu.size
    w, x = rng.normal(size=n), rng.uniform(-1.0, 1.0, n)
    v = np.isin(psu, thin).astype(float)
    a = rng.permutation(np.arange(n) % 2).astype(float)
    y = 0.4 * w + 0.3 * v + a * (0.5 + 0.4 * v + 0.6 * x + 0.5 * w) + rng.normal(size=n)
    return pd.DataFrame(
        {"Y": y, "A": a, "V": v, "X": x, "W": w, "psu": psu, "st": psu // 2, "wt": 1.0}
    )


def design(
    frame: pd.DataFrame, kind: str = "JKn", **settings: Any
) -> tuple[pd.DataFrame, ReplicateDesign]:
    """The frame with the replicate columns of ``kind``."""
    psu, stratum = frame["psu"].to_numpy(), frame["st"].to_numpy()
    multipliers = {
        "JK1": lambda: _jk1(psu),
        "JKn": lambda: _jkn(psu, stratum),
        "BRR": lambda: _brr(psu, stratum, PAIRS),
    }[kind]()
    names = tuple(f"r{j}" for j in range(multipliers.shape[1]))
    columns = pd.DataFrame(multipliers * frame["wt"].to_numpy()[:, None], columns=list(names))
    if kind != "JK1":
        settings.setdefault("strata", "st")
    return pd.concat([frame, columns], axis=1), ReplicateDesign(names, kind, **settings)


def quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def point(frame: pd.DataFrame, rep: Any = None, **settings: Any) -> Any:
    """A fit of the projection on ``terms``, or of a working model with ``msm=``."""
    terms = settings.pop("terms", ("V", "X"))
    estimator = settings.pop("estimator", TMLE)
    options: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "cross_fit": False,
        "q_bounds": (-12.0, 14.0),
        "random_state": 0,
        "simultaneous": False,
    }
    if "msm" not in settings:
        options["effect_modification"] = EffectModification(
            Linear(list(terms)), Modifiers(list(terms)), "difference"
        )
    known = settings.pop("treatment_probabilities", None)
    frame = frame.assign(p=0.5)
    columns: dict[str, Any] = {} if rep is None else {"replicates": rep}
    if rep is None or rep.type == "other":
        columns["id"] = "psu"
    data = CausalData.from_frame(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W", *(c for c in ("V", "X", "Z") if c in frame)],
        weights="wt",
        treatment_probabilities=known,
        **columns,
    )
    return quiet(lambda: estimator(**(options | settings)).fit(data).single())


def named(result: Any, end: str) -> Any:
    """The estimate whose name ends in ``[end]``."""
    (found,) = [e for name, e in result.estimates.items() if name.endswith(f"[{end}]")]
    return found


# ---- One design, two variances ------------------------------------------------------------------


@pytest.mark.parametrize("equal", [True, False])
def test_the_delete_one_design_gives_the_clustered_variance(equal: bool) -> None:
    """In sample the two fits have the same estimates, and both variances match one target."""
    per = PER if equal else np.random.default_rng(1).integers(4, 16, 2 * PAIRS)
    frame, rep = design(units(per=per), "JK1")
    terms = ("V",) if equal else ("V", "X")
    if equal:
        # Units of equal size, with one arm of five rows each.
        frame["A"] = np.tile([0.0, 1.0], len(frame) // 2)
    settings: dict[str, Any] = {"terms": terms}
    if equal:
        # The covariate of the fluctuation is then constant in each arm of a unit.
        settings["treatment_learner"] = DummyClassifier()
    clustered, replicated = point(frame, **settings), point(frame, rep, **settings)
    for name, estimate in replicated.estimates.items():
        other = clustered.estimates[name]
        assert estimate.psi == pytest.approx(other.psi, rel=1e-12)
        assert estimate.variance == pytest.approx(other.variance, rel=1e-10 if equal else 3e-4)


# ---- The reference ------------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["JKn", "BRR"])
def mixed(request: pytest.FixtureRequest) -> Any:
    """A fit with one term that eight units decide and two that every unit does."""
    return point(*design(units(), request.param))


def test_the_thin_term_alone_reads_its_own_reference(mixed: Any) -> None:
    thin = named(mixed, "V")
    assert 4.0 < thin.reference_df < 10.0 and thin.design_df == PAIRS
    for name in ("(intercept)", "X"):
        assert 11.0 < named(mixed, name).reference_df <= PAIRS
    (part,) = thin.deciding
    assert thin.reference_df == part.deciding_df
    half = stats.t.ppf(0.975, thin.reference_df) * thin.std_error
    assert thin.ci[1] - thin.psi == pytest.approx(half, rel=1e-9)
    curve = np.asarray(thin.influence_curve)
    assert thin.variance == pytest.approx(replicate_variance(curve, mixed.data.replicates))


def test_no_reference_exceeds_the_declared_degrees_of_freedom() -> None:
    result = point(*design(units(), degf=4))
    for name in ("(intercept)", "X"):
        estimate = named(result, name)
        assert estimate.deciding[0].deciding_df > 5.0
        assert estimate.reference_df == 4.0


def test_a_contrast_a_point_and_a_test_agree_with_the_coefficient(mixed: Any) -> None:
    (one, thin) = (named(mixed, n) for n in ("(intercept)", "V"))
    contrast = mixed.contrast(lambda t: t[0] + t[1], [one.name, thin.name])
    curve = mixed.effect_curve()
    at = curve.predict({"V": [1.0], "X": [0.0]}, interval=True).iloc[0]
    read = curve.model.references({"V": [1.0], "X": [0.0]})
    assert contrast.std_error == pytest.approx(at["std_err"], rel=1e-9)
    assert contrast.reference_df == pytest.approx(read.df[0], rel=1e-9)
    assert contrast.ci == pytest.approx((at["ci_lower"], at["ci_upper"]), rel=1e-8)
    assert contrast.design_df == PAIRS and contrast.reference_df < 10.0
    # The difference of two points at the same X is the coefficient itself.
    alone = mixed.contrast(lambda t: t[1] * 1.0, [one.name, thin.name])
    assert alone.ci == pytest.approx(thin.ci, rel=1e-8)


def test_the_test_of_one_term_is_the_terms_own() -> None:
    result = point(*design(units()), terms=("V",))
    test = result.heterogeneity_test()
    assert test.reference == "coefficient" and test.reference_df == PAIRS
    assert test.p_value == pytest.approx(named(result, "V").pvalue, rel=1e-9)


def test_the_test_of_two_terms_reads_the_law_of_the_design(mixed: Any) -> None:
    test = mixed.heterogeneity_test()
    assert test.df == 2 and test.reference_df == PAIRS
    assert test.deciding_units == pytest.approx(named(mixed, "V").reference_df + 1.0)
    assert test.reference in ("simulated covariance", "Hotelling F")
    assert test.p_value > stats.chi2.sf(test.statistic, 2)


def test_a_band_reads_the_smallest_reference_of_its_grid(mixed: Any) -> None:
    grid = {"V": [0.0, 1.0], "X": [0.0, 0.0]}
    model = mixed.effect_curve().model
    dense = model.band({"V": [0.0, 0.0], "X": [-0.5, 0.5]}, random_state=0)
    band = model.band(grid, random_state=0)
    thin = model.references(grid).df.min()
    assert band.critical_value > stats.t.ppf(0.975, thin)
    assert band.critical_value > dense.critical_value
    # At one point the band is that point's interval.
    alone = {"V": [1.0], "X": [0.0]}
    own = model.references(alone).df[0]
    critical = model.band(alone, n_replicates=20_000, random_state=0).critical_value
    assert critical == pytest.approx(stats.t.ppf(0.975, own), abs=0.08)
    assert critical > stats.t.ppf(0.975, PAIRS) + 0.2


@pytest.mark.parametrize("repeats", [1, 3])
def test_a_band_over_coefficients_reads_their_own_references(repeats: int) -> None:
    folds: dict[str, Any] = {} if repeats == 1 else {"cross_fit": True, "n_folds": 2}
    result = point(*design(units()), repeats=repeats, **folds)
    thin = named(result, "V")

    def band(estimates: dict[str, Any], reference: Any) -> Any:
        if repeats == 1:
            return simultaneous_bands(estimates, band_reference=reference, random_state=0)
        draws = [draw.estimates for draw in result.repeats]
        return median_bands(draws, estimates, band_reference=reference, random_state=0)

    alone = band({thin.name: thin}, "t")
    assert alone.bands[thin.name] == pytest.approx(thin.ci, rel=1e-9)
    assert alone.reference_df[thin.name] == thin.reference_df < 10.0
    joint = band(dict(result.estimates), "t").bands[thin.name]
    assert joint[0] < thin.ci[0] and joint[1] > thin.ci[1]
    with pytest.raises(CapabilityError, match="few sampling units"):
        band({thin.name: thin}, "normal")


def test_a_normal_band_stays_where_every_unit_decides_the_terms() -> None:
    result = point(*design(units(tuple(range(0, 40, 2)))), terms=("V",))
    assert named(result, "V").reference_df > 17.0
    assert len(simultaneous_bands(result.estimates, random_state=0).bands) == 2


def test_a_point_that_one_unit_decides_is_withheld_in_any_coding() -> None:
    frame, rep = design(units((0,)), "JK1")

    def coded(modifiers: Any) -> np.ndarray:
        v = np.asarray(modifiers["V"], dtype=float)
        return np.column_stack([1.0 - v, v])

    basis = UserBasis(coded, terms=("z", "v"), columns=("V",), basis_kind="known")
    settings = {"effect_modification": EffectModification(basis, Modifiers(["V"]), "difference")}
    read = point(frame, rep, **settings).effect_curve().predict({"V": [0.0, 1.0]}, interval=True)
    assert np.isfinite(read["ci_lower"]).tolist() == [True, False]


# ---- Withheld terms -----------------------------------------------------------------------------


def one_pair_level(**settings: Any) -> tuple[pd.DataFrame, ReplicateDesign]:
    """An indicator level that no replicate deletes, held by the units 0 and 1."""
    frame, rep = design(units((0, 1)))
    held = [f"r{j}" for j in range(2)]
    frame[held] = 1.0
    if settings.pop("rounded", False):
        # Weights of the file rounded to 2 decimals move by up to .005.
        noise = np.tile([0.0, 0.01], len(frame) // 2)
        for j, column in enumerate(held):
            frame.loc[frame["psu"] == j, column] += noise[:PER]
    # ``r0`` and ``r1`` delete nothing, so the design is declared by its constants.
    return frame, ReplicateDesign(
        rep.columns, "other", scale=1.0, rscales=(0.5,) * 40, degf=PAIRS - 1, mse=True
    )


@pytest.mark.parametrize("rounded", [False, True])
def test_a_level_without_a_design_variance_is_withheld_alone(rounded: bool) -> None:
    frame, rep = one_pair_level(rounded=rounded)

    def cells(arm: Any, data: Any) -> np.ndarray:
        v = np.asarray(data["V"], dtype=float)
        return np.column_stack([1.0 - v, v, arm * (1.0 - v), arm * v])

    coded = MSM(design=cells, terms=("z", "v", "az", "av"), design_kind="known")
    result = point(frame, rep, msm=coded, estimands=["msm"])
    read = {name: named(result, name).inference for name in ("z", "v", "az", "av")}
    assert read["v"] == read["av"] == FEW
    assert read["z"] != FEW and named(result, "az").supplies_inference
    assert named(result, "v").design_status not in (None, FEW)


@pytest.mark.parametrize("offset", [0.0, 100.0])
def test_a_treatment_coding_shows_its_terms_and_withholds_the_level(offset: float) -> None:
    frame, rep = one_pair_level(rounded=True)
    frame["V"] += offset
    result = point(frame, rep, terms=("V",))
    slope = named(result, "V")
    assert slope.supplies_inference and np.isfinite(slope.ci).all()
    one = named(result, "(intercept)")
    level = result.contrast(lambda t: t[0] + (offset + 1.0) * t[1], [one.name, slope.name])
    assert level.inference == FEW
    read = result.effect_curve().predict({"V": [offset, offset + 1.0]}, interval=True)
    assert np.isfinite(read["ci_lower"]).tolist() == [True, False]


def test_a_level_in_one_unit_of_each_pair_keeps_every_interval() -> None:
    """Its curve has a nonzero row in one unit a stratum, which left no design df (F1)."""
    frame, rep = design(units(tuple(range(0, 16, 2))))

    def cells(arm: Any, data: Any) -> np.ndarray:
        v = np.asarray(data["V"], dtype=float)
        return np.column_stack([1.0 - v, v, arm * (1.0 - v), arm * v])

    coded = MSM(design=cells, terms=("z", "v", "az", "av"), design_kind="known")
    result = point(frame, rep, msm=coded, estimands=["msm"])
    assert all(e.supplies_inference for e in result.estimates.values())
    frame.loc[frame["V"] == 1.0, "A"] = 1.0
    emptied = point(frame, rep, msm=coded, estimands=["msm"])
    shown = {name: named(emptied, name).supplies_inference for name in ("z", "v", "az", "av")}
    assert shown == {"z": True, "v": False, "az": True, "av": False}


# ---- Each variance ------------------------------------------------------------------------------


VARIANCES: dict[str, dict[str, Any]] = {
    "linearized": {},
    "refit": {"replicate_variance": "refit"},
    "jackknife": {"cluster_variance": "jackknife", "cross_fit": True, "n_folds": 2},
}


def spread(thin: tuple[int, ...], variance: str, **settings: Any) -> Any:
    frame, rep = design(units(thin), settings.pop("kind", "JK1"))
    if settings.pop("empty", False):
        frame.loc[frame["V"] == 1.0, "A"] = 1.0
    settings |= {"msm": MSM.linear(modifiers=("V", "X")), "estimands": ["msm"]}
    return point(
        frame, None if variance == "jackknife" else rep, **(VARIANCES[variance] | settings)
    )


@pytest.mark.parametrize("variance", VARIANCES)
def test_each_variance_reads_a_t_and_withholds(variance: str) -> None:
    thin = named(spread(THIN, variance), "V")
    assert 8.0 < thin.reference_df < 12.0
    half = stats.t.ppf(0.975, thin.reference_df) * thin.std_error
    assert thin.ci[1] - thin.psi == pytest.approx(half, rel=1e-9)
    withheld = spread((0, 3), variance)
    assert named(withheld, "V").inference == FEW
    assert named(withheld, "X").supplies_inference
    emptied = spread(THIN, variance, empty=True)
    assert named(emptied, "V").inference == FEW
    assert named(emptied, "(intercept)").supplies_inference


@pytest.mark.parametrize("variance", ["refit", "jackknife"])
def test_a_refit_variance_reads_the_first_order_curve(variance: str) -> None:
    """Its refits hold the leverage already, so the standard error is theirs."""
    result = spread(THIN, variance)
    thin = named(result, "V")
    curve = np.asarray(thin.influence_curve)
    assert abs(float(np.mean(curve))) < 1e-8
    if variance == "refit":
        design = thin.replicate.design
        corrected = float(np.sqrt(replicate_variance(curve, design)))
        (part,) = thin.deciding
        linear = part.coefficients @ part.design.linearized @ part.coefficients
        assert linear > 1.05 * corrected**2
        assert linear == pytest.approx(named(spread(THIN, "linearized"), "V").variance, rel=1e-9)


def three_levels(variance: str, reference: tuple[int, ...]) -> tuple[Any, pd.DataFrame]:
    """A working model of three levels: the units ``reference``, the four of ``V``, the others."""
    held = (6, 9, 12, 15)
    frame, rep = design(units(held), "JK1")
    frame["Z"] = (~frame["psu"].isin((*reference, *held))).astype(float)
    settings = VARIANCES[variance] | {
        "msm": MSM.linear(modifiers=("V", "Z", "X")),
        "estimands": ["msm"],
    }
    return point(frame, None if variance == "jackknife" else rep, **settings), frame


@pytest.mark.parametrize("variance", ["refit", "jackknife"])
def test_a_contrast_that_cancels_a_thin_level_reads_the_refits(variance: str) -> None:
    result, frame = three_levels(variance, (0, 3))
    level, other = (named(result, f"a:{end}") for end in "VZ")
    assert other.inference == FEW
    first = result.contrast(lambda t: t[0] - t[1], [level.name, other.name])
    second = result.contrast(lambda t: t[1] - t[0], [other.name, level.name])
    assert first.ci == pytest.approx(second.ci, rel=1e-9)
    assert first.supplies_inference and 2.0 < first.reference_df < 6.0
    record = first.replicate if variance == "refit" else first.jackknife
    names = record.covariance.names
    kept = record.covariance.values if variance == "refit" else record.covariance.leave_one_out
    gap = kept[:, names.index(level.name)] - kept[:, names.index(other.name)]
    if variance == "refit":
        # The values are the estimates of fits on each column of weights.
        settings = {"msm": MSM.linear(modifiers=("V", "Z", "X")), "estimands": ["msm"]}
        for column in (0, 6):
            part = frame.assign(wt=frame[f"r{column}"])
            refit = point(part, **settings)
            own = named(refit, "a:V").psi - named(refit, "a:Z").psi
            assert gap[column] == pytest.approx(own, abs=1e-6)
    centre = first.psi if variance == "refit" and record.design.mse else gap.mean()
    expected = 39.0 / 40.0 * np.sum((gap - centre) ** 2)
    assert first.variance == pytest.approx(expected, rel=1e-9)
    # The first-order curve of the fit is another number.
    curve = np.asarray(first.influence_curve)
    totals = np.bincount(frame["psu"], weights=curve) / len(frame)
    assert expected > 1.2 * np.sum(totals**2)


@pytest.mark.parametrize("variance", ["refit", "jackknife"])
def test_a_contrast_is_withheld_where_a_refit_loses_the_level(variance: str) -> None:
    """Without the one unit of the reference level no refit has the coefficients."""
    result, _ = three_levels(variance, (0,))
    names = [named(result, f"a:{end}").name for end in "VZ"]
    assert not any(result.estimates[name].supplies_inference for name in names)
    for order in (names, names[::-1]):
        contrast = result.contrast(lambda t: t[0] - t[1], order)
        assert (
            contrast.inference == f"{'replicate' if variance == 'refit' else variance}_refit_plugin"
        )


def test_an_estimate_without_refits_has_no_contrast_in_either_order() -> None:
    result, _ = three_levels("refit", (0, 3))
    names = [named(result, f"a:{end}").name for end in "VX"]
    estimate = result.estimates[names[0]]
    bare = replace(estimate, replicate=replace(estimate.replicate, covariance=None, gradient=None))
    object.__setattr__(result, "estimates", {**result.estimates, names[0]: bare})
    for order in (names, names[::-1]):
        with pytest.raises(CapabilityError, match="different fits"):
            result.contrast(lambda t: t[0] - t[1], order)


def test_a_half_sample_refit_with_thin_units_shows_its_interval() -> None:
    """Half of the eight units leave about three, whose own variance is not read."""
    result = spread(tuple(range(8)), "refit", kind="BRR")
    assert named(result, "V").supplies_inference
    assert not named(result, "V").replicate.failed_replicates


def test_a_refit_fails_when_its_point_is_no_estimate() -> None:
    """An empty cell is an extrapolation, and a status before the count can be a failure too."""
    shown = named(spread((0, 3), "linearized"), "V")
    emptied = named(spread(THIN, "linearized", empty=True), "V")
    assert shown.inference == emptied.inference == FEW
    failed = cluster_jackknife.refit_withheld
    assert not failed(shown) and failed(emptied)
    assert failed(replace(shown, design_status="constant_arm_cell_plugin"))
    plain = make_estimate("m", 0.0, np.array([1.0, -1.0, 0.5]), n=3, rule_widened=False)
    assert not failed(plain)


def test_a_refit_keeps_the_linearized_variance_of_the_corrected_curve() -> None:
    refit, linearized = (named(spread(THIN, kind), "V") for kind in ("refit", "linearized"))
    read = with_linearized(refit, refit.replicate.design)
    assert read.variance == pytest.approx(linearized.variance, rel=1e-10)
    first_order = replicate_variance(refit.influence_curve, refit.replicate.design)
    assert abs(first_order / read.variance - 1.0) > 0.01


def test_a_longitudinal_refit_keeps_the_first_order_curve() -> None:
    refit, linearized = (
        longitudinal(LTMLE, THIN, replicate_variance=kind) for kind in ("refit", "linearized")
    )
    for name, estimate in refit.estimates.items():
        assert estimate.deciding and estimate.score_offset == 0.0
        assert linearized.estimates[name].score_offset != 0.0
        assert abs(np.mean(estimate.influence_curve)) < 1e-6


@pytest.mark.parametrize("variance", ["refit", "jackknife"])
def test_a_longitudinal_contrast_that_cancels_a_thin_level_reads_the_refits(variance: str) -> None:
    def leveled(label: Any, horizon: int, data: Any) -> np.ndarray:
        return np.column_stack([dosed(label, horizon, data), np.asarray(data["Z"], dtype=float)])

    known = MSM(design=leveled, terms=("1", "d", "v", "z"), design_kind="known", link="identity")
    result = longitudinal(
        LTMLE,
        (6, 9, 12, 15),
        reference=(0, 3),
        clustered=variance == "jackknife",
        msm=known,
        **{key: value for key, value in VARIANCES[variance].items() if key != "cross_fit"},
    )
    (v,) = [name for name in result.estimates if name.endswith("[v]")]
    (z,) = [name for name in result.estimates if name.endswith("[z]")]
    assert result.estimates[z].inference == FEW
    first = result.contrast(lambda t: t[0] - t[1], [v, z])
    second = result.contrast(lambda t: t[1] - t[0], [z, v])
    assert first.supplies_inference
    assert first.ci == pytest.approx(second.ci, rel=1e-9)
    covariance = (first.replicate if variance == "refit" else first.jackknife).covariance
    values = covariance.values if variance == "refit" else covariance.leave_one_out
    gap = values[:, covariance.names.index(v)] - values[:, covariance.names.index(z)]
    centre = first.psi if variance == "refit" and first.replicate.design.mse else gap.mean()
    spread_of = 39.0 / 40.0 * np.sum((gap - centre) ** 2)
    assert first.variance == pytest.approx(spread_of, rel=1e-9)


# ---- Routes -------------------------------------------------------------------------------------


def panel(thin: tuple[int, ...], *, events: bool = False) -> tuple[pd.DataFrame, Any]:
    rng = np.random.default_rng(2)
    frame = units(thin)
    n = len(frame)
    frame["A2"] = rng.binomial(1, 0.5, n).astype(float)
    frame["L"] = 0.4 * frame["A"] + 0.4 * frame["W"] + rng.normal(size=n)
    linear = frame["A"] + frame["A2"] + 0.4 * frame["W"] + 0.3 * frame["V"]
    frame["Y"] = linear + rng.normal(size=n)
    frame["B"] = (frame["Y"] > 1.0).astype(float)
    if events:
        frame["Y1"] = rng.binomial(1, expit(-1.0 - 0.4 * frame["A"])).astype(float)
        gone = frame["Y1"] == 1.0
        later = rng.binomial(1, expit(-0.8 - 0.4 * frame["A2"])).astype(float)
        frame["Y2"] = np.where(gone, np.nan, later)
        frame.loc[gone, "A2"] = np.nan
    return design(frame, "JK1")


DOSES = {"never": 0.0, "always": 1.0, "0.5": 0.5, "2": 1.0}


def dosed(label: Any, horizon: int, data: Any) -> np.ndarray:
    v = np.asarray(data["V"], dtype=float)
    dose = next(d for part, d in DOSES.items() if part in str(label))
    return np.column_stack([np.ones_like(v), np.full_like(v, dose), v])


def longitudinal(estimator: Any, thin: tuple[int, ...], **settings: Any) -> Any:
    hazard = settings.get("survival_model") == "hazard"
    if hazard:
        settings["targeting"] = "one_step"
    outcome = settings.pop("outcome", "Y")
    clustered = settings.pop("clustered", False)
    reference = settings.pop("reference", None)
    frame, rep = panel(thin, events=hazard)
    if reference is not None:
        frame["Z"] = (~frame["psu"].isin((*thin, *reference))).astype(float)
    data = LongitudinalData.from_frame(
        frame,
        outcome=["Y1", "Y2"] if hazard else outcome,
        treatment=["A", "A2"],
        baseline=["W", "V"] if reference is None else ["W", "V", "Z"],
        time_varying=None if hazard else [[], ["L"]],
        weights="wt",
        **({"id": "psu"} if clustered else {"replicates": rep}),
    )
    binary = hazard or outcome == "B"
    options: dict[str, Any] = {
        "outcome_learner": LogisticRegression() if binary else LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
    }
    if not hazard:
        options["pseudo_learner"] = LinearRegression()
    if not binary:
        options["q_bounds"] = (-8.0, 10.0)
    if estimator is not BlipProjection:
        options["msm"] = MSM(
            design=dosed,
            terms=("1", "d", "v"),
            design_kind="known",
            link="logit" if hazard else "identity",
        )
    leading = settings.pop("leading", {"never": 0, "always": 1})
    return quiet(lambda: estimator(leading, **(options | settings)).fit(data))


ROUTES: dict[str, Callable[[tuple[int, ...]], Any]] = {
    "projection": lambda thin: point(*design(units(thin), "JK1"), terms=("V",)),
    "working model": lambda thin: point(
        *design(units(thin), "JK1"), msm=MSM.linear(modifiers=("V",)), estimands=["msm"]
    ),
    "doubly robust": lambda thin: point(
        *design(units(thin), "JK1"),
        terms=("V",),
        estimator=DRTMLE,
        treatment_probabilities={1: "p", 0: "p"},
    ),
    "LTMLE": lambda thin: longitudinal(LTMLE, thin),
    "hazard": lambda thin: longitudinal(LTMLE, thin, survival_model="hazard"),
    "SDR": lambda thin: longitudinal(SDR, thin),
    "IPSI": lambda thin: longitudinal(IPSI, thin, leading=[Incremental(0.5), Incremental(2.0)]),
    "blip": lambda thin: longitudinal(BlipProjection, thin, leading=[2], features={2: ["V"]}),
}


@pytest.mark.parametrize("route", ROUTES)
def test_each_route_keeps_what_decides_its_terms(route: str) -> None:
    """A level in one unit of a delete-one design is withheld, and one in eight reads a t."""
    for thin, shown in (((0,), False), (THIN, True)):
        result = ROUTES[route](thin)
        # Every route but the blip names its terms, and the blip's history holds ``V``.
        read = [e for name, e in result.estimates.items() if _of_level(name)]
        others = [e for name, e in result.estimates.items() if not _of_level(name)]
        assert read and others
        assert all(e.deciding for e in (*read, *others))
        assert {e.supplies_inference for e in read} == {shown}
        assert all(e.supplies_inference for e in others)
        assert all(e.design_df == 39 for e in others)
        if shown:
            assert all(8.0 < e.reference_df < 12.0 for e in read)
        else:
            assert {e.inference for e in read} == {FEW}


@pytest.mark.parametrize("route", ["LTMLE", "hazard", "SDR", "IPSI", "blip"])
def test_each_sequential_route_reports_the_corrected_variance(route: str) -> None:
    """A delete-one design gives the clustered variance, which holds the correction."""
    settings: dict[str, Any] = {
        "hazard": {"survival_model": "hazard"},
        "IPSI": {"leading": [Incremental(0.5), Incremental(2.0)]},
        "blip": {"leading": [2], "features": {2: ["V"]}},
    }.get(route, {})
    estimator = {"SDR": SDR, "IPSI": IPSI, "blip": BlipProjection}.get(route, LTMLE)
    clustered = longitudinal(estimator, THIN, clustered=True, **settings)
    result = longitudinal(estimator, THIN, **settings)
    level = [name for name in result.estimates if _of_level(name)]
    assert level
    for name in level:
        estimate, other = result.estimates[name], clustered.estimates[name]
        assert estimate.psi == pytest.approx(other.psi, rel=1e-9)
        assert estimate.variance == pytest.approx(other.variance, rel=1e-4)


def _of_level(name: str) -> bool:
    return any(end in name for end in ("[V]", "[v]", ":V]", ":v]"))


def test_a_constant_cell_withholds_the_term_that_reads_it() -> None:
    """Every outcome of one regimen is 1 at ``V = 1``, so the working model reads no error there."""
    frame, rep = panel(THIN)
    cell = (frame["V"] == 1.0) & (frame["A"] == 1.0) & (frame["A2"] == 1.0)
    frame.loc[cell, "B"] = 1.0

    def cells(label: Any, horizon: int, data: Any) -> np.ndarray:
        v, dose = np.asarray(data["V"], dtype=float), float(str(label) == "always")
        return np.column_stack([np.ones_like(v), np.full_like(v, dose), v, dose * v])

    data = LongitudinalData.from_frame(
        frame,
        outcome="B",
        treatment=["A", "A2"],
        baseline=["W", "V"],
        time_varying=[[], ["L"]],
        weights="wt",
        replicates=rep,
    )
    result = quiet(
        lambda: LTMLE(
            {"never": 0, "always": 1},
            msm=MSM(design=cells, terms=("1", "d", "v", "dv"), design_kind="known"),
            outcome_learner=LogisticRegression(),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=1,
            random_state=0,
            simultaneous=False,
        ).fit(data)
    )
    shown = {term: named(result, term).supplies_inference for term in ("1", "d", "v", "dv")}
    assert shown == {"1": True, "d": True, "v": True, "dv": False}


# ---- The centring warning -----------------------------------------------------------------------


def _shifted(result: Any, by: float) -> Any:
    """The fit with a score of ``by`` left in the curve of each estimate."""
    moved = {
        name: replace(e, influence_curve=np.asarray(e.influence_curve) + by)
        for name, e in result.estimates.items()
    }
    out = copy.copy(result)
    object.__setattr__(out, "estimates", moved)
    return out


@pytest.mark.parametrize("route", ["projection", "SDR", "IPSI"])
def test_the_centring_warning_reads_the_score_and_not_the_correction(
    route: str,
) -> None:
    result = ROUTES[route](THIN)
    assert max(abs(e.score_offset) for e in result.estimates.values()) > 1e-6
    assert replicate_centring_warning(result) is None
    if route != "projection":
        # The curve of a sequential fit is centred by construction, so any score is a defect.
        assert "msm" in str(replicate_centring_warning(_shifted(result, 1e-4)))
        plain = {n: replace(e, score_offset=0.0) for n, e in result.estimates.items()}
        object.__setattr__(result, "estimates", plain)
        assert replicate_centring_warning(result) is not None


# ---- Stored and repeated fits -------------------------------------------------------------------


def test_splits_on_both_sides_of_the_smallest_design_make_one_estimate() -> None:
    """The support reads the design's count, which the splits share."""
    result = longitudinal(LTMLE, tuple(range(12)), n_folds=2, repeats=3, random_state=0)
    level = next(e for name, e in result.estimates.items() if _of_level(name))
    read = [part.deciding_df for part in level.deciding]
    assert min(read) < REPLICATE_DF_FLOOR < max(read)
    assert level.reference_df == min(read) and level.design_df == 39


def test_repeats_read_the_split_with_the_fewest_units() -> None:
    frame, rep = design(units())
    result = point(frame, rep, cross_fit=True, n_folds=2, repeats=3)
    thin = named(result, "V")
    assert len(thin.deciding) == 3
    assert thin.reference_df == min(part.deciding_df for part in thin.deciding)


def test_a_stratum_reads_its_own_units() -> None:
    frame, rep = design(units(tuple(range(0, 24, 2))))
    frame["S"] = (frame["psu"] % 4 < 2).astype(int)
    data = CausalData.from_frame(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W", "V", "S"],
        weights="wt",
        strata="S",
        replicates=rep,
    )
    projection = EffectModification(Linear(["V"]), Modifiers(["V"]), "difference")
    fitted = quiet(
        lambda: (
            TMLE(
                effect_modification=projection,
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                cross_fit=False,
                q_bounds=(-12.0, 14.0),
                random_state=0,
                simultaneous=False,
            )
            .fit(data)
            .single()
        )
    )
    slopes = {name: e for name, e in fitted.estimates.items() if "[V" in name}
    whole = [e.reference_df for name, e in slopes.items() if "S=" not in name]
    parts = [e.reference_df for name, e in slopes.items() if "S=" in name]
    assert len(whole) == 1 and len(parts) == 2
    assert max(parts) < 0.7 * whole[0]


def test_a_stored_and_a_retargeted_fit_read_the_same(mixed: Any, tmp_path: Any) -> None:
    path = tmp_path / "fit.pkl"
    mixed.save(path)
    loaded = cleverly.load(path)
    sweep = quiet(lambda: mixed.diagnostics.truncation_curve())
    fitted = sweep[sweep["is_fitted_bound"]].set_index("estimand")
    for name, estimate in mixed.estimates.items():
        other = loaded.estimates[name]
        assert (other.inference, other.reference_df) == (estimate.inference, estimate.reference_df)
        assert other.ci == estimate.ci
        limits = fitted.loc[name, ["ci_lower", "ci_upper"]].to_numpy(dtype=float)
        assert limits == pytest.approx(np.array(estimate.ci), rel=1e-6)
    assert mixed.to_frame()["reference_df"].notna().all()


def test_the_summary_names_both_counts(mixed: Any) -> None:
    text = " ".join(str(mixed.summary(detail="full")).split())
    assert "(20)" in text
    assert "A coefficient that few sampling units decide" in text


@pytest.mark.parametrize("thin", [THIN, (0,)])
def test_a_truncation_replay_reads_the_same(thin: tuple[int, ...]) -> None:
    """The replay refuses unless every number behind the fit is the same."""
    result = ROUTES["LTMLE"](thin)
    lower, upper = result.config.g_bounds
    curve = quiet(lambda: result.diagnostics.truncation_curve(bounds=[(lower, upper)]))
    assert curve["is_fitted_bound"].all() and (curve["delta_from_fitted"] == 0.0).all()
    replay = longitudinal_module._refit_bound(result, result.repeats[0], (lower, upper))
    for name, estimate in result.estimates.items():
        found = replay.estimates[name]
        assert (found.inference, found.reference_df) == (estimate.inference, estimate.reference_df)
        assert found.variance == estimate.variance
