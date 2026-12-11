"""The balance bands of a fit with a survey design (X132 plan C sec. 2.6).

A design band keeps the null form's centre and linearization, ``SMD - centre ~ sum_i e_i / n``
with ``e_i = IF_i(A_i) - sum_a s_a IF_i(a)``, and reads the variance of that sum from the
design: the replicate variance against ``t`` on the design's degrees of freedom, the
case-control stratified sandwich, or the two-phase population and sampling terms around the
augmented centre. Each check below recomputes the variance by plain sums over the hand
influence curve of :mod:`tests.unit.test_covariate_balance_bands`. Every design band is
descriptive until the pilots measure its size, so a row outside it is never a finding.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly import ReplicateDesign
from cleverly.data.replicates import replicate_df, resolve_replicates
from cleverly.sensitivity import _balance_bands as bb
from cleverly.sensitivity import balance as balance_module
from cleverly.sensitivity import covariate_balance
from cleverly.validation._weight_calibration import CaseControlDesign, PhaseTwoDesign
from tests.unit.test_covariate_balance_bands import _hand_influence, _random_law

N = 240


def _residual(lay: bb.BalanceLayout, treatment: np.ndarray) -> np.ndarray:
    """``e``, ``(n, p)``, of the layout's one contrast, by the hand influence curve."""
    (contrast,) = lay.contrasts
    influence = _hand_influence(lay, treatment, contrast)
    centre = np.einsum("ia,iap->ip", lay.score, influence)
    return influence[np.arange(lay.n), treatment] - centre


def _spread(lay: bb.BalanceLayout, treatment: np.ndarray) -> np.ndarray:
    """``sum_a s_a (IF_i(a) - c_i)^2``, ``(n, p)``."""
    (contrast,) = lay.contrasts
    influence = _hand_influence(lay, treatment, contrast)
    centre = np.einsum("ia,iap->ip", lay.score, influence)
    return np.einsum("ia,iap->ip", lay.score, (influence - centre[:, None, :]) ** 2)


def _null_centre(lay: bb.BalanceLayout, treatment: np.ndarray) -> np.ndarray:
    return bb.null_form(lay, treatment, None).centre


def _jackknife(groups: int, n: int = N) -> Any:
    psu = np.arange(n) % groups
    columns = np.column_stack(
        [np.where(psu == g, 0.0, groups / (groups - 1)) for g in range(groups)]
    )
    design = ReplicateDesign(columns=tuple(f"jk{g}" for g in range(groups)), type="JK1")
    return resolve_replicates(columns, np.ones(n), design, None)


def test_a_band_design_sets_exactly_one_design() -> None:
    with pytest.raises(ValueError, match="exactly one design; got 0"):
        bb.BandDesign()
    rw = _jackknife(12)
    case = CaseControlDesign(
        case=np.zeros(N, bool), sets=None, prevalence=0.1, prevalence_se=0.0, method="sandwich"
    )
    with pytest.raises(ValueError, match="exactly one design; got 2"):
        bb.BandDesign(replicates=rw, case_control=case)
    assert bb.BandDesign(replicates=rw).reference == "replicate_t"
    assert bb.BandDesign(case_control=case).reference == "normal_case_control"
    assert set(bb.DESIGN_BAND_FORMS) == {"replicate_t", "normal_case_control", "normal_two_phase"}
    assert bb.DESIGN_BAND_FORMS == {
        "replicate_t": "tested",
        "normal_case_control": "tested",
        "normal_two_phase": "descriptive",
    }


def test_the_replicate_variance_is_the_replicate_spread_of_the_residual_mean() -> None:
    lay, treatment = _random_law(N, 2, seed=3)
    rw = _jackknife(24)
    form, nu = bb.design_form(lay, treatment, bb.BandDesign(replicates=rw))
    e = _residual(lay, treatment)
    totals = rw.multipliers.T @ e / N
    deviation = totals - e.sum(axis=0) / N if rw.mse else totals - totals.mean(axis=0)
    variance = rw.scale * (rw.rscales @ deviation**2)
    np.testing.assert_allclose(form.se, np.sqrt(variance), rtol=1e-9)
    np.testing.assert_allclose(form.centre, _null_centre(lay, treatment), rtol=1e-12)
    assert nu == replicate_df(rw) == 23
    assert not form.not_psd.any()

    observed = form.centre + 0.5 * form.se
    bands = bb.compute_bands(
        lay,
        treatment,
        observed,
        cluster=None,
        draws=None,
        seed_of=lambda: 0,
        design=bb.BandDesign(replicates=rw),
    )
    critical = stats.t.isf(bb.BALANCE_ALPHA / (2 * bands.family), nu)
    assert bands.reference == "replicate_t"
    assert bands.df == nu
    np.testing.assert_allclose(bands.high - form.centre, critical * form.se, rtol=1e-9)
    np.testing.assert_allclose(bands.p, 2.0 * stats.t.sf(0.5, nu), rtol=1e-9)
    assert critical > stats.norm.isf(bb.BALANCE_ALPHA / (2 * bands.family))


def _case_control(lay: bb.BalanceLayout, *, matched: bool, se: float = 0.0) -> CaseControlDesign:
    case = np.arange(lay.n) % 3 == 0
    sets = (np.arange(lay.n) // 4).astype(np.int64) if matched else None
    return CaseControlDesign(
        case=case,
        sets=sets,
        prevalence=None if matched else 0.1,
        prevalence_se=se,
        method="sandwich",
    )


def _sandwich(units: np.ndarray, strata: np.ndarray) -> np.ndarray:
    total = np.zeros(units.shape[1])
    for h in np.unique(strata):
        block = units[strata == h]
        size = block.shape[0]
        total += size / (size - 1) * np.sum((block - block.mean(axis=0)) ** 2, axis=0)
    return total


@pytest.mark.parametrize("matched", [False, True])
def test_the_case_control_variance_is_the_stratified_sandwich_of_the_residual(
    matched: bool,
) -> None:
    lay, treatment = _random_law(N, 2, seed=4)
    design = _case_control(lay, matched=matched)
    form, nu = bb.design_form(lay, treatment, bb.BandDesign(case_control=design))
    e = _residual(lay, treatment)
    if matched:
        assert design.sets is not None
        units = np.zeros((int(design.sets.max()) + 1, e.shape[1]))
        np.add.at(units, design.sets, e)
        variance = _sandwich(units, np.zeros(units.shape[0], int))
    else:
        variance = _sandwich(e, design.case.astype(int))
    np.testing.assert_allclose(form.se, np.sqrt(variance) / N, rtol=1e-9)
    np.testing.assert_allclose(form.centre, _null_centre(lay, treatment), rtol=1e-12)
    assert nu is None


def test_an_estimated_prevalence_widens_the_case_control_band() -> None:
    lay, treatment = _random_law(N, 2, seed=4)
    known, _ = bb.design_form(
        lay, treatment, bb.BandDesign(case_control=_case_control(lay, matched=False))
    )
    estimated, _ = bb.design_form(
        lay, treatment, bb.BandDesign(case_control=_case_control(lay, matched=False, se=0.02))
    )
    assert np.all(estimated.se > known.se)


def _two_phase_law() -> tuple[bb.BalanceLayout, np.ndarray, PhaseTwoDesign]:
    """A layout on a cohort whose base weight is zero off the phase-two rows."""
    rng = np.random.default_rng(6)
    lay, treatment = _random_law(N, 2, seed=6)
    sampling = rng.uniform(0.3, 0.9, N)
    sampling[:20] = 1.0  # rows sampled with certainty add no sampling term
    phase_two = rng.random(N) < sampling
    user = rng.uniform(0.5, 2.0, N)
    base = np.where(phase_two, user / sampling, 0.0)
    lay = bb.layout(lay.score, lay.clipped, base, lay.matrix, lay.contrasts)
    v = lay.matrix[:, :1]

    def augment(target: np.ndarray) -> np.ndarray:
        # A least-squares fit of each column on (1, V) over the phase-two rows.
        design = np.column_stack([np.ones(N), v])
        coef, *_ = np.linalg.lstsq(design[phase_two], target[phase_two], rcond=None)
        return design @ coef

    return lay, treatment, PhaseTwoDesign(phase_two, user, sampling, augment)


def test_the_two_phase_band_moves_to_the_augmented_centre_with_its_two_terms() -> None:
    lay, treatment, design = _two_phase_law()
    form, nu = bb.design_form(lay, treatment, bb.BandDesign(two_phase=design))
    e = _residual(lay, treatment)
    assert np.all(e[~design.phase_two] == 0.0)
    c = design.phase_two
    # ``user x`` on the phase-two rows, and its regression on the phase-one columns, whose
    # ``+G`` term on the rows outside phase two reads no user weight.
    x = np.where(c[:, None], e * design.sampling[:, None], 0.0)
    fitted = design.augment(x)
    ratio = np.where(c, 1.0 / design.sampling, 0.0)
    moment = ratio @ x - (c * ratio - 1.0) @ fitted
    shift = (e.sum(axis=0) - moment) / N
    population = design.sampling @ _spread(lay, treatment)
    pi = design.sampling[c]
    sampling = ((1.0 - pi) / pi**2) @ (x - fitted)[c] ** 2
    assert np.all(np.abs(shift) > 1e-6)
    np.testing.assert_allclose(form.centre, _null_centre(lay, treatment) + shift, rtol=1e-9)
    np.testing.assert_allclose(form.se, np.sqrt(population + sampling) / N, rtol=1e-9)
    assert nu is None


def test_draws_are_refused_with_a_design() -> None:
    lay, treatment = _random_law(N, 2, seed=3)
    with pytest.raises(ValueError, match="no exact redraw exists under a sampling design"):
        bb.compute_bands(
            lay,
            treatment,
            np.zeros(lay.rows),
            cluster=None,
            draws=400,
            seed_of=lambda: 0,
            design=bb.BandDesign(replicates=_jackknife(24)),
        )


# ------------------------------------------------------------------ fits with a design


@functools.cache
def _replicate_fit() -> Any:
    from tests.unit.test_weight_calibration_replicates import _fit

    return _fit(30)


@functools.cache
def _case_control_fit(matched: bool) -> Any:
    from tests.unit.test_weight_calibration_case_control import _fit

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit(matched)


def _captured(result: Any, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> tuple[Any, Any]:
    """The table, and the design ``covariate_balance`` passed to the bands."""
    seen: dict[str, Any] = {}
    original = balance_module.compute_bands

    def capture(*args: Any, **kwargs: Any) -> Any:
        seen["design"] = kwargs.get("design")
        return original(*args, **kwargs)

    monkeypatch.setattr(balance_module, "compute_bands", capture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return covariate_balance(result, **kw), seen.get("design")


def test_a_replicate_fit_prints_tested_t_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _replicate_fit()
    table, design = _captured(result, monkeypatch)
    assert design is not None and design.replicates is not None
    assert table.reference == "replicate_t"
    assert table.df == 29
    assert table.band_note is None
    for row in table.rows:
        assert row.smd_null_low < row.smd_null_high
        assert 0.0 <= row.smd_weighted_p <= 1.0
    text = " ".join(str(table.summary()).split())
    assert "t on the replicate design's 29 degrees of freedom" in text
    assert "0 of 1 differences after weighting lie outside their null bands" in text
    assert "is not called a finding" not in text
    assert "X132" not in text
    with pytest.raises(ValueError, match="no exact redraw"):
        _captured(result, monkeypatch, draws=400)


@pytest.mark.parametrize("matched", [False, True])
def test_a_case_control_fit_prints_sandwich_bands(
    matched: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    table, design = _captured(_case_control_fit(matched), monkeypatch)
    assert design is not None and design.case_control is not None
    assert (design.case_control.sets is not None) is matched
    assert table.reference == "normal_case_control"
    assert table.df is None
    assert all(np.isfinite(row.smd_null_high) for row in table.rows)
    assert "X132" not in str(table.summary())


def test_a_row_outside_a_tested_design_band_is_a_finding() -> None:
    table = covariate_balance(_replicate_fit())
    moved = tuple(replace(row, smd_weighted=row.smd_null_high + 1.0) for row in table.rows)
    outside = replace(table, rows=moved)
    assert len(outside.findings) == len(moved)
    assert outside.passed is False
    assert table.to_frame().shape[0] == 1


def test_a_row_outside_a_descriptive_design_band_is_not_a_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two-phase band ships descriptive; the switch is read the same way for any design."""
    table = covariate_balance(_replicate_fit())
    moved = tuple(replace(row, smd_weighted=row.smd_null_high + 1.0) for row in table.rows)
    outside = replace(table, rows=moved)
    monkeypatch.setitem(bb.DESIGN_BAND_FORMS, "replicate_t", "descriptive")
    assert outside.findings == ()
    assert outside.passed is None
    text = " ".join(str(outside.summary()).split())
    assert "1 of 1 differences after weighting lie outside their design bands" in text
    assert "is not called a finding" in text
    clustered = replace(outside, reference="normal_clustered", df=None)
    assert len(clustered.findings) == len(moved)
