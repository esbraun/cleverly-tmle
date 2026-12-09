"""The declared design of the stratified incremental and MSM study, recomputed before any run.

Each condition below was declared with the study and is checked here from the law itself:

* the incremental stratum means, and the dose slopes, are resolvably apart (at least 0.03);
* the treatment mechanism of L1 overlaps between 0.25 and 0.75;
* the dose grid of L2 lies inside the 1st to 99th percentile of the dose in every cell;
* each declared control is displaced from the truth by at least one standard deviation of the
  positive arm at n = 2,000, computed as the population limit of the control's own estimator
  on the law's 36 support points.  The both-wrong robustness control is the exception: it is
  displaced at least 0.45 positive SD in every stratum, and a 300-replication smoke run before
  the declaration measured 1.37, 0.83 and 0.53 of its own SD, so the 99% interval of its
  standardized bias clears the 0.25 margin at R = 1,200 by design;
* the single-correct robustness configurations have the truth as their population limit;
* the published cells are the declared cells, with the declared law's truths, before any run;
* X158-F2: the 16 gating dose calibration cells pass together with at least 0.95 at R = 4,000,
  at a true SE ratio of 1 and at the weighted fluctuation's measured shifts, and each reading's
  chance per cell is the stated one; the interval-normal hazard contains L2's binned density, and its ``-0.4 V^2`` mutation control
  does not; the dose cells' sizes, seeds and roles are the declared ones.

It also pins why three planned families are not declared: on L1 their controls stay near the
truth, so they could not fail.

The population limits solve each estimator's estimating equations with the law's probabilities
as weights, so no number here is a Monte Carlo estimate.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import binom, norm
from sklearn.linear_model import LogisticRegression

from cleverly.learners.density import _long_expansion
from tests.studies import canonical_stratified_incremental_msm as study
from tests.studies import repeated_sizing
from tests.studies import stratified_alternating_law as law
from tests.studies import stratified_incremental_msm_properties as properties
from tests.studies.evidence.inference import Interval, clopper_pearson
from tests.studies.evidence.properties import TRUTH_ABSOLUTE_FLOOR
from tests.studies.evidence.property_verdicts import (
    CALIBRATION_READINGS,
    DIAGNOSTIC_ROLE,
    calibration_reading,
)
from tests.studies.evidence.seeds import stream_seed

N = 2_000
#: The displacement, in efficiency SDs, that a declared targeting control must reach.
CONTROL_FLOOR = 1.0
SUPPORT = np.asarray(law.SUPPORT, dtype=float)
V, W, A, Y = SUPPORT.T
PROBS = law.PROBS
G = np.asarray(law.base.propensity(W, V))
Q1 = np.asarray(law.base.outcome(1.0, W, V))
Q0 = np.asarray(law.base.outcome(0.0, W, V))
#: ``P(V = v, W = w)`` at each support point.
CELL = PROBS.reshape(3, 3, 2, 2).sum(axis=(2, 3)).ravel()[np.arange(PROBS.size) // 4]
#: One support point per ``(v, w)`` cell.
FIRST = (A == 0) & (Y == 0)


def _sd(name: str, link: str | None = None) -> float:
    return law.efficiency_sd(name, link) / np.sqrt(N)


def _projection_without_v() -> tuple[np.ndarray, np.ndarray]:
    """The logistic projection of ``Y`` on ``(A, W)``, at each support point and each arm."""
    model = LogisticRegression(C=1e12, max_iter=10_000, tol=1e-12).fit(
        np.column_stack([A, W]), Y, sample_weight=PROBS
    )

    def at(arm: float) -> np.ndarray:
        return model.predict_proba(np.column_stack([np.full_like(W, arm), W]))[:, 1]

    return at(1.0), at(0.0)


def _fluctuate(initial: np.ndarray, covariate: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``epsilon`` solving ``sum p w H (Y - expit(logit Q + H epsilon)) = 0`` by Newton."""
    epsilon = np.zeros(covariate.shape[1])
    for _ in range(100):
        fitted = expit(logit(initial) + covariate @ epsilon)
        score = covariate.T @ (PROBS * weights * (Y - fitted))
        hessian = (covariate * (PROBS * weights * fitted * (1.0 - fitted))[:, None]).T @ covariate
        step = np.linalg.lstsq(hessian, score, rcond=None)[0]
        epsilon += step
        if np.max(np.abs(step)) < 1e-14:
            break
    return epsilon


def _stratum_mean(values: np.ndarray, stratum: int) -> float:
    """``E[values | V = s]``, where ``values`` is a function of ``(W, V)``."""
    inside = FIRST & (stratum == V)
    return float(np.sum(CELL[inside] * values[inside]) / np.sum(CELL[inside]))


def _tilt(delta: float, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``q_delta(1 | W, V)`` and the observed-arm weight ``h_delta(A, W, V)``."""
    d = delta * g + 1.0 - g
    return delta * g / d, np.where(A == 1.0, delta / d, 1.0 / d)


def _arm_weight(delta: float, arm: float) -> np.ndarray:
    d = delta * G + 1.0 - G
    return delta / d if arm == 1.0 else 1.0 / d


def incremental_necessity_limit(stratum: int) -> float:
    """The marginal incremental fit's stratum mixture at ``delta = 2``, with ``Q`` on ``(A, W)``."""
    p1, p0 = _projection_without_v()
    deltas = list(law.DELTAS.values())
    covariate = np.column_stack([_tilt(delta, G)[1] for delta in deltas])
    epsilon = _fluctuate(np.where(A == 1.0, p1, p0), covariate, np.ones_like(Y))
    star1 = expit(logit(p1) + np.column_stack([_arm_weight(d, 1.0) for d in deltas]) @ epsilon)
    star0 = expit(logit(p0) + np.column_stack([_arm_weight(d, 0.0) for d in deltas]) @ epsilon)
    q = _tilt(2.0, G)[0]
    return _stratum_mean(q * star1 + (1.0 - q) * star0, stratum)


def mechanism_wrong_limit(stratum: int) -> float:
    """The stratified incremental contrast at ``delta = 2`` with ``Q`` right and ``g`` on ``V``."""
    cells = PROBS.reshape(3, 3, 2, 2)
    by_v = cells[:, :, 1, :].sum(axis=(1, 2)) / cells.sum(axis=(1, 2, 3))
    g = by_v[V.astype(int)]
    inside = (stratum == V).astype(float)
    deltas = list(law.DELTAS.values())
    for _ in range(200):
        covariate = (
            np.column_stack([d * (Q1 - Q0) / (d * g + 1.0 - g) ** 2 for d in deltas])
            * inside[:, None]
        )
        epsilon = np.zeros(len(deltas))
        for _ in range(100):
            tilted = expit(logit(g) + covariate @ epsilon)
            score = covariate.T @ (PROBS * (A - tilted))
            hessian = (covariate * (PROBS * tilted * (1.0 - tilted))[:, None]).T @ covariate
            step = np.linalg.lstsq(hessian, score, rcond=None)[0]
            epsilon += step
            if np.max(np.abs(step)) < 1e-14:
                break
        updated = expit(logit(g) + covariate @ epsilon)
        moved = float(np.max(np.abs(updated - g)))
        g = updated
        if moved < 1e-13:
            break

    def mean(delta: float) -> float:
        q = _tilt(delta, g)[0]
        return _stratum_mean(q * Q1 + (1.0 - q) * Q0, stratum)

    return mean(2.0) - mean(1.0)


def _projection(
    q1: np.ndarray, q0: np.ndarray, mass: np.ndarray, *, with_w: bool = True
) -> np.ndarray:
    """The quasi-binomial projection of ``(q1, q0)`` on ``(1, a, W)``, or ``(1, a)``."""
    w = W[FIRST]
    cells = mass[FIRST]
    target = np.concatenate([q0[FIRST], q1[FIRST]])
    columns = [np.ones(2 * w.size), np.r_[np.zeros(w.size), np.ones(w.size)]]
    design = np.column_stack([*columns, np.r_[w, w]] if with_w else columns)
    weights = np.r_[cells, cells]
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        m = expit(design @ beta)
        score = design.T @ (weights * (target - m))
        jacobian = (design * (weights * m * (1 - m))[:, None]).T @ design
        beta = beta + np.linalg.solve(jacobian, score)
    return beta


def _cell_mass(stratum: int | None) -> np.ndarray:
    return CELL if stratum is None else np.where(stratum == V, CELL, 0.0)


def _msm_covariate(
    beta: np.ndarray, arm: float, share: np.ndarray, inside: np.ndarray
) -> np.ndarray:
    """``I(S = s) phi(arm, W) / g(arm)`` at each support point, free of ``beta``."""
    columns = [np.ones_like(W), np.full_like(W, arm), W][: beta.size]
    phi = np.column_stack(columns)
    return phi * (inside / share)[:, None]


def _linked_msm_limit(
    p1: np.ndarray,
    p0: np.ndarray,
    g: np.ndarray,
    scope: int | None,
    report: int | None,
    *,
    with_w: bool = True,
) -> float:
    """The logit-MSM slope of a fit over ``scope`` (``None`` is marginal).

    The covariate is free of ``beta``, so the loop below exits after its second round.

    The fluctuated regression is projected on the ``report`` stratum's cells.  ``with_w``
    selects the working model ``(1, a, W)`` or ``(1, a)``.
    """
    inside = np.ones_like(W) if scope is None else (scope == V).astype(float)
    beta = _projection(p1, p0, _cell_mass(scope), with_w=with_w)
    star1, star0 = p1, p0
    for _ in range(200):
        h1 = _msm_covariate(beta, 1.0, g, inside)
        h0 = _msm_covariate(beta, 0.0, 1.0 - g, inside)
        covariate = np.where((A == 1.0)[:, None], h1, h0)
        epsilon = _fluctuate(np.where(A == 1.0, p1, p0), covariate, np.ones_like(Y))
        star1 = expit(logit(p1) + h1 @ epsilon)
        star0 = expit(logit(p0) + h0 @ epsilon)
        updated = _projection(star1, star0, _cell_mass(scope), with_w=with_w)
        moved = float(np.max(np.abs(updated - beta)))
        beta = updated
        if moved < 1e-12:
            break
    return float(_projection(star1, star0, _cell_mass(report), with_w=with_w)[1])


def projection_necessity_limit(stratum: int) -> float:
    """The marginal logit-MSM fit with ``Q`` on ``(A, W)``, projected on one stratum."""
    p1, p0 = _projection_without_v()
    return _linked_msm_limit(p1, p0, G, None, stratum)


#: The intercept-only regressions of ``Y`` and ``A``: the wrong nuisances.
CONSTANT_Q = np.full_like(W, float(np.sum(PROBS * Y)))
CONSTANT_G = np.full_like(W, float(np.sum(PROBS * A)))


def both_wrong_limit(stratum: int, *, with_w: bool = False) -> float:
    """The stratified logit-MSM slope with intercept-only ``Q`` and ``g``.

    The declared robustness family fits ``(1, a)``; ``with_w=True`` is ``(1, a, W)``.
    """
    return _linked_msm_limit(CONSTANT_Q, CONSTANT_Q, CONSTANT_G, stratum, stratum, with_w=with_w)


def single_correct_limit(stratum: int, configuration: str) -> float:
    """The ``(1, a)`` slope limit with one nuisance right and the other intercept-only."""
    if configuration == "outcome_correct":
        return _linked_msm_limit(Q1, Q0, CONSTANT_G, stratum, stratum, with_w=False)
    return _linked_msm_limit(CONSTANT_Q, CONSTANT_Q, G, stratum, stratum, with_w=False)


def untargeted_limit(stratum: int) -> float:
    """The stratum projection of the logistic regression of ``Y`` on ``(A, W)``, untargeted."""
    p1, p0 = _projection_without_v()
    return float(_projection(p1, p0, _cell_mass(stratum))[1])


# ------------------------------------------------------------------------------ the tests


def test_the_incremental_stratum_means_are_resolvably_apart() -> None:
    for name in law.DELTAS:
        means = sorted(law.TRUTH_IPSI[f"ey_ipsi[{name}][V={s}]"] for s in law.STRATA)
        assert min(np.diff(means)) >= 0.03, name


def test_the_dose_slopes_are_resolvably_apart() -> None:
    for link in ("identity", "logit"):
        slopes = sorted(law.l2_truths(link)[f"msm[a][V={s}]"] for s in law.STRATA)
        assert min(np.diff(slopes)) >= 0.03, link


def test_the_mechanism_overlaps() -> None:
    assert G.min() >= 0.249 and G.max() <= 0.75


def test_the_grid_lies_inside_the_dose_percentiles_of_every_cell() -> None:
    for v in (0, 1, 2):
        for w in (0, 1, 2):
            mean = law.dose_mean(w, v)
            assert mean - 2.3263 < law.GRID[0] and law.GRID[-1] < mean + 2.3263, (v, w)


@pytest.mark.parametrize("stratum", study.NECESSITY_STRATA)
def test_the_incremental_necessity_control_is_displaced(stratum: int) -> None:
    name = f"ey_ipsi[odds x2][V={stratum}]"
    displacement = (incremental_necessity_limit(stratum) - law.TRUTH_IPSI[name]) / _sd(name)
    assert abs(displacement) >= 1.0, displacement


@pytest.mark.parametrize("stratum", [int(label[1]) for label in study.TARGETING_LABELS])
def test_the_untargeted_msm_control_is_displaced(stratum: int) -> None:
    name = f"msm[a][V={stratum}]"
    displacement = (untargeted_limit(stratum) - law.TRUTH_MSM["logit"][name]) / _sd(name, "logit")
    assert abs(displacement) >= CONTROL_FLOOR, displacement


def _arm_sd(name: str) -> float:
    return law.efficiency_sd(name, "logit", law.ARM_TERMS) / np.sqrt(N)


@pytest.mark.parametrize("stratum", [int(label[1]) for label in study.BOTH_WRONG_LABELS])
def test_the_both_wrong_msm_control_is_displaced(stratum: int) -> None:
    name = f"msm[a][V={stratum}]"
    displacement = (both_wrong_limit(stratum) - law.TRUTH_ARM_MSM[name]) / _arm_sd(name)
    assert abs(displacement) >= 0.45, displacement


@pytest.mark.parametrize("configuration", ["outcome_correct", "treatment_correct"])
@pytest.mark.parametrize("stratum", [int(label[1]) for label in study.DOUBLE_ROBUST_LABELS])
def test_one_correct_nuisance_reaches_the_truth(stratum: int, configuration: str) -> None:
    name = f"msm[a][V={stratum}]"
    limit = single_correct_limit(stratum, configuration)
    assert limit == pytest.approx(law.TRUTH_ARM_MSM[name], abs=1e-8)


class TestTheUndeclaredControlsCouldNotFail:
    """Why three planned families are not declared: on L1 their controls stay near the truth."""

    def test_stratum_two_does_not_resolve_the_untargeted_control(self) -> None:
        """Why the MSM targeting family reads strata 0 and 1.

        In stratum 2 the untargeted control is 0.61 SD off the truth, below the floor a
        declared control needs, so it could not resolve the pair.
        """
        name = "msm[a][V=2]"
        displacement = (untargeted_limit(2) - law.TRUTH_MSM["logit"][name]) / _sd(name, "logit")
        assert abs(displacement) < CONTROL_FLOOR, displacement

    @pytest.mark.parametrize("stratum", law.STRATA)
    def test_the_mechanism_tilt_repairs_a_mechanism_that_omits_w(self, stratum: int) -> None:
        name = f"ate_ipsi[odds x2 vs natural course][V={stratum}]"
        displacement = (mechanism_wrong_limit(stratum) - law.TRUTH_IPSI[name]) / _sd(name)
        assert abs(displacement) < 0.1

    @pytest.mark.parametrize("stratum", law.STRATA)
    def test_the_both_wrong_msm_fit_with_w_stays_near_the_truth(self, stratum: int) -> None:
        """Why the robustness family fits ``(1, a)`` and not the calibration model."""
        name = f"msm[a][V={stratum}]"
        truth = law.TRUTH_MSM["logit"][name]
        displacement = (both_wrong_limit(stratum, with_w=True) - truth) / _sd(name, "logit")
        assert abs(displacement) < 0.5

    @pytest.mark.parametrize("stratum", study.NECESSITY_STRATA)
    def test_the_marginal_msm_fluctuation_stays_near_the_truth(self, stratum: int) -> None:
        name = f"msm[a][V={stratum}]"
        truth = law.TRUTH_MSM["logit"][name]
        displacement = (projection_necessity_limit(stratum) - truth) / _sd(name, "logit")
        assert abs(displacement) < 0.6


def test_the_declared_cells_are_the_cells_a_run_publishes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-run guard for the truth-binding gate of ``tests/unit/test_method_evidence.py``.

    The n = 8,000 dose calibration fits run at n = 2,000 here: a name and a truth do not read
    the size, and two fits at n = 8,000 would take most of the test's memory budget.
    """
    monkeypatch.setattr(
        properties,
        "BATCHES",
        tuple(
            (family, key, 2_000 if n == 8_000 else n, budget)
            for family, key, n, budget in properties.BATCHES
        ),
    )
    declared = {(cell.property, cell.cell): cell for cell in properties.declared_cells()}
    rows = properties.generate_property_rows(n_jobs=1, budget=2)
    published = {tuple(key) for key in rows.groupby(["property", "cell"]).groups}
    assert published == set(declared)
    assert set(declared) == {
        (family, cell) for family, cells in study.STUDY.property_cells.items() for cell in cells
    }
    for (family, name), cell in declared.items():
        if family == "simultaneous_coverage":
            continue
        truth = rows.loc[(rows["property"] == family) & (rows["cell"] == name), "truth"]
        np.testing.assert_allclose(
            truth, cell.dgp.truth()[cell.estimand], rtol=1e-12, atol=TRUTH_ABSOLUTE_FLOOR
        )


def test_no_two_families_share_a_declared_stream() -> None:
    streams: dict[tuple[str, int], set[str]] = {}
    for cell in properties.declared_cells():
        if cell.property == "simultaneous_coverage":
            continue
        streams.setdefault((cell.dgp.name, cell.seed), set()).add(cell.property)
    assert all(len(families) == 1 for families in streams.values())


# ------------------------------------------------- the identity-MSM and DR-TMLE studies


def test_the_identity_msm_declared_cells_are_the_published_cells() -> None:
    from tests.studies import canonical_stratified_msm_identity as identity
    from tests.studies import stratified_msm_identity_properties as identity_properties

    declared = {(cell.property, cell.cell): cell for cell in identity_properties.declared_cells()}
    rows = identity_properties.generate_property_rows(n_jobs=1, budget=2)
    published = {tuple(key) for key in rows.groupby(["property", "cell"]).groups}
    assert published == set(declared)
    assert set(declared) == {
        (family, cell) for family, cells in identity.STUDY.property_cells.items() for cell in cells
    }
    for (family, name), cell in declared.items():
        truth = rows.loc[(rows["property"] == family) & (rows["cell"] == name), "truth"]
        np.testing.assert_allclose(
            truth, cell.dgp.truth()[cell.estimand], rtol=1e-12, atol=TRUTH_ABSOLUTE_FLOOR
        )


def test_the_natural_course_truths_are_l1_s_conditional_means() -> None:
    """Missingness leaves ``E[Y | V = s]`` alone: it is the incremental natural-course mean."""
    truths = law.natural_course_truths()
    for stratum in (None, *law.STRATA):
        suffix = "" if stratum is None else f"[V={stratum}]"
        assert truths[f"ey_obs{suffix}"] == pytest.approx(
            law.TRUTH_IPSI[f"ey_ipsi[natural course]{suffix}"], abs=1e-12
        )


def test_the_bounded_outcome_keeps_l1_s_mean() -> None:
    """The identity-MSM truths are L1's because the bounded outcome keeps ``E[Y | A, W, V]``."""
    frame = law.beta_sample(200_000, 7)
    expected = law.base.outcome(frame["A"], frame["W"], frame["V"])
    residual = frame["Y"].to_numpy() - np.asarray(expected)
    assert abs(float(np.mean(residual))) < 3e-3


def test_the_drtmle_declared_cells_are_the_published_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a stand-in fit: the names and truths a run publishes do not read the estimator.

    The stand-in is the in-sample stratified TMLE of the same estimands, which reports the same
    names at a fraction of the cross-fitted DR-TMLE fit's cost.
    """
    from cleverly.estimators import TMLE
    from tests.studies import canonical_stratified_drtmle as drtmle
    from tests.studies import stratified_drtmle_properties as drtmle_properties

    def stand_in(frame: object, configuration: str) -> object:
        del configuration
        return (
            TMLE(
                estimands=("ey", "ate"),
                outcome_learner=LogisticRegression(max_iter=1000),
                treatment_learner=LogisticRegression(max_iter=1000),
                cross_fit=False,
                simultaneous=False,
            )
            .fit(
                frame, outcome="Y", treatment="A", covariates=list(drtmle.COVARIATES), strata=["V"]
            )
            .single()
        )

    monkeypatch.setattr(drtmle_properties, "PROPERTY_N", 400)
    monkeypatch.setattr(drtmle_properties, "fit_cleverly", stand_in)
    declared = {(cell.property, cell.cell): cell for cell in drtmle_properties.declared_cells()}
    rows = drtmle_properties.generate_property_rows(n_jobs=1, budget=2)
    published = {tuple(key) for key in rows.groupby(["property", "cell"]).groups}
    assert published == set(declared)
    assert set(declared) == {
        (family, cell) for family, cells in drtmle.STUDY.property_cells.items() for cell in cells
    }
    for (family, name), cell in declared.items():
        truth = rows.loc[(rows["property"] == family) & (rows["cell"] == name), "truth"]
        np.testing.assert_allclose(
            truth, cell.dgp.truth()[cell.estimand], rtol=1e-12, atol=TRUTH_ABSOLUTE_FLOOR
        )


def test_the_drtmle_stratum_effects_are_resolvably_apart() -> None:
    effects = sorted(law.paper_truths()[f"ate[V={s}]"] for s in law.STRATA)
    assert min(np.diff(effects)) >= 0.03


def test_the_drtmle_both_wrong_control_is_displaced() -> None:
    """Both GLMs without ``W12`` bias each stratum ATE, in units of its SD at n = 2,000.

    This reads one large-sample fit at n = 10,000, whose own sampling noise is 0.45 of those
    units.  Measured at n = 60,000 the displacements are 6.7, 5.8 and 3.6.
    """
    from tests.studies import canonical_stratified_drtmle as drtmle

    frame, truth = drtmle.draw_from_seed(drtmle.SCENARIO, 10_000, 11)
    result = drtmle.fit_cleverly(frame, "both_wrong")
    for label, sd in drtmle.EFFICIENCY_SD.items():
        name = drtmle.ate_name(label)
        displacement = (result[name].psi - truth[name]) / (sd / np.sqrt(2_000))
        assert abs(displacement) >= 1.0, (name, displacement)


def test_the_dose_truths_are_the_integral_projection() -> None:
    """X158-F2: the L2 truths project on Lebesgue measure over the dose range.

    The identity truth has a closed form, because ``E[Yc | a, V]`` is linear in ``a``: each
    stratum's line, and the ``P(V)`` mixture of the lines marginally.  The logit truth's own
    rule has converged: 32 and 64 nodes per piece agree.
    """
    p_v, p_w = law.base.P_V, law.base.P_W_GIVEN_V
    lines = np.array(
        [[1.0 + 0.5 * float(p_w[s] @ np.arange(3.0)) + 0.5 * s, 1.0 + 0.5 * s] for s in range(3)]
    )
    for s in range(3):
        np.testing.assert_allclose(law.l2_beta("identity", s), lines[s], rtol=0, atol=1e-12)
    np.testing.assert_allclose(law.l2_beta("identity"), p_v @ lines, rtol=0, atol=1e-12)
    for stratum in (None, 0, 1, 2):
        np.testing.assert_allclose(
            law.l2_beta("logit", stratum),
            law.l2_beta("logit", stratum, nodes_per_piece=64),
            rtol=0,
            atol=1e-13,
        )
    nodes, mass = law.quadrature()
    assert mass.sum() == pytest.approx(law.GRID[-1] - law.GRID[0], abs=1e-14)
    assert nodes.min() > law.GRID[0] and nodes.max() < law.GRID[-1]


# ------------------------------------------------------------ X158-F2: the dose calibration


#: The true SE ratios at which the design states each reading's chance.
TRUE_RATIOS = (0.99, 1.00, 1.02, 1.10)
#: Each reading's chance per gating cell at R = 4,000, at each of :data:`TRUE_RATIOS`, in the
#: order of :data:`~tests.studies.evidence.property_verdicts.CALIBRATION_READINGS`
#: (calibrated, conservative, finite-sample, defect suspect), to four places.
READING_CHANCES = {
    0.99: (0.9978, 0.0000, 0.0000, 0.0022),
    1.00: (0.9998, 0.0001, 0.0000, 0.0001),
    1.02: (0.9648, 0.0352, 0.0000, 0.0000),
    1.10: (0.0000, 0.5549, 0.0000, 0.4451),
}
#: The pass probability of the 8 gating cells of one link, and of the 16 of both links, at
#: each true ratio.  Products over positively correlated cells, so slightly low.
FAMILY_PASS = {
    0.99: (0.9823, 0.9649),
    1.00: (0.9982, 0.9963),
    1.02: (0.7501, 0.5627),
    1.10: (0.0000, 0.0000),
}
#: The weighted fluctuation's measured shift of each gating cell's calibration ratio (mean SE
#: over SD, the weighted fit over the unweighted one on the same 150 draws at n = 8,000), in the
#: order of the identity then the logit link's ``msm[...]`` names: intercept, slope, and each
#: stratum's intercept and slope.  The design sizes R at a true ratio of 1 times these shifts.
WEIGHTED_SHIFTS = (
    1.0029, 1.0074, 1.0074, 1.0084, 0.9980, 1.0038, 1.0050, 1.0143,
    1.0020, 1.0062, 1.0002, 1.0073, 1.0016, 0.9985, 1.0048, 1.0070,
)  # fmt: skip


def _gating_replicates() -> int:
    return study.DOSE_CALIBRATION_REPLICATES[8_000]


def reading_chances(ratio: float, replicates: int) -> dict[str, float]:
    """The chance of each calibration reading of one cell at a true SE ratio.

    The rule's own model (:func:`tests.studies.repeated_sizing.calibration_pass`): the SE
    ratio's estimate is normal with relative SD ``1 / sqrt(2 (R - 1))`` and its 99% interval
    has half-width ``z_{0.995}`` of that SD at the true ratio; the covered count is binomial at
    the Wald coverage of the ratio, read through its exact interval.  The two are independent.
    Each grid point and count is read as
    :func:`~tests.studies.evidence.property_verdicts.calibration_reading` reads it, which a
    sample of points checks.
    """
    margins = study.STUDY.margins
    z = float(norm.ppf(0.5 + margins.confidence_level / 2.0))
    spread = ratio / np.sqrt(2.0 * (replicates - 1))
    half = z * spread
    coverage = float(repeated_sizing.wald_coverage(margins, np.array([ratio]))[0])
    counts = np.arange(replicates + 1)
    mass = binom.pmf(counts, replicates, coverage)
    counts, mass = counts[mass > 1e-15], mass[mass > 1e-15]
    exact = [
        clopper_pearson(int(k), replicates, confidence_level=margins.confidence_level)
        for k in counts
    ]
    cover_low = np.array([interval.low for interval in exact])[None, :]
    cover_high = np.array([interval.high for interval in exact])[None, :]
    edges = np.linspace(ratio - 9.0 * spread, ratio + 9.0 * spread, 6_001)
    middle = (edges[:-1] + edges[1:]) / 2.0
    weight = np.diff(norm.cdf((edges - ratio) / spread))[:, None] * mass[None, :]
    low, high = (middle - half)[:, None], (middle + half)[:, None]
    se_band, coverage_band = margins.calibration_se_ratio, margins.calibration_coverage
    nominal = 1.0 - margins.alpha
    calibrated = (
        (low >= se_band[0])
        & (high <= se_band[1])
        & (cover_low >= coverage_band[0])
        & (cover_high <= coverage_band[1])
    )
    conservative = ~calibrated & (low > 1.0) & (low <= se_band[1]) & (cover_low >= coverage_band[0])
    finite = ~calibrated & ~conservative & (low <= 1.0) & (high >= 1.0) & (cover_high >= nominal)
    rng = np.random.default_rng(0)
    for i, j in zip(
        rng.integers(middle.size, size=400), rng.integers(counts.size, size=400), strict=True
    ):
        flags = (calibrated[i, j], conservative[i, j], finite[i, j])
        expected = ("calibrated", "conservative", "finite_sample", "defect_suspect")[
            flags.index(True) if any(flags) else 3
        ]
        assert expected == calibration_reading(
            Interval(float(low[i, 0]), float(high[i, 0])),
            exact[j],
            se_band=se_band,
            coverage_band=coverage_band,
            nominal=nominal,
        )
    chances = {
        "calibrated": float(np.sum(weight * calibrated)),
        "conservative": float(np.sum(weight * conservative)),
        "finite_sample": float(np.sum(weight * finite)),
    }
    chances["defect_suspect"] = float(np.sum(weight)) - sum(chances.values())
    return chances


#: The SE ratio's SD at a ratio of 1 and R = 3,600 that the declaration's sizing read (Rev 7).
DECLARED_RATIO_SD = 0.0120


def _se_leg(spread: float) -> float:
    """The SE-ratio half of the rule at a true ratio of 1 and a given SD of the estimate."""
    low, high = study.STUDY.margins.calibration_se_ratio
    z = float(norm.ppf(0.5 + study.STUDY.margins.confidence_level / 2.0))
    return float(
        norm.cdf((high - z * spread - 1.0) / spread) - norm.cdf((low + z * spread - 1.0) / spread)
    )


def test_the_gating_dose_cells_pass_together_at_a_true_ratio_of_one() -> None:
    """The 16 gating cells of both links pass together with at least 0.95 at R = 4,000.

    On the rule's own model (:func:`tests.studies.repeated_sizing.calibration_pass`: relative
    SD ``1 / sqrt(2 (R - 1))``, 0.0112 at a ratio of 1, and the exact coverage half), each
    cell passes with 0.9998 and the 16 together with 0.996.  At the SD the Rev 7 sizing read,
    0.0120 at R = 3,600 (0.0114 at R = 4,000), the SE-ratio half alone gives 0.994.  R is 4,000
    rather than Rev 7's 3,600 because the weighted fluctuation raises the calibration ratio by
    up to 1.4% (:data:`WEIGHTED_SHIFTS`): at those shifts the 16 cells pass together with 0.978
    at R = 4,000 and only 0.951 at R = 3,600, at the floor.
    :data:`FAMILY_PASS` states the per-link and two-link products at each true ratio.
    """
    margins = study.STUDY.margins
    replicates = _gating_replicates()
    assert replicates == 4_000
    gating = [label for label in study.DOSE_CALIBRATION_LABELS if "_n8000_" in label]
    assert len(gating) == 16 == len(WEIGHTED_SHIFTS)
    for ratio, (link, both) in FAMILY_PASS.items():
        cell = float(repeated_sizing.calibration_pass(margins, replicates, np.array([ratio]))[0])
        assert cell**8 == pytest.approx(link, abs=5e-5)
        assert cell ** len(gating) == pytest.approx(both, abs=5e-5)
    one = float(repeated_sizing.calibration_pass(margins, replicates, np.array([1.0]))[0])
    assert one ** len(gating) >= 0.95
    declared = _se_leg(DECLARED_RATIO_SD * np.sqrt(3_600 / replicates)) ** len(gating)
    assert declared == pytest.approx(0.994, abs=5e-4)
    shifted = np.array(WEIGHTED_SHIFTS)
    weighted = np.prod(repeated_sizing.calibration_pass(margins, replicates, shifted))
    assert weighted == pytest.approx(0.978, abs=5e-4)
    rev7 = np.prod(repeated_sizing.calibration_pass(margins, 3_600, shifted))
    assert rev7 == pytest.approx(0.951, abs=5e-4)


@pytest.mark.parametrize("ratio", TRUE_RATIOS)
def test_each_reading_s_chance_is_the_stated_one(ratio: float) -> None:
    """Each reading's chance per gating cell at R = 4,000 (:data:`READING_CHANCES`).

    Every n = 8,000 reading other than calibrated is a red cell to diagnose; the calibrated
    chance is the cell's pass probability.
    """
    chances = reading_chances(ratio, _gating_replicates())
    stated = dict(zip(CALIBRATION_READINGS, READING_CHANCES[ratio], strict=True))
    for name, value in stated.items():
        assert chances[name] == pytest.approx(value, abs=5e-5), name
    assert sum(chances.values()) == pytest.approx(1.0, abs=1e-9)
    margins = study.STUDY.margins
    passing = repeated_sizing.calibration_pass(margins, _gating_replicates(), np.array([ratio]))
    assert chances["calibrated"] == pytest.approx(float(passing[0]), abs=1e-3)


def test_the_dose_controls_leave_the_band() -> None:
    """Both derived controls of a gating cell fail the SE-ratio band with near certainty.

    The fitted SE times ``sqrt(n)`` reads within 0.96 to 1.03 of ``l2_efficiency_sd``, so the
    shrunken control sits near 0.70 and the noise control near ``1 / sqrt(2)``.
    """
    margins = study.STUDY.margins
    for ratio in (properties.SHRUNKEN_SE_FACTOR * 1.03, 1.0 / np.sqrt(1.0 + 0.96**2)):
        for replicates in study.DOSE_CALIBRATION_REPLICATES.values():
            chance = repeated_sizing.calibration_control_probability(margins, replicates, ratio)
            assert chance > 0.9999, (ratio, replicates, chance)


def _binned_law(edges: np.ndarray, mean: float) -> tuple[np.ndarray, np.ndarray]:
    """The law's bin probabilities and binned hazards, outer bins open, on survival tails."""
    survival = norm.sf(edges[:-1] - mean)
    survival[0] = 1.0
    following = np.r_[norm.sf(edges[1:-1] - mean), 0.0]
    probabilities = survival - following
    return probabilities, (probabilities / survival)[:-1]


#: The ``(W, V)`` cells of L2 and their probabilities.
L2_CELLS = tuple((w, v) for v in range(3) for w in range(3))


def _l2_cell_mass(w: int, v: int) -> float:
    return float(law.base.P_V[v] * law.base.P_W_GIVEN_V[v][w])


def _hazard_design(edges: np.ndarray, w: int, v: int) -> np.ndarray:
    """The library's pooled records of one cell in every hazard bin."""
    design, _, _ = _long_expansion(
        np.array([[w, v]], dtype=float), np.array([edges.size - 2]), edges.size - 2
    )
    return np.asarray(design)


def _hazard_error(
    hazard: properties.IntervalNormalHazard, mean: Callable[[int, int], float]
) -> float:
    """The largest gap between a hazard's predictions and a law's binned hazards."""
    edges = np.asarray(hazard.edges, dtype=float)
    worst = 0.0
    for w, v in L2_CELLS:
        _, expected = _binned_law(edges, mean(w, v))
        fitted = hazard.predict_proba(_hazard_design(edges, w, v))[:, 1]
        worst = max(worst, float(np.max(np.abs(fitted - expected))))
    return worst


def _population_fit(
    edges: np.ndarray, mean: Callable[[int, int], float]
) -> properties.IntervalNormalHazard:
    """The hazard's maximum-likelihood fit to a law's population records on ``edges``."""
    covariates, bins, weights = [], [], []
    for w, v in L2_CELLS:
        probabilities, _ = _binned_law(edges, mean(w, v))
        for b, probability in enumerate(probabilities):
            covariates.append([w, v])
            bins.append(b)
            weights.append(_l2_cell_mass(w, v) * probability)
    design, target, rows = _long_expansion(
        np.asarray(covariates, dtype=float), np.asarray(bins), edges.size - 2
    )
    return properties.IntervalNormalHazard(edges=edges).fit(
        design, target, sample_weight=np.asarray(weights)[rows]
    )


def _mutated_mean(w: int, v: int) -> float:
    """The mutation: a ``-0.4 V^2`` term the model's linear mean cannot carry."""
    return float(law.dose_mean(w, v)) - 0.4 * v**2


@pytest.mark.parametrize("n", sorted(study.DOSE_CALIBRATION_REPLICATES))
def test_the_hazard_contains_the_binned_law(n: int) -> None:
    """At the law's parameters the hazard reproduces its binned hazards to 1e-12.

    ``(b0, b_W, b_V, log s) = (0, 0.5, -0.4, 0)`` on the edges a draw of size ``n`` reads,
    against the binned law computed on survival tails.  The maximum-likelihood fit to the law's
    population records recovers it (to 1e-6, the optimizer's tolerance).  Its mutation control:
    with a ``-0.4 V^2`` mean the same check fails at those parameters, and the population fit
    stays more than 0.01 off in some bin, because no linear mean contains it.
    """
    edges = properties.dose_edges(law.l2_sample(n, 0))
    assert edges.size - 1 > 6
    truth = properties.IntervalNormalHazard(edges=edges)
    truth.coef_ = np.array([0.0, 0.5, -0.4, 0.0])
    assert _hazard_error(truth, law.dose_mean) < 1e-12
    fitted = _population_fit(edges, law.dose_mean)
    assert fitted.converged_
    assert _hazard_error(fitted, law.dose_mean) < 1e-6
    # The mutation control.
    assert _hazard_error(truth, _mutated_mean) > 0.01
    mutated = _population_fit(edges, _mutated_mean)
    assert _hazard_error(mutated, _mutated_mean) > 0.01


def test_the_dose_cells_seeds_and_roles_are_the_declared_ones() -> None:
    """The X158-F2 cells: each configuration's n, R, stream root and roles, as declared.

    The calibration streams read indexes 1,000 + r of ``("interval_calibration",
    "dose_<link>_n<n>")`` for replicate ids 0 to R - 1; the wrong-outcome streams read index
    r of ``("double_robustness", "dose_wrong_<link>")``.
    """
    table = {
        ("interval_calibration", "dose_identity_n2000"): (2_000, 2_000, 1_000),
        ("interval_calibration", "dose_logit_n2000"): (2_000, 2_000, 1_000),
        ("interval_calibration", "dose_identity_n8000"): (8_000, 4_000, 1_000),
        ("interval_calibration", "dose_logit_n8000"): (8_000, 4_000, 1_000),
        ("double_robustness", "dose_wrong_identity"): (2_000, 1_600, 0),
        ("double_robustness", "dose_wrong_logit"): (2_000, 1_600, 0),
    }
    batches = {(family, key): (n, r) for family, key, n, r in properties.BATCHES}
    payloads = properties._payloads()
    for (family, key), (n, replicates, offset) in table.items():
        assert batches[family, key] == (n, replicates)
        keys = [payload[0] for payload in payloads if payload[0][:2] == (family, key)]
        assert [k[2] for k in keys] == list(range(replicates))
        assert all(k[3] == n and k[4] == replicates for k in keys)
        for k in (keys[0], keys[1], keys[-1]):
            assert k[5] == stream_seed(study.STUDY, "property_sample", family, key, offset + k[2])
    names = set(law.l2_truths("identity"))
    roles: dict[tuple[str, str], str] = {}
    for cell in properties.declared_cells():
        if not cell.cell.startswith("dose_"):
            continue
        roles[cell.property, cell.cell] = cell.role
        link = cell.cell.split("_")[1]
        if cell.property == "interval_calibration":
            size = cell.cell.split("_")[2]
            n, replicates, offset = table[cell.property, f"dose_{link}_{size}"]
            configuration = f"dose_{link}_{size}"
        else:
            n, replicates, offset = table[cell.property, f"dose_wrong_{link}"]
            configuration = f"dose_wrong_{link}"
        assert (cell.n, cell.replicates) == (n, replicates)
        assert cell.seed == stream_seed(
            study.STUDY, "property_sample", cell.property, configuration, offset
        )
        assert cell.dgp.name == f"stratified_l2_{link}"
        assert cell.estimand in names
    calibration = {
        name: role for (family, name), role in roles.items() if family == "interval_calibration"
    }
    assert len(calibration) == 96
    for name, role in calibration.items():
        kind = name.rsplit("__", 1)[1]
        if "_n2000_" in name:
            assert role == DIAGNOSTIC_ROLE, name
        else:
            assert role == ("positive" if kind == "correctly_specified" else "control"), name
    robustness = {
        name: role for (family, name), role in roles.items() if family == "double_robustness"
    }
    expected = {}
    for label in study.DOSE_WRONG_LABELS:
        slope = label.endswith("_a")
        expected[f"{label}__treatment_correct"] = "positive" if slope else DIAGNOSTIC_ROLE
        gated = slope and label != "dose_logit_v1_a"
        expected[f"{label}__untargeted"] = "control" if gated else DIAGNOSTIC_ROLE
    assert robustness == expected
    assert sorted(set(expected.values())) == sorted({"positive", "control", DIAGNOSTIC_ROLE})
