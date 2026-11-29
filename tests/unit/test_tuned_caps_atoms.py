"""Data-tuned caps at a dose with declared atoms (X75 part (a), plan section 2.1).

The tuner's influence function has three cases at a law with atoms: a continuity point
(A1), where the density is the continuous part's sub-density; a level inside an atom's
jump (A2), where the influence is zero; and a jump's edge (A3), which is not
differentiable.  The derivative of the mean in the cap adds, for each atom the map moves
onto another declared atom, a surface term at the boundary's crossing of the image.  The
exact-law witnesses read the oracle of ``tests/law_q_atoms.py``: law QA (one atom at 0)
and law Q2A (atoms at 0 and 1, atom 0 moved onto atom 1 where the cap reaches 1).  Each
fitted quantity is checked against a longhand on a sample, and each mutation control
M75-* is a monkeypatch that must move its witness by more than ``CAUGHT``.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression, QuantileRegressor

from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, DataError
from cleverly.interventions import DoseQuantile, LinearQuantileRegression, Shift, SupportBoundary
from cleverly.interventions import tuning as tuning_module
from cleverly.interventions.tuning import FittedTuner

from .. import law_q_atoms as law_atoms

CAUGHT = 1e-4
IDENTITY = 1e-6
NAME = "ey_policy[tuned]"
QA_Q = 0.7
Q2A_Q = 0.6
#: Law QA with its continuous part centred lower (``LOW``): the level ``JUMP_Q`` sits inside
#: the atom's jump (A2), and ``NEAR_Q`` is a continuity point within a bandwidth of the atom,
#: where the continuous density at the last moved dose ``a - 1`` is material.
LOW = (-0.8, 0.8)
JUMP_Q = 0.75
NEAR_Q = 0.6
#: Law Q2A with a dose quantile 4 tuner SEs (at n = 2,000) above the image ``b_0 = 1``:
#: atom 0 moves onto atom 1 on every row and atom 1 is held (T75-a4).
STEP_Q = 0.828


def _columns(atoms: tuple[tuple[float, float], ...]) -> dict[str, Any]:
    return {
        "outcome": "Y",
        "treatment": "A",
        "covariates": ["W"],
        "treatment_kind": "continuous",
        "dose_atoms": [value for value, _ in atoms],
    }


def _cap(kind: str, q: float) -> Any:
    if kind == "quantile":
        return DoseQuantile(q)
    return SupportBoundary(LinearQuantileRegression(("W",)), q)


def _fit(frame: pd.DataFrame, atoms: Any, kind: str, q: float, **overrides: Any) -> Any:
    settings: dict[str, Any] = {
        "q_bounds": (0.0, 1.0),
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=500),
        "density_bins": 20,
        "random_state": 1,
        "simultaneous": False,
        "n_folds": 2,
        "cross_fit": False,
        **overrides,
    }
    policies = [
        Shift(1.0, cap=_cap(kind, q), target="population", name="tuned"),
        Shift(0.0, cap=None),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(policies=policies, **settings).fit(frame, **_columns(atoms)).single()


@pytest.fixture(scope="module")
def qa_frame() -> pd.DataFrame:
    return law_atoms.sample(1500, 3, law_atoms.QA)


@pytest.fixture(scope="module")
def low_frame() -> pd.DataFrame:
    return law_atoms.sample(1500, 3, law_atoms.QA, mean=LOW)


@pytest.fixture(scope="module")
def q2a_frame() -> pd.DataFrame:
    return law_atoms.sample(1500, 5, law_atoms.Q2A)


@pytest.fixture(scope="module")
def step_frame() -> pd.DataFrame:
    return law_atoms.sample(2000, 21, law_atoms.Q2A)


def test_the_oracle_does_not_import_cleverly() -> None:
    """The longhand law shares no code with ``src/``."""
    source = Path(law_atoms.__file__).read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    assert not any(name.startswith("cleverly") for name in names)


# ------------------------------------------------------------------ the oracle identities


LAWS = {
    "QA quantile (A1)": law_atoms.AtomLaw(law_atoms.QA, QA_Q),
    "QA quantile in the jump (A2)": law_atoms.AtomLaw(law_atoms.QA, JUMP_Q, mean=LOW),
    "QA quantile near the atom (A1)": law_atoms.AtomLaw(law_atoms.QA, NEAR_Q, mean=LOW),
    "Q2A regression": law_atoms.AtomLaw(law_atoms.Q2A, Q2A_Q, regression=True),
    "Q2A quantile above the image (A4)": law_atoms.AtomLaw(law_atoms.Q2A, STEP_Q),
}


@pytest.mark.parametrize("label", list(LAWS))
@pytest.mark.parametrize("path", ["w", "a", "atom"])
def test_t75_a1_a2_a3_the_curve_is_the_pathwise_derivative(label: str, path: str) -> None:
    """T75-a1, a2, a3 (i): ``d/de Psi(P_e) = E[D_Psi s]`` along three tilts."""
    law = LAWS[label]
    assert law_atoms.pathwise_derivative(law, path) == pytest.approx(
        law.score_pairing(path), abs=IDENTITY
    )


def test_the_laws_sit_in_their_cases() -> None:
    """QA's quantile is a continuity point below the atom's image; A2's sits on the atom."""
    a1 = LAWS["QA quantile (A1)"]
    assert 0.0 < float(a1.theta[0]) < 1.0
    # R-b3 holds on the fixtures: the cap stays 6 tuner SEs below the image 1 at n = 1,500.
    assert 1.0 - float(a1.theta[0]) > 6.0 * a1.tuner_se(1500)
    assert float(LAWS["QA quantile in the jump (A2)"].theta[0]) == 0.0
    beta = LAWS["Q2A regression"].theta
    low, high = beta[0], beta[0] + beta[1]
    assert low < 1.0 < high <= 1.5
    step = LAWS["Q2A quantile above the image (A4)"]
    assert 3.9 < (float(step.theta[0]) - 1.0) / step.tuner_se(2000) < 4.1
    assert float(step.theta[0]) < 2.0
    np.testing.assert_array_equal(step.atom_derivative(), 0.0)


def test_the_size_checks() -> None:
    """Each tuning term is at least a tenth of the curve's spread; Q2A's atom term too."""
    term, _, phi = LAWS["QA quantile (A1)"].spreads()
    assert term > 0.1 * phi
    term, atom, phi = LAWS["Q2A regression"].spreads()
    assert term > 0.1 * phi
    assert atom > 0.1 * phi


def test_m75_a3_on_the_oracle_the_identity_needs_the_atom_term() -> None:
    """Without the atom term the Q2A identity fails; with it, it holds."""
    law = LAWS["Q2A regression"]
    gaps = [
        abs(law_atoms.pathwise_derivative(law, path) - law.score_pairing(path, atom_term=False))
        for path in ("w", "a", "atom")
    ]
    assert max(gaps) > CAUGHT


# ------------------------------------------------------------------ the fitted term, longhand


def _silverman(values: np.ndarray, power: float = 0.2) -> float:
    sd = float(np.std(values))
    iqr = float(
        np.quantile(values, 0.75, method="inverted_cdf")
        - np.quantile(values, 0.25, method="inverted_cdf")
    )
    return 0.9 * min(sd, iqr / 1.34) * values.size ** (-power)


def _longhand_term(
    frame: pd.DataFrame, nuisance: Any, kind: str, q: float, atoms: tuple[float, ...]
) -> np.ndarray:
    """``dPhi_n' IF`` at a dose with atoms, written out (X75 plan 2.1)."""
    dose = frame["A"].to_numpy()
    n = dose.size
    on_atom = np.isin(dose, atoms)
    if kind == "quantile":
        theta = np.array([np.quantile(dose, q, method="inverted_cdf")])
        design = np.ones((n, 1))
        if theta[0] in atoms:
            influence = np.zeros((n, 1))
        else:
            cont = dose[~on_atom]
            h = _silverman(cont)
            density = float(np.sum(stats.norm.pdf((theta[0] - cont) / h)) / (h * n))
            influence = (-((dose <= theta[0]).astype(float) - q) / density)[:, None]
    else:
        features = frame[["W"]].to_numpy()
        model = QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(features, dose)
        theta = np.concatenate([[model.intercept_], model.coef_])
        design = np.column_stack([np.ones(n), features])
        residual = dose - design @ theta
        hj = _silverman(residual, power=1.0 / 3.0)
        inside = (np.abs(residual) <= hj).astype(float)
        jacobian = (design * inside[:, None]).T @ design / (2.0 * hj * n)
        score = design * (q - (residual <= 0.0).astype(float))[:, None]
        influence = np.linalg.solve(jacobian, score.T).T
    boundary = design @ theta
    gap = dose - (boundary - 1.0)
    h = _silverman(gap[~on_atom])
    kernel = np.where(on_atom, 0.0, stats.norm.pdf(gap / h) / h)
    probes = nuisance.outcome_probes
    high, low = probes["tuned0:boundary"], probes["tuned0:edge"]
    derivative = (kernel * (high - low)) @ design / n
    moves = [(a, a + 1.0) for a in atoms if a + 1.0 in atoms]
    for k, (atom, image) in enumerate(moves):
        if np.ptp(boundary) == 0.0:
            continue
        hc = _silverman(boundary)
        kc = stats.norm.pdf((boundary - image) / hc) / hc
        moved, held = probes[f"tuned0:atom{k}:image"], probes[f"tuned0:atom{k}:atom"]
        derivative = derivative + ((dose == atom) * kc * (moved - held)) @ design / n
    return np.asarray(influence @ derivative)


@pytest.mark.parametrize(
    ("which", "kind", "q"),
    [
        ("qa", "quantile", QA_Q),
        ("low", "quantile", JUMP_Q),
        ("low", "quantile", NEAR_Q),
        ("q2a", "regression", Q2A_Q),
        ("step", "quantile", STEP_Q),
    ],
)
def test_the_reported_curve_adds_the_tuning_term_longhand(
    which: str,
    kind: str,
    q: float,
    qa_frame: Any,
    low_frame: Any,
    q2a_frame: Any,
    step_frame: Any,
) -> None:
    """T75-a1 to a4 (ii): the fitted term is the longhand of 2.1 on a sample."""
    frame = {"qa": qa_frame, "low": low_frame, "q2a": q2a_frame, "step": step_frame}[which]
    atoms = law_atoms.Q2A if which in ("q2a", "step") else law_atoms.QA
    values = tuple(value for value, _ in atoms)
    result = _fit(frame, atoms, kind, q)
    term = _longhand_term(frame, result.nuisance, kind, q, values)
    np.testing.assert_allclose(
        result.nuisance.policies.curve_terms[:, 0], term, rtol=1e-8, atol=1e-10
    )
    if q == JUMP_Q:
        np.testing.assert_array_equal(term, 0.0)
    else:
        assert np.std(term) > 0.05 * np.std(result.influence_curves[NAME])


def _moved(fitted: np.ndarray, baseline: np.ndarray) -> float:
    return float(np.max(np.abs(fitted - baseline)))


def test_m75_a1_the_density_over_every_row_moves_the_term(
    low_frame: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M75-a1: the density read over every at-risk row, atoms included, near the atom."""
    kept = _fit(low_frame, law_atoms.QA, "quantile", NEAR_Q).nuisance.policies.curve_terms[:, 0]
    influence = tuning_module.tuner_influence
    monkeypatch.setattr(
        "cleverly.estimators._tuned_policies.tuner_influence",
        lambda fitted, doses, frame, at_risk, weights=None, atoms=(): influence(
            fitted, doses, frame, at_risk, weights
        ),
    )
    mutated = _fit(low_frame, law_atoms.QA, "quantile", NEAR_Q).nuisance.policies.curve_terms[:, 0]
    assert _moved(mutated, kept) > CAUGHT


def test_m75_a1b_the_non_atom_normalisation_moves_the_term(
    qa_frame: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M75-a1b: ``f_c`` divided by the non-atom weight estimates ``f_c / (1 - p)``."""
    kept = _fit(qa_frame, law_atoms.QA, "quantile", QA_Q).nuisance.policies.curve_terms[:, 0]
    influence = tuning_module.tuner_influence

    def mutated_influence(fitted, doses, frame, at_risk, weights=None, atoms=()):  # type: ignore[no-untyped-def]
        out = influence(fitted, doses, frame, at_risk, weights, atoms)
        share = 1.0 - float(np.mean(np.isin(doses, atoms)))
        return out * share

    monkeypatch.setattr("cleverly.estimators._tuned_policies.tuner_influence", mutated_influence)
    mutated = _fit(qa_frame, law_atoms.QA, "quantile", QA_Q).nuisance.policies.curve_terms[:, 0]
    assert _moved(mutated, kept) > CAUGHT


def test_m75_a2_the_a1_form_on_the_atom_moves_the_term(
    low_frame: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M75-a2: the A1 form at ``theta_n = 0``, inside the atom's jump."""
    influence = tuning_module.tuner_influence

    def a1_form(fitted, doses, frame, at_risk, weights=None, atoms=()):  # type: ignore[no-untyped-def]
        a = np.asarray(doses, dtype=float)
        theta = float(fitted.theta[0])
        h = tuning_module.kernel_bandwidth(a, np.ones(a.size), rule="silverman")
        density = float(np.mean(stats.norm.pdf((theta - a) / h)) / h)
        return (-((a <= theta).astype(float) - fitted.tuner.q) / density)[:, None]

    del influence
    monkeypatch.setattr("cleverly.estimators._tuned_policies.tuner_influence", a1_form)
    mutated = _fit(low_frame, law_atoms.QA, "quantile", JUMP_Q).nuisance.policies.curve_terms
    assert mutated is not None
    assert float(np.max(np.abs(mutated[:, 0]))) > CAUGHT


def test_m75_a3_dropping_the_atom_term_moves_the_term(
    q2a_frame: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M75-a3: term 2 dropped from the fitted derivative."""
    kept = _fit(q2a_frame, law_atoms.Q2A, "regression", Q2A_Q).nuisance.policies.curve_terms
    monkeypatch.setattr(
        "cleverly.estimators._tuned_policies.atom_cap_derivative",
        lambda **kwargs: np.zeros(np.asarray(kwargs["gradient"]).shape[1]),
    )
    mutated = _fit(q2a_frame, law_atoms.Q2A, "regression", Q2A_Q).nuisance.policies.curve_terms
    assert _moved(mutated[:, 0], kept[:, 0]) > CAUGHT


def test_t75_a4_a_dose_quantile_forms_no_atom_kernel(
    step_frame: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T75-a4 (ii): on Q2A the constant cap moves atom 0 onto atom 1 on every row, and the
    reported atom term is exactly zero, with no kernel formed at ``b_0``."""
    calls: list[np.ndarray] = []
    shipped = tuning_module.atom_cap_derivative

    def spy(**kwargs: Any) -> np.ndarray:
        out = shipped(**kwargs)
        calls.append(out)
        return out

    def no_kernel(*args: Any, **kwargs: Any) -> float:
        raise AssertionError("a kernel was formed at the atom image")

    monkeypatch.setattr("cleverly.estimators._tuned_policies.atom_cap_derivative", spy)
    result = _fit(step_frame, law_atoms.Q2A, "quantile", STEP_Q)
    assert calls and all(np.array_equal(out, np.zeros(1)) for out in calls)
    with monkeypatch.context() as patch:
        patch.setattr(tuning_module, "kernel_bandwidth", no_kernel)
        tuning_module.atom_cap_derivative(
            weights=np.ones(3),
            prefix=np.ones(3),
            dose=np.zeros(3),
            boundary=np.full(3, 1.07),
            atom=0.0,
            image=1.0,
            moved=np.ones(3),
            held=np.zeros(3),
            gradient=np.ones((3, 1)),
            at_risk=np.ones(3, dtype=bool),
            rule="silverman",
        )
    assert result.nuisance.policies.curve_terms is not None


def test_m75_a4_a_kernel_atom_term_for_a_dose_quantile_moves_the_term(
    step_frame: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M75-a4: a kernel term 2 at the tuner's Silverman dose bandwidth."""
    kept = _fit(step_frame, law_atoms.Q2A, "quantile", STEP_Q).nuisance.policies.curve_terms
    dose = step_frame["A"].to_numpy()
    h = tuning_module.kernel_bandwidth(dose, np.ones(dose.size), rule="silverman")

    def kernel_term(**kwargs: Any) -> np.ndarray:
        on = np.asarray(kwargs["dose"]) == kwargs["atom"]
        c = np.asarray(kwargs["boundary"])
        k = stats.norm.pdf((c - kwargs["image"]) / h) / h
        jump = np.asarray(kwargs["moved"]) - np.asarray(kwargs["held"])
        return np.asarray((on * k * jump) @ kwargs["gradient"] / on.size)

    monkeypatch.setattr("cleverly.estimators._tuned_policies.atom_cap_derivative", kernel_term)
    mutated = _fit(step_frame, law_atoms.Q2A, "quantile", STEP_Q).nuisance.policies.curve_terms
    assert _moved(mutated[:, 0], kept[:, 0]) > CAUGHT


# ------------------------------------------------------------------ the kernels converge


def test_t75_a3_powell_and_the_atom_term_converge_to_the_quadrature() -> None:
    """T75-a3 (iii): at the quadrature ``beta0`` on 200,000 draws, Powell's ``J`` and the
    atom term match the oracle within four Monte Carlo SDs (about 5% relative)."""
    law = LAWS["Q2A regression"]
    beta = law.theta
    n = 200_000
    frame = law_atoms.sample(n, 17, law_atoms.Q2A)
    dose, w = frame["A"].to_numpy(), frame["W"].to_numpy()
    design = np.column_stack([np.ones(n), w])
    fitted = FittedTuner(SupportBoundary(LinearQuantileRegression(("W",)), Q2A_Q), beta)
    residual = dose - design @ beta
    jacobian = tuning_module.powell_jacobian(design, residual, np.ones(n), rule="silverman")
    np.testing.assert_allclose(jacobian, law.jacobian, rtol=0.05)
    boundary = fitted.boundary(frame, n)
    term = tuning_module.atom_cap_derivative(
        weights=np.ones(n),
        prefix=np.ones(n),
        dose=dose,
        boundary=boundary,
        atom=0.0,
        image=1.0,
        moved=law.m(np.ones(n), w),
        held=law.m(np.zeros(n), w),
        gradient=design,
        at_risk=np.ones(n, dtype=bool),
        rule="silverman",
    )
    np.testing.assert_allclose(term, law.atom_derivative(), rtol=0.05)


def test_m75_a3b_powell_without_the_atom_rows_misses_j() -> None:
    """M75-a3b: Powell's ``J`` without the atom rows misses the atom block."""
    law = LAWS["Q2A regression"]
    beta = law.theta
    n = 200_000
    frame = law_atoms.sample(n, 17, law_atoms.Q2A)
    dose, w = frame["A"].to_numpy(), frame["W"].to_numpy()
    keep = ~np.isin(dose, (0.0, 1.0))
    design = np.column_stack([np.ones(n), w])
    residual = dose - design @ beta
    weights = keep.astype(float)
    jacobian = tuning_module.powell_jacobian(design, residual, weights, rule="silverman")
    # Scaled back to every row, the continuous part alone is far from the oracle's J.
    jacobian = jacobian * float(np.mean(weights))
    assert float(np.max(np.abs(jacobian - law.jacobian) / np.abs(law.jacobian))) > 0.1


# ------------------------------------------------------------------ R75-3 and R-b3


def test_r75_3_a_boundary_through_an_atom_is_refused() -> None:
    """T75-a5: a binary boundary feature whose cell quantile is the atom.

    In group 0 the atom at 0 holds 40% of the doses and the rest lie above 0.5, so the cell
    quantile at level 0.3 is the atom.  The saturated linear program then interpolates every
    atom row of the cell, far more than its two coefficients.  Group 1's doses lie near 0.3,
    so every cap stays below the atom's image 1 and R-b3 holds.
    """
    rng = np.random.default_rng(4)
    n = 600
    group = rng.integers(0, 2, size=n).astype(float)
    dose = np.where(group == 0.0, 0.5 + rng.exponential(0.5, size=n), rng.normal(0.3, 0.1, n))
    dose[(group == 0.0) & (rng.uniform(size=n) < 0.4)] = 0.0
    frame = pd.DataFrame({"W": group, "A": dose, "Y": rng.normal(dose)})
    policies = [
        Shift(
            1.0,
            cap=SupportBoundary(LinearQuantileRegression(("W",)), 0.3),
            target="population",
            name="tuned",
        ),
        Shift(0.0, cap=None),
    ]
    with pytest.raises(DataError, match="passes through the atom 0 on"):
        TMLE(
            policies=policies,
            q_bounds=None,
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=500),
            density_bins=10,
            n_folds=2,
            cross_fit=False,
            simultaneous=False,
            random_state=1,
        ).fit(frame, **_columns(((0.0, 0.4),)))


def test_t75_a8_a_cap_that_moves_the_atom_off_the_declared_set_is_refused() -> None:
    """T75-a8: on law QA, a quantile at or above the atom's image 1 moves atom 0 to 1."""
    frame = law_atoms.sample(800, 9, law_atoms.QA)
    theta = float(np.quantile(frame["A"], 0.85, method="inverted_cdf"))
    assert theta >= 1.0
    with pytest.raises(CapabilityError, match="atom"):
        _fit(frame, law_atoms.QA, "quantile", 0.85)
