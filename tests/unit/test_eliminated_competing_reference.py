"""The R ``lmtp`` comparator inputs of ``eliminated-competing-events`` (X91), checked before any R run.

:mod:`tests.studies.eliminated_competing_reference` claims that, with the saturated regressions
of ``lmtp_saturated_learner.R``, R ``lmtp`` on its columns computes the committed subject's
estimate and standard error.  :func:`_lmtp_arithmetic` is that computation in NumPy, the
iterated mean with composite censoring that ``lmtp``'s TMLE reduces to when the fluctuation does
not move (saturated cells): it reads only the columns R reads.  The tests hold it to the committed
rows, so a wrong ratio, risk set or shift fails here rather than as a red G1 cell after a
queued run.  The mutation tests check that each declared mutation reaches the gate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.studies import eliminated_competing_events as study
from tests.studies import eliminated_competing_law as law
from tests.studies import eliminated_competing_reference as reference
from tests.studies.evidence.parity import G1_TOLERANCE, MUTATION_FACTOR
from tests.studies.evidence.seeds import replicate_seed

pytestmark = pytest.mark.xdist_group("eliminated_competing_reference")

SCENARIO = study.LTMLE_TV
N = study.PRIMARY_N


def _cell_means(train: np.ndarray, response: np.ndarray, new: np.ndarray) -> np.ndarray:
    """``CellMeans`` and ``lmtp_saturated_learner.R``: the cell's mean, else the overall mean."""
    keys, inverse = np.unique(np.round(train, 9), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    means = np.bincount(inverse, weights=response) / np.bincount(inverse)
    lookup = {tuple(key): mean for key, mean in zip(keys, means, strict=True)}
    default = float(np.mean(response))
    return np.array([lookup.get(tuple(row), default) for row in np.round(new, 9)])


def _lmtp_arithmetic(frame: pd.DataFrame, plan: str, horizon: int) -> tuple[float, np.ndarray]:
    """The estimate and influence curve of one plan and horizon, from the R columns alone."""
    n = len(frame)
    w, a1 = frame["W"].to_numpy(float), frame["A1"].to_numpy(float)
    l2 = np.nan_to_num(frame["L2"].to_numpy(float))
    a2 = np.nan_to_num(frame["A2"].to_numpy(float))
    r1, r2 = frame["Rcomp1"].to_numpy(float), frame["Rcomp2"].to_numpy(float)
    kept1 = frame["Ccomp1"].to_numpy(float) == 1.0
    kept2 = np.nan_to_num(frame["Ccomp2"].to_numpy(float)) == 1.0
    ratio1 = frame[f"ratio__{plan}__1"].to_numpy(float)
    ratio2 = frame[f"ratio__{plan}__2"].to_numpy(float)
    shift1 = frame[f"shift__{plan}__1"].to_numpy(float)
    shift2 = frame[f"shift__{plan}__2"].to_numpy(float)
    ic = np.zeros(n)
    if horizon == 1:
        pseudo = r1
    else:
        reached = ~np.isnan(frame["A2"].to_numpy(float))
        design = np.column_stack([w, a1, l2, a2])
        shifted = np.column_stack([w, a1, l2, shift2])
        q2_shifted = np.zeros(n)
        q2_observed = np.zeros(n)
        q2_shifted[reached] = _cell_means(design[kept2], r2[kept2], shifted[reached])
        q2_observed[reached] = _cell_means(design[kept2], r2[kept2], design[reached])
        pseudo = np.where(kept1, np.where(np.nan_to_num(r1) == 1.0, 1.0, q2_shifted), np.nan)
        ic += ratio1 * ratio2 * np.where(kept2, np.nan_to_num(r2) - q2_observed, 0.0)
    design1 = np.column_stack([w, a1])
    q1_shifted = _cell_means(design1[kept1], pseudo[kept1], np.column_stack([w, shift1]))
    q1_observed = _cell_means(design1[kept1], pseudo[kept1], design1)
    psi = float(np.mean(q1_shifted))
    ic += q1_shifted - psi + ratio1 * np.where(kept1, np.nan_to_num(pseudo) - q1_observed, 0.0)
    return psi, ic


def _estimates(frame: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Every paired estimand's estimate and standard error, as ``run_study.R`` assembles them."""
    fits = {
        (plan, horizon): _lmtp_arithmetic(frame, plan, horizon)
        for plan in reference.PLANS
        for horizon in law.TV_HORIZONS
    }
    out = {}
    for name in law.TV_ESTIMANDS:
        left, right, horizon = law._parse(name)
        psi, ic = fits[(left, horizon)]
        if right is not None:
            psi, ic = psi - fits[(right, horizon)][0], ic - fits[(right, horizon)][1]
        out[name] = (psi, float(np.std(ic, ddof=1) / np.sqrt(len(frame))))
    return out


@pytest.fixture(scope="module")
def committed() -> pd.DataFrame:
    rows = pd.read_parquet(study.STUDY.artifact("replicates.parquet"))
    return rows.loc[rows["scenario"] == SCENARIO].set_index(["replicate", "estimand"])


@pytest.mark.parametrize("replicate", [0, 1, 2799])
def test_reference_columns_reproduce_the_committed_subject(
    committed: pd.DataFrame, replicate: int
) -> None:
    """The arithmetic R runs, on the columns R gets, is the committed fit to G1 and beyond."""
    frame = study.reference_sample(SCENARIO, N, replicate).frame
    for name, (psi, se) in _estimates(frame).items():
        row = committed.loc[(replicate, name)]
        assert abs(psi - row["estimate"]) <= 1e-12, name
        assert abs(se - row["std_error"]) <= 1e-12, name


def test_death_is_censoring_in_the_composite_columns() -> None:
    frame = study.reference_sample(SCENARIO, 4_000, 0).frame
    died1 = frame["D1"].to_numpy(float) == 1.0
    assert died1.any()
    assert np.all(frame.loc[died1, "Ccomp1"] == 0.0)
    assert frame.loc[died1, "Rcomp1"].isna().all()
    for plan in reference.PLANS:
        assert np.all(frame.loc[died1, f"ratio__{plan}__1"] == 0.0)
    died2 = frame["D2"].to_numpy(float) == 1.0
    assert died2.any()
    assert np.all(frame.loc[died2, "Ccomp2"] == 0.0)
    for plan in reference.PLANS:
        assert np.all(frame.loc[died2, f"ratio__{plan}__2"] == 0.0)


def test_the_first_node_ratio_averages_one() -> None:
    """A saturated ratio's sample mean is exactly one at the first node (no positivity gap)."""
    frame = study.reference_sample(SCENARIO, N, 0).frame
    for plan in reference.PLANS:
        assert np.mean(frame[f"ratio__{plan}__1"]) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("name", ["total_effect", "drop_death_factor"])
def test_each_mutation_changes_the_inputs_it_names(name: str) -> None:
    frame = law.tv_sample(N, 7)
    plain = reference.columns(frame, "none")
    mutated = reference.columns(frame, name)
    assert mutated["design__mutation"][0] == reference.MUTATIONS[name]
    changed = [key for key in plain if key.startswith("ratio__")]
    assert any(not np.array_equal(plain[key], mutated[key]) for key in changed)


def test_dropping_the_death_factor_moves_the_standard_error_past_the_gate() -> None:
    """The SE half of G1 sees the death factor; the estimate half cannot, by saturation."""
    frame = study.reference_sample(SCENARIO, N, 0).frame
    mutated = frame.copy()
    for key, values in reference.columns(law.tv_sample(N, replicate_seed(study.STUDY, SCENARIO, 0)), "drop_death_factor").items():
        mutated[key] = values
    plain, moved = _estimates(frame), _estimates(mutated)
    largest = max(abs(plain[name][1] - moved[name][1]) for name in law.TV_ESTIMANDS)
    assert largest >= MUTATION_FACTOR * G1_TOLERANCE
    assert max(abs(plain[name][0] - moved[name][0]) for name in law.TV_ESTIMANDS) <= 1e-12


def test_only_the_one_fold_scenario_is_paired() -> None:
    with pytest.raises(KeyError):
        study.reference_sample(study.CROSSFIT_TV, N, 0)
    assert set(study.COMPARATOR_DECLARATION["reference_replicates"]) == {SCENARIO}
    assert {cell.scenario for cell in study.PARITY.cells} == {SCENARIO}
    assert {cell.estimand for cell in study.PARITY.cells} == set(law.TV_ESTIMANDS)
