"""A point vector treatment: a flag and a dose fitted together, against the mixed-law oracle.

The treatment is ``A = (F, D)``, a binary flag and a dose.  Two readings exist.

- With ``continuous_treatment=["D"]`` the dose is continuous, and the one supported fit is
  ``TMLE(policies=[JointPolicy(...)], ratio="classifier")``.  The stacked classifier of
  Díaz, Williams, Hoffman and Schenck (2023, Section 5.4) reads both components beside the
  covariates.
- Without it, both columns are categorical and the treatment is one categorical treatment
  over the observed tuples, read by every categorical estimand and by the discrete formula
  of a modified treatment policy.

The oracle is the mixed law of ``tests/discrete_law_policy_point.py``.  Its frame realises
the law by integer counts, and the learners are saturated, so every exact fit equals the
g-formula and its complex-step Gateaux derivative.  W8 is the targeting witness, where the
outcome regression is misspecified and the fluctuation moves.  The mutation controls are in
``tests/unit/test_point_vector_mutations.py``.
"""

from __future__ import annotations

import inspect
import math
import warnings
from collections.abc import Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import tests.discrete_law_policy_point as law
from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from cleverly.interventions import JointPolicy, ModifiedPolicy, Piece, Randomizer, Shift
from cleverly.targets import TARGETS
from tests.discrete_law_longitudinal import CellMeans
from tests.discrete_law_longitudinal_multivalue import CellProbabilities

#: The mixed laws put every dose on a grid, so R-b4 would refuse each fit; the
#: fixture turns that refusal off and leaves every other check on (X40 step H).
pytestmark = [
    pytest.mark.xdist_group("point_vector_treatment"),
    pytest.mark.usefixtures("exact_grid_law"),
]


@pytest.fixture(autouse=True)
def _close_figures() -> Any:
    """Close every pyplot figure around each test.

    This module runs on one worker, and its readers draw plots. Figures left open by earlier
    tests on that worker pass matplotlib's limit of 20, whose ``RuntimeWarning`` the suite
    raises as an error.
    """
    import matplotlib.pyplot as plt

    plt.close("all")
    yield
    plt.close("all")


#: What every one-column reader says at a vector treatment with a continuous component.
ONE_COLUMN = "reads a treatment of one column. Such a treatment has no arms"

EXACT = 1e-10
INF = np.inf
COLUMNS: dict[str, Any] = {"outcome": "Y", "treatment": ["F", "D"], "covariates": ["W"]}
#: The policies of W1: every mixed-law plan the classifier route fits.
LABELS = ("natural", "dose up", "flag gated", "dose gated", "random")


# ------------------------------------------------------------------ policies
#
# Module-level functions, so a fitted result pickles.


def set_flag(a: Any, h: Any) -> np.ndarray:
    """Set the flag to one."""
    return np.ones(len(a))


def flag_boundary(h: Any) -> np.ndarray:
    """Doses below 1.5 move where the natural flag is one; none move where it is zero."""
    return np.where(np.asarray(h["F"], dtype=float) == 1.0, 1.5, -INF)


def dose_up(a: Any, h: Any) -> np.ndarray:
    return np.asarray(a, dtype=float) + 1.0


def dose_down(b: Any, h: Any) -> np.ndarray:
    return np.asarray(b, dtype=float) - 1.0


def unit_slope(b: Any, h: Any) -> np.ndarray:
    return np.ones(len(b))


def tuple_dose_up(a: Any, h: Any) -> list[tuple[Any, float]]:
    """The categorical reading of "dose up": a map of tuple labels to tuple labels."""
    return [(f, min(float(d) + 1.0, 2.0)) for f, d in a]


UP = Shift(1.0, cap=2.0)
UP_IF_FLAGGED = ModifiedPolicy(
    "up if flagged",
    pieces=(
        Piece(-INF, flag_boundary, dose_up, dose_down, unit_slope),
        Piece(flag_boundary, INF),
    ),
    policy_kind="known",
)
SET_FLAG = ModifiedPolicy("set flag", apply=set_flag, policy_kind="known")


def joint(label: str) -> JointPolicy:
    """The declaration of a mixed-law plan, by its oracle label."""
    if label == "natural":
        return JointPolicy("natural", components={}, policy_kind="known")
    if label == "dose up":
        return JointPolicy("dose up", components={"D": UP}, policy_kind="known")
    if label == "flag gated":
        return JointPolicy(
            "flag gated", components={"F": SET_FLAG, "D": UP_IF_FLAGGED}, policy_kind="known"
        )
    if label == "dose gated":
        return JointPolicy("dose gated", components={"D": UP_IF_FLAGGED}, policy_kind="known")
    if label == "random":
        return JointPolicy(
            "random",
            components={"up": {"D": UP}, "stay": {}},
            randomizer=Randomizer(("up", "stay"), (0.25, 0.75)),
            policy_kind="known",
        )
    raise KeyError(label)


# ------------------------------------------------------------------ fits


def vector_data(frame: pd.DataFrame | None = None, **columns: Any) -> CausalData:
    """The mixed reading: ``D`` is a continuous component."""
    declared = {**COLUMNS, **columns}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalData.from_frame(
            law.mixed_frame() if frame is None else frame, continuous_treatment=["D"], **declared
        )


def categorical_data(frame: pd.DataFrame | None = None, **columns: Any) -> CausalData:
    """The all-categorical reading: the treatment levels are the observed tuples."""
    declared = {**COLUMNS, **columns}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalData.from_frame(law.mixed_frame() if frame is None else frame, **declared)


def settings(**overrides: Any) -> dict[str, Any]:
    """Saturated learners, one fold, one fit per parameter."""
    return {
        "outcome_learner": CellMeans(),
        "treatment_learner": CellMeans(),
        "cross_fit": False,
        "ratio": "classifier",
        "simultaneous": False,
        **overrides,
    }


def fit(
    labels: Sequence[str] = LABELS,
    data: CausalData | None = None,
    policies: Sequence[object] | None = None,
    **overrides: Any,
) -> Any:
    declared = [joint(label) for label in labels] if policies is None else list(policies)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(policies=declared, **settings(**overrides))
            .fit(vector_data() if data is None else data)
            .single()
        )


def deviation(result: Any, labels: Sequence[str], truth: Sequence[str] | None = None) -> float:
    """The largest error of an estimate or of its influence curve against the oracle."""
    rows = law.mixed_first_row_of()
    worst = 0.0
    for label, oracle in zip(labels, labels if truth is None else truth, strict=True):
        estimate = result.estimates[f"ey_policy[{label}]"]
        worst = max(worst, abs(estimate.psi - law.mixed_truth(oracle)))
        curve = np.asarray(estimate.influence_curve)[rows]
        worst = max(worst, float(np.max(np.abs(curve - law.mixed_eif(oracle)))))
    return worst


def misspecified_settings(**overrides: Any) -> dict[str, Any]:
    """A misspecified outcome regression, so the fluctuation has work to do."""
    from sklearn.linear_model import LogisticRegression

    return settings(outcome_learner=LogisticRegression(), **overrides)


# ------------------------------------------------------------------ storage


def test_a_dose_component_makes_a_vector_treatment() -> None:
    frame = law.mixed_frame()
    data = vector_data(frame)
    assert data.treatment_kind == "vector"
    assert data.is_vector_treatment
    assert data.treatment_name == "F+D"
    assert data.component_names == ("F", "D")
    assert np.all(np.isnan(data.treatment))
    assert data.treatment_components is not None
    np.testing.assert_array_equal(data.treatment_components, frame[["F", "D"]].to_numpy())
    # The flag enters as its drop-first indicator and the dose raw.
    np.testing.assert_array_equal(data.component_design(), frame[["F", "D"]].to_numpy())
    restored = data.to_frame()
    np.testing.assert_array_equal(restored[["F", "D"]].to_numpy(), frame[["F", "D"]].to_numpy())


#: Each one-column reader, called on the data.
READERS: dict[str, Any] = {
    "n_arms": lambda data: data.n_arms,
    "arm_codes": lambda data: data.arm_codes,
    "arm_label": lambda data: data.arm_label(0.0),
    "is_continuous_treatment": lambda data: data.is_continuous_treatment,
    "is_binary_treatment": lambda data: data.is_binary_treatment,
    "treatment_block": lambda data: data.treatment_block(np.zeros(data.n)),
    "with_known_mechanism": lambda data: data.with_known_mechanism(np.full((data.n, 2), 0.5)),
}


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_one_column_reader_refuses_a_vector_treatment(reader: str) -> None:
    data = vector_data()
    with pytest.raises(CapabilityError, match=rf"vector treatment.*{ONE_COLUMN}"):
        READERS[reader](data)


def test_an_all_categorical_vector_is_one_categorical_treatment_over_its_tuples() -> None:
    data = categorical_data()
    assert data.treatment_kind == "discrete"
    assert data.treatment_name == "F+D"
    assert data.component_names == ("F", "D")
    assert data.treatment_levels == (
        (0, 0.0),
        (0, 1.0),
        (0, 2.0),
        (1, 0.0),
        (1, 1.0),
        (1, 2.0),
    )
    assert data.treatment_components is None


# ------------------------------------------------------------------ W1, W4, W11


def test_w1_every_policy_mean_and_influence_curve_is_exact() -> None:
    result = fit()
    assert deviation(result, LABELS) < EXACT
    rows = law.mixed_first_row_of()
    contrast = result.estimates["ate_policy[flag gated vs natural]"]
    truth = law.mixed_truth("flag gated") - law.mixed_truth("natural")
    assert contrast.psi == pytest.approx(truth, abs=EXACT)
    eif = law.mixed_eif("flag gated") - law.mixed_eif("natural")
    np.testing.assert_allclose(np.asarray(contrast.influence_curve)[rows], eif, atol=EXACT)


def test_w1_the_policies_are_not_degenerate() -> None:
    """The plans differ pairwise, and each moves the mean away from the natural course."""
    truths = {label: law.mixed_truth(label) for label in LABELS}
    values = list(truths.values())
    for i, first in enumerate(values):
        for second in values[i + 1 :]:
            assert abs(first - second) > 1e-4
    for label in LABELS[1:]:
        assert abs(truths[label] - truths["natural"]) > 0.003


def test_w4_the_dose_map_reads_the_natural_flag_after_the_flag_moves() -> None:
    """The flag-gated plan reads the natural flag; its shifted-flag reading is far away."""
    natural = law.mixed_truth("flag gated")
    shifted = law.mixed_truth("flag gated (shifted flag)")
    assert abs(natural - shifted) >= 1e-2
    result = fit(("natural", "flag gated"))
    assert result.psi("ey_policy[flag gated]") == pytest.approx(natural, abs=EXACT)


def test_w11_a_known_randomizer_mixes_its_branches() -> None:
    """The randomized plan is exact (inside W1) and is the mixture of its branch means."""
    result = fit(("natural", "dose up", "random"))
    mixture = 0.25 * result.psi("ey_policy[dose up]") + 0.75 * result.psi("ey_policy[natural]")
    assert result.psi("ey_policy[random]") == pytest.approx(mixture, abs=EXACT)
    assert deviation(result, ("random",)) < EXACT


def test_l6_the_classifier_reads_the_components_beside_the_covariates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each stacked design is ``[flag indicator, dose, W]``, never a joint level code."""
    from cleverly.learners import density_ratio

    designs: list[np.ndarray] = []
    original = density_ratio.fit_learner

    def record(learner: Any, design: Any, target: Any, weight: Any, **kwargs: Any) -> Any:
        designs.append(np.asarray(design))
        return original(learner, design, target, weight, **kwargs)

    monkeypatch.setattr(density_ratio, "fit_learner", record)
    frame = law.mixed_frame()
    fit(("natural",))
    assert len(designs) == 1
    natural = frame[["F", "D", "W"]].to_numpy()
    np.testing.assert_array_equal(designs[0], np.vstack([natural, natural]))


# ------------------------------------------------------------------ W2, W12: all-categorical


def _categorical_declarations() -> dict[str, object]:
    return {
        "natural": joint("natural"),
        "joint dose up": JointPolicy(
            "joint dose up",
            components={"D": ModifiedPolicy("d", apply=_label_up, policy_kind="known")},
            policy_kind="known",
        ),
        "tuple dose up": ModifiedPolicy("tuple dose up", apply=tuple_dose_up, policy_kind="known"),
        "flag gated": JointPolicy(
            "flag gated",
            components={
                "F": ModifiedPolicy("f", apply=set_flag, policy_kind="known"),
                "D": ModifiedPolicy("d", apply=_label_up_if_flagged, policy_kind="known"),
            },
            policy_kind="known",
        ),
    }


def _label_up(a: Any, h: Any) -> np.ndarray:
    return np.minimum(np.asarray(a, dtype=float) + 1.0, 2.0)


def _label_up_if_flagged(a: Any, h: Any) -> np.ndarray:
    dose = np.asarray(a, dtype=float)
    return np.where(np.asarray(h["F"], dtype=float) == 1.0, np.minimum(dose + 1.0, 2.0), dose)


#: The oracle label of each all-categorical declaration.
CATEGORICAL_TRUTH = {
    "natural": "natural",
    "joint dose up": "dose up",
    "tuple dose up": "dose up",
    "flag gated": "flag gated",
}


@pytest.mark.parametrize("ratio", ["density", "classifier"])
def test_w2_policies_on_an_all_categorical_vector_are_exact(ratio: str) -> None:
    """A joint policy and a tuple map both reach the discrete formula, on either route."""
    declared = _categorical_declarations()
    learner = CellProbabilities() if ratio == "density" else CellMeans()
    result = fit(
        tuple(declared),
        data=categorical_data(),
        policies=list(declared.values()),
        ratio=ratio,
        treatment_learner=learner,
        g_bounds=(1e-6, 1.0 - 1e-6),
    )
    assert deviation(result, tuple(declared), tuple(CATEGORICAL_TRUTH.values())) < EXACT


def test_w2_a_static_tuple_level_is_the_static_intervention() -> None:
    result = _categorical_default_fit(categorical_data())
    rows = law.mixed_first_row_of()
    estimate = result.estimates["ey[(1, 2.0)]"]
    assert estimate.psi == pytest.approx(law.mixed_truth("static (1, 2)"), abs=EXACT)
    np.testing.assert_allclose(
        np.asarray(estimate.influence_curve)[rows], law.mixed_eif("static (1, 2)"), atol=EXACT
    )


def _categorical_default_fit(data: CausalData, **overrides: Any) -> Any:
    configuration = {
        "outcome_learner": CellMeans(),
        "treatment_learner": CellProbabilities(),
        "cross_fit": False,
        "g_bounds": (1e-6, 1.0 - 1e-6),
        "simultaneous": False,
        **overrides,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(**configuration).fit(data).single()


def test_w12_an_all_categorical_vector_equals_a_precombined_column() -> None:
    """Every default estimand equals the fit on one column coded ``3 f + d``."""
    frame = law.mixed_frame().assign(A=lambda f: 3 * f["F"] + f["D"])
    vector = _categorical_default_fit(categorical_data(frame))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        combined_data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=["W"])
    combined = _categorical_default_fit(combined_data)
    assert len(vector.estimates) == len(combined.estimates) == 21
    for (left, first), (right, second) in zip(
        vector.estimates.items(), combined.estimates.items(), strict=True
    ):
        assert left.split("[")[0] == right.split("[")[0]
        assert first.psi == pytest.approx(second.psi, abs=EXACT)
        np.testing.assert_allclose(first.influence_curve, second.influence_curve, atol=EXACT)


def test_tuple_level_names_parse_in_every_accessor() -> None:
    """A tuple label is a name: psi, ratio, contrast and a tuple ``reference=`` read it."""
    result = _categorical_default_fit(categorical_data())
    low, high = "ey[(0, 0.0)]", "ey[(1, 2.0)]"
    assert result.psi(high) - result.psi(low) == pytest.approx(
        result.psi("ate[(1, 2.0) vs (0, 0.0)]"), abs=EXACT
    )
    assert result.ratio(high, low).psi == pytest.approx(
        result.psi("rr[(1, 2.0) vs (0, 0.0)]"), abs=EXACT
    )
    difference = result.contrast(lambda v: v[0] - v[1], [high, low])
    assert difference.psi == pytest.approx(result.psi("ate[(1, 2.0) vs (0, 0.0)]"), abs=EXACT)
    referenced = _categorical_default_fit(categorical_data(), reference=(1, 2.0))
    assert referenced.psi("ate[(0, 0.0) vs (1, 2.0)]") == pytest.approx(
        result.psi(low) - result.psi(high), abs=EXACT
    )


@pytest.mark.parametrize("reading", ["categorical", "mixed"])
def test_a_vector_result_round_trips_through_dumps(reading: str) -> None:
    if reading == "categorical":
        result = _categorical_default_fit(categorical_data())
    else:
        result = fit(("natural", "flag gated"))
    restored = loads(dumps(result))
    assert restored.data.component_names == ("F", "D")
    assert restored.data.treatment_kind == result.data.treatment_kind
    for name, estimate in result.estimates.items():
        assert restored.psi(name) == estimate.psi
    if reading == "mixed":
        np.testing.assert_array_equal(
            restored.data.treatment_components, result.data.treatment_components
        )
        with pytest.raises(CapabilityError, match=ONE_COLUMN):
            restored.data.arm_codes  # noqa: B018


# ------------------------------------------------------------------ W8


def test_w8_targeting_on_the_exact_law_with_a_misspecified_outcome_reaches_the_truth() -> None:
    """Double robustness at the exact ratio: a misspecified ``Qbar`` and a moving fluctuation.

    The ratio is exact, so the targeted estimate equals the truth only when the clever
    covariate reads the right components at the observed and at the assigned values.  The
    mutation controls of the classifier label block and of the counterfactual design use it.
    """
    result = fit(**misspecified_settings())
    for label in LABELS:
        assert result.psi(f"ey_policy[{label}]") == pytest.approx(law.mixed_truth(label), abs=EXACT)
    epsilon = np.asarray(result.fluctuations["mtp"].epsilon, dtype=float)
    assert np.max(np.abs(epsilon)) > 1e-3
    assert result.fluctuations["mtp"].converged


@pytest.mark.parametrize("folds", [1, 3])
def test_w8_the_targeted_influence_curve_has_mean_zero_on_a_sample(folds: int) -> None:
    from sklearn.linear_model import LogisticRegression

    data = vector_data(law.mixed_sample(900, 11))
    result = fit(
        ("natural", "dose up", "flag gated", "random"),
        data=data,
        **misspecified_settings(
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=folds > 1,
            n_folds=max(folds, 2),
            random_state=5,
        ),
    )
    epsilon = np.asarray(result.fluctuations["mtp"].epsilon, dtype=float)
    assert np.max(np.abs(epsilon)) > 1e-3
    for estimate in result.estimates.values():
        assert abs(float(np.mean(estimate.influence_curve))) < 1e-10


# ------------------------------------------------------------------ H1: every reader


def _arguments(
    result: Any, where: str, tmp_path: Path
) -> dict[str, tuple[tuple[Any, ...], dict[str, Any]]]:
    names = list(result.estimates)
    return {
        "capability": (("support" if where == "diagnostics" else "evalue",), {}),
        "psi": ((names[0],), {}),
        "contrast": ((lambda v: v[1] - v[0], names[:2]), {}),
        "ratio": ((names[1], names[0]), {}),
        "save": ((tmp_path / "result.joblib",), {}),
        # X130 Part B (T5): the learner checks that read the dose mechanism, with drift's draws
        # fixed at 5 by the test, so both readings draw the same share subsamples.
        "learners": ((), {"checks": ("drift", "density", "ratio_balance"), "random_state": 3}),
    }


def _outcomes(subject: Any, arguments: dict[str, Any]) -> dict[str, tuple[str, Any]]:
    """Call every public member of ``subject``: ``("ok", value)``, or ``("error", type)``."""
    outcomes: dict[str, tuple[str, Any]] = {}
    owner = type(subject)
    for name in sorted(dir(owner)):
        if name.startswith("_"):
            continue
        static = inspect.getattr_static(owner, name)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = getattr(subject, name)
                if (
                    callable(value)
                    and not isinstance(static, property)
                    and not inspect.isclass(value)
                ):
                    args, kwargs = arguments.get(name, ((), {}))
                    value = value(*args, **kwargs)
                    if callable(getattr(value, "summary", None)):
                        value.summary()
        except Exception as error:
            outcomes[name] = ("error", type(error))
        else:
            outcomes[name] = ("ok", value)
    return outcomes


def _numbers(value: Any, depth: int = 0, seen: set[int] | None = None) -> list[float]:
    """Every number a returned value holds, in a fixed order: the value to compare."""
    import dataclasses

    seen = set() if seen is None else seen
    if depth > 6 or id(value) in seen or value is None:
        return []
    if isinstance(value, (str, bytes, Path)):
        return []
    if isinstance(value, (bool, int, float, np.number)):
        return [float(value)]
    if isinstance(value, np.ndarray):
        return list(value.astype(float).ravel()) if value.dtype.kind in "fiub" else []
    if isinstance(value, pd.DataFrame):
        return list(value.select_dtypes(["number", "bool"]).to_numpy(float).ravel())
    if isinstance(value, pd.Series):
        return list(value.to_numpy(float)) if value.dtype.kind in "fiub" else []
    seen.add(id(value))
    if isinstance(value, dict):
        return [x for key in sorted(value, key=str) for x in _numbers(value[key], depth + 1, seen)]
    if isinstance(value, (list, tuple)):
        return [x for item in value for x in _numbers(item, depth + 1, seen)]
    if callable(getattr(value, "to_frame", None)) and not isinstance(value, type):
        try:
            return _numbers(value.to_frame(), depth + 1, seen)
        except Exception:
            pass
    if dataclasses.is_dataclass(value):
        fields = dataclasses.fields(value)
        return [x for f in fields for x in _numbers(getattr(value, f.name), depth + 1, seen)]
    if hasattr(value, "__dict__"):
        return _numbers(vars(value), depth + 1, seen)
    return []


def _same(found: Any, expected: Any, where: str) -> None:
    left, right = np.asarray(_numbers(found)), np.asarray(_numbers(expected))
    assert left.shape == right.shape, f"{where}: {left.shape} numbers against {right.shape}"
    # A Hessian condition number past 1e15 marks a singular fluctuation (policies with equal
    # ratio columns), and its digits are rounding: both readings must be singular there.
    # Only the fluctuation record holds a condition number.
    singular = (np.abs(left) > 1e15) & (np.abs(right) > 1e15) & (where == "result.fluctuations")
    np.testing.assert_allclose(
        left[~singular], right[~singular], rtol=1e-9, atol=1e-9, err_msg=where
    )


def _same_influence(found: Any, expected: Any, vector: Any, scalar: Any) -> None:
    """``diagnostics.influence`` on both readings, with a rounding tie in ``bca_z0`` allowed.

    ``bca_z0`` counts a bootstrap draw equal to the estimate for half.  A draw of
    ``ey_policy[natural]`` is the mean of a resample, which can equal the full-sample mean in
    exact arithmetic, so the draw meets the estimate only up to rounding (5.6e-17 on the
    density fit) and a reading counts it below or tied by the summation order.  Every other
    number compares as for any reader.  Where the two ``bca_z0`` differ, a draw of each
    reading lies within rounding of its estimate, and each ``bca_z0`` is a value that the tie
    can give.
    """
    import dataclasses

    from cleverly.inference.bootstrap import normal_quantile

    assert len(found.rows) == len(expected.rows)
    for left, right in zip(found.rows, expected.rows, strict=True):
        assert left.name == right.name
        _same(
            dataclasses.replace(left, bca_z0=math.nan),
            dataclasses.replace(right, bca_z0=math.nan),
            f"diagnostics.influence {left.name}",
        )
        if left.bca_z0 == right.bca_z0 or (math.isnan(left.bca_z0) and math.isnan(right.bca_z0)):
            continue
        for result, row in ((vector, left), (scalar, right)):
            draws = np.asarray(result.bootstrap.draws[row.name], dtype=float)
            draws = draws[np.isfinite(draws)]
            psi = float(result.estimates[row.name].psi)
            near = np.abs(draws - psi) <= 1e-12 * max(1.0, abs(psi))
            assert near.any(), f"{row.name}: bca_z0 differs with no draw at the estimate"
            below = int(np.count_nonzero(draws < psi) - np.count_nonzero(near & (draws < psi)))
            allowed = [
                normal_quantile((below + 0.5 * step) / draws.size)
                for step in range(2 * int(near.sum()) + 1)
            ]
            assert any(math.isclose(row.bca_z0, value) for value in allowed), (row.name, allowed)


def _up(a: Any, h: Any) -> np.ndarray:
    return np.asarray(a, dtype=float) + 1.0


def _down(b: Any, h: Any) -> np.ndarray:
    return np.asarray(b, dtype=float) - 1.0


def _one(b: Any, h: Any) -> np.ndarray:
    return np.ones(np.asarray(b).shape)


#: The scalar reading of the vector policies "natural", "dose up" and "random" on the dose
#: ``D`` with ``F`` among the covariates: each leaves ``F`` at its natural value, so its
#: ratio is the ratio of ``D`` given ``(F, W)``.  ``UP`` holds the top dose ``2`` by its cap,
#: and the pieces of "random" hold it by an identity piece.
SCALAR_READING = (
    Shift(0.0, cap=None, name="natural"),
    Shift(1.0, cap=2.0, name="dose up"),
    ModifiedPolicy(
        "random",
        pieces={
            "up": (Piece(-INF, 1.5, _up, _down, _one), Piece(1.5, INF)),
            "stay": (Piece(-INF, INF),),
        },
        randomizer=Randomizer(("up", "stay"), (0.25, 0.75)),
        policy_kind="known",
    ),
)


class _NoStepsLogit(LogisticRegression):  # type: ignore[misc]
    """A logistic regression that takes the classifier design without policy steps."""

    policy_steps = "omit"


def _sample_fits(ratio: str = "classifier") -> tuple[Any, Any]:
    """A vector fit and its scalar reading on the same sample, folds and learners.

    The vector lists the dose first, and the scalar fit lists ``F`` before ``W``, so both
    fits read the same design columns in the same order.
    """
    from sklearn.linear_model import LogisticRegression

    frame = law.mixed_sample(500, 7)
    configuration = {
        "outcome_learner": LogisticRegression(),
        # The vector route adds no policy steps, so its scalar reading opts out of them.
        "treatment_learner": _NoStepsLogit(),
        "ratio": ratio,
        "n_bootstrap": 5,
        "cross_fit": True,
        "n_folds": 3,
        "random_state": 0,
        "simultaneous": False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vector = CausalData.from_frame(
            frame,
            outcome="Y",
            treatment=["D", "F"],
            covariates=["W"],
            continuous_treatment=["D"],
        )
        dose = CausalData.from_frame(
            frame, outcome="Y", treatment="D", covariates=["F", "W"], treatment_kind="continuous"
        )
        policies = [joint(label) for label in ("natural", "dose up", "random")]
        fitted = TMLE(policies=policies, **configuration).fit(vector).single()
        scalar = TMLE(policies=list(SCALAR_READING), **configuration).fit(dose).single()
    return fitted, scalar


#: Members whose value differs between the readings by construction, and why.  Each one is
#: compared below on the parts the two readings share.
_DECLARED_DIFFERENTLY = {
    "result.estimator": "holds the declared policies, a JointPolicy against a Shift",
    "result.provenance": "digests the vector's components and counts F as a covariate",
    "result.nuisance": "the vector's shifted values are (n, C, d)",
    "result.nuisances": "the vector's shifted values are (n, C, d)",
    "result.repeats": "each split holds its nuisances, whose shifted values are (n, C, d)",
    "result.fit_warnings": (
        "each reading records the warnings its own fit raised, and F is a treatment "
        "component on one and a covariate on the other"
    ),
    "result.plot": (
        "each call draws a new figure, and matplotlib numbers its windows in order; the "
        "drawn estimates are compared below"
    ),
    "diagnostics.nuisance_models": (
        "on the density route the vector reports its categorical factor's per-cell calibration "
        "(X130 Part B), a model the scalar reading, with F a covariate, does not have; the "
        "models both readings report are compared below"
    ),
    "diagnostics.learners": (
        "on the density route drift counts the unit-thinned fits of the dose mechanism, and the "
        "vector fits its categorical factor's cell model besides the dose's density; every "
        "other number is compared below"
    ),
    "diagnostics.support": (
        "a cap holds the top dose of 'random' on the vector, a piece on D; the vector's "
        "min_density is the joint density of (D, F), the scalar's that of D given F"
    ),
}


def _observed_dose(result: Any) -> np.ndarray:
    """The observed dose of a vector fit whose first component is ``D``."""
    return np.asarray(result.data.treatment_components, dtype=float)[:, 0]


def _matched_columns(ours: np.ndarray, theirs: np.ndarray) -> bool:
    """Whether each column of ``ours`` equals a distinct column of ``theirs``."""
    if ours.shape != theirs.shape:
        return False
    free = list(range(theirs.shape[1]))
    for j in range(ours.shape[1]):
        match = next((k for k in free if np.allclose(ours[:, j], theirs[:, k], atol=1e-12)), None)
        if match is None:
            return False
        free.remove(match)
    return True


def _same_learner_columns(vector: Any, scalar: Any) -> None:
    """The dose checks build the same columns on both readings (X130 Part B, T5).

    The dose's regressor set holds ``F`` on both: a covariate of the scalar reading, an
    earlier component's indicator on the vector. The balance functions read ``F`` on the
    right side at the policy's value, which is ``F`` itself here. Witness: with the vector's
    ``F`` moved by the policy, the right sides differ.
    """
    from types import SimpleNamespace

    from cleverly.validation import _learner_assessment as la

    ours_x, _ = la._regressors(vector.data, 0)
    theirs_x, _ = la._regressors(scalar.data, None)
    assert _matched_columns(ours_x, theirs_x)
    ours, theirs = la._balance_inputs(vector, None), la._balance_inputs(scalar, None)
    assert len(ours) == len(theirs)
    for (_, ratio, columns, _), (_, other_ratio, other, _) in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(ratio, other_ratio, atol=1e-12)
        assert _matched_columns(columns.left, other.left)
        assert _matched_columns(columns.right, other.right)
    policies = vector.nuisance.policies
    shifted = np.array(policies.shifted, dtype=float)
    shifted[:, :, 1] = 1.0 - shifted[:, :, 1]
    moved = SimpleNamespace(
        data=vector.data,
        nuisance=SimpleNamespace(policies=replace(policies, shifted=shifted)),
    )
    witness = la._balance_inputs(moved, None)
    assert not any(
        _matched_columns(mine[2].right, other[2].right)
        for mine, other in zip(witness, theirs, strict=True)
    )


@pytest.mark.usefixtures("exact_grid_law")
@pytest.mark.parametrize("ratio", ["classifier", "density"])
def test_h1_every_reader_of_a_vector_result_equals_its_scalar_reading(
    ratio: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each public member of the vector result equals the member of its scalar reading.

    The vector policies leave ``F`` at its natural value, so the fit is the fit of the dose
    ``D`` with ``F`` a covariate: an independent computation of every value.  A member
    that returns a value returns the same numbers on both readings; a member that raises
    raises ``CapabilityError`` on the vector, or the error the scalar reading raises.  A
    scalar read of the vector, such as a digest of its ``NaN`` treatment slot or a cap
    record left empty, changes a number here.
    """
    from cleverly.validation import _learner_assessment

    monkeypatch.setattr(_learner_assessment, "DRIFT_START_DRAWS", 5)
    monkeypatch.setattr(_learner_assessment, "DRIFT_MAX_DRAWS", 5)
    vector, scalar = _sample_fits(ratio)
    subjects = {
        "result": (vector, scalar),
        "diagnostics": (vector.diagnostics, scalar.diagnostics),
        "sensitivity": (vector.sensitivity, scalar.sensitivity),
    }
    compared = 0
    for where, (subject, reference) in subjects.items():
        found = _outcomes(subject, _arguments(vector, where, tmp_path))
        expected = _outcomes(reference, _arguments(scalar, where, tmp_path))
        assert set(found) == set(expected), where
        if where == "result":
            assert "assessment_work" in found
        for name, (kind, value) in found.items():
            key = f"{where}.{name}"
            other_kind, other = expected[name]
            if key == "result.assessment_work":
                assert kind == other_kind == "ok"
                ours, theirs = dict(value), dict(other)
                # Only the scalar reading adjusts for F alongside W. On the density
                # route the vector also tests one slope for the two complementary
                # cells of F. Both readings test the outcome slope.
                assert ours.pop("adjustment_width") == 1
                assert theirs.pop("adjustment_width") == 2
                assert ours.pop("family_size") == (2 if ratio == "density" else 1)
                assert theirs.pop("family_size") == 1
                assert ours == theirs
                compared += 1
                continue
            if kind == "error":
                assert issubclass(value, CapabilityError) or other is value, key
                assert other_kind == "error", f"{key} refuses the vector only"
                continue
            assert other_kind == "ok", f"{key} returns on the vector only"
            if key == "diagnostics.influence":
                _same_influence(value, other, vector, scalar)
                compared += 1
            elif key not in _DECLARED_DIFFERENTLY:
                _same(value, other, key)
                compared += 1
    assert compared >= 30
    # The members declared differently, on what the two readings share.
    assert len(vector.repeats) == len(scalar.repeats) == 1
    for ours_split, their_split in zip(vector.repeats, scalar.repeats, strict=True):
        split_fields = {field.name for field in fields(ours_split)}
        assert {"psi", "inference", "estimates", "fluctuations", "seed", "nuisance"} <= split_fields
        for name in sorted(split_fields - {"nuisance"}):
            _same(getattr(ours_split, name), getattr(their_split, name), f"result.{name}")
        np.testing.assert_array_equal(
            ours_split.nuisance.folds.assignment, their_split.nuisance.folds.assignment
        )
        assert list(ours_split.estimates) == list(their_split.estimates)
        for name, estimate in ours_split.estimates.items():
            other = their_split.estimates[name]
            assert estimate.std_error == pytest.approx(other.std_error, abs=1e-12)
            np.testing.assert_allclose(
                estimate.influence_curve, other.influence_curve, rtol=0, atol=1e-12
            )
    ours_models = {m.name: m for m in vector.diagnostics.nuisance_models().models}
    their_models = {m.name: m for m in scalar.diagnostics.nuisance_models().models}
    shared = sorted(set(ours_models) & set(their_models))
    assert shared
    for name in shared:
        _same(ours_models[name].metrics, their_models[name].metrics, f"nuisance_models[{name}]")
    extra = set(ours_models) - set(their_models)
    assert all(name.startswith("density[cells: ") for name in extra), extra
    _same_learner_columns(vector, scalar)
    learner_options = _arguments(vector, "diagnostics", tmp_path)["learners"][1]
    ours_checks = vector.diagnostics.learners(**learner_options)
    their_checks = scalar.diagnostics.learners(**learner_options)
    for check in ("drift", "density", "ratio_balance"):
        ours_values = dict(ours_checks[check].values)
        their_values = dict(their_checks[check].values)
        if check == "drift":
            # Both routes thin units. On the density route the vector's cell model is one more
            # unit-thinned fit beside each fit of the dose's factor, so the count doubles; the
            # classifier route fits no cell model.
            fits = "unit_thinned_share_fits"
            ours_fits, their_fits = ours_values.pop(fits, 0), their_values.pop(fits, 0)
            assert their_fits > 0
            assert ours_fits == (2 if ratio == "density" else 1) * their_fits
        assert set(ours_values) == set(their_values), check
        for key in ours_values:
            _same(ours_values[key], their_values[key], f"diagnostics.learners[{check}][{key}]")
        assert ours_checks[check].flagged == their_checks[check].flagged
    for name, estimate in vector.estimates.items():
        reference = scalar.estimates[name]
        assert estimate.psi == pytest.approx(reference.psi, abs=1e-12)
        assert estimate.std_error == pytest.approx(reference.std_error, abs=1e-12)
        np.testing.assert_allclose(
            estimate.influence_curve, reference.influence_curve, rtol=0, atol=1e-12
        )
        assert abs(float(np.mean(estimate.influence_curve))) < 1e-10
    drawn = [
        [
            line.get_xdata()[0]
            for ax in fig.axes
            for line in ax.lines
            if line.get_gid() == "cleverly-point"
        ]
        for fig in (vector.plot(), scalar.plot())
    ]
    np.testing.assert_allclose(drawn[0], drawn[1], rtol=0, atol=1e-12)
    assert drawn[0]
    assert vector.provenance.n == scalar.provenance.n
    assert vector.provenance.fold_fingerprint == scalar.provenance.fold_fingerprint
    assert vector.provenance.data_fingerprint != scalar.provenance.data_fingerprint
    ours, theirs = vector.nuisance.policies, scalar.nuisance.policies
    np.testing.assert_array_equal(ours.shifted[:, :, 0], theirs.shifted)
    flag = np.asarray(vector.data.treatment_components)[:, 1:2]
    np.testing.assert_array_equal(
        ours.shifted[:, :, 1], np.broadcast_to(flag, theirs.shifted.shape)
    )
    for field in ("ratio", "ratio_at", "moved"):
        np.testing.assert_allclose(getattr(ours, field), getattr(theirs, field), atol=1e-12)
    # Components: natural, dose up, then the "up" and "stay" branches of "random".  The
    # vector's "up" branch is the capped UP, so its cap record is dose up's.
    assert ours.capped is not None and theirs.capped is not None
    np.testing.assert_array_equal(ours.capped[:, :2], theirs.capped[:, :2])
    np.testing.assert_array_equal(ours.capped[:, 2], ours.capped[:, 1])
    assert ours.capped[:, 1].any() and not ours.capped[:, 3].any()
    support, reference_support = vector.diagnostics.support(), scalar.diagnostics.support()
    assert set(support) == set(reference_support)
    for label, row in support.items():
        if label == "random":
            assert row.capped_fraction == pytest.approx(0.25 * float(ours.capped[:, 1].mean()))
            row = replace(row, capped_fraction=reference_support[label].capped_fraction)
        if ours.joint is not None:
            # g(d, f | w) = g_C(f | w) g_D(d | f, w) at the observed value.
            cells = ours.joint.cell_probabilities[np.arange(vector.n), ours.joint.targets[:, 0]]
            observed = cells * ours.joint.densities["D"].density_at(
                np.asarray(_observed_dose(vector))
            )
            assert row.min_density == pytest.approx(float(observed.min()), rel=1e-12)
            assert reference_support[label].min_density is not None
            row = replace(row, min_density=reference_support[label].min_density)
        _same(row, reference_support[label], f"diagnostics.support[{label}]")
    _same(vector.nuisance.outcome, scalar.nuisance.outcome, "nuisance.outcome")
    # The capability tables agree operation by operation.
    for facade in ("diagnostics", "sensitivity"):
        statuses = [
            (item.operation, item.status, item.available)
            for item in getattr(vector, facade).capabilities
        ]
        assert statuses == [
            (item.operation, item.status, item.available)
            for item in getattr(scalar, facade).capabilities
        ]
    assert vector.bootstrap is not None
    assert vector.bootstrap.n_failed == 0
    for draws in vector.bootstrap.draws.values():
        assert np.all(np.isfinite(draws))


def test_h1_retargeting_cached_nuisances_reproduces_the_fit() -> None:
    result = fit(("natural", "flag gated"), **misspecified_settings())
    estimator = TMLE(policies=[joint("natural"), joint("flag gated")], **misspecified_settings())
    estimates, _ = estimator.retarget(
        result.data, result.nuisance, estimands=result.config.estimands
    )
    for name, estimate in result.estimates.items():
        assert estimates[name].psi == pytest.approx(estimate.psi, abs=1e-12)


# ------------------------------------------------------------------ registry-wide refusal


def _registered_estimators() -> list[type]:
    import cleverly.estimators as estimators

    found = []
    for name in estimators.__all__:
        candidate = getattr(estimators, name)
        if inspect.isclass(candidate) and issubclass(candidate, TMLE):
            found.append(candidate)
    return found


def test_every_estimator_and_estimand_but_the_policy_route_refuses_as_a_dose_does() -> None:
    """Every registered estimator class and every target refuses with a dose's reason.

    A vector with a continuous component has no arms, as a continuous dose has none.  Each
    request off the policy route must raise the error type that the same request raises
    on the one-column dose ``D`` with ``F`` among the covariates, and the vector's message
    must name the vector.  The one exception is an estimand that is not a policy mean or
    contrast beside ``policies=``, which the vector refuses by name.  ``rank_exposures``
    and the array function ``tmle()`` take no ``CausalData`` and are outside this sweep.
    """
    data = vector_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dose = CausalData.from_frame(
            law.mixed_frame(),
            outcome="Y",
            treatment="D",
            covariates=["W", "F"],
            treatment_kind="continuous",
        )
    estimators = _registered_estimators()
    assert {item.__name__ for item in estimators} >= {"TMLE", "CTMLE", "DRTMLE"}
    learners = {"outcome_learner": CellMeans(), "treatment_learner": CellMeans()}

    def attempt(build: Any, target: CausalData) -> BaseException:
        with pytest.raises(Exception) as caught, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            build(target).fit(target)
        return caught.value

    def policies(target: CausalData) -> list[object]:
        return [joint("dose up")] if target is data else [UP]

    builds: list[Any] = []
    for estimator in estimators:
        builds.append(lambda target, estimator=estimator: estimator(**learners, cross_fit=False))
        if estimator is not TMLE:
            builds.append(
                lambda target, estimator=estimator: estimator(
                    **learners, policies=policies(target), ratio="classifier", cross_fit=False
                )
            )
    for target_name in TARGETS:
        builds.append(
            lambda target, name=target_name: TMLE(**learners, estimands=[name], cross_fit=False)
        )
    for build in builds:
        vector_error, dose_error = attempt(build, data), attempt(build, dose)
        assert type(vector_error) is type(dose_error), (vector_error, dose_error)
        assert isinstance(vector_error, (CapabilityError, DataError))
        # The estimator's own reason, word for word, or the dose's reason naming the vector.
        assert str(vector_error) == str(dose_error) or "'F+D'" in str(vector_error)
    for target_name in TARGETS:
        if target_name in ("ey_policy", "ate_policy"):
            continue
        with pytest.raises(CapabilityError, match="A policy fit reports"):
            fit(("dose up",), estimands=[target_name])


# ------------------------------------------------------------------ subset


def test_a_reversed_subset_with_repeats_keeps_each_row_with_its_components() -> None:
    frame = law.mixed_frame()
    index = np.concatenate([np.arange(len(frame))[::-1], [0, 0, 5, 200]])
    for build in (vector_data, categorical_data):
        data = build(frame)
        part = data.subset(index)
        assert part.n == index.size
        np.testing.assert_array_equal(part.outcome, data.outcome[index])
        np.testing.assert_array_equal(part.covariates, data.covariates[index])
        np.testing.assert_array_equal(part.component_design(), data.component_design()[index])
        if data.treatment_components is not None:
            np.testing.assert_array_equal(
                part.treatment_components, data.treatment_components[index]
            )
        else:
            np.testing.assert_array_equal(part.treatment, data.treatment[index])
            assert part.treatment_levels == data.treatment_levels
        rebuilt = build(frame.iloc[index].reset_index(drop=True))
        np.testing.assert_array_equal(part.component_design(), rebuilt.component_design())


def test_a_fit_on_a_subset_equals_the_fit_on_the_same_rows() -> None:
    frame = law.mixed_frame()
    index = np.concatenate([np.arange(len(frame))[::-1], np.arange(0, len(frame), 2)])
    by_subset = fit(("natural", "flag gated"), data=vector_data(frame).subset(index))
    by_rows = fit(
        ("natural", "flag gated"), data=vector_data(frame.iloc[index].reset_index(drop=True))
    )
    for name, estimate in by_rows.estimates.items():
        assert by_subset.psi(name) == pytest.approx(estimate.psi, abs=EXACT)


# ------------------------------------------------------------------ compositions


def test_integer_weights_equal_the_expanded_sample() -> None:
    frame = law.mixed_sample(600, 3)
    weights = 1.0 + (np.arange(len(frame)) % 3 == 0)
    expanded = pd.concat([frame, frame[weights == 2.0]], ignore_index=True)
    labels = ("natural", "flag gated", "random")
    by_weight = fit(labels, data=vector_data(frame.assign(w=weights), weights="w"))
    by_copy = fit(labels, data=vector_data(expanded))
    for label in labels:
        name = f"ey_policy[{label}]"
        assert by_weight.psi(name) == pytest.approx(by_copy.psi(name), abs=1e-10)


def _recorded_groups(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    from cleverly.learners import density_ratio

    seen: list[np.ndarray] = []
    original = density_ratio.fit_learner

    def record(learner: Any, design: Any, target: Any, weight: Any, **kwargs: Any) -> Any:
        seen.append(np.asarray(kwargs["groups"]))
        return original(learner, design, target, weight, **kwargs)

    monkeypatch.setattr(density_ratio, "fit_learner", record)
    return seen


@pytest.mark.parametrize("folds", [1, 3])
def test_a_clustered_fit_keeps_whole_clusters(folds: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stacked classifier groups a cluster's rows and their copies."""
    from sklearn.linear_model import LogisticRegression

    seen = _recorded_groups(monkeypatch)
    frame = law.mixed_sample(900, 4).assign(cluster=lambda f: np.arange(len(f)) // 3)
    result = fit(
        ("natural", "flag gated"),
        data=vector_data(frame, id="cluster"),
        treatment_learner=LogisticRegression(),
        cross_fit=folds > 1,
        n_folds=max(folds, 2),
        random_state=1,
    )
    assert np.isfinite(result.psi("ate_policy[flag gated vs natural]"))
    clusters = result.data.cluster
    assert seen
    for groups in seen:
        assert set(np.unique(groups)) <= set(np.unique(clusters))
        if folds > 1:
            held = set(np.unique(clusters)) - set(np.unique(groups))
            assert held
            # A held-out cluster is held out whole: none of its rows trains.
            assert not np.isin(clusters[np.isin(clusters, list(held))], groups).any()


def test_cross_fitting_splits_units_not_stacked_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """A unit's two copies train together, and the held-out units partition the sample."""
    from sklearn.linear_model import LogisticRegression

    seen = _recorded_groups(monkeypatch)
    result = fit(
        ("natural", "flag gated"),
        data=vector_data(law.mixed_sample(600, 2)),
        treatment_learner=LogisticRegression(),
        cross_fit=True,
        n_folds=3,
        random_state=3,
    )
    n = result.data.n
    # Two plans and three folds: one classifier per plan and fold.
    assert len(seen) == 2 * 3
    for plan in range(2):
        held_out = []
        for groups in seen[3 * plan : 3 * plan + 3]:
            units, counts = np.unique(groups, return_counts=True)
            assert np.all(counts == 2)
            held_out.append(np.setdiff1d(np.arange(n), units))
        merged = np.concatenate(held_out)
        assert merged.size == n
        np.testing.assert_array_equal(np.sort(merged), np.arange(n))


# ------------------------------------------------------------------ refusals


def test_a_known_mechanism_of_a_dose_vector_is_refused() -> None:
    frame = law.mixed_frame().assign(p=0.5)
    with pytest.raises(CapabilityError) as caught, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CausalData.from_frame(
            frame, continuous_treatment=["D"], treatment_probabilities=["p", "p"], **COLUMNS
        )
    text = str(caught.value)
    assert "treatment 'F+D' is a vector with a continuous component" in text
    assert "treatment_probabilities=" in text
    assert caught.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP
    assert caught.value.refusal.roadmap == "X63"


def test_a_missing_treatment_of_a_dose_vector_is_refused_as_a_dose_is() -> None:
    frame = law.mixed_frame().assign(observed=1.0)
    with pytest.raises(DataError) as caught:
        CausalData.from_frame(
            frame, continuous_treatment=["D"], treatment_delta="observed", **COLUMNS
        )
    text = str(caught.value)
    assert "a missing treatment is supported for an arm-coded treatment only" in text
    assert "F+D is a vector with a continuous component" in text
    assert "observed=" in text


def test_a_policy_on_the_whole_vector_is_refused() -> None:
    with pytest.raises(CapabilityError) as caught:
        fit(policies=[UP])
    assert "is declared on the vector treatment 'F+D' as a whole" in str(caught.value)
    assert "Declare JointPolicy(name, components={column: policy, ...}" in str(caught.value)


def test_an_estimand_beside_the_policy_means_is_refused() -> None:
    with pytest.raises(CapabilityError) as caught:
        fit(("natural", "dose up"), estimands=["ey_policy", "ate"])
    text = str(caught.value)
    assert "treatment 'F+D' is a vector with a continuous component" in text
    assert "estimands= asks for ['ate']" in text
    assert "['ate_policy', 'ey_policy']" in text
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION


@pytest.mark.parametrize(
    ("keyword", "message"),
    [
        ({"treatment": ["F"]}, "A vector treatment names two or more columns"),
        ({"treatment": ["F", "F"]}, "repeats a column"),
        ({"treatment": "D"}, "is one column"),
    ],
)
def test_a_malformed_vector_declaration_is_a_data_error(
    keyword: dict[str, Any], message: str
) -> None:
    frame = law.mixed_frame()
    with pytest.raises(DataError, match=message):
        CausalData.from_frame(
            frame, outcome="Y", covariates=["W"], continuous_treatment=["D"], **keyword
        )


def test_w12_a_missing_tuple_equals_a_missing_precombined_column() -> None:
    """An all-categorical vector declared missing at random is one categorical treatment.

    Every seventh row records neither component.  The fit equals the fit on the column
    ``3 f + d`` with the same rows missing and the same ``treatment_delta=``.
    """
    frame = law.mixed_frame().assign(A=lambda f: 3 * f["F"] + f["D"])
    unrecorded = np.arange(len(frame)) % 7 == 0
    frame.loc[unrecorded, ["F", "D", "A"]] = np.nan
    frame = frame.assign(recorded=(~unrecorded).astype(float))
    vector_data_ = categorical_data(frame, treatment_delta="recorded")
    assert vector_data_.treatment_kind == "discrete"
    assert np.isnan(vector_data_.treatment[unrecorded]).all()
    vector = _categorical_default_fit(vector_data_)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        combined_data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates=["W"], treatment_delta="recorded"
        )
    combined = _categorical_default_fit(combined_data)
    assert len(vector.estimates) == len(combined.estimates) > 0
    for (left, first), (right, second) in zip(
        vector.estimates.items(), combined.estimates.items(), strict=True
    ):
        assert left.split("[")[0] == right.split("[")[0]
        assert first.psi == pytest.approx(second.psi, abs=EXACT)
        np.testing.assert_allclose(first.influence_curve, second.influence_curve, atol=EXACT)


def test_a_recorded_row_with_a_missing_component_is_a_data_error() -> None:
    frame = law.mixed_frame().assign(recorded=1.0)
    frame.loc[0, "D"] = np.nan
    with pytest.raises(
        DataError, match=r"'D' has 1 missing value\(s\) on rows flagged as recorded"
    ):
        categorical_data(frame, treatment_delta="recorded")


# ------------------------------------------------------------------ fingerprint (review MEDIUM-1)


def test_the_data_fingerprint_reads_every_vector_component() -> None:
    """Two vector datasets that differ in one component fingerprint differently.

    On (a2) the treatment slot holds ``NaN`` alone, so a digest of it could not tell two
    samples apart; the ``SplitPlan`` source binding and the provenance read this digest.
    """
    from cleverly.provenance import data_fingerprint, fingerprint_array

    frame = law.mixed_sample(200, 4)
    dose = frame.copy()
    dose.loc[dose.index[0], "D"] = 7.0
    flag = frame.copy()
    flag.loc[flag.index[0], "F"] = 1.0 - flag.loc[flag.index[0], "F"]
    base = vector_data(frame)
    digests = {
        "base": data_fingerprint(base),
        "dose": data_fingerprint(vector_data(dose)),
        "flag": data_fingerprint(vector_data(flag)),
        "all categorical": data_fingerprint(categorical_data(frame)),
    }
    assert len(set(digests.values())) == len(digests), digests
    # A copy that takes the dose sample's components is that sample.
    moved = base.with_treatment(np.asarray(vector_data(dose).treatment_components))
    assert data_fingerprint(moved) == digests["dose"]
    renamed = vector_data(frame.rename(columns={"F": "E"}), treatment=["E", "D"])
    assert data_fingerprint(renamed) != digests["base"]
    scalar = CausalData.from_frame(frame, outcome="Y", treatment="F", covariates=["W", "D"])
    assert data_fingerprint(scalar) == fingerprint_array(
        scalar.outcome, scalar.treatment, scalar.covariates
    )


# ------------------------------------------------------------------ to_frame (review LOW-1)


def test_to_frame_keeps_a_missing_tuple_missing() -> None:
    """(a1) with ``treatment_delta=``: a missing row's components are ``NaN``.

    The frame used to index the level table by ``NaN`` cast to ``int64`` and raised
    ``IndexError``.
    """
    frame = law.mixed_frame()
    frame["R"] = (np.arange(len(frame)) % 7 != 0).astype(float)
    frame.loc[frame["R"] == 0.0, ["F", "D"]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = CausalData.from_frame(frame, treatment_delta="R", **COLUMNS)
    assert data.treatment_kind == "discrete" and data.has_missing_treatment
    out = data.to_frame()
    missing = frame["R"].to_numpy() == 0.0
    for name in ("F", "D"):
        column = pd.to_numeric(pd.Series(out[name]), errors="coerce").to_numpy(dtype=float)
        assert np.all(np.isnan(column[missing])), name
        np.testing.assert_array_equal(column[~missing], frame[name].to_numpy()[~missing])
