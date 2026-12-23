"""A treatment level's spelling moves no number.

Each fit below holds the rows, clusters, weights and the meaning of the reference fixed and
changes only how the arms are written. The arms sit unevenly in clusters of unequal size, so the
treated, the control and the row masses give three different clustered standard errors, and a mask
read from the wrong coding shows.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sklearn.linear_model

import cleverly as cl
import cleverly.estimators._point_summary as point_summary
import cleverly.estimators.base as base_module
from cleverly.data import CausalData
from cleverly.estimators import CTMLE, DRTMLE, TMLE, AdaptiveIPTW
from cleverly.exceptions import CapabilityError, DataError
from cleverly.inference.cluster import influence_variance
from cleverly.interventions import Static
from cleverly.validation.refute import (
    _contrast_codes,
    _level_arm_code,
    _reference_code,
    _resolve_arm_code,
)

#: The package binds the function ``tmle`` over its module, so ``import ... as`` finds that.
tmle_module = import_module("cleverly.estimators.tmle")

pytestmark = pytest.mark.filterwarnings("ignore")

#: Two arms, the lower first. ``(0, 1)`` is the coding every other one must reproduce.
TWO: tuple[tuple[Any, Any], ...] = (
    (10, 20),
    (1, 2),
    (-1, 0),
    (0.5, 1.0),
    (False, True),
    ("0", "1"),
    ("no", "yes"),
    (pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")),
    ((0, 0), (1, 1)),
)
THREE: tuple[tuple[Any, ...], ...] = (
    (10, 20, 30),
    (-1, 0, 1),
    (0, 0.5, 1),
    ("a", "b", "c"),
)
ESTIMANDS = (cl.ATE, cl.ATT, cl.ATC)
DESIGNS: dict[str, dict[str, str]] = {
    "rows": {},
    "clustered": {"cluster": "h"},
    "weighted": {"cluster": "h", "weights": "w"},
}


def _design(arms: int = 2, *, balanced: bool = False) -> SimpleNamespace:
    """Arm codes, outcome, covariate, weights and clusters of one fixed sample."""
    rng = np.random.default_rng(669)
    if balanced:
        clusters, size = 60, 20
        h = np.repeat(np.arange(clusters), size)
        a = np.tile(np.r_[np.ones(8, dtype=int), np.zeros(12, dtype=int)], clusters)
    else:
        sizes = np.where(np.arange(60) % 3 == 0, 45, 12)
        h = np.repeat(np.arange(60), sizes)
        # The upper arm is concentrated in a tenth of the clusters.
        upper = np.where(h < 6, 0.85, 0.1)
        a = (rng.random(h.size) < upper).astype(int)
        if arms == 3:
            a = np.where(a == 1, 2, (rng.random(h.size) < 0.45).astype(int))
    x = rng.normal(size=h.size)
    y = rng.binomial(1, 1 / (1 + np.exp(-0.9 * x - 0.5 * a)))
    return SimpleNamespace(a=a, x=x, y=y, h=h, w=1 + np.abs(x))


def _frame(design: SimpleNamespace, levels: tuple[Any, ...]) -> tuple[pd.DataFrame, Any]:
    """The sample with its arms spelled as ``levels``, and the treatment declaration."""
    frame = pd.DataFrame({"x": design.x, "y": design.y, "h": design.h, "w": design.w})
    if isinstance(levels[0], tuple):
        frame["a1"] = [levels[code][0] for code in design.a]
        frame["a2"] = [levels[code][1] for code in design.a]
        return frame, ("a1", "a2")
    frame["a"] = [levels[code] for code in design.a]
    return frame, "a"


def _learners(**options: Any) -> dict[str, Any]:
    return {
        "outcome_learner": sklearn.linear_model.LogisticRegression(),
        "treatment_learner": sklearn.linear_model.LogisticRegression(),
        "cross_fit": False,
        "random_state": 0,
        **options,
    }


def _fit(
    design: SimpleNamespace,
    levels: tuple[Any, ...],
    estimand: Any,
    reference: int,
    declared: Mapping[str, str],
) -> Any:
    frame, treatment = _frame(design, levels)
    study = cl.CausalStudy(
        frame,
        design=cl.PointTreatment(
            outcome="y", treatment=treatment, adjustment=("x",), **dict(declared)
        ),
    )
    return study.identify(estimand(reference=levels[reference])).estimate(**_learners())


def _direct(design: SimpleNamespace, levels: tuple[Any, ...], **options: Any) -> Any:
    frame, treatment = _frame(design, levels)
    options = _learners(**options)
    return (
        TMLE(**options)
        .fit(frame, outcome="y", treatment=treatment, covariates=["x"], id="h")
        .single()
    )


def _numbers(result: Any) -> list[tuple[Any, ...]]:
    """Every reported number and label of ``result``, in report order, without the names."""
    return [
        (
            estimate.psi,
            estimate.std_error,
            *estimate.ci,
            estimate.reference_df,
            estimate.effective_clusters,
            estimate.inference,
            estimate.support.label,
        )
        for estimate in result.estimates.values()
    ]


def _assert_same(result: Any, coded: Any) -> None:
    got, want = _numbers(result), _numbers(coded)
    assert len(got) == len(want) > 0
    for left, right in zip(got, want, strict=True):
        assert left[-2:] == right[-2:]
        for one, other in zip(left[:-2], right[:-2], strict=True):
            assert one == (None if other is None else pytest.approx(other, rel=1e-9))


# ------------------------------------------------------------------ invariance


@pytest.mark.parametrize("declared", DESIGNS.values(), ids=DESIGNS)
@pytest.mark.parametrize("estimand", ESTIMANDS, ids=lambda item: item.__name__)
def test_two_arm_fits_do_not_read_the_spelling(estimand: Any, declared: dict[str, str]) -> None:
    design = _design()
    for reference in (0, 1):
        coded = _fit(design, (0, 1), estimand, reference, declared)
        for levels in TWO:
            _assert_same(_fit(design, levels, estimand, reference, declared), coded)


@pytest.mark.parametrize("estimand", ESTIMANDS, ids=lambda item: item.__name__)
def test_balanced_clusters_do_not_read_the_spelling(estimand: Any) -> None:
    design = _design(balanced=True)
    coded = _fit(design, (0, 1), estimand, 0, DESIGNS["clustered"])
    for levels in ((10, 20), (-1, 0), ("no", "yes")):
        _assert_same(_fit(design, levels, estimand, 0, DESIGNS["clustered"]), coded)


@pytest.mark.parametrize("estimand", ESTIMANDS, ids=lambda item: item.__name__)
def test_three_arm_fits_do_not_read_the_spelling(estimand: Any) -> None:
    design = _design(arms=3)
    for reference in (0, 1, 2):
        coded = _fit(design, (0, 1, 2), estimand, reference, DESIGNS["clustered"])
        assert len(coded.estimates) == 2
        for levels in THREE:
            _assert_same(_fit(design, levels, estimand, reference, DESIGNS["clustered"]), coded)


def test_stacked_reports_do_not_read_the_spelling() -> None:
    design = _design()
    options = {"cross_fit": True, "n_folds": 3, "estimands": ("ate", "att", "atc")}
    for reference in (0, 1):
        coded = _direct(design, (0, 1), reference=(0, 1)[reference], **options)
        for levels in ((10, 20), (-1, 0), ("no", "yes")):
            _assert_same(_direct(design, levels, reference=levels[reference], **options), coded)


def test_fold_evaluated_reports_do_not_read_the_spelling() -> None:
    # The fold-evaluated ATT refuses clusters of unequal treated mass, so this design is
    # balanced. The masks then agree, and the wrong reference arm is what it can show.
    design = _design(balanced=True)
    options = {
        "cross_fit": True,
        "n_folds": 3,
        "cv_evaluation": True,
        "estimands": ("ate", "att", "atc"),
    }
    coded = _direct(design, (0, 1), reference=1, **options)
    for levels in ((-1, 0), ("no", "yes")):
        _assert_same(_direct(design, levels, reference=levels[1], **options), coded)


def test_a_named_regime_reference_fits_with_clusters() -> None:
    design = _design()
    for levels in ((0, 1), ("no", "yes")):
        regimes = [Static(levels[0], name="never"), Static(levels[1], name="always")]
        default = _direct(design, levels, interventions=regimes)
        _assert_same(_direct(design, levels, interventions=regimes, reference="never"), default)
        other = _direct(design, levels, interventions=regimes, reference="always")
        contrast = other.estimates["ate_regime[never vs always]"]
        mirrored = default.estimates["ate_regime[always vs never]"]
        assert contrast.psi == pytest.approx(-mirrored.psi)
        assert contrast.std_error == pytest.approx(mirrored.std_error)


# ------------------------------------------------------------------ the masks


@pytest.mark.parametrize("levels", [(0, 1), *TWO], ids=str)
def test_the_centring_masses_are_the_arms_own_weights(levels: tuple[Any, Any]) -> None:
    design = _design()
    for reference in (0, 1):
        inside = design.a == reference
        curves = {}
        for estimand, own in ((cl.ATT, ~inside), (cl.ATC, inside)):
            result = _fit(design, levels, estimand, reference, DESIGNS["weighted"])
            (estimate,) = result.estimates.values()
            weights = np.asarray(result.data.weights, dtype=float)
            assert 0 < own.sum() < own.size
            np.testing.assert_allclose(estimate.centring, weights * own)
            curves[estimand] = (estimate, weights, own)
        # The witness: a mask of every row, or of none, gives another standard error here.
        for estimate, weights, own in curves.values():
            curve, cluster = np.asarray(estimate.influence_curve), design.h
            right = influence_variance(curve, cluster, centring=weights * own)
            for wrong in (weights, np.zeros_like(weights), weights * ~own):
                other = influence_variance(curve, cluster, centring=wrong)
                assert abs(other / right - 1.0) > 1e-4


# ------------------------------------------------------------------ mutation controls


def _codes_by_label_or_code(self: CausalData, label: Any) -> float:
    for code, declared in zip(self.arm_codes, self.treatment_levels, strict=True):
        if declared == label or code == label:
            return code
    raise DataError("no such level")


def _agrees(levels: tuple[Any, Any], estimand: Any, reference: int) -> bool:
    design = _design()
    coded = _fit(design, (0, 1), estimand, reference, DESIGNS["clustered"])
    try:
        _assert_same(_fit(design, levels, estimand, reference, DESIGNS["clustered"]), coded)
    except AssertionError:
        return False
    return True


def test_a_label_or_code_match_picks_the_wrong_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _agrees((-1, 0), cl.ATE, 1)
    monkeypatch.setattr(CausalData, "arm_code", _codes_by_label_or_code)
    assert not _agrees((-1, 0), cl.ATE, 1)


def test_a_mask_read_from_the_label_moves_the_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    shipped = tmle_module._conditional_centring
    for estimand in (cl.ATT, cl.ATC):
        assert _agrees((10, 20), estimand, 0)
    monkeypatch.setattr(
        tmle_module,
        "_conditional_centring",
        lambda data, estimates, reference: shipped(
            data, estimates, float(data.arm_label(reference))
        ),
    )
    for estimand in (cl.ATT, cl.ATC):
        assert not _agrees((10, 20), estimand, 0)


def test_a_vector_without_its_centring_mass_moves_the_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shipped = tmle_module._conditional_centring
    monkeypatch.setattr(
        tmle_module,
        "_conditional_centring",
        lambda data, estimates, reference: (
            {} if data.is_vector_treatment else shipped(data, estimates, reference)
        ),
    )
    assert not _agrees(((0, 0), (1, 1)), cl.ATT, 0)


def test_a_vector_without_its_arms_moves_the_effective_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shipped = base_module.treatment_arms

    def without_vectors(data: CausalData) -> Any:
        return () if data.is_vector_treatment else shipped(data)

    monkeypatch.setattr(base_module, "treatment_arms", without_vectors)
    monkeypatch.setattr(tmle_module, "treatment_arms", without_vectors)
    assert not _agrees(((0, 0), (1, 1)), cl.ATE, 0)


# ------------------------------------------------------------------ the reference arm


@pytest.mark.parametrize(
    "estimand",
    [cl.ATE, cl.ATT, cl.RiskRatio, cl.PopulationAttributableRisk],
    ids=lambda item: item.__name__,
)
def test_a_zero_that_is_the_upper_level_is_the_reference_asked_for(estimand: Any) -> None:
    design = _design()
    coded = _fit(design, (0, 1), estimand, 1, {})
    result = _fit(design, (-1, 0), estimand, 1, {})
    _assert_same(result, coded)
    (key,) = result.parameter_keys.values()
    if estimand is cl.PopulationAttributableRisk:
        assert key.value == 0
    else:
        assert (key.value, key.reference) == (-1, 0)


@pytest.mark.parametrize("engine", [TMLE, CTMLE, DRTMLE, AdaptiveIPTW])
def test_every_engine_resolves_the_label(engine: Any) -> None:
    for levels in ((-1, 0, 1), (0, 0.5, 1), (10, 20, 30)):
        frame, _ = _frame(_design(arms=3), levels)
        data = CausalData.from_frame(frame, outcome="y", treatment="a", covariates=["x"])
        for code, level in enumerate(levels):
            estimator = engine(**_learners(reference=level, estimands=("ate",)))
            assert estimator._reference_arm(data) == float(code)


@pytest.mark.parametrize("levels", [(10, 20), ("no", "yes")], ids=str)
def test_an_arm_code_is_not_a_reference(levels: tuple[Any, Any]) -> None:
    with pytest.raises(DataError, match=r"reference=1 is not a level of a; its levels are"):
        _direct(_design(), levels, reference=1)


@pytest.mark.parametrize("levels", [(0, 1), *TWO, *THREE], ids=str)
def test_arm_code_inverts_arm_label(levels: tuple[Any, ...]) -> None:
    frame, treatment = _frame(_design(arms=len(levels)), levels)
    data = CausalData.from_frame(frame, outcome="y", treatment=treatment, covariates=["x"])
    for code, level in enumerate(levels):
        assert data.arm_code(level) == float(code)
        assert data.arm_code(data.arm_label(code)) == float(code)
        assert _resolve_arm_code(data, level, "the value", "a test") == float(code)
    with pytest.raises(DataError, match="is not a level of"):
        data.arm_code("absent")
    with pytest.raises(CapabilityError, match="is not an arm of"):
        _resolve_arm_code(data, "absent", "the value", "a test")


def test_a_key_without_a_value_names_its_arm_by_code() -> None:
    result = _fit(_design(), (1, 2), cl.ATE, 1, {})
    for estimand, code in (("ey0", 0.0), ("ey1", 1.0)):
        key = SimpleNamespace(estimand=estimand, value=None, reference=None)
        assert _level_arm_code(result.data, key, "a test") == code
    # The fit's reference is the upper arm, which a fallback to the first arm would miss.
    assert _reference_code(result, None, "the value", "a test") == 1.0
    assert _reference_code(result, 1, "the value", "a test") == 0.0
    for value, reference in ((None, None), (1, 2), (1, None)):
        contrast = SimpleNamespace(estimand="ate", value=value, reference=reference)
        assert _contrast_codes(result, contrast, "a test") == (0.0, 1.0)


# ------------------------------------------------------------------ the printed question


def _question(levels: tuple[Any, Any], reference: int) -> tuple[str, Any, Any]:
    result = _fit(_design(), levels, cl.ATE, reference, {})
    (key,) = result.parameter_keys.values()
    return point_summary._fill("{v} vs {r}", result, key), result, key


@pytest.mark.parametrize("levels", [(0, 1), (1, 2), (-1, 0), ("no", "yes")], ids=str)
def test_the_summary_names_the_arms_of_the_key(levels: tuple[Any, Any]) -> None:
    for reference in (0, 1):
        text, result, key = _question(levels, reference)
        assert text == f"{key.value} vs {key.reference}"
        assert key.value != key.reference
        # The question fills the left column of the printed header.
        left = " ".join(" ".join(line[:40] for line in str(result.summary()).splitlines()).split())
        assert f"({key.value} compared with {key.reference})" in left
        # The control: reading the key's labels as codes names another contrast.
        if levels in ((1, 2), (-1, 0)):
            as_codes = [
                point_summary._arm_text(result, part) for part in (key.value, key.reference)
            ]
            assert as_codes != [str(key.value), str(key.reference)]


def test_the_summary_names_the_arms_of_three_levels() -> None:
    levels = (-1, 0, 1)
    for reference, level in enumerate(levels):
        result = _fit(_design(arms=3), levels, cl.ATE, reference, {})
        for name, key in result.parameter_keys.items():
            assert key.reference == level
            meaning = point_summary._meaning(result, name)
            _, _, named = meaning.partition("had a = ")
            assert named.startswith(f"{key.value}, ")
            assert named.endswith(f"had a = {key.reference}")


def test_a_fit_without_keys_names_its_arms_by_code() -> None:
    for levels in ((1, 2), ("no", "yes")):
        result = _direct(_design(), levels, estimands=("ey0", "ey1", "ate"), reference=levels[1])
        assert not result.parameter_keys
        lower, upper = (str(result.data.arm_label(code)) for code in (0.0, 1.0))
        assert point_summary._fill("{v}", result, None, "ey0") == lower
        assert point_summary._fill("{v}", result, None, "ey1") == upper
        assert point_summary._fill("{v} vs {r}", result, None, "ate") == f"{lower} vs {upper}"
