"""Each clustered variance reads its own estimate's centring mass and its own clusters.

A curve is ``phi_i - c_i psi``. Its delete-one-cluster variance divides each re-centred cluster
sum by one minus the cluster's share of ``sum c_i``, and counts the clusters the estimate reads.
The mass ``c_i`` differs by estimate: the stratum's rows for a stratum estimate, the contrast's own
arm for an ATT, the declared propensity under ``conditional_form="known_score"``. The laws below
have clusters of unequal size whose arm shares differ, so each wrong mass gives another number.
"""

from __future__ import annotations

import ast
import pickle
from collections.abc import Callable
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import CausalStudy, ConditionalContrast, PointTreatment
from cleverly.bases import Linear, Modifiers
from cleverly.estimators import DRTMLE, TMLE, AdaptiveIPTW
from cleverly.inference import Transform, simultaneous_bands
from cleverly.inference.cluster import (
    FoldPartition,
    band_scores,
    cluster_sums,
    cluster_terms,
    cross_validated_variance,
    fold_cluster_terms,
    fold_evaluated_variance,
    influence_covariance,
    influence_variance,
    terms_variance,
)
from cleverly.inference.influence import (
    ClusterReference,
    kish_count,
    make_estimate,
    ratio_estimates,
)
from cleverly.inference.multiplier import multiplier_critical_value
from cleverly.inference.results import (
    _rule_covariance,
    estimate_covariance,
    smooth_contrast,
    transform_estimate,
)
from cleverly.interventions import LearnedRule
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean
from cleverly.plotting._diagnostics import _variance_gap
from cleverly.sensitivity import marginal_sensitivity_bounds, omitted_variable_bounds
from cleverly.sensitivity._tilt_targeting import targeted_tilt_estimates
from tests.conftest import uncorrected_variance

marginal_module = import_module("cleverly.sensitivity.marginal")
missingness_module = import_module("cleverly.sensitivity.missingness")
structural_module = import_module("cleverly.longitudinal.structural")
tmle_module = import_module("cleverly.estimators.tmle")

pytestmark = pytest.mark.filterwarnings("ignore")

J = 60


def _expit(value: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-value))


def _frame() -> pd.DataFrame:
    """Sixty unequal clusters, two and three arms, and a stratum of each kind.

    ``Sc`` is constant in each cluster and ``Sr`` varies inside it.
    """
    rng = np.random.default_rng(3)
    cl = np.repeat(np.arange(J), rng.integers(4, 26, J))
    n = cl.size
    b = rng.normal(size=J)
    w = rng.normal(size=n) + 0.5 * rng.normal(size=J)[cl]
    p = np.clip(_expit(0.6 * w + 0.8 * b[cl]), 0.1, 0.9)
    a = (rng.random(n) < p).astype(int)
    a3 = a + (rng.random(n) < 0.4)
    y = (rng.random(n) < _expit(-0.4 + 0.4 * a3 + 0.5 * w + 0.7 * b[cl])).astype(int)
    return pd.DataFrame(
        {
            "Y": y,
            "A": a,
            "A3": a3,
            "W": w,
            "Sc": (np.arange(J) % 2)[cl],
            "Sr": (rng.random(n) < 0.45).astype(int),
            "cl": cl,
            "wt": rng.uniform(0.3, 2.0, n),
            "p1": p,
            "p0": 1.0 - p,
        }
    )


FRAME = _frame()
N = len(FRAME)
CODES = FRAME["cl"].to_numpy()
WEIGHTS = FRAME["wt"].to_numpy()
ARMS_OF = {2: "A", 3: "A3"}
STEMS = ("ate", "att", "atc", "ey1", "ey0", "rr")
STEMS3 = ("ate", "att", "atc", "ey")


def _fit(
    *,
    arms: int = 2,
    stratum: str | None = None,
    weighted: bool = False,
    known: bool = False,
    estimator: Any = TMLE,
    frame: pd.DataFrame = FRAME,
    estimands: tuple[str, ...] | None = None,
    **options: Any,
) -> Any:
    settings: dict[str, Any] = {
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": 0,
        "estimands": estimands or (STEMS if arms == 2 else STEMS3),
        **options,
    }
    declared: dict[str, Any] = {}
    if stratum is not None:
        declared["strata"] = [stratum]
    if weighted:
        declared["weights"] = "wt"
    if known:
        declared["treatment_probabilities"] = {0: "p0", 1: "p1"}
        if weighted:
            declared["mechanism_law"] = "target"
    covariates = ["W"] if stratum is None else ["W", stratum]
    return (
        estimator(**settings)
        .fit(
            frame,
            outcome="Y",
            treatment=ARMS_OF[arms],
            covariates=covariates,
            id="cl",
            **declared,
        )
        .single()
    )


_CACHE: dict[Any, Any] = {}


def _cached(**options: Any) -> Any:
    key = tuple(sorted(options.items(), key=lambda item: item[0]))
    if key not in _CACHE:
        _CACHE[key] = _fit(**options)
    return _CACHE[key]


def _user_mass(name: str, *, arms: int, stratum: str | None, weighted: bool, known: bool) -> Any:
    """The mass ``c`` of the estimate called ``name``, from the user's columns alone."""
    treatment = FRAME[ARMS_OF[arms]].to_numpy()
    mass = WEIGHTS.copy() if weighted else np.ones(N)
    stem, *brackets = name.replace("]", "").split("[")
    if stem in ("att", "atc"):
        pair = ("1", "0") if arms == 2 else tuple(brackets[0].split(" vs "))
        arm = int(float(pair[0] if stem == "att" else pair[1]))
        mass = mass * (FRAME[f"p{arm}"].to_numpy() if known else treatment == arm)
    if stratum is not None and f"{stratum}=" in name:
        level = int(float(name.split(f"{stratum}=")[1].rstrip("]")))
        mass = mass * (FRAME[stratum].to_numpy() == level)
    return mass


def _shares(mass: Any) -> Any:
    held = np.ones(N) if mass is None else np.asarray(mass, dtype=float)
    return held / held.sum()


FITS: tuple[dict[str, Any], ...] = tuple(
    {"arms": arms, "stratum": stratum, "weighted": weighted}
    for arms in (2, 3)
    for stratum in (None, "Sr", "Sc")
    for weighted in (False, True)
)
KNOWN_FITS: tuple[dict[str, Any], ...] = tuple(
    {
        "stratum": stratum,
        "weighted": False,
        "known": True,
        "conditional_form": "known_score",
        "estimands": ("att", "atc"),
    }
    for stratum in (None, "Sr", "Sc")
)


def _id(options: dict[str, Any]) -> str:
    return "-".join(str(value) for value in options.values() if not isinstance(value, tuple))


def _law(options: dict[str, Any]) -> dict[str, Any]:
    return {
        "arms": options.get("arms", 2),
        "stratum": options.get("stratum"),
        "weighted": options.get("weighted", False),
        "known": "conditional_form" in options,
    }


def _brute(curve: Any, mass: Any, cluster: Any) -> float:
    """The delete-one-cluster jackknife of ``sum phi / sum c`` over the clusters it reads.

    ``phi = D (sum c / n) + c psi`` recovers the numerator of a curve ``D`` at any ``psi``, and
    the jackknife does not read ``psi``: it moves every delete-one ratio by the same amount.
    """
    curve, mass = np.asarray(curve, dtype=float), np.asarray(mass, dtype=float)
    n = curve.size
    phi = curve * mass.sum() / n + mass * 0.7
    read = [g for g in np.unique(cluster) if mass[cluster == g].any() or curve[cluster == g].any()]
    whole = phi.sum() / mass.sum()
    deleted = [phi[cluster != g].sum() / mass[cluster != g].sum() - whole for g in read]
    return float((len(read) - 1) / len(read) * np.sum(np.square(deleted)))


# --------------------------------------------------------------- 1 to 3: the mass and its variance


class TestTheMassOfEachEstimate:
    @pytest.mark.parametrize("options", (*FITS, *KNOWN_FITS), ids=_id)
    def test_it_is_the_curves_own_and_gives_the_jackknife(self, options: dict[str, Any]) -> None:
        result = _cached(**options)
        moved = 0
        for name, estimate in result.estimates.items():
            assert estimate.supplies_inference
            mass = _user_mass(name, **_law(options))
            np.testing.assert_allclose(_shares(estimate.centring), _shares(mass), atol=1e-15)
            variance = uncorrected_variance(estimate)
            curve = estimate.influence_curve
            assert variance == pytest.approx(_brute(curve, mass, CODES), rel=1e-9)
            inside = mass > 0
            if "=" in name and not name.startswith(("att", "atc")):
                # Subset invariance: the same curve on the stratum's rows alone.
                part = influence_variance(
                    curve[inside], CODES[inside], centring=mass[inside]
                ) * float((inside.sum() / N) ** 2)
                assert variance == pytest.approx(part, rel=1e-9)
            for wrong in self._wrong_masses(name, mass, options):
                moved += abs(influence_variance(curve, CODES, wrong) / variance - 1) > 1e-5
        assert moved or options in (FITS[0], FITS[1])

    @staticmethod
    def _wrong_masses(name: str, mass: Any, options: dict[str, Any]) -> list[Any]:
        """The masses read before: the whole fit's, every treated row's, the arm indicator."""
        law = _law(options)
        weights = WEIGHTS if law["weighted"] else np.ones(N)
        out = []
        if "=" in name:
            out.append(weights)
        if name.startswith("att") and law["arms"] == 3:
            out.append(weights * (FRAME["A3"].to_numpy() != 0))
        if name.startswith(("att", "atc")) and law["known"]:
            out.append(_user_mass(name, **{**law, "known": False}))
        return out

    @pytest.mark.parametrize(
        ("options", "name", "wrong"),
        [
            (FITS[4], "ate[Sc=0]", "whole"),
            (FITS[4], "att[Sc=1]", "whole"),
            (FITS[2], "atc[Sr=0]", "whole"),
            (FITS[6], "att[1.0 vs 0.0]", "treated"),
            (KNOWN_FITS[0], "att", "indicator"),
            (KNOWN_FITS[0], "atc", "indicator"),
        ],
        ids=str,
    )
    def test_each_wrong_mass_fails_the_jackknife(
        self, options: dict[str, Any], name: str, wrong: str
    ) -> None:
        law = _law(options)
        estimate = _cached(**options).estimates[name]
        mass = _user_mass(name, **law)
        other = {
            "whole": np.ones(N),
            "treated": (FRAME["A3"].to_numpy() != 0).astype(float),
            "indicator": _user_mass(name, **{**law, "known": False}),
        }[wrong]
        right = _brute(estimate.influence_curve, mass, CODES)
        assert influence_variance(estimate.influence_curve, CODES, other) != pytest.approx(
            right, rel=1e-5
        )

    def test_counting_every_cluster_fails_the_jackknife(self) -> None:
        estimate = _cached(**FITS[4]).estimates["ate[Sc=0]"]
        mass = (FRAME["Sc"].to_numpy() == 0).astype(float)
        terms = cluster_terms(estimate.influence_curve, CODES, mass)
        read = J // 2
        # The factor of all J clusters on the same terms is long by (1 - 1/J) / (1 - 2/J).
        whole = np.sum(terms.variance**2) / N**2 * ((J - 1) / J) / ((read - 1) / read)
        right = _brute(estimate.influence_curve, mass, CODES)
        assert np.sum(terms.variance**2) / N**2 == pytest.approx(right, rel=1e-9)
        assert whole > 1.01 * right

    def test_the_marginal_estimates_of_a_stratified_fit_do_not_move(self) -> None:
        for stratum in ("Sr", "Sc"):
            result = _cached(arms=2, stratum=stratum, weighted=False)
            for name in ("ate", "ey1", "ey0", "rr"):
                estimate = result.estimates[name]
                assert estimate.centring is None
                assert uncorrected_variance(estimate) == influence_variance(
                    estimate.influence_curve, CODES
                )

    def test_estimates_share_one_read_only_array(self) -> None:
        estimates = _cached(**FITS[5]).estimates
        first = estimates["ate[Sc=0]"].centring
        assert estimates["ey1[Sc=0]"].centring is first
        assert estimates["att[Sc=0]"].centring is not first
        assert not first.flags.writeable

    @pytest.mark.parametrize("stratum", ["Sr", "Sc"])
    def test_a_component_reads_its_parents_mass(self, stratum: str) -> None:
        estimate = _cached(arms=2, stratum=stratum, weighted=True).estimates[f"ate[{stratum}=1]"]
        assert estimate.components is not None
        for part in estimate.components:
            assert part.centring is estimate.centring
            assert part.variance == influence_variance(
                part.influence_curve, CODES, estimate.centring
            )
            # The part's own name is in no stratum, so a lookup by it reads the whole fit.
            reference = ClusterReference(
                CODES,
                weights=WEIGHTS,
                strata=FRAME[stratum].to_numpy(),
                stratum_of={estimate.name: 1},
            )
            assert reference.variance(part.name, part.influence_curve) != pytest.approx(
                part.variance, rel=1e-5
            )

    @pytest.mark.parametrize(
        ("estimator", "options"),
        [
            (
                DRTMLE,
                {
                    "reduced_outcome_learner": LinearRegression(),
                    "reduced_mechanism_residual_learner": LinearRegression(),
                },
            ),
            (AdaptiveIPTW, {"known": True}),
        ],
        ids=["drtmle", "iptw"],
    )
    def test_the_other_point_estimators_read_the_stratum(
        self, estimator: Any, options: dict[str, Any]
    ) -> None:
        result = _fit(estimator=estimator, stratum="Sc", estimands=("ate", "ey1", "ey0"), **options)
        for level in (0, 1):
            estimate = result.estimates[f"ate[Sc={level}]"]
            mass = (FRAME["Sc"].to_numpy() == level).astype(float)
            np.testing.assert_array_equal(estimate.centring, mass)
            assert uncorrected_variance(estimate) == pytest.approx(
                _brute(estimate.influence_curve, mass, CODES), rel=1e-9
            )


# ------------------------------------------------------------------- 4: the clusters that count


class TestTheClustersAnEstimateReads:
    def test_a_cluster_of_weight_zero_changes_no_standard_error(self) -> None:
        extra = FRAME.head(40).assign(cl=np.repeat([J, J + 1], 20), wt=0.0)
        padded = pd.concat([FRAME, extra], ignore_index=True)
        curve = _cached(**FITS[1]).estimates["ate"].influence_curve
        n = len(padded)
        longer = np.r_[curve, np.zeros(40)]
        codes = padded["cl"].to_numpy()
        weights = padded["wt"].to_numpy()
        scale = (N / n) ** 2
        got = influence_variance(longer, codes, weights)
        assert got == pytest.approx(influence_variance(curve, CODES, WEIGHTS) * scale, rel=1e-12)
        matrix = influence_covariance(np.column_stack([longer, 2 * longer]), codes, weights)
        np.testing.assert_allclose(matrix, got * np.array([[1, 2], [2, 4]]), rtol=1e-12)
        scores = band_scores(longer[:, None], codes, weights)[:, 0]
        np.testing.assert_allclose(scores[:J], band_scores(curve[:, None], CODES, WEIGHTS)[:, 0])
        assert not scores[J:].any()

    def test_a_control_only_cluster_of_an_att_still_counts(self) -> None:
        rng = np.random.default_rng(8)
        cluster = np.repeat(np.arange(8), [3, 5, 2, 6, 4, 3, 5, 4])
        treated = (rng.random(cluster.size) < 0.5) & (cluster != 2)
        curve = rng.normal(size=cluster.size)
        got = influence_variance(curve, cluster, treated.astype(float))
        assert got == pytest.approx(_brute(curve, treated, cluster), rel=1e-12)
        dropped = np.where(cluster == 2, 0.0, curve)
        assert cluster_terms(dropped, cluster, treated * 1.0).variance[2] == 0.0
        assert cluster_terms(curve, cluster, treated * 1.0).variance[2] != 0.0

    def test_fewer_than_two_read_clusters_give_no_variance(self) -> None:
        cluster = np.repeat(np.arange(4), 3)
        mass = (cluster == 1).astype(float)
        curve = mass * np.arange(12.0)
        assert np.isnan(influence_variance(curve, cluster, mass))
        assert np.isnan(influence_covariance(curve[:, None], cluster, mass)[0, 0])


# ----------------------------------------------------------------------- 6 and 13: contrasts


def _quadratic(
    result: Any, names: list[str], gradient: Any, *, masses: Any = None, shipped: bool = True
) -> float:
    """``g' Cov g`` with each input's curve at its own mass, on the inputs' inference scales."""
    estimates = [result.estimates[name] for name in names]
    curves = np.column_stack([item.influence_curve for item in estimates])
    if masses is None:
        masses = np.column_stack(
            [np.ones(N) if item.centring is None else item.centring for item in estimates]
        )
    g = np.asarray(gradient, dtype=float)
    return float(g @ influence_covariance(curves, CODES, masses) @ g)


MINUS = np.array([1.0, -1.0])


def _difference(point: Any) -> float:
    return float(point[0] - point[1])


class TestADerivedEstimateIsTheQuadraticForm:
    CASES = (
        (FITS[0], ("att", "ate")),
        (FITS[4], ("ate[Sc=1]", "ate[Sc=0]")),
        (FITS[2], ("ate[Sr=1]", "ate[Sr=0]")),
        (FITS[5], ("att[Sc=1]", "ate[Sc=0]")),
        (FITS[6], ("att[1.0 vs 0.0]", "att[2.0 vs 0.0]")),
    )

    @pytest.mark.parametrize(("options", "names"), CASES, ids=str)
    def test_a_contrast(self, options: dict[str, Any], names: tuple[str, str]) -> None:
        result = _cached(**options)
        one = result.contrast(_difference, list(names), gradient=lambda _: MINUS)
        two = result.contrast(_difference, list(names)[::-1], gradient=lambda _: MINUS)
        expected = _quadratic(result, list(names), MINUS)
        assert uncorrected_variance(one) == pytest.approx(expected, rel=1e-11)
        assert uncorrected_variance(two) == pytest.approx(expected, rel=1e-11)
        assert one.cluster_terms is not None
        # The rule of before: the first input's mass for the whole derived curve.
        first = result.estimates[names[0]].centring
        assert influence_variance(one.influence_curve, CODES, first) != pytest.approx(
            expected, rel=1e-5
        )

    def test_a_ratio_of_two_strata(self) -> None:
        result = _cached(**FITS[4])
        names = ["ey1[Sc=1]", "ey1[Sc=0]"]
        ratio = result.ratio(*names)
        gradient = [1 / result.estimates[names[0]].psi, -1 / result.estimates[names[1]].psi]
        assert uncorrected_variance(ratio) == pytest.approx(
            _quadratic(result, names, gradient), rel=1e-11
        )

    def test_disjoint_whole_cluster_strata_have_covariance_zero(self) -> None:
        result = _cached(**FITS[4])
        assert result.covariance(["ate[Sc=0]", "ate[Sc=1]"])[0, 1] == 0.0

    def test_the_covariance_holds_the_stored_variances(self) -> None:
        result = _cached(**FITS[5])
        names = list(result.estimates)
        matrix = result.covariance(names)
        for index, name in enumerate(names):
            assert matrix[index, index] == pytest.approx(result.estimates[name].variance, rel=1e-11)

    def test_a_contrast_of_contrasts_and_its_covariance(self) -> None:
        result = _cached(**FITS[4])
        names = ["att[Sc=1]", "ate[Sc=0]", "ate"]
        cluster = result.data.cluster
        inner = result.contrast(_difference, names[:2], gradient=lambda _: MINUS)
        pool = {"inner": inner, "ate": result.estimates["ate"]}
        outer = smooth_contrast(
            pool, _difference, ["inner", "ate"], n=N, cluster=cluster, gradient=lambda _: MINUS
        )
        expected = _quadratic(result, names, [1.0, -1.0, -1.0])
        assert uncorrected_variance(outer) == pytest.approx(expected, rel=1e-11)
        plain = {
            name: replace(item, leverage=None, variance=uncorrected_variance(item))
            for name, item in pool.items()
        }
        matrix = estimate_covariance(plain, ["inner", "ate"], cluster=cluster)
        assert MINUS @ matrix @ MINUS == pytest.approx(expected, rel=1e-11)

    def test_a_transformed_contrast_and_one_read_back_from_it(self) -> None:
        result = _cached(**FITS[4])
        names = ["ey1[Sc=1]", "ey1[Sc=0]"]
        total = lambda point: float(point[0] + point[1])  # noqa: E731
        mapped = result.contrast(
            total, names, gradient=lambda _: np.ones(2), transform=Transform.log(), scale="level"
        )
        slope = 1.0 / mapped.psi
        own = _quadratic(result, names, [slope, slope])
        assert uncorrected_variance(mapped) == pytest.approx(own, rel=1e-11)
        self._reads_back(result, mapped, [1.0, 1.0], names)

    def test_a_contrast_of_a_ratio(self) -> None:
        result = _cached(**FITS[4])
        names = ["ey1[Sc=1]", "ey1[Sc=0]"]
        ratio = result.ratio(*names)
        one, zero = (result.estimates[name].psi for name in names)
        self._reads_back(result, ratio, [1.0 / zero, -one / zero**2], names)

    @staticmethod
    def _reads_back(result: Any, item: Any, gradient: list[float], names: list[str]) -> None:
        """A contrast of ``item`` with the ATE equals the direct one, in variance and scores."""
        cluster = result.data.cluster
        pool = {"item": item, "ate": result.estimates["ate"]}
        chained = smooth_contrast(
            pool, _difference, ["item", "ate"], n=N, cluster=cluster, gradient=lambda _: MINUS
        )
        g = np.array([*gradient, -1.0])
        inputs = [result.estimates[name] for name in (*names, "ate")]
        assert uncorrected_variance(chained) == pytest.approx(
            _quadratic(result, [*names, "ate"], g), rel=1e-10
        )
        parts = [cluster_terms(i.influence_curve, CODES, i.centring) for i in inputs]
        for field in ("variance", "band"):
            direct = sum(slope * getattr(p, field) for slope, p in zip(g, parts, strict=True))
            stored = getattr(chained.cluster_terms, field)
            np.testing.assert_allclose(stored, direct, atol=1e-9 * np.abs(direct).max())
            # Without the factor of the input's scale the stored vector is another one.
            raw = getattr(item.cluster_terms, field) - getattr(parts[-1], field)
            assert np.max(np.abs(raw - direct)) > 1e-3 * np.abs(direct).max()

    def test_equal_masses_in_distinct_arrays_take_the_curves_path(self) -> None:
        result = _cached(**FITS[1])
        copied = {
            name: replace(result.estimates[name], centring=result.estimates[name].centring.copy())
            for name in ("ey1", "ey0")
        }
        cluster = result.data.cluster
        kwargs: dict[str, Any] = {"n": N, "cluster": cluster, "gradient": lambda _: MINUS}
        got = smooth_contrast(copied, _difference, ["ey1", "ey0"], **kwargs)
        assert got.cluster_terms is None
        assert uncorrected_variance(got) == influence_variance(
            got.influence_curve, CODES, result.data.weights
        )

    def test_a_mass_of_ones_and_none_agree(self) -> None:
        rng = np.random.default_rng(1)
        curves = rng.normal(size=(2, N))
        pool = {
            "a": make_estimate("a", 0.0, curves[0], n=N, cluster=CODES, rule_widened=False),
            "b": make_estimate(
                "b", 0.0, curves[1], n=N, cluster=CODES, rule_widened=False, centring=np.ones(N)
            ),
            "w": make_estimate(
                "w", 0.0, curves[1], n=N, cluster=CODES, rule_widened=False, centring=WEIGHTS
            ),
        }
        kwargs: dict[str, Any] = {"n": N, "cluster": CODES, "gradient": lambda _: MINUS}
        same = smooth_contrast(pool, _difference, ["a", "b"], **kwargs)
        assert same.cluster_terms is None
        assert same.variance == influence_variance(curves[0] - curves[1], CODES)
        # The weighted longitudinal pair: a node record reads one per row, a level the weights.
        mixed = smooth_contrast(pool, _difference, ["a", "w"], **kwargs)
        masses = np.column_stack([np.ones(N), WEIGHTS])
        expected = MINUS @ influence_covariance(curves.T, CODES, masses) @ MINUS
        assert mixed.variance == pytest.approx(expected, rel=1e-11)
        assert mixed.variance != pytest.approx(
            influence_variance(mixed.influence_curve, CODES, WEIGHTS), rel=1e-5
        )

    def test_the_stored_terms_survive_a_pickle(self) -> None:
        result = _cached(**FITS[4])
        contrast = result.contrast(_difference, ["ate[Sc=1]", "ate[Sc=0]"])
        back = pickle.loads(pickle.dumps(contrast))
        np.testing.assert_array_equal(back.cluster_terms.band, contrast.cluster_terms.band)

    def test_the_terms_replace_a_mass_and_need_clusters(self) -> None:
        curve = np.arange(6.0)
        terms = cluster_terms(curve, np.repeat([0, 1, 2], 2))
        with pytest.raises(ValueError, match="cluster_terms"):
            make_estimate("x", 0.0, curve, n=6, rule_widened=False, cluster_terms=terms)


# ------------------------------------------------------------------------------- 7: the bands


class TestTheBandsReadTheSameTerms:
    def test_a_members_scores_have_the_variance_of_its_interval(self) -> None:
        for name, estimate in _cached(**FITS[5]).estimates.items():
            scores = band_scores(estimate.influence_curve[:, None], CODES, estimate.centring)
            read = np.unique(CODES[_user_mass(name, **_law(FITS[5])) > 0]).size
            if name.startswith(("att", "atc")):
                read = J // 2 if "=" in name else J
            assert np.sum(scores**2) / N**2 == pytest.approx(
                (read - 1) / read * uncorrected_variance(estimate), rel=1e-9
            )

    def test_a_band_with_a_mixed_contrast_reads_its_stored_terms(self) -> None:
        # A band refuses members with a t reference, which a stratum's 30 clusters give.
        result = _cached(**FITS[0])
        names = ["att", "ate"]
        contrast = result.contrast(_difference, names, name="gap", gradient=lambda _: MINUS)
        members = [replace(item, reference_df=None) for item in (result.estimates["ey1"], contrast)]
        settings: dict[str, Any] = {"n_replicates": 400, "random_state": 5, "kind": "mammen"}
        band = simultaneous_bands(members, cluster=CODES, band_reference="t", **settings)
        parts = [
            band_scores(
                result.estimates[name].influence_curve[:, None],
                CODES,
                result.estimates[name].centring,
            )[:, 0]
            for name in names
        ]
        level = band_scores(members[0].influence_curve[:, None], CODES)[:, 0]
        scores = np.column_stack([level, parts[0] - parts[1]])
        errors = np.sqrt([uncorrected_variance(item) for item in members])
        curves = np.column_stack([item.influence_curve for item in members])
        critical = multiplier_critical_value(
            curves, errors, n=N, cluster=CODES, cluster_scores=scores, **settings
        )
        assert band.critical_value == pytest.approx(critical, rel=1e-12)
        assert band.reference_df["gap"] == pytest.approx(kish_count(scores[:, 1]), rel=1e-9)
        row = band_scores(curves, CODES)[:, 1]
        assert band.reference_df["gap"] != pytest.approx(kish_count(row), rel=1e-4)

    def test_the_median_of_repeated_draws_carries_the_mass(self) -> None:
        result = _repeated()
        treated = FRAME["A"].to_numpy() == 1
        np.testing.assert_array_equal(result.estimates["att"].centring, treated)
        assert result.estimates["ate"].centring is None
        inside = FRAME["Sc"].to_numpy() == 1
        np.testing.assert_array_equal(result.estimates["ate[Sc=1]"].centring, inside)
        gap = result.contrast(_difference, ["att", "ate"], gradient=lambda _: MINUS)
        central = [
            repeat
            for repeat in result.repeats
            if repeat.estimates["att"].psi - repeat.estimates["ate"].psi == gap.psi
        ]
        assert len(central) == 1
        parts = [
            cluster_terms(e.influence_curve, CODES, e.centring)
            for e in (central[0].estimates[name] for name in ("att", "ate"))
        ]
        np.testing.assert_allclose(gap.cluster_terms.band, parts[0].band - parts[1].band, atol=1e-9)
        names = ("att", "ate[Sc=1]")
        members = [replace(result.estimates[name], reference_df=None) for name in names]
        band = simultaneous_bands(
            members, cluster=CODES, band_reference="t", n_replicates=200, random_state=1
        )
        for member in members:
            own, row = (
                max(kish_count(band_scores(member.influence_curve[:, None], CODES, m)[:, 0]), 5.0)
                for m in (member.centring, None)
            )
            assert band.reference_df[member.name] == pytest.approx(own, rel=1e-12)
        assert own != pytest.approx(row, rel=1e-4)


_REPEATED: list[Any] = []


def _repeated() -> Any:
    if not _REPEATED:
        _REPEATED.append(
            _fit(stratum="Sc", cross_fit=True, n_folds=3, repeats=3, estimands=("ate", "att"))
        )
    return _REPEATED[0]


# --------------------------------------------------------------------------- 8: bit identity


def _former_shares(cluster: Any, centring: Any) -> Any:
    mass = np.ones(cluster.size) if centring is None else np.asarray(centring, dtype=float)
    totals = cluster_sums(mass, cluster)
    return np.asarray(totals / float(totals.sum()), dtype=float)


def _former_equal(shares: Any) -> bool:
    return bool(float(np.ptp(shares)) <= 1e-12 * float(np.max(np.abs(shares))))


def _former_leveraged(sums: Any, shares: Any) -> Any:
    centred = sums - shares * sums.sum(axis=0)
    return np.where(shares < 1.0 - 1e-12, centred / (1.0 - shares), np.nan)


def _former_variance(curve: Any, cluster: Any, centring: Any) -> float:
    sums, shares, n = cluster_sums(curve, cluster), _former_shares(cluster, centring), curve.size
    m = sums.shape[0]
    if _former_equal(shares):
        return float(m * np.var(sums, ddof=1) / n**2)
    return float((m - 1) / m * np.sum(_former_leveraged(sums, shares) ** 2) / n**2)


def _former_covariance(curves: Any, cluster: Any, centring: Any) -> Any:
    sums, shares, (n, k) = (
        cluster_sums(curves, cluster),
        _former_shares(cluster, centring),
        (curves.shape),
    )
    m = sums.shape[0]
    if _former_equal(shares):
        return np.asarray(m * np.cov(sums, rowvar=False, ddof=1).reshape(k, k) / n**2)
    t = np.column_stack([_former_leveraged(sums[:, j], shares) for j in range(k)])
    return np.asarray((m - 1) / m * (t.T @ t) / n**2).reshape(k, k)


def _former_scores(curves: Any, cluster: Any, centring: Any) -> Any:
    sums, shares = cluster_sums(curves, cluster), _former_shares(cluster, centring)
    m = sums.shape[0]
    return np.column_stack(
        [
            column - column.mean()
            if _former_equal(shares)
            else (m - 1) / m * _former_leveraged(column, shares)
            for column in sums.T
        ]
    )


@pytest.mark.parametrize("equal", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
def test_a_fit_that_reads_every_cluster_keeps_every_bit(equal: bool, weighted: bool) -> None:
    rng = np.random.default_rng(11)
    cluster = np.repeat(np.arange(30), 6 if equal else rng.integers(1, 12, 30))
    curves = rng.normal(size=(cluster.size, 3)) + 0.2
    mass = rng.uniform(0.2, 3.0, cluster.size) if weighted else None
    fitted = _cached(**FITS[int(weighted)])
    stored = np.column_stack([fitted.estimates[name].influence_curve for name in ("ate", "ey1")])
    for block, codes, centring in (
        (curves, cluster, mass),
        (stored, CODES, WEIGHTS if weighted else None),
    ):
        assert influence_variance(block[:, 0], codes, centring) == _former_variance(
            block[:, 0], codes, centring
        )
        np.testing.assert_array_equal(
            influence_covariance(block, codes, centring), _former_covariance(block, codes, centring)
        )
        np.testing.assert_array_equal(
            band_scores(block, codes, centring), _former_scores(block, codes, centring)
        )


# ---------------------------------------------------------------------------- 10: the plot note


def test_the_influence_plot_names_no_gap_on_any_clustered_estimate() -> None:
    result = _cached(**FITS[4])
    mixed = result.contrast(_difference, ["ate[Sc=1]", "ate[Sc=0]"])
    for estimate in (result.estimates["att"], result.estimates["ate[Sc=1]"], mixed):
        sums = cluster_sums(estimate.influence_curve, CODES)
        total = float(np.sum((sums - sums.mean()) ** 2))
        assert _variance_gap(estimate, result, total, J, N, CODES) is None
        # The comparison is live: another variance gets the note.
        other = replace(estimate, variance=1.01 * estimate.variance)
        assert _variance_gap(other, result, total, J, N, CODES) is not None


# --------------------------------------------------------------------- 11: sensitivity limits


class TestTheSensitivityLimits:
    @pytest.mark.parametrize("repeated", [False, True])
    def test_the_omitted_variable_limits_start_at_the_interval(
        self, repeated: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _repeated() if repeated else _cached(**FITS[0])
        estimate = result.estimates["att"]
        bound = omitted_variable_bounds(result, "att", cf_y=0.0, cf_d=0.0, level=0.975)
        assert (bound.ci_lower, bound.ci_upper) == pytest.approx(estimate.ci, rel=1e-10)
        module = import_module("cleverly.sensitivity.omitted_variable")
        shipped = module._bound_std_error
        monkeypatch.setattr(module, "_bound_std_error", lambda *a: shipped(*a[:-1], None))
        without = omitted_variable_bounds(result, "att", cf_y=0.0, cf_d=0.0, level=0.975)
        assert (without.ci_lower, without.ci_upper) != pytest.approx(estimate.ci, rel=1e-10)

    @pytest.mark.parametrize(
        ("requested", "name"),
        [
            (("ate", "ey1", "ey0"), "ate[Sc=1]"),
            (("ey1", "ey0"), "ate[Sc=1]"),
            (("ate", "ey1", "ey0"), "rr[Sc=0]"),
            (("att",), "att"),
        ],
    )
    def test_the_marginal_bound_reads_its_targets_mass(
        self, requested: tuple[str, ...], name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _cached(
            stratum="Sc" if "Sc" in name else None,
            estimands=requested,
            cross_fit=True,
            n_folds=2,
        )
        captured: list[Any] = []
        shipped = marginal_module._target_ends

        def record(*args: Any) -> Any:
            captured.append(shipped(*args))
            return captured[-1]

        monkeypatch.setattr(marginal_module, "_target_ends", record)
        row = marginal_sensitivity_bounds(result, 1.0, estimand=name).rows[0]
        mass = _user_mass(name, arms=2, stratum="Sc", weighted=False, known=False)
        reported = result.estimates.get(name)
        multiplier = 1.0
        if reported is not None and reported.leverage is not None:
            multiplier = reported.leverage.multiplier
        expected = influence_variance(captured[0][0].curve, CODES, mass)
        assert row.lower_std_error**2 / multiplier == pytest.approx(expected, rel=1e-10)
        monkeypatch.setattr(marginal_module, "_end_centring", lambda data, target: None)
        without = marginal_sensitivity_bounds(result, 1.0, estimand=name).rows[0]
        assert without.lower_std_error**2 / multiplier != pytest.approx(expected, rel=1e-10)


# ---------------------------------------------------- 12: readers that recompute after the stamp


class TestTheReadersAfterTheStamp:
    @pytest.mark.parametrize(("name", "weighted"), [("att", False), ("ate", True)])
    def test_a_tilt_of_nothing_keeps_the_standard_error(self, name: str, weighted: bool) -> None:
        rng = np.random.default_rng(4)
        delta = (rng.random(N) < 0.85).astype(int)
        frame = FRAME.assign(Delta=delta, Y=FRAME["Y"].where(delta == 1))
        result = (
            TMLE(
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                missingness_learner=LogisticRegression(),
                cross_fit=False,
                simultaneous=False,
                random_state=0,
                estimands=(name,),
            )
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=["W"],
                delta="Delta",
                id="cl",
                weights="wt" if weighted else None,
            )
            .single()
        )
        targets = [missingness_module._tilt_targets(result)[name]]
        tilted, _ = targeted_tilt_estimates(
            result, result.repeats[0], targets, 1e-9, dict.fromkeys(result.data.arm_codes, 1.0)
        )
        reported = result.estimates[name]
        assert tilted[name].variance == pytest.approx(uncorrected_variance(reported), rel=1e-6)
        assert influence_variance(tilted[name].influence_curve, CODES) != pytest.approx(
            uncorrected_variance(reported), rel=1e-5
        )
        for part in tilted[name].components or ():
            assert part.variance == influence_variance(
                part.influence_curve, CODES, reported.centring
            )

    def test_a_projection_band_reads_the_stratums_mass(self) -> None:
        study = CausalStudy(
            FRAME,
            design=PointTreatment(
                outcome="Y", treatment="A", adjustment=("W", "Sc"), strata=("Sc",), cluster="cl"
            ),
        )
        result = study.identify(
            ConditionalContrast(Modifiers(["W"]), model=Linear(["W"]))
        ).estimate(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            cross_fit=False,
            random_state=0,
        )
        grid = pd.DataFrame({"W": [-1.0, 0.0, 1.0]})
        settings: dict[str, Any] = {"n_replicates": 500, "random_state": 3}
        shown = result.effect_curve(grid=grid, stratum="Sc=1", kind="rademacher", **settings)
        # Few of the 60 clusters decide each point of the stratum, which refuses its band. The
        # record is dropped here, so the band's own centring is what the check reads.
        assert shown.band is None and shown.model.band_refusal(grid) is not None
        projection = replace(shown.model, deciding=())
        inside = (FRAME["Sc"].to_numpy() == 1).astype(float)
        np.testing.assert_array_equal(projection.centring, inside)
        phi = projection.design(grid)
        errors = projection.std_error(grid)
        own, row = (
            multiplier_critical_value(
                projection.influence @ phi.T,
                errors,
                n=N,
                cluster=CODES,
                kind="rademacher",
                centring=mass,
                **settings,
            )
            for mass in (inside, None)
        )
        band = projection.band(grid, **settings)
        assert (band.upper - band.lower) / (2 * errors) == pytest.approx(own, rel=1e-9)
        assert own != pytest.approx(row, rel=1e-4)

    @pytest.mark.parametrize("known", [True, False])
    def test_the_iptw_table_reads_what_the_report_reads(self, known: bool) -> None:
        result = _fit(
            estimator=AdaptiveIPTW, weighted=True, known=known, estimands=("ey1", "ey0", "ate")
        )
        record = result.extra["adaptive_iptw"]
        table = getattr(record, result.estimator.form)
        assert result.estimates["ey1"].supplies_inference is known
        for name in ("ey1", "ey0"):
            estimate = result.estimates[name]
            error = dict(table.values())[estimate.psi]
            assert np.sqrt(uncorrected_variance(estimate)) == pytest.approx(error, rel=1e-12)
            other = None if known else WEIGHTS
            assert np.sqrt(
                influence_variance(estimate.influence_curve, CODES, other)
            ) != pytest.approx(error, rel=1e-5)

    def test_a_model_check_reads_the_weights(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rng = np.random.default_rng(6)
        cl = np.repeat(np.arange(50), rng.integers(6, 20, 50))
        n = cl.size
        w = rng.binomial(1, 0.5, n)
        a1 = rng.binomial(1, _expit(-0.3 + 0.8 * w))
        l2 = rng.binomial(1, _expit(-0.2 + 0.7 * w + 0.9 * a1))
        a2 = rng.binomial(1, _expit(-0.4 + 0.8 * l2 + 0.5 * a1))
        y = a1 * (1 + 0.5 * w) + a2 * 0.5 + 0.7 * l2 + rng.normal(size=n)
        frame = pd.DataFrame(
            {"W": w * 1.0, "A1": a1, "L2": l2 * 1.0, "A2": a2, "Y": y, "cl": cl}
        ).assign(wt=rng.uniform(0.3, 2.0, 50)[cl])
        result = StructuralNestedMean(
            {"never": [0, 0], "always": [1, 1], "first": [1, 0]},
            blip_features={1: ["W"], 2: ["W", "A1"]},
            outcome_learner=GLM(family="gaussian", interactions=2),
            treatment_learner=GLM(interactions=2),
            n_folds=1,
            simultaneous=False,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L2"]],
            family="gaussian",
            id="cl",
            weights="wt",
        )
        calls: list[tuple[Any, Any]] = []
        shipped = structural_module._split_covariance

        def record(differences: Any, curves: Any, cluster: Any, centring: Any = None) -> Any:
            calls.append((curves, shipped(differences, curves, cluster, centring)))
            return calls[-1][1]

        monkeypatch.setattr(structural_module, "_split_covariance", record)
        result.check_model()
        ((curves, covariance),) = calls
        assert len(curves) == 1
        expected = influence_covariance(curves[0], cl, frame["wt"].to_numpy())
        np.testing.assert_allclose(covariance, expected, rtol=1e-10)
        gap = influence_covariance(curves[0], cl)[0, 0] / covariance[0, 0] - 1
        assert abs(gap) > 1e-4


def test_the_public_ratio_estimates_takes_the_mass() -> None:
    result = _cached(**FITS[1])
    one, zero = result.estimates["ey1"], result.estimates["ey0"]
    settings: dict[str, Any] = {"n": N, "rule_widened": False, "cluster": CODES}
    ratio = ratio_estimates(
        one.psi,
        one.influence_curve,
        zero.psi,
        zero.influence_curve,
        centring=WEIGHTS,
        **settings,
    )
    assert ratio["rr"].variance == pytest.approx(
        uncorrected_variance(result.estimates["rr"]), rel=1e-9
    )
    for estimate in ratio.values():
        assert estimate.variance == influence_variance(estimate.influence_curve, CODES, WEIGHTS)


def test_a_transform_scales_the_terms_a_mixed_contrast_carries() -> None:
    """Without the slope, the variance and the band terms keep the identity scale's size."""
    estimates = _cached(**FITS[0]).estimates
    settings: dict[str, Any] = {
        "n": N,
        "cluster": CODES,
        "gradient": lambda _: np.array([1.0, 0.5]),
    }

    def combined(psi: Any) -> float:
        return float(psi[0] + 0.5 * psi[1])

    plain = smooth_contrast(estimates, combined, ["ey1", "att"], **settings)
    direct = smooth_contrast(
        estimates, combined, ["ey1", "att"], transform=Transform.log(), **settings
    )
    mapped = transform_estimate(plain, Transform.log(), cluster=CODES)
    assert plain.cluster_terms is not None and abs(plain.psi - 1.0) > 0.05
    assert mapped.variance == pytest.approx(plain.variance / plain.psi**2, rel=1e-10)
    assert mapped.variance == pytest.approx(direct.variance, rel=1e-10)
    for field in ("variance", "band"):
        np.testing.assert_allclose(
            getattr(mapped.cluster_terms, field), getattr(direct.cluster_terms, field), rtol=1e-10
        )


# ----------------------------------------------------------------------- the fold-evaluated rule


def _stored(curve: np.ndarray, folds: Any) -> np.ndarray:
    """The fold curve on the report's scale, with the ``n / (V n_v)`` fold weights."""
    out = np.asarray(curve, dtype=float).copy()
    for index in folds:
        out[index] *= out.size / (len(folds) * index.size)
    return out


def _fold_brute(estimate: Any, mass: np.ndarray) -> float:
    """The fold-evaluated jackknife variance by hand, on the stored curve and one mass."""
    curve, folds = np.asarray(estimate.influence_curve), estimate.partition.folds
    parts = [_brute(curve[i], mass[i], CODES[i]) * i.size**2 for i in folds]
    return float(sum(parts) / curve.size**2)


class TestTheFoldEvaluatedEstimatesReadTheirOwnMass:
    """Inside each validation fold, the variance, the matrix and a contrast read one mass."""

    FOLDS = tuple(np.flatnonzero(v == CODES % 5) for v in range(5))

    @pytest.mark.parametrize("weighted", [True, False])
    def test_the_terms_hold_the_stored_variance(self, weighted: bool) -> None:
        rng = np.random.default_rng(2)
        curve = rng.normal(size=N) + rng.normal(size=J)[CODES]
        mass = WEIGHTS if weighted else None
        got = cross_validated_variance(curve, self.FOLDS, CODES, centring=mass)
        stored = _stored(curve, self.FOLDS)
        terms = fold_cluster_terms(stored, self.FOLDS, CODES, mass)
        assert terms_variance(terms.variance, N) == pytest.approx(got, rel=1e-12)
        own = np.ones(N) if mass is None else mass
        direct = sum(_brute(curve[i], own[i], CODES[i]) for i in self.FOLDS) / 25
        assert got == pytest.approx(direct, rel=1e-9)
        np.testing.assert_array_equal(terms.band, cluster_terms(stored, CODES, mass).band)
        if mass is None:
            partition = FoldPartition(self.FOLDS, CODES)
            assert fold_evaluated_variance(stored, partition) == pytest.approx(got, rel=1e-12)

    @pytest.mark.parametrize("weighted", [True, False])
    @pytest.mark.parametrize("known", [True, False])
    def test_a_fold_targeted_fit_admits_unequal_clusters(self, weighted: bool, known: bool) -> None:
        """``targeting_scheme="fold"`` publishes a fold-evaluated report and never refuses a mass."""
        form = {"conditional_form": "known_score"} if known else {}
        names = ("att", "atc") if known else ("ate", "att", "atc", "ey1", "ey0")
        result = _fit(
            weighted=weighted,
            known=known,
            cross_fit=True,
            targeting_scheme="fold",
            n_folds=5,
            estimands=names,
            **form,
        )
        report = result.cv_targeting.fold_evaluated
        for name in names:
            mass = _user_mass(name, arms=2, stratum=None, weighted=weighted, known=known)
            estimate = report[name]
            own = _fold_brute(estimate, mass)
            assert uncorrected_variance(estimate) == pytest.approx(own, rel=1e-9), name
            np.testing.assert_allclose(
                estimate.cluster_terms.band,
                cluster_terms(estimate.influence_curve, CODES, mass).band,
                rtol=1e-12,
            )
            # Mutation control: one equal mass per cluster gives another number.
            equal = _fold_brute(estimate, 1.0 / np.bincount(CODES)[CODES])
            assert abs(equal / own - 1.0) > 1e-3, name
        pair = ["att", names[1] if known else "ate"]
        covariance = _rule_covariance(report, pair, cluster=CODES)
        for index, name in enumerate(pair):
            assert covariance[index, index] == pytest.approx(
                uncorrected_variance(report[name]), rel=1e-10
            )
        gap = smooth_contrast(
            report,
            lambda psi: psi[0] - psi[1],
            pair,
            n=N,
            cluster=CODES,
            gradient=lambda _: np.array([1.0, -1.0]),
        )
        quadratic = covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]
        assert uncorrected_variance(gap) == pytest.approx(quadratic, rel=1e-9)

    @pytest.mark.parametrize("weighted", [True, False])
    def test_a_learned_rule_reads_the_weights(self, weighted: bool) -> None:
        result = _fit(
            weighted=weighted,
            cross_fit=True,
            cv_evaluation=True,
            n_folds=5,
            learned_rule=LearnedRule(),
            estimands=("ey_learned_rule",),
        )
        name = next(key for key in result.estimates if key.startswith("ey_learned_rule"))
        estimate = result.estimates[name]
        own = _fold_brute(estimate, WEIGHTS if weighted else np.ones(N))
        assert uncorrected_variance(estimate) == pytest.approx(own, rel=1e-9)
        assert result.covariance([name])[0, 0] == pytest.approx(estimate.variance, rel=1e-10)
        # Mutation control: equal shares, the de-meaned form, give another number.
        equal = _fold_brute(estimate, 1.0 / np.bincount(CODES)[CODES])
        assert abs(equal / own - 1.0) > 1e-3

    def test_a_weighted_fit_with_unequal_rows_reports_one_variance(self) -> None:
        sizes = np.bincount(CODES)
        frame = FRAME.assign(wt=1.0 / sizes[CODES])
        result = _fit(
            frame=frame,
            weighted=True,
            cross_fit=True,
            cv_evaluation=True,
            n_folds=5,
            estimands=("ate", "ey1", "ey0"),
        )
        estimate = result.estimates["ate"]
        assert estimate.covariance_rule == "fold_evaluated"
        assert result.covariance(["ate", "ey1"])[0, 0] == pytest.approx(
            estimate.variance, rel=1e-11
        )
        gap = result.contrast(_difference, ["ey1", "ey0"], gradient=lambda _: MINUS)
        assert uncorrected_variance(gap) == pytest.approx(uncorrected_variance(estimate), rel=1e-10)


# ----------------------------------------------------------------------- 14: no unlisted reader

#: The calls that turn curves into a clustered variance, a covariance or band terms, and the
#: position of ``cluster`` where it can be positional. The next position is the centring.
READERS: dict[str, int | None] = {
    "make_estimate": None,
    "influence_variance": 1,
    "influence_covariance": 1,
    "cross_validated_variance": 2,
    "band_scores": 1,
    "cluster_terms": 1,
    "fold_cluster_terms": 2,
    "_average_over_folds": None,
    "t_critical_values": 2,
    "multiplier_critical_value": None,
}
MASS = {"centring", "cluster_terms", "cluster_scores"}

STAMPED = "stamped later"
REFUSED = "clusters refused"
DEFAULT = "default mass"

#: Each call that passes a cluster and no centring, and why its number is right on a weighted fit.
LISTED: dict[tuple[str, str, str, int], tuple[str, str]] = {
    ("effect_curves.py", "score_assessment.estimate", "make_estimate", 1): (
        STAMPED,
        "score_assessment.built calls restamp_cluster_reference with the weights",
    ),
    ("estimators/_strata.py", "stratum_mixture", "ParameterEstimate", 1): (
        REFUSED,
        "fold_evaluated_strata_refusal: n_clusters is n",
    ),
    ("estimators/atmle_result.py", "fit_trial_effect", "ParameterEstimate", 1): (
        REFUSED,
        "the augmented trial takes no clusters: n_clusters is n",
    ),
    ("estimators/dose_response.py", "DoseResponseTMLE._target", "make_estimate", 1): (
        REFUSED,
        "the dose-response preflight refuses clusters (roadmap X95)",
    ),
    ("estimators/iptw.py", "AdaptiveIPTW._assemble", "make_estimate", 1): (
        STAMPED,
        "AdaptiveIPTW._retarget_detailed calls stamp_inference with stratum_of",
    ),
    ("estimators/tmle.py", "TMLE._stratum_estimates.embedded", "make_estimate", 1): (
        STAMPED,
        "TMLE._retarget_detailed calls stamp_inference with stratum_of",
    ),
    ("estimators/tmle.py", "_with_arm_components", "make_estimate", 1): (
        STAMPED,
        "the stamp gives a component its parent's mass",
    ),
    ("inference/cluster.py", "fold_evaluated_covariance", "fold_cluster_terms", 1): (
        DEFAULT,
        "a curve with a partition and no mass; an estimate of a fit carries its terms",
    ),
    ("estimators/two_phase.py", "_rebuilt", "make_estimate", 1): (
        REFUSED,
        "CASE_CONTROL_CLUSTER_REFUSAL, and a matched design returns before the rebuild",
    ),
    ("longitudinal/blip.py", "BlipProjection._estimates", "make_estimate", 1): (
        STAMPED,
        "the same function calls restamp_cluster_reference with the weights",
    ),
    ("longitudinal/estimator.py", "_estimates", "make_estimate", 2): (
        STAMPED,
        "the same function calls restamp_cluster_reference; a node record keeps one per row, "
        "the convention inference.md states",
    ),
    ("longitudinal/estimator.py", "_policy_estimates", "make_estimate", 2): (
        STAMPED,
        "the same function calls restamp_cluster_reference, and the policy rule refuses clusters",
    ),
    ("longitudinal/estimator.py", "_msm_estimates", "make_estimate", 1): (
        STAMPED,
        "the same function calls restamp_cluster_reference with the weights",
    ),
    ("longitudinal/structural.py", "StructuralNestedMean._estimates.build", "make_estimate", 1): (
        STAMPED,
        "the same function calls restamp_cluster_reference with the weights",
    ),
    ("sensitivity/omitted_variable.py", "_elements_for", "variance", 1): (
        DEFAULT,
        "the operator's weights: the plug-in nu2 is a weighted mean over every row, and its "
        "variance is a guard on a correction, not an interval",
    ),
    ("survival/longitudinal_result.py", "build_result.build", "make_estimate", 1): (
        REFUSED,
        "the ** holds no cluster: the survival data has none",
    ),
    ("survival/result.py", "build_estimates.build", "make_estimate", 1): (
        REFUSED,
        "the ** holds no cluster: the survival data has none",
    ),
    ("targets/base.py", "TargetContext.finish", "make_estimate", 1): (
        STAMPED,
        "TMLE._retarget_detailed calls stamp_inference",
    ),
    ("targets/base.py", "TargetContext.finish_unscaled", "make_estimate", 1): (
        STAMPED,
        "TMLE._retarget_detailed calls stamp_inference",
    ),
}


def _called(function: ast.expr) -> str | None:
    if isinstance(function, ast.Name):
        return function.id
    return function.attr if isinstance(function, ast.Attribute) else None


def _is_operator(value: ast.expr, names: frozenset[str]) -> bool:
    if isinstance(value, ast.Call):
        return _called(value.func) == "variance_operator"
    if isinstance(value, ast.Attribute):
        return value.attr.endswith("operator")
    return isinstance(value, ast.Name) and value.id in names


def _unread(node: ast.Call, operators: frozenset[str]) -> bool:
    """Whether the call reads a cluster and names no centring."""
    name = _called(node.func)
    keywords = {item.arg: item.value for item in node.keywords}
    # A literal ``centring=None`` names no mass.
    named = any(
        not (isinstance(value, ast.Constant) and value.value is None)
        for key, value in keywords.items()
        if key in MASS
    )
    hidden = None in keywords
    if name in READERS:
        position, cluster = READERS[name], keywords.get("cluster")
        if position is not None:
            if len(node.args) > position:
                cluster = node.args[position]
            named = named or len(node.args) > position + 1
        given = cluster is not None and not (
            isinstance(cluster, ast.Constant) and cluster.value is None
        )
        return (given or hidden) and not named
    if name == "ParameterEstimate":
        return ("n_clusters" in keywords or hidden) and not named
    if name in ("variance", "covariance") and isinstance(node.func, ast.Attribute):
        return _is_operator(node.func.value, operators) and len(node.args) < 2 and not named
    return False


def _scan(source: str) -> list[tuple[str, str]]:
    """``(qualified name of the caller, called name)`` of each reader without a centring."""
    hits: list[tuple[str, str]] = []

    def visit(node: ast.AST, path: tuple[str, ...], operators: frozenset[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            path = (*path, node.name)
            operators |= {
                target.id
                for item in ast.walk(node)
                if isinstance(item, ast.Assign) and _is_operator(item.value, frozenset())
                for target in item.targets
                if isinstance(target, ast.Name)
            }
        if isinstance(node, ast.Call) and _unread(node, operators):
            hits.append((".".join(path), str(_called(node.func))))
        for child in ast.iter_child_nodes(node):
            visit(child, path, operators)

    visit(ast.parse(source), (), frozenset())
    return hits


class TestNoUnlistedReader:
    def test_every_call_without_a_centring_is_listed(self) -> None:
        root = Path(cleverly.__file__).parent
        counts: dict[tuple[str, str, str], int] = {}
        for path in sorted(root.rglob("*.py")):
            for caller, called in _scan(path.read_text(encoding="utf-8")):
                key = (path.relative_to(root).as_posix(), caller, called)
                counts[key] = counts.get(key, 0) + 1
        assert {(*key, count) for key, count in counts.items()} == set(LISTED)
        assert {reason for reason, _ in LISTED.values()} <= {STAMPED, REFUSED, DEFAULT}

    @pytest.mark.parametrize(
        ("source", "found"),
        [
            ("def f():\n    op = variance_operator(d)\n    op.variance(c)", True),
            ("def f():\n    op = variance_operator(d)\n    op.variance(c, centring=m)", False),
            ("def f():\n    variance_operator(d).covariance(c)", True),
            ("def f():\n    influence_variance(c, cluster)", True),
            ("def f():\n    influence_variance(c, cluster, m)", False),
            ("def f():\n    influence_variance(c, None)", False),
            ("def f():\n    m.influence_covariance(c, cluster=k)", True),
            ("def f():\n    ParameterEstimate(name=n, n_clusters=3)", True),
            ("def f():\n    make_estimate(n, p, c, n=3, **options)", True),
            ("def f():\n    make_estimate(n, p, c, n=3, centring=None, **options)", True),
            ("def f():\n    make_estimate(n, p, c, n=3, centring=m, **options)", False),
            ("def f():\n    self.operator.variance(c)", True),
            ("def f():\n    op = self.operator\n    op.variance(c)", True),
            ("def f():\n    _average_over_folds(p, s, i, n=3, cluster=k)", True),
            ("def f():\n    fold_cluster_terms(c, folds, k)", True),
            ("def f():\n    cluster_terms(c, k, m)", False),
        ],
    )
    def test_the_scan_sees_each_form(self, source: str, found: bool) -> None:
        assert bool(_scan(source)) is found


def test_an_unnamed_conditional_estimate_is_refused_not_centred_on_the_weights() -> None:
    data = _cached(**FITS[0]).data
    masses: Callable[..., Any] = tmle_module._conditional_centring
    assert set(masses(data, ["ate", "att", "atc"], 0.0)) == {"att", "atc"}
    with pytest.raises(RuntimeError, match="no centring mass"):
        masses(data, ["att[other]"], 0.0)
