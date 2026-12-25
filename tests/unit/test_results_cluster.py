"""Direct inference helpers must know the independent units of every selected input."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError
from cleverly.inference import Transform
from cleverly.inference.influence import make_estimate
from cleverly.inference.results import (
    DerivedStamp,
    covariance_rule,
    estimate_covariance,
    linear_functional,
    median_covariance,
    median_derived,
    ratio_contrast,
    shared_partition,
    smooth_contrast,
    transform_estimate,
)

CODES = np.array([0, 0, 1, 1])
NAMES = ("a", "b")
MESSAGE = "b records 2 clusters for 4 rows. Pass cluster=result.data.cluster."


def _pair(cluster: Any = None) -> dict[str, Any]:
    return {
        name: make_estimate(
            name,
            psi,
            np.array(curve, dtype=float),
            n=4,
            rule_widened=False,
            scale="level",
            cluster=cluster,
        )
        for name, psi, curve in [("a", 0.75, [-1, -1, 1, 1]), ("b", 0.5, [-1, 0, 1, 0])]
    }


def _difference(x: np.ndarray) -> float:
    return float(x[0] - x[1])


@pytest.mark.parametrize("kwargs", [{}, {"cluster": None}])
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda d, k: covariance_rule(d, NAMES, **k), id="rule"),
        pytest.param(lambda d, k: shared_partition(d, NAMES, "centered", **k), id="partition"),
        pytest.param(lambda d, k: estimate_covariance(d, NAMES, **k), id="covariance"),
        pytest.param(lambda d, k: estimate_covariance(d, ["b"], **k), id="scalar"),
        pytest.param(lambda d, k: smooth_contrast(d, _difference, NAMES, n=4, **k), id="smooth"),
        pytest.param(lambda d, k: ratio_contrast(d, *NAMES, n=4, name="rr", **k), id="ratio"),
        pytest.param(
            lambda d, k: linear_functional(
                d, {"a": 1, "b": -1}, n=4, name="d", scale="difference", **k
            ),
            id="linear",
        ),
        pytest.param(lambda d, k: transform_estimate(d["b"], Transform.log(), **k), id="transform"),
        pytest.param(lambda d, k: median_covariance([_pair(), d], NAMES, **k), id="vector-median"),
        pytest.param(lambda d, k: median_covariance([_pair(), d], ["b"], **k), id="scalar-median"),
    ],
)
def test_second_input_needs_codes(call: Any, kwargs: dict[str, Any]) -> None:
    estimates = _pair()
    estimates["b"] = _pair(CODES)["b"]
    with pytest.raises(ValueError) as caught:
        call(estimates, kwargs)
    assert type(caught.value) is ValueError
    assert str(caught.value) == MESSAGE


@pytest.mark.parametrize("kwargs", [{}, {"cluster": None}])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("on_return", [False, True])
def test_median_checks_each_draw_before_and_after_callback(
    kwargs: dict[str, Any], indexed: bool, on_return: bool
) -> None:
    independent = _pair()
    clustered = _pair(CODES)["b"]
    later = independent if on_return else {**independent, "b": clustered}
    calls = []

    def callback(i: int, draw: Any) -> Any:
        calls.append(i)
        return clustered if on_return and i else draw["a"]

    options = {"indexed": callback} if indexed else {"function": lambda d: callback(len(calls), d)}
    with pytest.raises(ValueError) as caught:
        median_derived([independent, later], **options, **kwargs)
    assert type(caught.value) is ValueError
    assert str(caught.value) == "draw 2 of 2: " + MESSAGE
    assert calls == ([0, 1] if on_return else [0])


@pytest.mark.parametrize("cluster", [None, np.arange(4), CODES])
def test_codes_and_selection_preserve_the_variance_unit(cluster: Any) -> None:
    d = _pair(cluster)
    d["unused"] = _pair(CODES)["b"]
    grouped = cluster is CODES
    matrix = np.array([[1, 0.5], [0.5, 0.25]]) if grouped else np.array([[4, 2], [2, 2]]) / 12
    assert covariance_rule(d, NAMES, cluster=cluster) == "centered"
    assert shared_partition(d, NAMES, "centered", cluster=cluster) is None
    np.testing.assert_allclose(estimate_covariance(d, NAMES, cluster=cluster), matrix)
    np.testing.assert_allclose(median_covariance([d, d], NAMES, cluster=cluster), matrix)
    assert median_covariance([d], ["a"], cluster=cluster)[0, 0] == d["a"].variance

    def reference(slopes: Any, curve: Any) -> Any:
        np.testing.assert_array_equal(slopes, [1, -1])
        np.testing.assert_array_equal(curve, [0, -1, 0, 1])
        return DerivedStamp(None, 7.0)

    smooth = smooth_contrast(
        d,
        _difference,
        NAMES,
        n=4,
        cluster=cluster,
        gradient=lambda _: np.array([1.0, -1.0]),
        reference_of=reference,
    )
    assert smooth.reference_df == 7
    linear = linear_functional(
        d, {"a": 1, "b": -1}, n=4, name="d", scale="difference", cluster=cluster
    )
    ratio = ratio_contrast(d, *NAMES, n=4, name="rr", cluster=cluster)
    mapped = transform_estimate(d["a"], Transform.log(), cluster=cluster)
    for est, psi, gradient in [
        (smooth, 0.25, [1, -1]),
        (linear, 0.25, [1, -1]),
        (ratio, 1.5, [1 / 0.75, -2]),
        (mapped, 0.75, [1 / 0.75, 0]),
    ]:
        assert est.psi == pytest.approx(psi)
        assert est.n_clusters == (2 if grouped else 4)
        np.testing.assert_allclose(
            est.influence_curve,
            np.array(gradient) @ [d["a"].influence_curve, d["b"].influence_curve],
        )
        assert est.variance == pytest.approx(gradient @ matrix @ gradient)
    assert linear.support == smooth.support


@pytest.mark.parametrize("mode", ["in_sample", "stacked", "fold"])
def test_cluster_fit(mode: str) -> None:
    groups = np.repeat(np.arange(48), 8)
    row = np.tile(np.arange(8), 48)
    arm = row % 2
    y = (row // 2 < 1 + groups % 3 + arm * (groups % 4 != 0)).astype(int)
    frame = pd.DataFrame({"Y": y, "A": arm, "W": groups % 5 - 2, "cl": groups})
    names = ("ey1", "ey0")
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            simultaneous=False,
            family="binomial",
            random_state=42,
            estimands=names,
            cross_fit=mode != "in_sample",
            n_folds=4,
            cv_evaluation=mode == "fold",
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W"], id="cl")
        .single()
    )
    d = fit.estimates
    codes = fit.data.cluster
    first = d["ey1"]
    mapped = median_derived(
        [d], indexed=lambda i, draw: draw["ey1"], transform=Transform.log(), cluster=codes
    )
    assert mapped.n_clusters == 48
    assert mapped.variance == pytest.approx(first.variance / first.psi**2)
    if mode == "fold":
        with pytest.raises(ValueError, match="carries its variance by cluster"):
            transform_estimate(first, Transform.log())
        assert shared_partition(d, names, "fold_evaluated", cluster=codes) is first.partition
        with pytest.raises(ValueError, match="partition"):
            shared_partition(
                {**d, "ey1": replace(first, partition=None)}, names, "fold_evaluated", cluster=codes
            )
        other = replace(first.partition, folds=first.partition.folds[::-1])
        with pytest.raises(ValueError, match="different validation partitions"):
            shared_partition(
                {**d, "ey1": replace(first, partition=other)},
                names,
                "fold_evaluated",
                cluster=codes,
            )

    derived = smooth_contrast(d, _difference, names, n=fit.n, cluster=codes)
    assert derived.n_clusters == 48
    assert derived.partition is first.partition
    with pytest.raises(ValueError, match="ey1 records 48 clusters"):
        smooth_contrast(d, _difference, names, n=fit.n)
    with pytest.raises(ValueError, match="draw 1 of 1: ey1 records 48 clusters"):
        median_derived([d], lambda draw: draw["ey1"], transform=Transform.log())


def test_median_invalid_domain_still_names_the_draw() -> None:
    d = _pair(CODES)
    with (
        np.errstate(invalid="ignore"),
        pytest.raises(CapabilityError, match=r"draw 1 of 1: .*no finite value"),
    ):
        median_derived(
            [d], lambda draw: replace(draw["a"], psi=-1.0), transform=Transform.log(), cluster=CODES
        )


def test_missing_codes_precede_user_functions_but_not_callback_validation() -> None:
    d = _pair(CODES)

    def unexpected(_: Any) -> Any:
        pytest.fail("a user callback ran without the fit's cluster codes")

    with pytest.raises(ValueError, match="a records 2 clusters"):
        smooth_contrast(d, unexpected, NAMES, n=4)
    with pytest.raises(ValueError, match="a records 2 clusters"):
        transform_estimate(d["a"], Transform("sentinel", unexpected, unexpected, unexpected))
    with pytest.raises(TypeError, match="exactly one"):
        median_derived([d], unexpected, indexed=lambda i, draw: draw["a"])
    with pytest.raises(TypeError, match="exactly one"):
        median_derived([d])
