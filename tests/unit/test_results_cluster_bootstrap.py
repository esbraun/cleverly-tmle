"""Derived bootstrap intervals need the independent units of every selected estimate."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from cleverly.inference.bootstrap import BootstrapResult, bca_acceleration
from cleverly.inference.influence import BootstrapInterval, ParameterEstimate, make_estimate
from cleverly.inference.results import derived_bootstrap, with_derived_bootstrap

_CODES = np.repeat(np.arange(3), 2)
_NAMES = ("a", "b")


def _example(
    interval: BootstrapInterval, grouped: str
) -> tuple[dict[str, ParameterEstimate], BootstrapResult, ParameterEstimate]:
    delta = np.linspace(-0.5, 0.5, 41)
    boot = BootstrapResult(
        draws={"a": 3 + 2 * delta, "b": 1 + delta}, n_requested=41, n_failed=0, resampling="cluster"
    )
    difference = np.array([-1.0, -1.0, -1.0, -1.0, 2.0, 2.0])
    b = np.array([1.0, 0.0, -1.0, -1.0, 0.0, 1.0])
    inputs = {}
    for name, psi, curve in (("a", 3.0, b + difference), ("b", 1.0, b)):
        codes = _CODES if name in grouped else None
        estimate = make_estimate(name, psi, curve, n=6, rule_widened=False, cluster=codes)
        inputs[name] = estimate.with_bootstrap(
            boot.interval(
                name,
                0.05,
                interval=interval,
                estimate=psi,
                acceleration=bca_acceleration(curve, codes),
            )
        )
    derived = make_estimate(
        "d", 2.0, difference, n=6, rule_widened=False, cluster=_CODES if "d" in grouped else None
    )
    return inputs, boot, derived


def _unexpected(_: np.ndarray) -> float:
    raise RuntimeError("callback reached")


@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"cluster": None}])
@pytest.mark.parametrize("grouped", ["b", "d"])
@pytest.mark.parametrize(
    "case", ["bca", "percentile", "no bootstrap", "missing draw", "no summary"]
)
def test_missing_codes_precede_callbacks_and_empty_returns(
    attached: bool, kwargs: dict[str, None], grouped: str, case: str
) -> None:
    inputs, boot, derived = _example("bca" if case == "bca" else "percentile", grouped)
    if case == "missing draw":
        boot = replace(boot, draws={"b": boot.draws["b"]})
        del inputs["a"]
    elif case == "no summary":
        inputs["a"] = replace(inputs["a"], bootstrap=None)
    draws = None if case == "no bootstrap" else boot
    args = (inputs, draws, _NAMES, _unexpected)
    with pytest.raises(ValueError) as error:
        if attached:
            with_derived_bootstrap(derived, *args, **kwargs)
        else:
            derived_bootstrap(*args, alpha=0.05, derived=derived, **kwargs)
    assert error.type is ValueError
    assert (
        str(error.value)
        == f"{grouped} records 3 clusters for 6 rows. Pass cluster=result.data.cluster."
    )


@pytest.mark.parametrize("interval", ["bca", "percentile"])
@pytest.mark.parametrize("grouped", [True, False])
def test_valid_bootstrap_uses_resampled_units(interval: BootstrapInterval, grouped: bool) -> None:
    inputs, boot, derived = _example(interval, "abd" if grouped else "")
    codes = _CODES if grouped else None
    inputs["unused"] = _example(interval, "d")[2]

    def difference(x: np.ndarray) -> float:
        return float(x[0] - x[1])

    args = (inputs, boot, _NAMES, difference)
    summary = derived_bootstrap(*args, alpha=0.05, derived=derived, cluster=codes, own_target=False)
    assert summary is not None
    attached = with_derived_bootstrap(derived, *args, cluster=codes).bootstrap
    assert attached is not None
    np.testing.assert_equal(asdict(summary), asdict(attached))
    np.testing.assert_array_equal(summary.draws, boot.draws["a"] - boot.draws["b"])
    assert summary.interval == interval
    if interval == "bca":
        # Row values (-1,-1,-1,-1,2,2) aggregate to (-2,-2,4).
        expected = 48 / (6 * 24**1.5) if grouped else 12 / (6 * 12**1.5)
        assert summary.acceleration == pytest.approx(expected)
    else:
        assert summary.ci == pytest.approx((1.525, 2.475))
    empty = (inputs, None, _NAMES, _unexpected)
    assert derived_bootstrap(*empty, alpha=0.05, derived=derived, cluster=codes) is None
    assert with_derived_bootstrap(derived, *empty, cluster=codes) is derived


@pytest.mark.parametrize("mode", ["missing", "supplied", "independent"])
def test_bootstrap_error_order(mode: str) -> None:
    inputs, boot, _ = _example("bca", "" if mode == "independent" else "b")
    codes = _CODES if mode == "supplied" else None
    mixed = {**inputs, "a": _example("percentile", "")[0]["a"]}
    with pytest.raises(ValueError, match="mix intervals"):
        derived_bootstrap(mixed, boot, _NAMES, _unexpected, alpha=0.05, cluster=codes)
    if mode == "missing":
        with pytest.raises(ValueError, match="needs the derived estimate"):
            derived_bootstrap(inputs, boot, _NAMES, _unexpected, alpha=0.05)
    else:
        with pytest.raises(RuntimeError, match="callback reached"):
            derived_bootstrap(inputs, boot, _NAMES, _unexpected, alpha=0.05, cluster=codes)
