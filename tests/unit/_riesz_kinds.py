"""The ``riesz_tmle`` fits the capability sweep and the plot matrix share (plan 6.1).

Each builder fits one configuration of the Riesz engine on the samples its own tests use,
smaller, so a sweep or matrix run fits each once. The point fits read the arm law of
``test_riesz_direct`` and the parity sample of ``test_riesz_parity``; the regimen fits read the
``NESTED3`` sample (analytic) and the two-node panel (direct) of ``test_riesz_longitudinal``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, OddsRatio, RegimeContrast, RegimeMean, RiskRatio
from cleverly.bases import Additive, Indicators, Tensor
from cleverly.longitudinal import DynamicRegimen
from cleverly.riesz import AnalyticRepresenter, DirectRiesz
from tests.unit import test_riesz_direct as direct
from tests.unit import test_riesz_longitudinal as longitudinal
from tests.unit import test_riesz_mar as mar
from tests.unit import test_riesz_parity as parity

__all__ = ["POINT", "REGIMEN"]


def _logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=1000)


def _quiet(call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def _arm(estimand: Any = None, **options: Any) -> Any:
    return direct._fit(direct._arm_law(400, 3)[0], estimand, **options)


def _analytic(estimand: Any = None, **options: Any) -> Any:
    return _arm(
        estimand, representer=AnalyticRepresenter(), treatment_learner=_logistic(), **options
    )


def fit_analytic_ate() -> Any:
    """The analytic ATE on the default covariate submodel: the ``TMLE`` fit's numbers."""
    return _analytic()


def fit_analytic_ate_weighted() -> Any:
    """The analytic ATE on the weighted submodel: ``TMLE(target_weights=True)``'s numbers."""
    return _analytic(submodel="weighted")


def fit_direct_ate() -> Any:
    """The direct ATE on the default dictionary and tuning."""
    return _arm()


def fit_direct_rr() -> Any:
    """The direct risk ratio, which reports an interval the E-value reads."""
    return _arm(RiskRatio())


def fit_direct_or() -> Any:
    """The direct odds ratio."""
    return _arm(OddsRatio())


def fit_analytic_mar() -> Any:
    """The analytic ATE with a missing outcome: treatment and observation factors."""
    return mar._pair(mar._study().identify(ATE()))[0]


def fit_direct_mar() -> Any:
    """The direct ATE with a missing outcome."""
    return mar._direct_ate()


def fit_analytic_mtp() -> Any:
    """The analytic two-shift modified treatment policy: the shipped MTP fit's numbers."""
    return parity._pair(parity._dose_effect(), **parity._learners(), n_folds=4)[0]


def fit_direct_mtp() -> Any:
    """The direct single covering piece on a declared support."""
    return direct._dose_fit(direct._pieces(direct._mapped(-10.0, 10.0)), direct.DOSE_SUPPORT)


def fit_direct_saturated() -> Any:
    """The direct ATE on the saturated dictionary of the two binary covariates."""
    frame = direct._arm_law(400, 3)[0].copy()
    for name in ("W1", "W2"):
        frame[name] = (frame[name] > 0.0).astype(int)
    saturated = Tensor(Indicators("W1", (0, 1)), Indicators("W2", (0, 1)))
    return direct._fit(frame, representer=DirectRiesz(dictionary=saturated))


def fit_direct_fixed_dictionary() -> Any:
    """A fixed dictionary at a fixed penalty: ``riesz_fixed_dictionary_plugin`` withholds."""
    dictionary = Additive(direct.COSINES["W1"], direct.COSINES["W2"])
    return direct._fit(
        direct._arm_law(400, 20)[0], representer=DirectRiesz(dictionary=dictionary, penalty=1.0)
    )


def fit_direct_appendix_tuning() -> Any:
    """The direct ATE under the appendix's tuning rule."""
    return _arm(representer=DirectRiesz(tuning="appendix"))


def fit_direct_repeats() -> Any:
    """The direct ATE over two draws of the split."""
    return _arm(repeats=2)


def fit_analytic_clustered_point() -> Any:
    """The analytic ATE with cluster ids: the clustered ``TMLE`` fit's numbers."""
    effect = parity._study(cluster="G").identify(ATE())
    return parity._pair(effect, **parity._learners(), n_folds=5)[0]


def _nested(estimand: Any, n: int = 600, seed: int = 17, **options: Any) -> Any:
    design = options.pop("design", {})
    study = longitudinal._nested_study(n, seed, **design)
    settings = (
        {
            "n_folds": 2,
            "random_state": 3,
            "simultaneous": False,
            "representer": AnalyticRepresenter(),
        }
        | longitudinal.LEARNERS
        | longitudinal.MECHANISMS
        | options
    )
    return _quiet(study.identify(estimand).estimate, method="riesz_tmle", **settings)


def fit_analytic_regimen() -> Any:
    """The analytic dynamic regimen on the default covariate submodel."""
    return _nested(RegimeMean({"d": longitudinal.DYNAMIC}))


def fit_analytic_regimen_weighted() -> Any:
    """The analytic dynamic regimen on the weighted submodel: ``LTMLE``'s numbers."""
    return _nested(RegimeMean({"d": longitudinal.DYNAMIC}), submodel="weighted")


def fit_analytic_regimen_repeats() -> Any:
    """The analytic dynamic regimen over two draws of the split."""
    return _nested(RegimeMean({"d": longitudinal.DYNAMIC}), repeats=2)


def fit_analytic_clustered_regimen() -> Any:
    """The analytic regimen contrast with cluster ids."""
    return _nested(longitudinal._estimand("contrast"), design={"cluster": True}, seed=11)


def _panel(estimand: Any) -> Any:
    settings = {"n_folds": 2, "random_state": 5, "simultaneous": False}
    study = longitudinal._panel_study(600, 12)
    return _quiet(
        study.identify(estimand).estimate,
        "riesz_tmle",
        **settings,
        **longitudinal.PANEL_LEARNERS,
    )


def fit_direct_regimen_dynamic() -> Any:
    """The direct dynamic regimen: treat at node 1, then as ``L2`` says."""
    rule = DynamicRegimen(
        "d",
        (1, lambda h: (np.asarray(h["L2"]) > np.median(h["L2"])).astype(int)),
        rule_kind="known",
    )
    return _panel(RegimeMean({"d": rule}))


def fit_direct_contrast() -> Any:
    """The direct always-against-never contrast."""
    return _panel(RegimeContrast({"always": 1, "never": 0}, reference="never"))


#: The point fits, keyed as the sweep's kinds name them after ``riesz:``.
POINT: dict[str, Callable[[], Any]] = {
    "analytic-ate": fit_analytic_ate,
    "analytic-ate-weighted": fit_analytic_ate_weighted,
    "direct-ate": fit_direct_ate,
    "direct-rr": fit_direct_rr,
    "direct-or": fit_direct_or,
    "analytic-mar": fit_analytic_mar,
    "direct-mar": fit_direct_mar,
    "analytic-mtp": fit_analytic_mtp,
    "direct-mtp": fit_direct_mtp,
    "direct-saturated": fit_direct_saturated,
    "direct-fixed-dictionary": fit_direct_fixed_dictionary,
    "direct-appendix-tuning": fit_direct_appendix_tuning,
    "direct-repeats": fit_direct_repeats,
    "analytic-clustered-point": fit_analytic_clustered_point,
}
#: The regimen fits.
REGIMEN: dict[str, Callable[[], Any]] = {
    "analytic-regimen": fit_analytic_regimen,
    "analytic-regimen-weighted": fit_analytic_regimen_weighted,
    "direct-regimen-dynamic": fit_direct_regimen_dynamic,
    "direct-contrast": fit_direct_contrast,
    "analytic-regimen-repeats": fit_analytic_regimen_repeats,
    "analytic-clustered-regimen": fit_analytic_clustered_regimen,
}
