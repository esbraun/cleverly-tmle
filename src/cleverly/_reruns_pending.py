"""The registered studies whose committed run predates a result-determining change.

A change that moves a study's results can merge before the study is regenerated, when the
owner allows it. Until the regeneration lands, a label or verdict that a listed study licenses
still reads as before, and says in its limits that the evidence describes the earlier fit.
``tests/canonical/reruns-pending.md`` is the ledger of those runs, and
``tests/unit/test_reruns_pending.py`` holds :data:`RERUNS_PENDING` to it.

A leaf module: it imports nothing from the package.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Final

__all__ = ["RERUNS_PENDING", "WINDOW_FIT", "pending_limits"]

#: The change of Fix-21, as a clause.
WINDOW_FIT: Final[str] = (
    "the change that fits every continuous-time hazard only up to the last target time"
)

#: Each registered study whose rerun is pending, and the change its committed run predates.
RERUNS_PENDING: Final[Mapping[str, str]] = MappingProxyType(
    {
        "adaptive-iptw-pairing": "the comparison of standard errors before arm leverage scaling",
        "boundary-node-ltmle": "the MOVER interval of its contrasts",
        "canonical-categorical-ltmle": "the range-logit, MOVER and skew-t interval scales",
        "canonical-categorical-ltmle-crossfit": "the range-logit, MOVER and skew-t interval scales",
        "canonical-ltmle": "the range-logit, MOVER and skew-t interval scales",
        "canonical-ltmle-competing": "the range-logit, MOVER and skew-t interval scales",
        "canonical-ltmle-competing-crossfit": "the range-logit, MOVER and skew-t interval scales",
        "canonical-ltmle-crossfit": "the range-logit, MOVER and skew-t interval scales",
        "canonical-ltmle-survival": "the range-logit, MOVER and skew-t interval scales",
        "canonical-ltmle-survival-crossfit": "the range-logit, MOVER and skew-t interval scales",
        "canonical-stratified-msm-identity": "the range-logit, MOVER and skew-t interval scales",
        "categorical-incremental": "the range-logit, MOVER and skew-t interval scales",
        "clustered-few-cluster-tmle": "the cluster and arm leverage adjustments",
        "deterministic-regimes": "the range-logit, MOVER and skew-t interval scales",
        "eliminated-competing-events": "the range-logit, MOVER and skew-t interval scales",
        "few-cluster-adaptive-learners": "the cluster and arm leverage adjustments",
        "hazard-multinode": "the range-logit, MOVER and skew-t interval scales",
        "hazard-time-varying": "the range-logit, MOVER and skew-t interval scales",
        "incremental-interventions": "the range-logit, MOVER and skew-t interval scales",
        "isotonic-binding": "the range-logit, MOVER and skew-t interval scales",
        "known-node-mechanisms": "the range-logit, MOVER and skew-t interval scales",
        "learned-regimen-ltmle": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-compositions": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-contrast": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-cvtmle": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-cvtmle-boundary": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-ep": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-in-sample": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-intermediate": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-learners": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-optimal-value": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-split-mean": "the range-logit, MOVER and skew-t interval scales",
        "learned-rule-strata": "the range-logit, MOVER and skew-t interval scales",
        "learner-assessment-longitudinal": "the withheld inference of its regimen estimates",
        "long-horizon-categorical-ltmle": (
            "the withholding of regimen inference and the range-logit and MOVER interval scales"
        ),
        "long-horizon-ltmle": (
            "the withholding of regimen inference and the range-logit and MOVER interval scales"
        ),
        "long-horizon-sdr": (
            "the withholding of regimen inference and the range-logit and MOVER interval scales"
        ),
        "longitudinal-incremental": "the range-logit, MOVER and skew-t interval scales",
        "longitudinal-incremental-dropout": "the range-logit, MOVER and skew-t interval scales",
        "longitudinal-repeated-crossfit": "the range-logit, MOVER and skew-t interval scales",
        "longitudinal-repeated-ipsi": "the range-logit, MOVER and skew-t interval scales",
        "longitudinal-repeated-outcome": "the range-logit, MOVER and skew-t interval scales",
        "longitudinal-repeated-sdr": "the range-logit, MOVER and skew-t interval scales",
        "mar-natural-course-tmle": "the range-logit, MOVER and skew-t interval scales",
        "mtp-pricing-censored": "the MOVER interval of its contrasts",
        "option-markov-order": "the range-logit, MOVER and skew-t interval scales",
        "option-ratio-trim": "the range-logit, MOVER and skew-t interval scales",
        "option-stopping-ltmle": "the range-logit, MOVER and skew-t interval scales",
        "point-msm": "the range-logit, MOVER and skew-t interval scales",
        "point-shift-learned-density": "the change to the truths its rows are scored against",
        "point-survival-curve": "the range-logit, MOVER and skew-t interval scales",
        "point-survival-curve-crossfit": "the range-logit, MOVER and skew-t interval scales",
        "point-survival-hazard": "the range-logit, MOVER and skew-t interval scales",
        "point-treatment-survival": "the range-logit, MOVER and skew-t interval scales",
        "point-treatment-survival-crossfit": "the range-logit, MOVER and skew-t interval scales",
        "point-treatment-survival-policies": "the range-logit, MOVER and skew-t interval scales",
        "separable-effects": "the range-logit, MOVER and skew-t interval scales",
        "sequential-baselines": "the range-logit, MOVER and skew-t interval scales",
        "shift-policies": "the change to the truths its rows are scored against",
        "small-sample-wald": "the change to which of its intervals the estimator withholds",
        "stacked-mar-natural-course-cvtmle": "the range-logit, MOVER and skew-t interval scales",
        "stochastic-regimes": "the range-logit, MOVER and skew-t interval scales",
        "structural-nested-mean": (
            "the range-logit, MOVER and skew-t scales and the one-split two-fold refusal"
        ),
        "survival-dr-tmle": "the range-logit, MOVER and skew-t interval scales",
        "survival-node-bounds": "the range-logit, MOVER and skew-t interval scales",
        "two-phase-tmle": "the arm leverage correction",
    }
)


def pending_limits(studies: Iterable[str]) -> tuple[str, ...]:
    """The limit sentence for each listed study among ``studies``, in their order.

    Parameters
    ----------
    studies : iterable of str
        The registered studies a label or verdict names as its evidence.

    Returns
    -------
    tuple of str
        One sentence per listed study, empty when none is listed.

    Examples
    --------
    >>> from cleverly._reruns_pending import pending_limits
    >>> pending_limits(["canonical-tmle"])
    ()
    """
    return tuple(
        f"The committed run of the registered {study} study predates {RERUNS_PENDING[study]}, "
        "and its rerun is pending."
        for study in dict.fromkeys(studies)
        if study in RERUNS_PENDING
    )
