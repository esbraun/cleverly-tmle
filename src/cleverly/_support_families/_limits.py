"""The width limits of an outcome regression and the options that stay out of a key."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

#: The most columns per effective unit of an in-sample outcome regression that a point label
#: extends to: rows, clusters whose treatment shares differ, and either in the smallest treatment
#: group (:mod:`cleverly._design_width`). It is a tolerance and not a theorem: the largest
#: two-decimal ratio at which ``2 Phi(1.96 (1 - d/m)) - 1`` loses at most half a percentage point
#: of coverage. It comes from that formula, not from where a study cell failed.
#: A regression of a binary outcome keeps it also on four times its effective events, or non-events
#: where those are fewer: one column for 12.5 of them.
DESIGN_WIDTH_LIMIT: Final[float] = 0.02


#: The most columns per cluster when treatment shares do not differ between clusters, beside
#: :data:`DESIGN_WIDTH_LIMIT` on the rows. It is the size that was measured, not a derived number.
CLUSTER_WIDTH_CAP: Final[float] = 0.20


#: The most columns and the fewest rows of the studies of an in-sample learned rule and of the
#: optimal value. A rule learned and scored on the same rows is biased upward, which no ratio
#: describes, so a fit past this design says so beside its own reason.
LEARNED_RULE_DESIGN: Final[tuple[int, int]] = (6, 2000)


#: The constructor options that stay out of a key, each with a file that states the option. An
#: option here changes how a nuisance is fitted or how a run is seeded and scheduled, and a
#: study covers the target at every value. A row names a learner class only where it sets
#: ``learners``. ``g_bounds`` is not here: a fixed bound narrower than the one a row's studies
#: ran, and than ``"auto"``, makes the fit experimental through the truncation condition.
#: ``n_folds`` stays out of every key, but a repeated structural key holds the realized fold
#: count of its splits as ``outer_folds`` (``structural_key``, X165-F10b): the few-fold defect
#: of a structural fit was measured, so its repeated rows cover the fold count they measured.
OPTION_ALLOWLIST: Final[Mapping[str, str]] = {
    "outcome_learner": "src/cleverly/estimators/tmle.py",
    "treatment_learner": "src/cleverly/estimators/tmle.py",
    "missingness_learner": "src/cleverly/estimators/tmle.py",
    "intermediate_learner": "src/cleverly/estimators/tmle.py",
    "reduced_outcome_learner": "src/cleverly/estimators/iptw.py",
    "pseudo_learner": "docs/technical-reference/longitudinal-tmle.md",
    "censoring_learner": "docs/technical-reference/longitudinal-tmle.md",
    "n_folds": "docs/technical-reference/cv-tmle.md",
    "learner_folds": "docs/technical-reference/longitudinal-tmle.md",
    "random_state": "src/cleverly/estimators/tmle.py",
    "n_jobs": "src/cleverly/estimators/tmle.py",
    "run_id": "src/cleverly/estimators/tmle.py",
}
