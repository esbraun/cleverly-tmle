"""The measured few-cluster floors of ``LTMLE`` estimates, as plain rows.

``few-cluster-longitudinal-designs`` (X54 (l)) measured the rows of the plan means and their
contrasts, and ``few-cluster-longitudinal-msm`` those of the working-model coefficients.
:mod:`cleverly._inference_status` builds
:data:`~cleverly._inference_status.LONGITUDINAL_ESTIMAND_FLOORS` and its magnitude bounds from
them, and every reader uses those tables. A design is ``(nodes, levels, censoring, outcome)``, the
fields of :class:`~cleverly._inference_status.PanelDesign`. The tables are the studies'
``point-floors.csv`` and the bounds their pilots'
(``tests/unit/test_few_cluster_longitudinal_committed_record.py``).
"""

from __future__ import annotations

from typing import Final, Literal

__all__ = [
    "CATEGORICAL_KINDS",
    "ENTRY_RAISES",
    "FLOORS",
    "FOLLOW_BOUNDS",
    "MEASURED_KINDS",
    "MODEL_ENTRY_RAISES",
    "MODEL_FLOORS",
    "MODEL_FOLLOW_BOUNDS",
    "MODEL_KINDS",
    "MODEL_SHIFT_BOUNDS",
    "POLICY_KINDS",
    "SHIFT_BOUNDS",
    "UNMEASURED_ENTRIES",
    "UNMEASURED_MODEL_ENTRIES",
]

Design = tuple[
    int,
    int | Literal["continuous"],
    Literal["none", "censored"],
    Literal["end", "survival", "competing"],
]

#: The kinds of a categorical design's row, in column order.
CATEGORICAL_KINDS: Final[tuple[str, ...]] = (
    "contrast_always_never",
    "arm_mean_always_never",
    "contrast_static",
    "arm_mean_static",
    "rule_contrast",
    "rule_mean",
    "stochastic_contrast",
    "stochastic_mean",
)
#: The kinds of a continuous design's row, in column order.
POLICY_KINDS: Final[tuple[str, ...]] = ("policy_contrast", "policy_mean")

#: Each family's floors on each design, one per kind of the design's columns
#: (:data:`CATEGORICAL_KINDS`, or :data:`POLICY_KINDS` on a continuous design). ``None`` marks a
#: kind the design does not have: one binary node has no static plan but always and never.
FLOORS: Final[tuple[tuple[str, Design, tuple[int | None, ...]], ...]] = (
    ("ltmle_in_sample", (1, 2, "none", "end"), (6, 12, None, None, 6, 6, 6, 6)),
    ("ltmle_in_sample", (1, 2, "censored", "end"), (6, 6, None, None, 6, 6, 6, 6)),
    ("ltmle_in_sample", (1, 3, "none", "end"), (6, 6, 6, 6, 6, 6, 6, 6)),
    ("ltmle_in_sample", (1, 3, "censored", "end"), (6, 6, 6, 6, 6, 6, 6, 6)),
    ("ltmle_in_sample", (2, 2, "none", "end"), (6, 6, 6, 6, 6, 6, 6, 6)),
    ("ltmle_in_sample", (2, 2, "censored", "end"), (6, 6, 6, 6, 6, 6, 6, 6)),
    ("ltmle_in_sample", (2, 3, "none", "end"), (15, 30, 12, 12, 16, 20, 30, 6)),
    ("ltmle_in_sample", (2, 3, "censored", "end"), (19, 39, 16, 15, 30, 30, 39, 6)),
    ("ltmle_in_sample", (3, 2, "none", "end"), (11, 20, 11, 16, 10, 14, 16, 6)),
    ("ltmle_in_sample", (3, 2, "censored", "end"), (16, 30, 16, 20, 16, 30, 30, 6)),
    ("ltmle_in_sample", (3, 3, "none", "end"), (40, 40, 40, 40, 40, 39, 40, 10)),
    ("ltmle_in_sample", (3, 3, "censored", "end"), (40, 40, 40, 40, 40, 40, 40, 39)),
    ("ltmle_in_sample", (2, 2, "none", "survival"), (7, 8, 7, 6, 7, 7, 6, 6)),
    ("ltmle_in_sample", (2, 2, "censored", "survival"), (7, 8, 7, 7, 7, 7, 6, 6)),
    ("ltmle_in_sample", (2, 3, "none", "survival"), (9, 13, 9, 8, 17, 20, 13, 6)),
    ("ltmle_in_sample", (2, 3, "censored", "survival"), (12, 19, 12, 11, 30, 30, 16, 6)),
    ("ltmle_in_sample", (3, 2, "none", "survival"), (8, 11, 9, 12, 9, 17, 6, 6)),
    ("ltmle_in_sample", (3, 2, "censored", "survival"), (9, 19, 10, 30, 18, 30, 18, 6)),
    ("ltmle_in_sample", (3, 3, "none", "survival"), (40, 40, 40, 40, 40, 30, 40, 16)),
    ("ltmle_in_sample", (3, 3, "censored", "survival"), (40, 40, 40, 40, 40, 40, 40, 40)),
    ("ltmle_in_sample", (2, 2, "none", "competing"), (7, 12, 10, 12, 11, 12, 6, 6)),
    ("ltmle_in_sample", (2, 2, "censored", "competing"), (7, 13, 10, 13, 13, 13, 7, 6)),
    ("ltmle_in_sample", (2, 3, "none", "competing"), (7, 15, 7, 13, 39, 17, 8, 6)),
    ("ltmle_in_sample", (2, 3, "censored", "competing"), (9, 14, 7, 14, 39, 30, 16, 6)),
    ("ltmle_in_sample", (3, 2, "none", "competing"), (8, 13, 11, 13, 13, 13, 9, 6)),
    ("ltmle_in_sample", (3, 2, "censored", "competing"), (8, 13, 12, 13, 14, 14, 10, 6)),
    ("ltmle_in_sample", (3, 3, "none", "competing"), (40, 40, 40, 40, 40, 30, 40, 16)),
    ("ltmle_in_sample", (3, 3, "censored", "competing"), (40, 40, 40, 40, 40, 40, 40, 40)),
    ("ltmle_cross_fitted", (1, 2, "none", "end"), (5, 5, None, None, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (1, 2, "censored", "end"), (5, 5, None, None, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (1, 3, "none", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (1, 3, "censored", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "none", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "censored", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (2, 3, "none", "end"), (7, 20, 7, 5, 11, 12, 17, 5)),
    ("ltmle_cross_fitted", (2, 3, "censored", "end"), (11, 30, 9, 8, 17, 18, 20, 5)),
    ("ltmle_cross_fitted", (3, 2, "none", "end"), (5, 14, 6, 5, 6, 7, 10, 5)),
    ("ltmle_cross_fitted", (3, 2, "censored", "end"), (8, 17, 9, 10, 9, 11, 15, 5)),
    ("ltmle_cross_fitted", (3, 3, "none", "end"), (40, 40, 40, 30, 40, 20, 40, 14)),
    ("ltmle_cross_fitted", (3, 3, "censored", "end"), (40, 40, 40, 40, 40, 30, 40, 40)),
    ("ltmle_cross_fitted", (2, 2, "none", "survival"), (7, 7, 7, 6, 7, 7, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "censored", "survival"), (8, 8, 8, 7, 8, 7, 6, 5)),
    ("ltmle_cross_fitted", (2, 3, "none", "survival"), (11, 13, 11, 8, 17, 18, 11, 7)),
    ("ltmle_cross_fitted", (2, 3, "censored", "survival"), (14, 16, 14, 10, 30, 30, 14, 8)),
    ("ltmle_cross_fitted", (3, 2, "none", "survival"), (10, 10, 10, 9, 10, 10, 8, 6)),
    ("ltmle_cross_fitted", (3, 2, "censored", "survival"), (13, 17, 15, 13, 17, 17, 14, 9)),
    ("ltmle_cross_fitted", (3, 3, "none", "survival"), (40, 40, 40, 40, 40, 30, 40, 30)),
    ("ltmle_cross_fitted", (3, 3, "censored", "survival"), (40, 40, 40, 40, 40, 40, 40, 40)),
    ("ltmle_cross_fitted", (2, 2, "none", "competing"), (7, 12, 10, 12, 11, 12, 7, 5)),
    ("ltmle_cross_fitted", (2, 2, "censored", "competing"), (8, 13, 12, 13, 13, 13, 9, 6)),
    ("ltmle_cross_fitted", (2, 3, "none", "competing"), (10, 15, 11, 12, 30, 16, 10, 7)),
    ("ltmle_cross_fitted", (2, 3, "censored", "competing"), (13, 14, 13, 14, 39, 30, 13, 9)),
    ("ltmle_cross_fitted", (3, 2, "none", "competing"), (9, 13, 16, 13, 17, 14, 12, 6)),
    ("ltmle_cross_fitted", (3, 2, "censored", "competing"), (13, 13, 19, 13, 20, 17, 14, 9)),
    ("ltmle_cross_fitted", (3, 3, "none", "competing"), (40, 40, 40, 40, 40, 30, 40, 30)),
    ("ltmle_cross_fitted", (3, 3, "censored", "competing"), (40, 40, 40, 40, 40, 40, 40, 40)),
    ("ltmle_in_sample", (1, "continuous", "none", "end"), (6, 6)),
    ("ltmle_in_sample", (2, "continuous", "censored", "end"), (6, 6)),
    ("ltmle_cross_fitted", (1, "continuous", "none", "end"), (5, 5)),
    ("ltmle_cross_fitted", (2, "continuous", "censored", "end"), (5, 5)),
)

#: Each categorical design's follow-share bounds, of its rule kinds and of its stochastic kinds:
#: per count the smallest, over the measured regimens and size laws, of the 5th percentile of
#: the realized follow share, and the largest of those over the ladder. Both families read the
#: same draws, so they share a bound.
FOLLOW_BOUNDS: Final[dict[Design, tuple[float, float]]] = {
    (1, 2, "none", "end"): (0.39927771578601906, 0.4958247528413962),
    (1, 2, "censored", "end"): (0.3697767279455014, 0.4536355520093184),
    (1, 3, "none", "end"): (0.22024344112263577, 0.33146935376737197),
    (1, 3, "censored", "end"): (0.2032051282051282, 0.30409853458450314),
    (2, 2, "none", "end"): (0.17352845229467947, 0.2618639281778632),
    (2, 2, "censored", "end"): (0.14411003918021756, 0.21757533837327003),
    (2, 3, "none", "end"): (0.05576923076923077, 0.12736804625136047),
    (2, 3, "censored", "end"): (0.046007402559205976, 0.10547607550223291),
    (3, 2, "none", "end"): (0.07078602951218504, 0.1399324850605462),
    (3, 2, "censored", "end"): (0.05452727831324565, 0.10471713913899171),
    (3, 3, "none", "end"): (0.05512820512820513, 0.05010375280758753),
    (3, 3, "censored", "end"): (0.03916666666666667, 0.03718482147429269),
    (2, 2, "none", "survival"): (0.2850061059334242, 0.36441965200480286),
    (2, 2, "censored", "survival"): (0.2518910256410256, 0.3221517064237766),
    (2, 3, "none", "survival"): (0.1338440546917195, 0.21993547470878644),
    (2, 3, "censored", "survival"): (0.12176282051282052, 0.19535562954753719),
    (3, 2, "none", "survival"): (0.2373577465036968, 0.30662556155891774),
    (3, 2, "censored", "survival"): (0.20832873436350258, 0.267221265424916),
    (3, 3, "none", "survival"): (0.17663884170448338, 0.1816920295746568),
    (3, 3, "censored", "survival"): (0.15398138651127186, 0.16268695800602073),
    (2, 2, "none", "competing"): (0.28201311649063776, 0.36468140760747464),
    (2, 2, "censored", "competing"): (0.24996086412022542, 0.32311228465882486),
    (2, 3, "none", "competing"): (0.1371794871794872, 0.21888780382184134),
    (2, 3, "censored", "competing"): (0.1195347216468941, 0.19550200003164023),
    (3, 2, "none", "competing"): (0.2358974358974359, 0.3067420911191433),
    (3, 2, "censored", "competing"): (0.21052009456264775, 0.2680390392793441),
    (3, 3, "none", "competing"): (0.1782999845826267, 0.1822574524513572),
    (3, 3, "censored", "competing"): (0.15559951499739227, 0.16420331606075256),
}

#: Each continuous design's bound on the largest shift over the node's dose standard deviation:
#: the smallest, over the size laws and the ladder, of the ratio's 95th percentile.
SHIFT_BOUNDS: Final[dict[Design, float]] = {
    (1, "continuous", "none", "end"): 0.4782572359956551,
    (2, "continuous", "censored", "end"): 0.4785038025744964,
}

#: The kinds of a working model's row, in column order: one per link.
MODEL_KINDS: Final[tuple[str, ...]] = ("msm_identity", "msm_log", "msm_logit")

#: Each family's measured floors of a working model's coefficients on each design, one per link
#: (:data:`MODEL_KINDS`). ``_inference_status`` raises seven of them where another study measured a
#: higher floor for an estimate that a coefficient can equal.
MODEL_FLOORS: Final[tuple[tuple[str, Design, tuple[int, int, int]], ...]] = (
    ("ltmle_in_sample", (1, 2, "none", "end"), (6, 6, 6)),
    ("ltmle_in_sample", (1, 2, "censored", "end"), (6, 6, 7)),
    ("ltmle_in_sample", (1, 3, "none", "end"), (6, 6, 6)),
    ("ltmle_in_sample", (1, 3, "censored", "end"), (6, 6, 6)),
    ("ltmle_in_sample", (2, 2, "none", "end"), (6, 6, 6)),
    ("ltmle_in_sample", (2, 2, "censored", "end"), (6, 6, 6)),
    ("ltmle_in_sample", (2, 3, "none", "end"), (30, 30, 11)),
    ("ltmle_in_sample", (2, 3, "censored", "end"), (30, 30, 20)),
    ("ltmle_in_sample", (3, 2, "none", "end"), (20, 17, 9)),
    ("ltmle_in_sample", (3, 2, "censored", "end"), (30, 19, 14)),
    ("ltmle_in_sample", (3, 3, "none", "end"), (40, 40, 40)),
    ("ltmle_in_sample", (3, 3, "censored", "end"), (40, 40, 40)),
    ("ltmle_in_sample", (2, 2, "none", "survival"), (12, 12, 11)),
    ("ltmle_in_sample", (2, 2, "censored", "survival"), (12, 12, 12)),
    ("ltmle_in_sample", (2, 3, "none", "survival"), (30, 20, 20)),
    ("ltmle_in_sample", (2, 3, "censored", "survival"), (30, 30, 30)),
    ("ltmle_in_sample", (3, 2, "none", "survival"), (30, 30, 30)),
    ("ltmle_in_sample", (3, 2, "censored", "survival"), (30, 30, 30)),
    ("ltmle_in_sample", (3, 3, "none", "survival"), (40, 40, 40)),
    ("ltmle_in_sample", (3, 3, "censored", "survival"), (40, 40, 40)),
    ("ltmle_in_sample", (2, 2, "none", "competing"), (30, 30, 30)),
    ("ltmle_in_sample", (2, 2, "censored", "competing"), (39, 30, 30)),
    ("ltmle_in_sample", (2, 3, "none", "competing"), (40, 40, 40)),
    ("ltmle_in_sample", (2, 3, "censored", "competing"), (40, 40, 40)),
    ("ltmle_in_sample", (3, 2, "none", "competing"), (40, 40, 40)),
    ("ltmle_in_sample", (3, 2, "censored", "competing"), (40, 40, 40)),
    ("ltmle_in_sample", (3, 3, "none", "competing"), (40, 40, 40)),
    ("ltmle_in_sample", (3, 3, "censored", "competing"), (40, 40, 40)),
    ("ltmle_in_sample", (1, "continuous", "none", "end"), (6, 7, 6)),
    ("ltmle_in_sample", (2, "continuous", "censored", "end"), (6, 6, 6)),
    ("ltmle_cross_fitted", (1, 2, "none", "end"), (5, 5, 6)),
    ("ltmle_cross_fitted", (1, 2, "censored", "end"), (5, 5, 6)),
    ("ltmle_cross_fitted", (1, 3, "none", "end"), (5, 5, 5)),
    ("ltmle_cross_fitted", (1, 3, "censored", "end"), (5, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "none", "end"), (5, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "censored", "end"), (5, 6, 6)),
    ("ltmle_cross_fitted", (2, 3, "none", "end"), (19, 15, 8)),
    ("ltmle_cross_fitted", (2, 3, "censored", "end"), (20, 16, 8)),
    ("ltmle_cross_fitted", (3, 2, "none", "end"), (15, 10, 10)),
    ("ltmle_cross_fitted", (3, 2, "censored", "end"), (15, 8, 13)),
    ("ltmle_cross_fitted", (3, 3, "none", "end"), (40, 40, 40)),
    ("ltmle_cross_fitted", (3, 3, "censored", "end"), (40, 40, 40)),
    ("ltmle_cross_fitted", (2, 2, "none", "survival"), (11, 12, 11)),
    ("ltmle_cross_fitted", (2, 2, "censored", "survival"), (12, 12, 12)),
    ("ltmle_cross_fitted", (2, 3, "none", "survival"), (20, 20, 20)),
    ("ltmle_cross_fitted", (2, 3, "censored", "survival"), (30, 30, 30)),
    ("ltmle_cross_fitted", (3, 2, "none", "survival"), (30, 30, 30)),
    ("ltmle_cross_fitted", (3, 2, "censored", "survival"), (30, 30, 30)),
    ("ltmle_cross_fitted", (3, 3, "none", "survival"), (40, 40, 40)),
    ("ltmle_cross_fitted", (3, 3, "censored", "survival"), (40, 40, 40)),
    ("ltmle_cross_fitted", (2, 2, "none", "competing"), (30, 30, 30)),
    ("ltmle_cross_fitted", (2, 2, "censored", "competing"), (39, 30, 30)),
    ("ltmle_cross_fitted", (2, 3, "none", "competing"), (40, 40, 40)),
    ("ltmle_cross_fitted", (2, 3, "censored", "competing"), (40, 40, 40)),
    ("ltmle_cross_fitted", (3, 2, "none", "competing"), (40, 40, 40)),
    ("ltmle_cross_fitted", (3, 2, "censored", "competing"), (40, 40, 40)),
    ("ltmle_cross_fitted", (3, 3, "none", "competing"), (40, 40, 40)),
    ("ltmle_cross_fitted", (3, 3, "censored", "competing"), (40, 40, 40)),
    ("ltmle_cross_fitted", (1, "continuous", "none", "end"), (5, 6, 5)),
    ("ltmle_cross_fitted", (2, "continuous", "censored", "end"), (5, 5, 5)),
)

#: Entries of :data:`FLOORS` raised after the run, as ``(family, design, kind, floor)``. The run
#: predates the bound ratio and the omission reach (X340), and it counts a withheld interval as a
#: miss. On these designs the cumulative bound clips a true part of the population of a random plan.
#: The rule then withholds the mean in 6% to 23% of the draws at 39 clusters of equal size. That
#: cell fails the study's coverage test at 3,000 of the run's draws fitted on the shipped code, the
#: first look at which a cell can fail, so no count under 40 is a floor.
ENTRY_RAISES: Final[tuple[tuple[str, Design, str, int], ...]] = (
    ("ltmle_in_sample", (3, 3, "none", "end"), "stochastic_mean", 40),
    ("ltmle_in_sample", (3, 3, "censored", "end"), "stochastic_mean", 40),
    ("ltmle_cross_fitted", (3, 3, "none", "end"), "stochastic_mean", 40),
)

#: The entries of :data:`FLOORS` whose floor is measured on the shipped code, as
#: ``(family, design)`` and kinds: those under which an interval can carry the supported label
#: below 40 clusters (``G06`` and ``G07`` of the support table).
MEASURED_KINDS: Final[dict[tuple[str, Design], tuple[str, ...]]] = {
    ("ltmle_in_sample", (1, 2, "none", "end")): (
        "contrast_always_never",
        "arm_mean_always_never",
    ),
    ("ltmle_cross_fitted", (2, 2, "censored", "end")): (
        "contrast_always_never",
        "arm_mean_always_never",
    ),
}

#: Every other mean and contrast entry below 40, as ``(family, design, kind)``. They ship at 40.
#: Rule entries also await verification under the check for a constant treatment level.
#: The run predates two interval changes: the outcome limits of targeting that follow
#: the sample, and the bound on the error that an event-free node can hide. The bound widens
#: intervals, and the study's test of the upper end of the SE ratio can then fail at a count that
#: passed. A run on the shipped code replaces these entries.
UNMEASURED_ENTRIES: Final[frozenset[tuple[str, Design, str]]] = frozenset(
    (family, design, kind)
    for family, design, floors in FLOORS
    for kind, floor in zip(
        POLICY_KINDS if design in SHIFT_BOUNDS else CATEGORICAL_KINDS, floors, strict=True
    )
    if floor is not None
    and floor < 40
    and kind not in MEASURED_KINDS.get((family, design), ())
    and (family, design, kind) not in {entry[:3] for entry in ENTRY_RAISES}
)

#: Working-model entries raised above their measured floor after the run, in the layout of
#: :data:`MODEL_FLOORS`, ``None`` where the measured floor stands. The run predates the rule that
#: withholds the interval of a coefficient that fewer than three clusters decide, which it counts
#: as a miss. 100 committed draws of each affected count were refitted on the shipped code, and the
#: entry is the smallest count from which every later count still passes. They stand until the
#: affected counts are read again in full (``tests/canonical/reruns-pending.md``).
MODEL_ENTRY_RAISES: Final[tuple[tuple[str, Design, tuple[int | None, ...]], ...]] = (
    ("ltmle_in_sample", (1, 3, "none", "end"), (8, 8, 8)),
    ("ltmle_in_sample", (1, 3, "censored", "end"), (9, 9, 9)),
    ("ltmle_in_sample", (2, 2, "none", "end"), (8, 8, 8)),
    ("ltmle_in_sample", (2, 2, "censored", "end"), (14, 13, 14)),
    ("ltmle_in_sample", (2, 3, "none", "end"), (40, 40, 40)),
    ("ltmle_in_sample", (2, 3, "censored", "end"), (39, 39, 40)),
    ("ltmle_in_sample", (3, 2, "none", "end"), (None, None, 17)),
    ("ltmle_in_sample", (3, 2, "censored", "end"), (None, 20, 39)),
    ("ltmle_in_sample", (1, "continuous", "none", "end"), (7, None, 7)),
    ("ltmle_in_sample", (2, "continuous", "censored", "end"), (8, 8, 8)),
    ("ltmle_cross_fitted", (1, 2, "none", "end"), (8, 8, 8)),
    ("ltmle_cross_fitted", (1, 2, "censored", "end"), (10, 7, 8)),
    ("ltmle_cross_fitted", (1, 3, "none", "end"), (11, 11, 11)),
    ("ltmle_cross_fitted", (1, 3, "censored", "end"), (14, 16, 9)),
    ("ltmle_cross_fitted", (2, 2, "none", "end"), (14, 14, 9)),
    ("ltmle_cross_fitted", (2, 2, "censored", "end"), (19, 15, 12)),
    ("ltmle_cross_fitted", (2, 3, "none", "end"), (40, 40, 40)),
    ("ltmle_cross_fitted", (2, 3, "censored", "end"), (40, 40, 40)),
    ("ltmle_cross_fitted", (3, 2, "none", "end"), (40, 40, 40)),
    ("ltmle_cross_fitted", (3, 2, "censored", "end"), (39, 40, 39)),
    ("ltmle_cross_fitted", (2, 2, "censored", "survival"), (13, 13, 13)),
    ("ltmle_cross_fitted", (1, "continuous", "none", "end"), (7, 8, 7)),
    ("ltmle_cross_fitted", (2, "continuous", "censored", "end"), (13, 15, 12)),
)

#: Each categorical design's follow-share bounds of a rule and of a stochastic plan inside a
#: working model, read as :data:`FOLLOW_BOUNDS` over the plans of the measured model: one rule,
#: which works with the treatment mechanism, and one density.
MODEL_FOLLOW_BOUNDS: Final[dict[Design, tuple[float, float]]] = {
    (1, 2, "none", "end"): (0.47692307692307695, 0.4956829469477083),
    (1, 2, "censored", "end"): (0.43899454849204256, 0.4529049483772843),
    (1, 3, "none", "end"): (0.3211538461538462, 0.33103570718660186),
    (1, 3, "censored", "end"): (0.29633134474300893, 0.3040370907830757),
    (2, 2, "none", "end"): (0.2653525641025641, 0.262239457981167),
    (2, 2, "censored", "end"): (0.2176576659498448, 0.21701956244227477),
    (2, 3, "none", "end"): (0.1343954891161815, 0.1271751590532694),
    (2, 3, "censored", "end"): (0.11085043988269795, 0.10534714472320661),
    (3, 2, "none", "end"): (0.1435576923076923, 0.13992066907032175),
    (3, 2, "censored", "end"): (0.10700012123359849, 0.10490639557190264),
    (3, 3, "none", "end"): (0.05576923076923077, 0.04999163500023959),
    (3, 3, "censored", "end"): (0.039719742422607, 0.0370421929967661),
    (2, 2, "none", "survival"): (0.3595833333333333, 0.36551819690984394),
    (2, 2, "censored", "survival"): (0.3121474358974359, 0.32274554243736864),
    (2, 3, "none", "survival"): (0.2173076923076923, 0.22029650003703422),
    (2, 3, "censored", "survival"): (0.18985696960570508, 0.1957268743943971),
    (3, 2, "none", "survival"): (0.2942640547403283, 0.3068297840453799),
    (3, 2, "censored", "survival"): (0.25681014333046415, 0.2692978752486447),
    (3, 3, "none", "survival"): (0.17745275596347085, 0.18369949331162197),
    (3, 3, "censored", "survival"): (0.15547230590929748, 0.16189438570038714),
    (2, 2, "none", "competing"): (0.3546151443583199, 0.3647349998400741),
    (2, 2, "censored", "competing"): (0.3152042760575247, 0.3250209474015681),
    (2, 3, "none", "competing"): (0.21634910290325648, 0.2197163668449179),
    (2, 3, "censored", "competing"): (0.18974358974358974, 0.1960053001902916),
    (3, 2, "none", "competing"): (0.2942908024303373, 0.3053032361856856),
    (3, 2, "censored", "competing"): (0.2564248164666575, 0.2690769357755675),
    (3, 3, "none", "competing"): (0.17668293409827515, 0.18235310184597073),
    (3, 3, "censored", "competing"): (0.15565099033136204, 0.16207042589212534),
}

#: Each continuous design's bound on the shifts inside a working model, read as
#: :data:`SHIFT_BOUNDS`.
MODEL_SHIFT_BOUNDS: Final[dict[Design, float]] = {
    (1, "continuous", "none", "end"): 0.4782671054091784,
    (2, "continuous", "censored", "end"): 0.4787776025391269,
}


#: Direct working-model marks, separate from those inherited from the plan entries.
UNMEASURED_MODEL_ENTRIES: Final[frozenset[tuple[str, Design, str]]] = frozenset(
    {
        ("ltmle_cross_fitted", (1, 2, "censored", "end"), "msm_log"),
        ("ltmle_cross_fitted", (1, 2, "censored", "end"), "msm_logit"),
        ("ltmle_cross_fitted", (1, 3, "censored", "end"), "msm_log"),
        ("ltmle_cross_fitted", (1, 3, "censored", "end"), "msm_logit"),
        ("ltmle_cross_fitted", (1, 3, "none", "end"), "msm_log"),
        ("ltmle_cross_fitted", (1, 3, "none", "end"), "msm_logit"),
        ("ltmle_cross_fitted", (2, 2, "censored", "competing"), "msm_log"),
        ("ltmle_cross_fitted", (2, 2, "censored", "competing"), "msm_logit"),
        ("ltmle_cross_fitted", (2, 2, "censored", "end"), "msm_log"),
        ("ltmle_cross_fitted", (2, 2, "censored", "end"), "msm_logit"),
        ("ltmle_cross_fitted", (2, 2, "censored", "survival"), "msm_log"),
        ("ltmle_cross_fitted", (2, 2, "censored", "survival"), "msm_logit"),
        ("ltmle_cross_fitted", (2, 2, "none", "competing"), "msm_log"),
        ("ltmle_cross_fitted", (2, 2, "none", "competing"), "msm_logit"),
        ("ltmle_cross_fitted", (2, 2, "none", "end"), "msm_log"),
        ("ltmle_cross_fitted", (2, 2, "none", "end"), "msm_logit"),
        ("ltmle_cross_fitted", (2, 2, "none", "survival"), "msm_log"),
        ("ltmle_cross_fitted", (2, 2, "none", "survival"), "msm_logit"),
        ("ltmle_cross_fitted", (2, 3, "censored", "survival"), "msm_log"),
        ("ltmle_cross_fitted", (2, 3, "censored", "survival"), "msm_logit"),
        ("ltmle_cross_fitted", (2, 3, "none", "survival"), "msm_log"),
        ("ltmle_cross_fitted", (2, 3, "none", "survival"), "msm_logit"),
        ("ltmle_cross_fitted", (3, 2, "censored", "end"), "msm_logit"),
        ("ltmle_cross_fitted", (3, 2, "censored", "survival"), "msm_log"),
        ("ltmle_cross_fitted", (3, 2, "censored", "survival"), "msm_logit"),
        ("ltmle_cross_fitted", (3, 2, "none", "survival"), "msm_log"),
        ("ltmle_cross_fitted", (3, 2, "none", "survival"), "msm_logit"),
        ("ltmle_in_sample", (1, 2, "censored", "end"), "msm_log"),
        ("ltmle_in_sample", (1, 2, "censored", "end"), "msm_logit"),
        ("ltmle_in_sample", (1, 2, "none", "end"), "msm_log"),
        ("ltmle_in_sample", (1, 2, "none", "end"), "msm_logit"),
        ("ltmle_in_sample", (1, 3, "censored", "end"), "msm_log"),
        ("ltmle_in_sample", (1, 3, "censored", "end"), "msm_logit"),
        ("ltmle_in_sample", (1, 3, "none", "end"), "msm_log"),
        ("ltmle_in_sample", (1, 3, "none", "end"), "msm_logit"),
        ("ltmle_in_sample", (2, 2, "censored", "competing"), "msm_log"),
        ("ltmle_in_sample", (2, 2, "censored", "competing"), "msm_logit"),
        ("ltmle_in_sample", (2, 2, "censored", "end"), "msm_log"),
        ("ltmle_in_sample", (2, 2, "censored", "end"), "msm_logit"),
        ("ltmle_in_sample", (2, 2, "censored", "survival"), "msm_log"),
        ("ltmle_in_sample", (2, 2, "censored", "survival"), "msm_logit"),
        ("ltmle_in_sample", (2, 2, "none", "competing"), "msm_log"),
        ("ltmle_in_sample", (2, 2, "none", "competing"), "msm_logit"),
        ("ltmle_in_sample", (2, 2, "none", "end"), "msm_log"),
        ("ltmle_in_sample", (2, 2, "none", "end"), "msm_logit"),
        ("ltmle_in_sample", (2, 2, "none", "survival"), "msm_log"),
        ("ltmle_in_sample", (2, 2, "none", "survival"), "msm_logit"),
        ("ltmle_in_sample", (2, 3, "censored", "end"), "msm_log"),
        ("ltmle_in_sample", (2, 3, "censored", "survival"), "msm_log"),
        ("ltmle_in_sample", (2, 3, "censored", "survival"), "msm_logit"),
        ("ltmle_in_sample", (2, 3, "none", "survival"), "msm_log"),
        ("ltmle_in_sample", (2, 3, "none", "survival"), "msm_logit"),
        ("ltmle_in_sample", (3, 2, "censored", "end"), "msm_log"),
        ("ltmle_in_sample", (3, 2, "censored", "end"), "msm_logit"),
        ("ltmle_in_sample", (3, 2, "censored", "survival"), "msm_log"),
        ("ltmle_in_sample", (3, 2, "censored", "survival"), "msm_logit"),
        ("ltmle_in_sample", (3, 2, "none", "end"), "msm_log"),
        ("ltmle_in_sample", (3, 2, "none", "end"), "msm_logit"),
        ("ltmle_in_sample", (3, 2, "none", "survival"), "msm_log"),
        ("ltmle_in_sample", (3, 2, "none", "survival"), "msm_logit"),
    }
)
