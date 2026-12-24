"""The measured few-cluster floors of ``LTMLE`` estimates, as plain rows.

``few-cluster-longitudinal-designs`` (X54 (l)) measured each row.
:mod:`cleverly._inference_status` builds
:data:`~cleverly._inference_status.LONGITUDINAL_ESTIMAND_FLOORS` and its magnitude bounds from
them, and every reader uses those tables. A design is ``(nodes, levels, censoring, outcome)``, the
fields of :class:`~cleverly._inference_status.PanelDesign`. The tables are the study's
``point-floors.csv`` and the bounds its pilot's
(``tests/unit/test_few_cluster_longitudinal_committed_record.py``).
"""

from __future__ import annotations

from typing import Final, Literal

__all__ = ["CATEGORICAL_KINDS", "FLOORS", "FOLLOW_BOUNDS", "POLICY_KINDS", "SHIFT_BOUNDS"]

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
    ("ltmle_in_sample", (2, 3, "none", "end"), (6, 13, 6, 6, 9, 13, 13, 6)),
    ("ltmle_in_sample", (2, 3, "censored", "end"), (6, 17, 7, 8, 11, 17, 12, 6)),
    ("ltmle_in_sample", (3, 2, "none", "end"), (6, 15, 6, 11, 6, 6, 6, 6)),
    ("ltmle_in_sample", (3, 2, "censored", "end"), (8, 16, 7, 9, 10, 13, 16, 6)),
    ("ltmle_in_sample", (3, 3, "none", "end"), (40, 40, 40, 30, 40, 20, 40, 6)),
    ("ltmle_in_sample", (3, 3, "censored", "end"), (40, 40, 40, 40, 40, 30, 40, 30)),
    ("ltmle_in_sample", (2, 2, "none", "survival"), (6, 6, 6, 6, 7, 6, 6, 6)),
    ("ltmle_in_sample", (2, 2, "censored", "survival"), (6, 6, 6, 6, 6, 6, 6, 6)),
    ("ltmle_in_sample", (2, 3, "none", "survival"), (6, 10, 6, 6, 13, 12, 6, 6)),
    ("ltmle_in_sample", (2, 3, "censored", "survival"), (8, 11, 7, 6, 18, 17, 11, 6)),
    ("ltmle_in_sample", (3, 2, "none", "survival"), (7, 8, 7, 7, 8, 8, 6, 6)),
    ("ltmle_in_sample", (3, 2, "censored", "survival"), (8, 9, 8, 12, 8, 18, 6, 6)),
    ("ltmle_in_sample", (3, 3, "none", "survival"), (40, 40, 40, 39, 40, 18, 40, 11)),
    ("ltmle_in_sample", (3, 3, "censored", "survival"), (40, 40, 40, 40, 40, 39, 40, 39)),
    ("ltmle_in_sample", (2, 2, "none", "competing"), (6, 6, 6, 6, 8, 6, 6, 6)),
    ("ltmle_in_sample", (2, 2, "censored", "competing"), (6, 9, 6, 9, 8, 9, 6, 6)),
    ("ltmle_in_sample", (2, 3, "none", "competing"), (6, 6, 6, 6, 30, 6, 6, 6)),
    ("ltmle_in_sample", (2, 3, "censored", "competing"), (6, 8, 6, 6, 39, 16, 6, 6)),
    ("ltmle_in_sample", (3, 2, "none", "competing"), (7, 7, 7, 7, 7, 7, 6, 6)),
    ("ltmle_in_sample", (3, 2, "censored", "competing"), (7, 7, 7, 6, 8, 6, 7, 6)),
    ("ltmle_in_sample", (3, 3, "none", "competing"), (40, 40, 40, 39, 40, 20, 40, 11)),
    ("ltmle_in_sample", (3, 3, "censored", "competing"), (40, 40, 40, 40, 40, 30, 40, 30)),
    ("ltmle_cross_fitted", (1, 2, "none", "end"), (5, 5, None, None, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (1, 2, "censored", "end"), (5, 5, None, None, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (1, 3, "none", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (1, 3, "censored", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "none", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "censored", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (2, 3, "none", "end"), (6, 12, 6, 5, 9, 9, 6, 5)),
    ("ltmle_cross_fitted", (2, 3, "censored", "end"), (7, 11, 7, 5, 10, 11, 10, 5)),
    ("ltmle_cross_fitted", (3, 2, "none", "end"), (5, 5, 5, 5, 5, 5, 5, 5)),
    ("ltmle_cross_fitted", (3, 2, "censored", "end"), (7, 8, 7, 7, 8, 8, 7, 5)),
    ("ltmle_cross_fitted", (3, 3, "none", "end"), (40, 40, 40, 30, 40, 10, 40, 11)),
    ("ltmle_cross_fitted", (3, 3, "censored", "end"), (40, 40, 40, 40, 40, 20, 40, 40)),
    ("ltmle_cross_fitted", (2, 2, "none", "survival"), (6, 5, 6, 5, 7, 5, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "censored", "survival"), (7, 6, 6, 6, 7, 6, 5, 5)),
    ("ltmle_cross_fitted", (2, 3, "none", "survival"), (9, 9, 9, 7, 13, 13, 9, 5)),
    ("ltmle_cross_fitted", (2, 3, "censored", "survival"), (11, 12, 9, 9, 18, 18, 11, 7)),
    ("ltmle_cross_fitted", (3, 2, "none", "survival"), (9, 8, 9, 7, 8, 8, 8, 5)),
    ("ltmle_cross_fitted", (3, 2, "censored", "survival"), (11, 11, 13, 10, 12, 11, 10, 8)),
    ("ltmle_cross_fitted", (3, 3, "none", "survival"), (40, 40, 40, 39, 40, 20, 40, 30)),
    ("ltmle_cross_fitted", (3, 3, "censored", "survival"), (40, 40, 40, 40, 40, 39, 40, 40)),
    ("ltmle_cross_fitted", (2, 2, "none", "competing"), (6, 8, 6, 8, 7, 8, 5, 5)),
    ("ltmle_cross_fitted", (2, 2, "censored", "competing"), (7, 6, 7, 6, 8, 6, 5, 5)),
    ("ltmle_cross_fitted", (2, 3, "none", "competing"), (9, 9, 9, 6, 20, 10, 8, 5)),
    ("ltmle_cross_fitted", (2, 3, "censored", "competing"), (11, 11, 11, 8, 39, 16, 11, 7)),
    ("ltmle_cross_fitted", (3, 2, "none", "competing"), (8, 8, 8, 7, 10, 8, 8, 5)),
    ("ltmle_cross_fitted", (3, 2, "censored", "competing"), (11, 10, 12, 10, 14, 12, 10, 8)),
    ("ltmle_cross_fitted", (3, 3, "none", "competing"), (40, 40, 40, 39, 40, 20, 40, 30)),
    ("ltmle_cross_fitted", (3, 3, "censored", "competing"), (40, 40, 40, 40, 40, 30, 40, 40)),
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
