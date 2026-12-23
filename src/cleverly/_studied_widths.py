"""The wide regressions that the studies of each in-sample longitudinal row ran and passed.

``tests/studies/longitudinal_width_counts.py`` derives each design from 2,000 draws of the row's
own cells, and ``tests/unit/test_design_width_studies.py`` checks the two against each other. Only a
cell that passed its calibration for a kind of interval gives a design for that kind.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from ._design_width import Role, StudiedDesign, WidthUnit

if TYPE_CHECKING:
    from ._support import Kind, TargetInterval

__all__ = ["CONCENTRATED_LIMIT", "LONGITUDINAL_DESIGNS", "width_limits"]


def _designs(
    kind: Kind,
    interval: TargetInterval,
    *designs: tuple[Role, WidthUnit, int, int, int, float],
) -> tuple[StudiedDesign, ...]:
    """The designs of one kind: role, unit, first visit, first horizon, columns and units."""
    return tuple(
        StudiedDesign(columns, units, unit, kind, interval, role, visit, horizon)
        for role, unit, visit, horizon, columns, units in designs
    )


#: By support row. A row that is not here ran no regression past a limit, or none that passed.
LONGITUDINAL_DESIGNS: Final[Mapping[str, tuple[StudiedDesign, ...]]] = MappingProxyType(
    {
        "G01": (
            *_designs(
                "band",
                "wald",
                ("outcome", "events", 2, 2, 3, 88),
                ("outcome", "plan_rows", 2, 2, 3, 72),
            ),
            *_designs(
                "bootstrap",
                "percentile",
                ("outcome", "events", 2, 2, 3, 28),
                ("outcome", "plan_rows", 2, 2, 3, 32),
            ),
            *_designs(
                "derived",
                "wald",
                ("outcome", "events", 2, 2, 3, 84),
                ("outcome", "plan_rows", 2, 2, 3, 69),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 2, 3, 88),
                ("outcome", "plan_rows", 2, 2, 3, 72),
            ),
        ),
        "G05.in_sample": (
            *_designs(
                "bootstrap",
                "percentile",
                ("outcome", "events", 2, 2, 3, 60),
                ("outcome", "plan_rows", 2, 2, 3, 52),
            ),
        ),
        "G06": (
            *_designs(
                "wald_t",
                "wald",
                ("outcome", "events", 1, 1, 2, 76),
                ("outcome", "plan_rows", 1, 1, 2, 66),
            ),
        ),
        "G08.in_sample": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "level_rows", 2, 2, 3, 126),
                ("outcome", "plan_rows", 2, 2, 3, 126),
                ("outcome", "plan_rows", 2, 2, 63, 2000),
            ),
        ),
        "G11": (
            *_designs(
                "band",
                "wald",
                ("outcome", "events", 2, 2, 3, 52),
                ("outcome", "plan_rows", 2, 2, 3, 43),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 2, 3, 52),
                ("outcome", "plan_rows", 2, 2, 3, 44),
            ),
        ),
        "G11.nodes4": (
            *_designs(
                "bootstrap",
                "percentile",
                ("outcome", "events", 1, 2, 3, 109.17),
                ("outcome", "events", 2, 2, 3, 40),
                ("outcome", "events", 4, 4, 3, 12),
                ("outcome", "plan_rows", 2, 2, 3, 105),
                ("outcome", "plan_rows", 3, 4, 3, 64),
                ("outcome", "plan_rows", 4, 4, 3, 36),
            ),
            *_designs(
                "derived",
                "wald",
                ("outcome", "events", 3, 4, 3, 126.3),
                ("outcome", "events", 4, 4, 3, 28),
                ("outcome", "plan_rows", 3, 4, 3, 144),
                ("outcome", "plan_rows", 4, 4, 3, 85),
            ),
            *_designs(
                "restricted_mean",
                "percentile",
                ("outcome", "events", 1, 1, 3, 44),
                ("outcome", "events", 2, 2, 3, 28),
                ("outcome", "events", 3, 3, 3, 16),
                ("outcome", "events", 4, 4, 3, 12),
                ("outcome", "plan_rows", 2, 2, 3, 98),
                ("outcome", "plan_rows", 3, 3, 3, 64),
                ("outcome", "plan_rows", 4, 4, 3, 36),
            ),
            *_designs(
                "restricted_mean",
                "wald",
                ("outcome", "events", 1, 1, 3, 104),
                ("outcome", "events", 2, 2, 3, 96),
                ("outcome", "events", 3, 3, 3, 52),
                ("outcome", "events", 4, 4, 3, 28),
                ("outcome", "plan_rows", 3, 3, 3, 144),
                ("outcome", "plan_rows", 4, 4, 3, 85),
            ),
            *_designs(
                "restricted_mean_difference",
                "wald",
                ("outcome", "events", 1, 1, 3, 104),
                ("outcome", "events", 2, 2, 3, 96),
                ("outcome", "events", 3, 3, 3, 52),
                ("outcome", "events", 4, 4, 3, 28),
                ("outcome", "plan_rows", 3, 3, 3, 144),
                ("outcome", "plan_rows", 4, 4, 3, 85),
            ),
        ),
        "G14.competing": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 1, 4, 7, 325.98),
                ("outcome", "events", 2, 2, 2, 60),
                ("outcome", "events", 2, 4, 7, 214.4),
                ("outcome", "events", 3, 4, 7, 111.16),
                ("outcome", "events", 4, 4, 7, 32),
            ),
        ),
        "G14.continuous_time": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 4, 4, 7, 276),
            ),
        ),
        "G14.survival": (
            *_designs(
                "band",
                "wald",
                ("outcome", "events", 1, 1, 7, 264),
                ("outcome", "events", 2, 2, 7, 220),
                ("outcome", "events", 3, 3, 7, 196),
                ("outcome", "events", 4, 4, 7, 172),
                ("outcome", "events", 5, 5, 7, 132),
            ),
            *_designs(
                "restricted_mean_difference",
                "wald",
                ("outcome", "events", 1, 1, 7, 264),
                ("outcome", "events", 2, 2, 7, 220),
                ("outcome", "events", 3, 3, 7, 196),
                ("outcome", "events", 4, 4, 7, 172),
                ("outcome", "events", 5, 5, 7, 132),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 5, 5, 7, 144),
            ),
        ),
        "G14.three_arm": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 3, 15, 437.23),
                ("outcome", "events", 3, 3, 23, 164),
                ("outcome", "plan_rows", 2, 3, 15, 448),
                ("outcome", "plan_rows", 3, 3, 23, 348),
            ),
        ),
        "G16": (
            *_designs(
                "wald_t",
                "wald",
                ("outcome", "events", 5, 5, 7, 208),
                ("outcome", "plan_clusters", 1, 5, 7, 22.68),
                ("outcome", "plan_clusters", 2, 5, 7, 21.75),
                ("outcome", "plan_clusters", 3, 5, 7, 20.57),
                ("outcome", "plan_clusters", 4, 5, 7, 19.37),
                ("outcome", "plan_clusters", 5, 5, 7, 18.16),
                ("outcome", "plan_equal_clusters", 1, 5, 7, 24.42),
            ),
        ),
        "G18.policy": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 5, 47, 1575.92),
                ("outcome", "events", 4, 5, 47, 905.57),
                ("outcome", "events", 5, 5, 47, 364),
                ("outcome", "level_rows", 1, 5, 7, 94),
                ("outcome", "level_rows", 2, 5, 7, 76),
                ("outcome", "level_rows", 3, 5, 7, 66),
                ("outcome", "level_rows", 4, 5, 7, 52),
                ("outcome", "level_rows", 5, 5, 7, 40),
                ("outcome", "plan_rows", 1, 5, 47, 2000),
                ("outcome", "plan_rows", 2, 5, 47, 1622),
                ("outcome", "plan_rows", 3, 5, 47, 1329),
                ("outcome", "plan_rows", 4, 5, 47, 1089),
                ("outcome", "plan_rows", 5, 5, 47, 887),
            ),
        ),
        "G18.stochastic": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 5, 5, 15, 368),
            ),
        ),
        "G19": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 2, 3, 88),
                ("outcome", "plan_rows", 2, 2, 3, 71),
            ),
        ),
        "G27": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 3, 5, 196),
            ),
        ),
        "G28.d2.gcomp": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "level_rows", 2, 2, 6, 212),
                ("outcome", "plan_rows", 2, 2, 6, 197),
            ),
        ),
        "G28.g.gcomp": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "plan_rows", 3, 3, 5, 146),
            ),
        ),
        "G29.g3": (
            *_designs(
                "wald",
                "wald",
                ("hazard", "events", 2, 2, 5, 216),
                ("hazard", "events", 2, 4, 5, 212),
                ("hazard", "events", 3, 4, 7, 140),
                ("hazard", "events", 4, 4, 9, 84),
            ),
        ),
        "G30.competing": (
            *_designs(
                "wald",
                "wald",
                ("hazard", "events", 1, 4, 15, 268),
                ("hazard", "events", 2, 4, 15, 232),
                ("hazard", "events", 3, 4, 15, 208),
                ("hazard", "events", 4, 4, 15, 156),
            ),
        ),
        "G31.clustered": (
            *_designs(
                "wald_t",
                "wald",
                ("hazard", "level_clusters", 1, 5, 4, 22.11),
                ("hazard", "level_clusters", 2, 5, 4, 21.16),
                ("hazard", "level_clusters", 3, 5, 4, 19.89),
                ("hazard", "level_clusters", 4, 5, 4, 18.95),
                ("hazard", "level_clusters", 5, 5, 4, 17.47),
                ("hazard", "risk_clusters", 1, 5, 5, 25),
                ("hazard", "risk_clusters", 2, 5, 5, 24.8),
                ("hazard", "risk_clusters", 3, 5, 5, 24.48),
                ("hazard", "risk_clusters", 4, 5, 5, 23.96),
                ("hazard", "risk_clusters", 5, 5, 5, 23.13),
            ),
        ),
        "G31.clustered_per_horizon": (
            *_designs(
                "wald_t",
                "wald",
                ("hazard", "level_clusters", 1, 5, 4, 22.49),
                ("hazard", "level_clusters", 2, 5, 4, 21.44),
                ("hazard", "level_clusters", 3, 5, 4, 20.16),
                ("hazard", "level_clusters", 4, 5, 4, 19.22),
                ("hazard", "level_clusters", 5, 5, 4, 18.14),
                ("hazard", "risk_clusters", 1, 5, 5, 25),
                ("hazard", "risk_clusters", 2, 5, 5, 24.8),
                ("hazard", "risk_clusters", 3, 5, 5, 24.43),
                ("hazard", "risk_clusters", 4, 5, 5, 23.93),
                ("hazard", "risk_clusters", 5, 5, 5, 23.22),
            ),
        ),
        "G31.competing": (
            *_designs(
                "wald",
                "wald",
                ("hazard", "events", 1, 4, 15, 280),
                ("hazard", "events", 2, 4, 15, 240),
                ("hazard", "events", 3, 4, 15, 196),
                ("hazard", "events", 4, 4, 15, 168),
            ),
        ),
        "G31.isotonic": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 2, 3, 52),
                ("outcome", "plan_rows", 2, 2, 3, 40),
            ),
        ),
        "G37.in_sample": (
            *_designs(
                "band",
                "wald",
                ("outcome", "events", 3, 3, 863, 7068),
                ("outcome", "level_rows", 2, 2, 17, 840),
                ("outcome", "level_rows", 3, 3, 107, 374),
                ("outcome", "plan_rows", 3, 3, 863, 6851),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 3, 863, 7068),
                ("outcome", "level_rows", 2, 2, 17, 843),
                ("outcome", "level_rows", 2, 3, 17, 840),
                ("outcome", "level_rows", 3, 3, 107, 374),
                ("outcome", "plan_rows", 3, 3, 863, 6851),
            ),
        ),
        "G45.mean_model": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 3, 2, 73.22),
                ("outcome", "events", 3, 3, 2, 28),
            ),
        ),
        "G46.sdr.sdr_binary_k3": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 3, 3, 140),
                ("outcome", "plan_rows", 3, 3, 3, 145),
            ),
        ),
        "G46.sdr.sdr_categorical_k5": (
            *_designs(
                "bootstrap_bca",
                "bca",
                ("outcome", "events", 5, 5, 5, 76),
                ("outcome", "plan_rows", 5, 5, 5, 181),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 5, 5, 5, 48),
                ("outcome", "plan_rows", 5, 5, 5, 119),
            ),
        ),
        "G46.tmle.binary_k3": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 3, 3, 140),
                ("outcome", "plan_rows", 3, 3, 3, 138),
            ),
        ),
        "G46.tmle.categorical_k5": (
            *_designs(
                "bootstrap_bca",
                "bca",
                ("outcome", "events", 5, 5, 5, 76),
                ("outcome", "plan_rows", 5, 5, 5, 179),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 5, 5, 5, 44),
                ("outcome", "plan_rows", 5, 5, 5, 117),
            ),
        ),
        "G49.in_sample": (
            *_designs(
                "wald",
                "wald",
                ("hazard", "risk_rows", 3, 3, 7, 237),
            ),
        ),
        "G57": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 4, 4, 4, 176),
                ("outcome", "plan_rows", 4, 4, 4, 184),
            ),
        ),
        "G63.held.competing": (
            *_designs(
                "band",
                "wald",
                ("continuation", "events", 1, 2, 7, 346.99),
                ("continuation", "events", 2, 3, 7, 202.43),
                ("continuation", "events", 3, 4, 7, 55.93),
                ("continuation", "plan_rows", 3, 4, 7, 306.03),
                ("hazard", "events", 1, 1, 3, 128),
            ),
            *_designs(
                "wald",
                "wald",
                ("continuation", "events", 1, 4, 7, 339.8),
                ("continuation", "events", 2, 3, 7, 195.66),
                ("continuation", "events", 3, 4, 7, 61.98),
                ("continuation", "plan_rows", 3, 4, 7, 306.03),
                ("hazard", "events", 1, 1, 3, 136),
                ("hazard", "events", 1, 2, 3, 128),
            ),
        ),
        "G63.held.in_sample": (
            *_designs(
                "band",
                "wald",
                ("continuation", "events", 3, 4, 7, 277.51),
                ("continuation", "events", 4, 5, 7, 117.82),
                ("continuation", "plan_rows", 4, 5, 7, 306),
                ("hazard", "events", 1, 1, 3, 132),
            ),
            *_designs(
                "wald",
                "wald",
                ("continuation", "events", 3, 4, 7, 271.3),
                ("continuation", "events", 3, 5, 7, 269.61),
                ("continuation", "events", 4, 5, 7, 120.24),
                ("continuation", "plan_rows", 4, 5, 7, 302),
                ("hazard", "events", 1, 1, 3, 136),
                ("hazard", "events", 1, 4, 3, 132),
                ("hazard", "events", 1, 5, 3, 124),
            ),
        ),
        "G63.held.mtp": (
            *_designs(
                "wald",
                "wald",
                ("continuation", "events", 3, 4, 23, 727.31),
                ("continuation", "events", 4, 5, 23, 266.88),
                ("continuation", "level_rows", 3, 4, 7, 278.68),
                ("continuation", "level_rows", 3, 5, 7, 275.64),
                ("continuation", "level_rows", 4, 5, 7, 198),
                ("hazard", "events", 1, 1, 4, 112),
                ("hazard", "events", 1, 4, 4, 96),
                ("hazard", "events", 5, 5, 5, 232),
            ),
        ),
        "G63.multinode.in_sample": (
            *_designs(
                "band",
                "wald",
                ("continuation", "events", 1, 2, 7, 209.22),
                ("continuation", "events", 2, 3, 7, 37.85),
                ("continuation", "events", 2, 3, 31, 1517.83),
                ("continuation", "level_rows", 2, 3, 7, 129),
                ("continuation", "plan_rows", 2, 3, 7, 200),
                ("continuation", "plan_rows", 2, 3, 31, 1225),
            ),
            *_designs(
                "wald",
                "wald",
                ("continuation", "events", 1, 2, 7, 239.7),
                ("continuation", "events", 1, 3, 7, 226.74),
                ("continuation", "events", 2, 3, 7, 47.86),
                ("continuation", "events", 2, 3, 31, 1508.78),
                ("continuation", "level_rows", 2, 3, 7, 129),
                ("continuation", "plan_rows", 2, 3, 7, 203),
                ("continuation", "plan_rows", 2, 3, 31, 1220),
            ),
        ),
        "G67.linearized_in_sample_brr": (
            *_designs(
                "wald_t",
                "wald",
                ("outcome", "plan_clusters", 1, 2, 7, 55.31),
                ("outcome", "plan_clusters", 2, 2, 4, 44.83),
            ),
        ),
        "G67.refit_in_sample_brr": (
            *_designs(
                "wald_t",
                "wald",
                ("outcome", "plan_clusters", 1, 2, 7, 55.18),
                ("outcome", "plan_clusters", 2, 2, 4, 44.52),
            ),
        ),
        "G67.refit_in_sample_jkn": (
            *_designs(
                "wald_t",
                "wald",
                ("outcome", "plan_clusters", 1, 2, 7, 55.18),
                ("outcome", "plan_clusters", 2, 2, 4, 44.52),
            ),
        ),
    }
)

_WIDTH_LIMIT: Final[str] = (
    "The studies also passed with some outcome or hazard models of more than one column per 50 "
    "rows or per 12.5 events. A fit reads supported past those limits only with no more columns, "
    "and no fewer rows, events or clusters, than those models had at that visit or an earlier one."
)
_EARLY_LIMIT: Final[str] = (
    "For a wide model at a visit before the estimate's own, the evidence is the interval of that "
    "later estimate."
)
#: The loss that no count of rows or events shows.
CONCENTRATED_LIMIT: Final[str] = (
    "When a few people whose outcome is uncertain hold most of its variance, the interval of an "
    "in-sample fit can be too narrow inside the limits on columns too."
)


def width_limits(row: str) -> tuple[str, ...]:
    """What the limits of an in-sample row with studied designs say about its width."""
    designs = LONGITUDINAL_DESIGNS.get(row, ())
    if not designs:
        return ()
    early = any(
        item.role == "continuation"
        or (item.visit is not None and item.horizon is not None and item.visit < item.horizon)
        for item in designs
    )
    return (_WIDTH_LIMIT, *((_EARLY_LIMIT,) if early else ()))
