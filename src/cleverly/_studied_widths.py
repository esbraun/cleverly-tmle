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
                ("outcome", "plan_rows", 2, 2, 3, 71),
            ),
            *_designs(
                "bootstrap",
                "percentile",
                ("outcome", "events", 2, 2, 3, 32),
                ("outcome", "plan_rows", 2, 2, 3, 31),
            ),
            *_designs(
                "derived",
                "wald",
                ("outcome", "events", 2, 2, 3, 88),
                ("outcome", "plan_rows", 2, 2, 3, 71),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 2, 3, 88),
                ("outcome", "plan_rows", 2, 2, 3, 71),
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
                ("outcome", "level_rows", 2, 2, 3, 125),
                ("outcome", "plan_rows", 2, 2, 3, 127),
                ("outcome", "plan_rows", 2, 2, 63, 2000),
            ),
        ),
        "G11": (
            *_designs(
                "band",
                "wald",
                ("outcome", "events", 2, 2, 3, 52),
                ("outcome", "plan_rows", 2, 2, 3, 44),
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
                ("outcome", "events", 2, 2, 3, 32),
                ("outcome", "events", 4, 4, 3, 12),
                ("outcome", "plan_rows", 2, 2, 3, 105),
                ("outcome", "plan_rows", 2, 4, 3, 101),
                ("outcome", "plan_rows", 3, 4, 3, 58),
                ("outcome", "plan_rows", 4, 4, 3, 38),
            ),
            *_designs(
                "derived",
                "wald",
                ("outcome", "events", 3, 4, 3, 119.03),
                ("outcome", "events", 4, 4, 3, 32),
                ("outcome", "plan_rows", 3, 4, 3, 144),
                ("outcome", "plan_rows", 4, 4, 3, 85),
            ),
            *_designs(
                "restricted_mean",
                "percentile",
                ("outcome", "events", 1, 1, 3, 36),
                ("outcome", "events", 2, 2, 3, 16),
                ("outcome", "events", 4, 4, 3, 12),
                ("outcome", "plan_rows", 2, 2, 3, 101),
                ("outcome", "plan_rows", 3, 3, 3, 58),
                ("outcome", "plan_rows", 4, 4, 3, 36),
            ),
            *_designs(
                "restricted_mean",
                "wald",
                ("outcome", "events", 1, 1, 3, 100),
                ("outcome", "events", 2, 2, 3, 96),
                ("outcome", "events", 3, 3, 3, 56),
                ("outcome", "events", 4, 4, 3, 28),
                ("outcome", "plan_rows", 3, 3, 3, 143),
                ("outcome", "plan_rows", 4, 4, 3, 85),
            ),
            *_designs(
                "restricted_mean_difference",
                "wald",
                ("outcome", "events", 1, 1, 3, 100),
                ("outcome", "events", 2, 2, 3, 96),
                ("outcome", "events", 3, 3, 3, 56),
                ("outcome", "events", 4, 4, 3, 28),
                ("outcome", "plan_rows", 3, 3, 3, 143),
                ("outcome", "plan_rows", 4, 4, 3, 85),
            ),
        ),
        "G14.competing": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 1, 4, 7, 339.17),
                ("outcome", "events", 2, 2, 2, 60),
                ("outcome", "events", 2, 4, 7, 210.74),
                ("outcome", "events", 3, 4, 7, 111.16),
                ("outcome", "events", 4, 4, 7, 36),
            ),
        ),
        "G14.continuous_time": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 4, 4, 7, 280),
            ),
        ),
        "G14.survival": (
            *_designs(
                "band",
                "wald",
                ("outcome", "events", 1, 1, 7, 264),
                ("outcome", "events", 2, 2, 7, 224),
                ("outcome", "events", 3, 3, 7, 200),
                ("outcome", "events", 4, 4, 7, 164),
                ("outcome", "events", 5, 5, 7, 132),
            ),
            *_designs(
                "restricted_mean_difference",
                "wald",
                ("outcome", "events", 1, 1, 7, 264),
                ("outcome", "events", 2, 2, 7, 224),
                ("outcome", "events", 3, 3, 7, 200),
                ("outcome", "events", 4, 4, 7, 164),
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
                ("outcome", "events", 2, 3, 15, 432.61),
                ("outcome", "events", 3, 3, 23, 164),
                ("outcome", "plan_rows", 2, 3, 15, 448),
                ("outcome", "plan_rows", 3, 3, 23, 348),
            ),
        ),
        "G16": (
            *_designs(
                "wald_t",
                "wald",
                ("outcome", "events", 5, 5, 7, 204),
                ("outcome", "plan_clusters", 1, 5, 7, 22.68),
                ("outcome", "plan_clusters", 2, 5, 7, 21.69),
                ("outcome", "plan_clusters", 3, 5, 7, 20.38),
                ("outcome", "plan_clusters", 4, 5, 7, 19.28),
                ("outcome", "plan_clusters", 5, 5, 7, 17.87),
                ("outcome", "plan_equal_clusters", 1, 5, 7, 24.46),
            ),
        ),
        "G18.policy": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 5, 47, 1587.08),
                ("outcome", "events", 4, 5, 47, 908.15),
                ("outcome", "events", 5, 5, 47, 364),
                ("outcome", "level_rows", 1, 5, 7, 96),
                ("outcome", "level_rows", 2, 5, 7, 79),
                ("outcome", "level_rows", 3, 5, 7, 64),
                ("outcome", "level_rows", 4, 5, 7, 50),
                ("outcome", "level_rows", 5, 5, 7, 37),
                ("outcome", "plan_rows", 1, 5, 47, 2000),
                ("outcome", "plan_rows", 2, 5, 47, 1625),
                ("outcome", "plan_rows", 3, 5, 47, 1348),
                ("outcome", "plan_rows", 4, 5, 47, 1098),
                ("outcome", "plan_rows", 5, 5, 47, 875),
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
                ("outcome", "plan_rows", 2, 2, 3, 74),
            ),
        ),
        "G27": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 3, 5, 192),
            ),
        ),
        "G28.d2.gcomp": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "level_rows", 2, 2, 6, 210),
                ("outcome", "plan_rows", 2, 2, 6, 198),
            ),
        ),
        "G28.g.gcomp": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "plan_rows", 3, 3, 5, 144),
            ),
        ),
        "G29.g3": (
            *_designs(
                "wald",
                "wald",
                ("hazard", "events", 2, 2, 5, 212),
                ("hazard", "events", 2, 4, 5, 204),
                ("hazard", "events", 3, 4, 7, 140),
                ("hazard", "events", 4, 4, 9, 88),
            ),
        ),
        "G30.competing": (
            *_designs(
                "wald",
                "wald",
                ("hazard", "events", 1, 4, 15, 268),
                ("hazard", "events", 2, 4, 15, 236),
                ("hazard", "events", 3, 4, 15, 196),
                ("hazard", "events", 4, 4, 15, 160),
            ),
        ),
        "G31.clustered": (
            *_designs(
                "wald_t",
                "wald",
                ("hazard", "level_clusters", 1, 5, 4, 22.42),
                ("hazard", "level_clusters", 2, 5, 4, 21.34),
                ("hazard", "level_clusters", 3, 5, 4, 20.56),
                ("hazard", "level_clusters", 4, 5, 4, 19.14),
                ("hazard", "level_clusters", 5, 5, 4, 17.47),
                ("hazard", "risk_clusters", 1, 5, 5, 25),
                ("hazard", "risk_clusters", 2, 5, 5, 24.79),
                ("hazard", "risk_clusters", 3, 5, 5, 24.42),
                ("hazard", "risk_clusters", 4, 5, 5, 23.92),
                ("hazard", "risk_clusters", 5, 5, 5, 23.16),
            ),
        ),
        "G31.clustered_per_horizon": (
            *_designs(
                "wald_t",
                "wald",
                ("hazard", "level_clusters", 1, 5, 4, 22.49),
                ("hazard", "level_clusters", 2, 5, 4, 21.44),
                ("hazard", "level_clusters", 3, 5, 4, 20.08),
                ("hazard", "level_clusters", 4, 5, 4, 18.74),
                ("hazard", "level_clusters", 5, 5, 4, 17.61),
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
                ("hazard", "events", 1, 4, 15, 268),
                ("hazard", "events", 2, 4, 15, 240),
                ("hazard", "events", 3, 4, 15, 208),
                ("hazard", "events", 4, 4, 15, 164),
            ),
        ),
        "G31.isotonic": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 2, 3, 52),
                ("outcome", "plan_rows", 2, 2, 3, 42),
            ),
        ),
        "G37.bounded": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "level_rows", 3, 3, 107, 378),
                ("outcome", "plan_rows", 3, 3, 863, 6871),
            ),
        ),
        "G37.in_sample": (
            *_designs(
                "band",
                "wald",
                ("outcome", "events", 3, 3, 863, 7048),
                ("outcome", "level_rows", 2, 2, 17, 842),
                ("outcome", "level_rows", 3, 3, 107, 374),
                ("outcome", "plan_rows", 3, 3, 863, 6851),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 3, 863, 7072),
                ("outcome", "level_rows", 2, 2, 17, 849),
                ("outcome", "level_rows", 2, 3, 17, 842),
                ("outcome", "level_rows", 3, 3, 107, 374),
                ("outcome", "plan_rows", 3, 3, 863, 6851),
            ),
        ),
        "G38.continuous": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "plan_rows", 3, 3, 107, 3434),
            ),
        ),
        "G38.in_sample": (
            *_designs(
                "band",
                "wald",
                ("outcome", "events", 3, 3, 107, 2620),
                ("outcome", "plan_rows", 3, 3, 107, 3413),
            ),
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 3, 107, 2620),
                ("outcome", "plan_rows", 3, 3, 107, 3413),
            ),
        ),
        "G45.mean_model": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 2, 3, 2, 76.82),
                ("outcome", "events", 3, 3, 2, 28),
            ),
        ),
        "G46.sdr.sdr_binary_k3": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 3, 3, 3, 140),
                ("outcome", "plan_rows", 3, 3, 3, 143),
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
                ("outcome", "plan_rows", 3, 3, 3, 140),
            ),
        ),
        "G46.tmle.categorical_k5": (
            *_designs(
                "bootstrap_band",
                "wald",
                ("outcome", "events", 5, 5, 5, 80),
                ("outcome", "plan_rows", 5, 5, 5, 153),
            ),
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
        "G48.hazard": (
            *_designs(
                "wald",
                "wald",
                ("hazard", "events", 3, 3, 7, 344),
                ("hazard", "level_rows", 3, 3, 1, 32),
                ("hazard", "risk_rows", 3, 3, 7, 231),
            ),
        ),
        "G49.in_sample": (
            *_designs(
                "wald",
                "wald",
                ("hazard", "risk_rows", 3, 3, 7, 236),
            ),
        ),
        "G57": (
            *_designs(
                "wald",
                "wald",
                ("outcome", "events", 4, 4, 4, 176),
                ("outcome", "plan_rows", 4, 4, 4, 185),
            ),
        ),
        "G63.held.competing": (
            *_designs(
                "band",
                "wald",
                ("continuation", "events", 1, 2, 7, 331.07),
                ("continuation", "events", 2, 3, 7, 195.95),
                ("continuation", "events", 3, 4, 7, 61.4),
                ("continuation", "plan_rows", 3, 4, 7, 304.47),
                ("hazard", "events", 1, 1, 3, 124),
            ),
            *_designs(
                "wald",
                "wald",
                ("continuation", "events", 1, 4, 7, 331.07),
                ("continuation", "events", 2, 3, 7, 201.47),
                ("continuation", "events", 2, 4, 7, 195.95),
                ("continuation", "events", 3, 4, 7, 61.4),
                ("continuation", "plan_rows", 3, 4, 7, 304.47),
                ("hazard", "events", 1, 1, 3, 136),
                ("hazard", "events", 1, 2, 3, 128),
                ("hazard", "events", 1, 4, 3, 124),
            ),
        ),
        "G63.held.in_sample": (
            *_designs(
                "band",
                "wald",
                ("continuation", "events", 3, 4, 7, 278.36),
                ("continuation", "events", 4, 5, 7, 116.73),
                ("continuation", "plan_rows", 4, 5, 7, 306),
                ("hazard", "events", 1, 1, 3, 128),
            ),
            *_designs(
                "wald",
                "wald",
                ("continuation", "events", 3, 4, 7, 281.27),
                ("continuation", "events", 3, 5, 7, 273.77),
                ("continuation", "events", 4, 5, 7, 109.42),
                ("continuation", "plan_rows", 4, 5, 7, 301),
                ("hazard", "events", 1, 1, 3, 136),
                ("hazard", "events", 1, 4, 3, 128),
                ("hazard", "events", 1, 5, 3, 124),
            ),
        ),
        "G63.held.mtp": (
            *_designs(
                "wald",
                "wald",
                ("continuation", "events", 3, 4, 23, 736.19),
                ("continuation", "events", 3, 5, 23, 723.09),
                ("continuation", "events", 4, 5, 23, 282.13),
                ("continuation", "level_rows", 3, 4, 7, 282.91),
                ("continuation", "level_rows", 4, 5, 7, 199),
                ("hazard", "events", 1, 1, 4, 112),
                ("hazard", "events", 1, 4, 4, 96),
                ("hazard", "events", 4, 5, 5, 244),
                ("hazard", "events", 5, 5, 5, 220),
            ),
        ),
        "G63.multinode.in_sample": (
            *_designs(
                "band",
                "wald",
                ("continuation", "events", 1, 2, 7, 209.22),
                ("continuation", "events", 2, 3, 7, 35.96),
                ("continuation", "events", 2, 3, 31, 1515.07),
                ("continuation", "level_rows", 2, 3, 7, 129),
                ("continuation", "plan_rows", 2, 3, 7, 203),
                ("continuation", "plan_rows", 2, 3, 31, 1224),
            ),
            *_designs(
                "wald",
                "wald",
                ("continuation", "events", 1, 2, 7, 241.36),
                ("continuation", "events", 1, 3, 7, 220.24),
                ("continuation", "events", 2, 3, 7, 48.5),
                ("continuation", "events", 2, 3, 31, 1514.7),
                ("continuation", "level_rows", 2, 3, 7, 129),
                ("continuation", "plan_rows", 2, 3, 7, 203),
                ("continuation", "plan_rows", 2, 3, 31, 1220),
            ),
        ),
        "G67.linearized_in_sample_brr": (
            *_designs(
                "wald_t",
                "wald",
                ("outcome", "plan_clusters", 1, 2, 7, 55.18),
                ("outcome", "plan_clusters", 2, 2, 4, 44.52),
            ),
        ),
        "G67.linearized_in_sample_jkn": (
            *_designs(
                "wald_t",
                "wald",
                ("outcome", "plan_clusters", 1, 2, 7, 55.18),
                ("outcome", "plan_clusters", 2, 2, 4, 44.52),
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


# Only through the exact target matcher, never the later-node registry.
G14_TERMINAL: Final = MappingProxyType({"plan_rows": (31, 348.0), "events": (31, 164.0)})


def width_limits(row: str) -> tuple[str, ...]:
    """What the limits of an in-sample row with studied designs say about its width."""
    if row == "G14.three_arm":
        return (
            "For the visit-3 Wald risk difference between arms 2 and 0 in either direction "
            "(third and first treatment levels in data order), each separate terminal outcome "
            "regression may use up to 31 columns with at least 348 effective plan rows and "
            "41 effective events or non-events, whichever is fewer. The regressions at visits "
            "1 and 2 keep their tighter limits.",
            "The three-arm study measured 2 minus 0 on simulated samples of 2,000 people. "
            "Every fit in the study had 31 columns at visit 3. No smaller width was tested, "
            "and no fit was at both limits at once. Both limits come from arm 2. Arm 0 never "
            "had fewer than 443 plan rows or 63 events. The opposite direction is the same "
            "number with its sign changed, and was not studied separately.",
            "The limits were set so that all but eight of the 1,600 fits qualify. "
            "This exception does not cover either arm's risk alone. The study used an earlier "
            "interval calculation. Support does not guarantee coverage on your data. "
            "You choose and validate your nuisance fits. Use the assessment tools to check them.",
            _EARLY_LIMIT,
        )
    designs = LONGITUDINAL_DESIGNS.get(row, ())
    if not designs:
        return ()
    early = any(
        item.role == "continuation"
        or (item.visit is not None and item.horizon is not None and item.visit < item.horizon)
        for item in designs
    )
    return (_WIDTH_LIMIT, *((_EARLY_LIMIT,) if early else ()))
