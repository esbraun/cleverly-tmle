"""X316 Wave A. One owner fit yields the entire paired vector of missing risks.

The owner settings, including the fixed fold split (random_state=0), stay intact.
The sampling streams are new. No differences enter these declarations.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
import pandas as pd

from cleverly._support import Target
from cleverly.longitudinal import LongitudinalResult
from tests.studies import point_survival_common as common
from tests.studies import point_survival_curve_properties as hazard
from tests.studies import point_survival_properties as mean


@dataclass(frozen=True)
class Level:
    """One printed level and its population quantities. The SD is on the root-n scale."""

    plan: str
    descriptor: str
    visit: int
    name: str
    truth: float
    efficiency_sd: float
    cause: int = 0  # Support uses positions. The law below uses event code 1.
    kind: str = "wald"


@dataclass(frozen=True)
class Design:
    """One independent fit stream, with one scenario per prospective record."""

    row: str
    n: int
    law: str
    owner: Literal["iterated_mean", "hazard"]
    scenario: str
    fit_label: str
    n_folds: int
    levels: tuple[Level, ...]
    seed: int
    configuration: str = "both_correct"

    @property
    def slug(self) -> str:
        stem = self.row.lower().replace(".", "-").replace("_", "-")
        return f"curve-levels-{stem}-n{self.n}"

    @property
    def targeting(self) -> str:
        if self.owner == "hazard" and not self.fit_label.endswith("_per_horizon"):
            return "one_step"
        return "iterative"


def _levels(label: str, plans: tuple[str, ...]) -> tuple[Level, ...]:
    if label == "rule_t3":
        law, truths = hazard.THREE_ARM, hazard.THREE_ARM_TRUTH
    else:
        law, truths = mean.LABELS[label][0], mean.TRUTHS[label]
    weight = mean.weight if label == "weighted_t5" else None
    levels = []
    for plan in plans:
        descriptor = {"rule": "rule", "policy": "stochastic"}.get(plan, plan.removeprefix("arm"))
        for visit in range(1, law.n_times + 1):
            name = common.risk_name(plan, visit)
            target = (
                common.Target(1.0, "static", int(descriptor), visit)
                if descriptor.isdigit()
                else common.Target(1.0, "policy", hazard.THREE_ARM_PLANS[plan], visit)
            )
            sd = common.efficiency_sd(law, [target], weight=weight)
            levels.append(Level(plan, descriptor, visit, name, truths[name], sd))
    return tuple(levels)


_WEIGHTED = _levels("weighted_t5", ("arm0", "arm1"))
_STATIC = _levels("three_arm_t3", ("arm0", "arm1", "arm2"))
_MIDDLE = tuple(level for level in _STATIC if level.plan == "arm1")
_S3 = _levels("rule_t3", ("arm0", "rule", "policy"))

WAVE_A = (
    Design(
        "G15",
        2000,
        "survival",
        "iterated_mean",
        "weighted_t5",
        "weighted_t5",
        1,
        _WEIGHTED,
        3160101,
    ),
    Design(
        "G31.weighted",
        2000,
        "survival",
        "hazard",
        "weighted_t5",
        "weighted_t5",
        1,
        _WEIGHTED,
        3160201,
    ),
    Design(
        "G31.weighted_per_horizon",
        2000,
        "survival",
        "hazard",
        "weighted_t5_per_horizon",
        "weighted_t5_per_horizon",
        1,
        _WEIGHTED,
        3160301,
    ),
    Design(
        "G14.three_arm",
        2000,
        "three_arm",
        "iterated_mean",
        "three_arm_t3",
        "three_arm_t3",
        1,
        _STATIC,
        3160401,
    ),
    Design(
        "G17.three_arm",
        2000,
        "three_arm",
        "iterated_mean",
        "three_arm_t3",
        "three_arm_t3",
        5,
        _MIDDLE,
        3160501,
    ),
    Design(
        "G31.three_arm", 2000, "three_arm_s3", "hazard", "three_arm", "rule_t3", 1, _S3, 3160601
    ),
    Design(
        "G14.three_arm",
        16000,
        "three_arm",
        "iterated_mean",
        "three_arm_t3",
        "three_arm_t3",
        1,
        _STATIC,
        3160701,
    ),
    Design(
        "G17.three_arm",
        16000,
        "three_arm",
        "iterated_mean",
        "three_arm_t3",
        "three_arm_t3",
        5,
        _MIDDLE,
        3160801,
    ),
)

Stage = Literal["primary", "pilot", "interval_calibration", "diagnostic"]
_OFFSETS = {"primary": 0, "pilot": 1, "interval_calibration": 2, "diagnostic": 3}


def stage_root(design: Design, stage: Stage) -> int:
    """Exclude the entire exposed G17 calibration stream, including undrawn IDs."""
    if (design.row, design.n, stage) == ("G17.three_arm", 2000, "interval_calibration"):
        return design.seed + 10
    return design.seed + _OFFSETS[stage]


def sample_seed(design: Design, stage: Stage, replicate: int) -> int:
    """Use the registry's primary convention (one scenario), with disjoint stage roots."""
    if not 0 <= replicate < 2**32:
        raise ValueError("replicate must fit one unsigned word")
    sequence = np.random.SeedSequence(stage_root(design, stage), spawn_key=(0, replicate))
    # Registry primaries are uint32. Preserve all four words elsewhere.
    words = sequence.generate_state(1 if stage == "primary" else 4)
    return sum(int(word) << (32 * i) for i, word in enumerate(words))


def draw_from_seed(design: Design, n: int, seed: int) -> pd.DataFrame:
    owner = hazard if design.owner == "hazard" else mean
    return owner.draw(design.scenario, n, seed)


def fit(design: Design, frame: pd.DataFrame) -> LongitudinalResult:
    """Call the owner once, including all three fitted arms even when scoring only arm1."""
    owner = hazard if design.owner == "hazard" else mean
    result: LongitudinalResult = owner.fit_label(
        design.fit_label,
        frame,
        configuration=design.configuration,
        simultaneous=False,
        n_folds=design.n_folds,
    )
    return result


@dataclass(frozen=True)
class Observation:
    level: Level
    estimate: float
    std_error: float
    lower: float
    upper: float


class InvalidInterval(FloatingPointError):
    """A returned numerical failure, recordable as a loss of the entire fit."""


def extract(design: Design, result: LongitudinalResult) -> tuple[Observation, ...]:
    """Read the released intervals as a unit. A failed coordinate fails the whole vector."""
    config = result.config
    key = config.support_key
    if (
        result.n != design.n
        or config.estimator != "tmle"
        or config.outcome_kind != "survival"
        or config.survival_model != design.owner
        or config.targeting != design.targeting
        or config.n_folds != design.n_folds
        or config.reference != "arm0"
        or config.horizons != tuple(range(1, max(level.visit for level in design.levels) + 1))
        or config.g_bounds_spec != "auto"
        or config.random_state != 0
        or key is None
        or key.weighting != ("fixed" if design.law == "survival" else "none")
    ):
        raise ValueError(f"{design.slug}: unexpected fit configuration")
    # G17 scores only arm1, but the fitted problem must include all three arms.
    fitted = {"survival": _WEIGHTED, "three_arm": _STATIC, "three_arm_s3": _S3}[design.law]
    targets = result._targets()
    if {name: t for name, t in targets.items() if t.statistic == "level"} != {
        v.name: Target("level", (v.descriptor,), v.visit, v.cause) for v in fitted
    }:
        raise ValueError(f"{design.slug}: unexpected target set for fitted plans")
    observations = []
    for level in design.levels:
        estimate = result[level.name]
        if (
            estimate.name != level.name
            or estimate.support.row != design.row
            or targets.get(level.name)
            != Target("level", (level.descriptor,), level.visit, level.cause)
            or estimate.inference != "influence_curve"
            or estimate.alpha != 0.05
        ):
            raise ValueError(f"{design.slug}: unexpected target or inference for {level.name}")
        lower, upper = estimate.ci
        value, se = estimate.psi, estimate.std_error
        observations.append(Observation(level, value, se, lower, upper))
    # Check every structural identity before allowing a numerical loss.
    for obs in observations:
        if (
            not all(map(isfinite, (obs.estimate, obs.std_error, obs.lower, obs.upper)))
            or obs.std_error <= 0
            or obs.lower >= obs.upper
        ):
            raise InvalidInterval(f"{design.slug}: invalid interval for {obs.level.name}")
    return tuple(observations)
