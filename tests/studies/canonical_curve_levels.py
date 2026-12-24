"""X316 Wave A primary records. Each fit supplies a complete vector of arm risks.

These records are deliberately unregistered until the calibration budgets are reviewed.
A red primary stays visible under reporting and cannot license a level on its own.
"""

from __future__ import annotations

from dataclasses import asdict
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

from cleverly.longitudinal import LongitudinalResult
from tests.parallel import STUDY_JOBS
from tests.studies import curve_levels as curves
from tests.studies.canonical_ltmle import regimen_rows
from tests.studies.canonical_point_survival_hazard import initial_estimates
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

PRIMARY_REPLICATES = 1_600
_DESIGNS = {design.slug: design for design in curves.WAVE_A}
_MODULES = (
    "tests/studies/canonical_curve_levels.py",
    "tests/studies/curve_levels.py",
    "tests/discrete_law_longitudinal.py",
    "tests/discrete_law_survival.py",
    "tests/studies/canonical_ltmle.py",
    "tests/studies/canonical_ltmle_survival.py",
    "tests/studies/canonical_point_survival.py",
    "tests/studies/canonical_point_survival_curve.py",
    "tests/studies/canonical_point_survival_hazard.py",
    "tests/studies/canonical_tmle.py",
    "tests/studies/fractional_glm.py",
    "tests/studies/ltmle_survival_properties.py",
    "tests/studies/point_study_helpers.py",
    "tests/studies/point_survival_common.py",
    "tests/studies/point_survival_curve_properties.py",
    "tests/studies/point_survival_hazard_properties.py",
    "tests/studies/point_survival_properties.py",
    "src/cleverly/datasets/survival_point.py",
    "src/cleverly/longitudinal/hazard.py",
    "tests/studies/evidence/inference.py",
    "tests/studies/evidence/performance.py",
    "tests/studies/evidence/replication.py",
    "tests/studies/evidence/schema.py",
    "tests/studies/evidence/seeds.py",
)


def primary_record(design: curves.Design) -> StudyRecord:
    """Declare one size, one fit stream and every missing level of the design."""
    stem = design.slug.replace("-", "_")
    return StudyRecord(
        name=f"Arm risks for {design.row} at n = {design.n:,}",
        slug=design.slug,
        artifacts=ROOT / "tests" / "canonical" / stem,
        document=f"docs/technical-reference/method-evidence/{design.slug}.md",
        anchor=design.slug,
        scenarios={design.scenario: tuple(level.name for level in design.levels)},
        replicates=PRIMARY_REPLICATES,
        n=design.n,
        seed=design.seed,
        resampling_seed=design.seed + 4,
        margins=Margins(),
        efficiency_bounds={level.name: level.efficiency_sd for level in design.levels},
        implementation="cleverly",
        reference=None,
        failure_bound={"cleverly": 0.01},
        modules=(f"tests/studies/canonical_{stem}.py", *_MODULES),
        runner_module=f"tests.studies.canonical_{stem}",
        properties_module="",
        publication_policy="reporting",
    )


PRIMARY_RECORDS = {slug: primary_record(design) for slug, design in _DESIGNS.items()}

_Key = tuple[str, int, int]
_Draw = tuple[pd.DataFrame, dict[str, float]]
_Rows = list[dict[str, Any]]


def _validate(value: _Rows | str) -> str | None:
    """Give returned numerical failures the harness's invalid_result classification."""
    if isinstance(value, str):
        return value
    return replication.invalid_rows(value, coverage=False)


def _initials(
    result: LongitudinalResult, design: curves.Design, names: tuple[str, ...]
) -> dict[str, float]:
    if design.owner == "hazard":
        return initial_estimates(result, names)
    # The original iterated-mean primary used unweighted means. G15 standardizes
    # the node-one predictions to the tilted empirical distribution.
    values = {
        (fit.regimen.label, fit.cause, fit.horizon): float(
            np.average(fit.steps[0].initial, weights=result.data.weights)
        )
        for fit in result.fits.values()
    }
    index = result.parameter_index or {}
    return {name: values[index[name]] for name in names}


class PrimaryRunner:
    """Bind the module-based regeneration interface to a single, fixed design."""

    def __init__(self, slug: str) -> None:
        self.design = d = _DESIGNS[slug]
        self.STUDY = PRIMARY_RECORDS[slug]
        self.TRUTH = {d.scenario: {level.name: level.truth for level in d.levels}}
        self.CONFIGURATION = {
            "row": d.row,
            "law": d.law,
            "survival_model": d.owner,
            "fit_label": d.fit_label,
            "targeting": d.targeting,
            "n_folds": d.n_folds,
            "random_state": 0,
            "nuisance_configuration": d.configuration,
            "levels": [asdict(level) for level in d.levels],
        }

    def draw_from_seed(self, scenario: str, n: int, seed: int) -> _Draw:
        truth = dict(self.TRUTH[scenario])
        return curves.draw_from_seed(self.design, n, seed), truth

    def draw_scenario(self, scenario: str, n: int, replicate: int) -> _Draw:
        return draw_replicate(self.STUDY, self.draw_from_seed, scenario, n, replicate)

    def _draw(self, key: _Key) -> _Draw:
        scenario, replicate, n = key
        return self.draw_scenario(scenario, n, replicate)

    def _replicate(self, key: _Key, drawn: _Draw) -> _Rows | str:
        scenario, replicate, n = key
        frame, truth = drawn
        result = curves.fit(self.design, frame)
        try:
            observations = curves.extract(self.design, result)
        except curves.InvalidInterval as error:
            return str(error)
        names = self.STUDY.scenarios[scenario]
        if tuple(obs.level for obs in observations) != self.design.levels:
            raise ValueError(f"{self.STUDY.slug}: wrong level vector")
        initials = _initials(result, self.design, names)
        if not all(map(isfinite, initials.values())):
            return f"{self.STUDY.slug}: non-finite initial level"
        return regimen_rows(
            self.STUDY,
            result,
            truth,
            initials,
            names,
            scenario,
            replicate,
            n=n,
        )

    def draw_and_fit(
        self, *, replicates: int, n: int, n_jobs: int = STUDY_JOBS
    ) -> replication.PhaseResult:
        """Run a prefix of the declared primary, accounting for failures by whole fit."""
        if n != self.STUDY.n or not 1 <= replicates <= self.STUDY.replicates:
            raise ValueError(f"{self.STUDY.slug}: outside declared primary")
        outcomes = replication.fit_replicates(
            [(self.design.scenario, i, n) for i in range(replicates)],
            self._replicate,
            draw=self._draw,
            label="primary",
            cell_of=lambda key: key[0],
            replicate_of=lambda key: key[1],
            validate=_validate,
            n_jobs=n_jobs,
            implementation=self.STUDY.implementation,
            seed_of=lambda key: replicate_seed(self.STUDY, key[0], key[1]),
        )
        rows = pd.DataFrame(
            [row for result in outcomes.kept for row in result], columns=REPLICATE_COLUMNS
        )
        return replication.result(outcomes, rows)
