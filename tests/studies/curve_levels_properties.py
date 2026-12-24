"""X316 Wave A. Pair bias with persisted primary fits and calibration with fresh fits.

Calibration shards populate the harness checkpoints independently. Assemble the
primary first and point the final property wrapper at that run's output directory.
Only the merge derives controls. No calibration budget is implicit here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from cleverly.validation import ReplicationFailure
from tests.parallel import STUDY_JOBS
from tests.studies import curve_levels as curves
from tests.studies import curve_levels_displaced as displaced
from tests.studies.canonical_curve_levels import primary_record
from tests.studies.evidence import failures, replication
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts as pv
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell
from tests.studies.point_survival_curve_properties import EFFICIENCY_RATIO_BAND

CALIBRATION = "interval_calibration"
BIAS = "curve_level_primary_bias"
_SORT = ["property", "cell", "replicate"]
_COLUMNS = (*REPLICATE_COLUMNS, "lower", "upper")


def _row_error(rows: pd.DataFrame) -> str | None:
    """The property harness records this message as invalid_result at row check."""
    if "invalid_reason" not in rows:
        return None
    return str(rows["invalid_reason"].iloc[0])


def _diagnosis(record: dict[str, Any]) -> tuple[str, str]:
    pair = (str(record.get("class")), str(record.get("stage")))
    if pair not in (
        (replication.INVALID_RESULT, replication.ROW_STAGE),
        (replication.FITTING_FAILURE, replication.FIT_STAGE),
    ):
        raise ValueError("unexpected arm-risk failure class or stage")
    return pair


def _positive_side(family: str, cell: str) -> int:
    return 1


@dataclass(frozen=True)
class _Law:
    design: curves.Design

    @property
    def name(self) -> str:
        return f"{self.design.slug}__{self.design.scenario}"

    def truth(self) -> dict[str, float]:
        return {level.name: level.truth for level in self.design.levels}


@dataclass(frozen=True)
class _PrimaryDraw:
    """Regenerate samples only when the failure witness needs them."""

    design: curves.Design
    seed: int


def _witness(draw: _PrimaryDraw | pd.DataFrame) -> float:
    if isinstance(draw, _PrimaryDraw):
        draw = curves.draw_from_seed(draw.design, draw.design.n, draw.seed)
    return pv.SAMPLE_WITNESS.statistic(draw)


class CurveProperties:
    """Bind one future property module to a design and its reviewed calibration count."""

    FAILURE_BOUND = 0.01
    PROPERTY_WITNESS = replication.Witness(pv.SAMPLE_WITNESS.name, _witness)
    PROPERTY_RULES = (
        pv.calibration_rule(efficiency_band=EFFICIENCY_RATIO_BAND),
        pv.signed_bias_rule(BIAS, _positive_side),
        *displaced.PROPERTY_RULES,
    )

    def __init__(
        self, design: curves.Design, *, replicates: int, output: Path | None = None
    ) -> None:
        if (
            design not in curves.WAVE_A
            or type(replicates) is not int
            or not 2 <= replicates <= 2**32
        ):
            raise ValueError("expected a Wave A design and a calibration count")
        self.design = design
        self.STUDY = primary_record(design)
        self.output = output
        self.replicates = replicates
        self.EFFICIENCY_SD = {displaced.label(v): v.efficiency_sd for v in design.levels}
        shifts = displaced.derived_cells(design)
        self.DERIVED_CELLS = {
            base: (*controls, *shifts[base])
            for base, controls in pv.calibration_derived(tuple(self.EFFICIENCY_SD)).items()
        }
        self.DERIVED_CELLS.update(
            {
                f"{BIAS}/{label}__primary": (f"{BIAS}/{label}__bias_control",)
                for label in self.EFFICIENCY_SD
            }
        )

    def declared_cells(self) -> tuple[PropertyCell, ...]:
        law = _Law(self.design)
        cells = []
        for level in self.design.levels:
            for family, stage, suffix, count in (
                (CALIBRATION, "interval_calibration", "correctly_specified", self.replicates),
                (BIAS, "primary", "primary", self.STUDY.replicates),
            ):
                name = f"{displaced.label(level)}__{suffix}"
                source = PropertyCell(
                    property=family,
                    cell=name,
                    dgp=law,
                    estimand=level.name,
                    n=self.design.n,
                    replicates=count,
                    seed=curves.sample_seed(self.design, stage, 0),
                    outcome_learner=lambda: None,
                    treatment_learner=lambda: None,
                )
                cells.append(source)
                for control in self.DERIVED_CELLS[f"{family}/{name}"]:
                    target, cell = control.split("/")
                    cells.append(replace(source, property=target, cell=cell, role="control"))
        return tuple(cells)

    def _names(self, family: str) -> list[str]:
        return [
            name
            for base, controls in self.DERIVED_CELLS.items()
            if base.startswith(f"{family}/")
            for name in (base, *controls)
        ]

    def _positive(
        self, replicate: int, observations: tuple[curves.Observation, ...], family: str
    ) -> list[dict[str, Any]]:
        if tuple(obs.level for obs in observations) != self.design.levels:
            raise ValueError("incomplete or reordered vector of arm risks")
        calibration = family == CALIBRATION
        return [
            {
                "property": family,
                "cell": displaced.source_cell(o.level)
                if calibration
                else f"{displaced.label(o.level)}__primary",
                "role": "positive",
                "replicate": replicate,
                "n": self.design.n,
                "requested_replicates": self.replicates if calibration else self.STUDY.replicates,
                "failed_replicates": 0,
                "truth": o.level.truth,
                "estimate": o.estimate,
                "std_error": o.std_error,
                "lower": o.lower,
                "upper": o.upper,
                "covered": int(o.lower <= o.level.truth <= o.upper),
                "rejected": int(o.lower > 0 or o.upper < 0),
            }
            for o in observations
        ]

    def _invalid_rows(self, family: str, reason: str) -> list[dict[str, Any]]:
        """Name every lost positive for validation without inventing any estimates."""
        return [
            {"property": family, "cell": base.split("/")[1], "invalid_reason": reason}
            for base in self.DERIVED_CELLS
            if base.startswith(f"{family}/")
        ]

    def _calibration_rows(self, i: int, report: Any) -> list[dict[str, Any]]:
        try:
            observations = curves.extract(self.design, report)
        except curves.InvalidInterval as error:
            return self._invalid_rows(CALIBRATION, str(error))
        return self._positive(i, observations, CALIBRATION)

    def fit_calibration(self, *, n_jobs: int, shard: tuple[int, int] | None = None) -> pd.DataFrame:
        """One fit per global ID. Shards retain the whole run's requested count."""
        design = self.design
        names = self._names(CALIBRATION)

        def seed(i: int) -> int:
            return curves.sample_seed(design, "interval_calibration", i)

        def fit(i: int, frame: pd.DataFrame) -> list[dict[str, Any]]:
            return self._calibration_rows(i, curves.fit(design, frame))

        return replication.fit_property_rows(
            [i for i in range(self.replicates) if replication.in_shard(i, shard)],
            fit,
            columns=_COLUMNS,
            sort_by=_SORT,
            n_jobs=n_jobs,
            label=CALIBRATION,
            cells_of=lambda i: names,
            cell_of=lambda i: design.slug,
            replicate_of=int,
            seed_of=seed,
            derived=self.DERIVED_CELLS,
            extra=_row_error,
            draw=lambda i: curves.draw_from_seed(design, design.n, seed(i)),
        )

    def _primary_rows(self, primary: replication.PhaseResult) -> pd.DataFrame:
        """Require the complete primary output, including the matching failure ledger."""
        rows = primary.rows
        design = self.design
        failures.reconcile(rows, primary.failures, record=self.STUDY)
        if primary.failures is not None:
            for lost in primary.failures.itertuples(index=False):
                seed = curves.sample_seed(design, "primary", int(lost.replicates))
                if str(lost.seed) != str(seed):
                    raise ValueError("primary failure seed differs from its paired draw")
        truth = rows["estimand"].map(_Law(design).truth())
        if (
            set(rows["estimand"]) != set(_Law(design).truth())
            or not (rows["implementation"] == self.STUDY.implementation).all()
            or not (rows["scenario"] == design.scenario).all()
            or not (rows["n"] == design.n).all()
            or not (rows["replicate"] == rows["replicate"].astype(int)).all()
            or not np.allclose(rows["truth"], truth, rtol=1e-13, atol=1e-13)
            or not np.isfinite(rows[["ci_lower", "ci_upper"]]).all().all()
            or not (rows["ci_lower"] < rows["ci_upper"]).all()
            or replication.invalid_rows(rows)
        ):
            raise ValueError("invalid primary source for arm-risk bias")
        labels = rows["estimand"].map({v.name: displaced.label(v) for v in design.levels})
        return (
            rows.rename(columns={"ci_lower": "lower", "ci_upper": "upper"})
            .assign(
                property=BIAS,
                cell=labels + "__primary",
                role="positive",
                requested_replicates=self.STUDY.replicates,
                failed_replicates=0,
                rejected=((rows["ci_lower"] > 0) | (rows["ci_upper"] < 0)).astype(int),
            )
            .loc[:, list(_COLUMNS)]
            .sort_values(_SORT, ignore_index=True)
        )

    def _primary_loss(self, item: dict[str, Any]) -> pd.DataFrame:
        """Route previously judged failures through the corresponding harness branch."""
        if _diagnosis(item)[0] == replication.INVALID_RESULT:
            return pd.DataFrame(self._invalid_rows(BIAS, item["message"]))
        raise replication._Recorded(
            ReplicationFailure(
                int(item["replicates"]),
                int(item["seed"]),
                item["class"],
                item["message"],
                item["call"],
            )
        )

    def _replay(self, primary: replication.PhaseResult) -> pd.DataFrame:
        """Carry a lost primary fit through the harness's already-recorded failure path."""
        rows = self._primary_rows(primary)
        if primary.failures is None or primary.failures.empty:
            return rows
        lost = {int(item["replicates"]): item for item in primary.failures.to_dict("records")}
        kept = {int(i): group for i, group in rows.groupby("replicate")}

        def replay(i: int, draw: _PrimaryDraw) -> pd.DataFrame:
            if i in lost:
                return self._primary_loss(lost[i])
            return kept[i]

        names = self._names(BIAS)

        def seed(i: int) -> int:
            return curves.sample_seed(self.design, "primary", i)

        replication.fit_properties(
            list(range(self.STUDY.replicates)),
            replay,
            cells_of=lambda i: names,
            cell_of=lambda i: self.design.slug,
            replicate_of=int,
            n_jobs=1,
            label=BIAS,
            seed_of=seed,
            checkpoint=None,
            derived=self.DERIVED_CELLS,
            extra=_row_error,
            draw=lambda i: _PrimaryDraw(self.design, seed(i)),
        )
        return rows

    def _derived(self, calibration: pd.DataFrame, bias: pd.DataFrame) -> pd.DataFrame:
        controls = pv.calibration_controls(
            calibration.loc[:, list(REPLICATE_COLUMNS)],
            self.STUDY,
            labels=tuple(self.EFFICIENCY_SD),
            efficiency_bounds=self.EFFICIENCY_SD,
            calibration_n=self.design.n,
            shrunken_se_factor=0.70,
            critical=float(norm.ppf(1 - self.STUDY.margins.alpha / 2)),
        )
        labels = bias["cell"].str.removesuffix("__primary")
        # A bias-only control carries the shared unit-SE placeholder.
        shifted = bias.loc[:, list(REPLICATE_COLUMNS)].assign(
            cell=labels + "__bias_control",
            role="control",
            estimate=bias["estimate"] + labels.map(self.EFFICIENCY_SD) / sqrt(self.design.n),
            std_error=1.0,
            covered=0,
            rejected=0,
        )
        return pd.concat(
            [controls, shifted, displaced.controls(calibration, self.design)], ignore_index=True
        )

    def generate_property_rows(self, *, n_jobs: int = STUDY_JOBS) -> pd.DataFrame:
        if self.output is None:
            raise ValueError("supply this regeneration's primary output directory")
        primary = replication.PhaseResult(
            read_rows(self.output / "replicates.parquet"),
            failures=failures.read(self.output / failures.FAILURES),
        )
        bias = self._replay(primary)
        calibration = self.fit_calibration(n_jobs=n_jobs)
        rows = pd.concat([calibration, bias, self._derived(calibration, bias)], ignore_index=True)
        rows = rows.sort_values(_SORT, ignore_index=True)
        records = replication.recorded_failures()
        self.validate_artifact(pf.stamp(rows, records), primary, records)
        return rows

    def _validate_losses(
        self, primary: replication.PhaseResult, records: pd.DataFrame | None
    ) -> None:
        """Check whole fits before the shared reconciliation expands them into cells."""
        primary_losses = {
            int(item["replicates"]): _diagnosis(item)
            for item in ([] if primary.failures is None else primary.failures.to_dict("records"))
        }
        names = {family: sorted(self._names(family)) for family in (BIAS, CALIBRATION)}
        seen: dict[str, set[int]] = {BIAS: set(), CALIBRATION: set()}
        if records is not None and not records.empty:
            if not {"seed", "replicates", "scenarios", "group_id"} <= set(records.columns):
                raise ValueError("incomplete arm-risk failure ledger")
            if records["group_id"].duplicated().any():
                raise ValueError("duplicate arm-risk failure group")
            for record in records.to_dict("records"):
                cells = sorted(str(record["scenarios"]).split(";"))
                family = BIAS if cells == names[BIAS] else CALIBRATION
                if cells != names[family]:
                    raise ValueError("failure must name exactly one full arm-risk vector")
                raw = str(record["replicates"])
                if not raw.isdecimal() or raw != str(int(raw)) or int(raw) in seen[family]:
                    raise ValueError("expected one distinct global ID per failure")
                i = int(raw)
                diagnosis = _diagnosis(record)
                if family == BIAS and primary_losses.get(i) != diagnosis:
                    raise ValueError("bias loss differs from primary ID or diagnosis")
                seen[family].add(i)
                seed = curves.sample_seed(
                    self.design, "primary" if family == BIAS else "interval_calibration", i
                )
                if not isinstance(record["seed"], str) or record["seed"] != str(seed):
                    raise ValueError("property failure seed differs from its paired draw")
        if seen[BIAS] != set(primary_losses):
            raise ValueError("bias losses differ from primary losses")

    def validate_artifact(
        self,
        rows: pd.DataFrame,
        primary: replication.PhaseResult,
        records: pd.DataFrame | None = None,
    ) -> None:
        """Audit all joins, roles, controls and assigned counts without regenerating fits."""
        expected = {(c.property, c.cell, c.role, c.replicates) for c in self.declared_cells()}
        declared = rows[["property", "cell", "role", "requested_replicates"]].drop_duplicates()
        if (
            set(declared.itertuples(index=False, name=None)) != expected
            or not (rows["n"] == self.design.n).all()
            or not (rows["replicate"] == rows["replicate"].astype(int)).all()
        ):
            raise ValueError("wrong arm-risk roster, roles or counts")
        self._validate_losses(primary, records)
        pf.reconcile(rows, records, derived=self.DERIVED_CELLS)
        displaced.validate_artifact(rows, self.design, records)
        positives = rows.loc[rows["role"] == "positive"]
        calibration = positives.loc[
            positives["property"] == CALIBRATION, list(_COLUMNS)
        ].sort_values(_SORT)
        if not (calibration.groupby("replicate").size() == len(self.design.levels)).all():
            raise ValueError("incomplete calibration vector")
        bias = self._primary_rows(primary)
        rebuilt = pd.concat(
            [calibration, bias, self._derived(calibration, bias)], ignore_index=True
        )
        rebuilt = pf.stamp(rebuilt, records).sort_values(_SORT, ignore_index=True)
        actual = rows.loc[:, rebuilt.columns].sort_values(_SORT, ignore_index=True)
        try:
            pd.testing.assert_frame_equal(
                actual, rebuilt, check_dtype=False, rtol=1e-13, atol=1e-14
            )
        except AssertionError as error:
            raise ValueError("arm-risk controls or paired primary rows changed") from error

    def summarize_properties(self, rows: pd.DataFrame) -> pd.DataFrame:
        summary, rates = pv.apply_shared_verdicts(
            rows, self.STUDY, rate_labels=(), efficiency_bounds=self.EFFICIENCY_SD
        )
        pv.calibration_verdicts(
            summary, margins=self.STUDY.margins, efficiency_band=EFFICIENCY_RATIO_BAND
        )
        pv.signed_bias_verdicts(summary, families=(BIAS,), side=_positive_side)
        displaced.displaced_verdicts(summary, self.STUDY.margins)
        return pv.finish(summary, rates)
