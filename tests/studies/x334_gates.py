"""Read both intervals without mixing the conditional subsets with calibration samples."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd

from tests.studies.evidence import failures, replication
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts as pv
from tests.studies.evidence.inference import Interval, clopper_pearson, student_interval
from tests.studies.evidence.performance import independent_performance_tests
from tests.studies.evidence.properties import mean_difference_interval
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.seeds import stream_seed
from tests.studies.x334_fits import CONDITIONAL, LENGTH, MULTI, RECORDS, c, h, hp, m, mp

CONTROLS = {"two_stochastic", "half_hidden"}
BAND = "simultaneous_coverage"
PRIMARY = {"primary_rule", "primary_policy"}


def cp(k: Any, n: int) -> Interval:
    return clopper_pearson(int(k), int(n), confidence_level=0.99)


def conditional(cell: str) -> str:
    return "unflagged" if cell in MULTI or cell.startswith("pricing_ltmle") else "supported"


def matrix(x: pd.DataFrame, n: int) -> pd.DataFrame:
    if x.rep.duplicated().any() or not x.rep.between(0, n - 1).all():
        raise ValueError("Unexpected replicate key")
    d = x.set_index("rep").reindex(range(n))
    d["lost"] = d.lost.fillna(1).astype(bool)
    valid = ~d.lost
    if "lo" in d and d.lo.notna().any():
        d["base"] = valid & (d.lower <= d.truth) & (d.truth <= d.upper)
        d["shown"] = valid & (d.lo <= d.truth) & (d.truth <= d.hi)
    d["supported"] = valid & d.label.eq("supported")
    d["flagged"] = valid & d.flag.eq(True) if "flag" in d else False
    d["unflagged"] = valid & ~d.flagged
    return d


def extra(cell: str, x: pd.DataFrame, n: int) -> list[dict[str, Any]]:
    """A None verdict means the number is printed only."""
    d = matrix(x, n)
    kept = d[~d.lost]
    rows = []

    def add(suffix: str, value: Any, passed: Any = None, **fields: Any) -> None:
        rows.append(
            dict(cell=cell + suffix, value=value, passed=passed, lost=int(d.lost.sum()), **fields)
        )

    band = cell == BAND
    full = cell in CONDITIONAL or cell in CONTROLS
    primary = cell in PRIMARY
    if not band:
        flag = cp(d.flagged.sum(), n)
        add(
            "__flag_share",
            d.flagged.mean(),
            flag.high <= 0.45 if cell == "none_hidden" else None,
            upper=flag.high,
        )
        u = d[d.supported]
        f = d[d.flagged]
        err = u.estimate - u.truth
        sd = err.std()
        add(
            "__diagnostics",
            len(u),
            se_sd=u.reported.mean() / sd,
            se_rmse=u.reported.mean() / np.sqrt((err**2).mean()),
            shift=err.mean() / sd,
            below=(u.truth < u.lo).mean(),
            above=(u.truth > u.hi).mean(),
            flagged_base=f.base.mean(),
            flagged_reported=f.shown.mean(),
        )
    if full or primary or band:
        iv = cp(d.shown.sum(), n)
        add(
            "__reported",
            d.shown.sum() / n,
            iv.low >= 0.92
            if cell in CONTROLS or primary or band or cell.endswith("__ate__option")
            else None,
            lower=iv.low,
        )
    if cell in LENGTH or primary:
        ratios = (kept.reported / kept.se).to_numpy()
        high = student_interval(ratios, confidence_level=0.99).high if len(ratios) > 1 else np.inf
        add(
            "__length",
            np.mean(ratios),
            high <= LENGTH[cell] if cell in LENGTH else None,
            upper=high,
        )
    if cell in CONDITIONAL or primary or band:
        kind = conditional(cell)
        subset = d[d[kind]]
        low = cp(subset.shown.sum(), len(subset)).low if len(subset) else 0.0
        add(
            "__" + kind,
            subset.shown.mean(),
            None if primary else len(subset) >= 2000 and low >= 0.92,
            count=len(subset),
            lower=low,
        )
    if full or primary or cell in c.SIZES:
        sample = d.iloc[:200]
        tested = sample.loc[~sample.lost, "parts"]
        passed = len(tested) > 0 and tested.eq(True).all() and tested.notna().all()
        add(
            "__parts",
            int(tested.eq(True).sum()),
            None if primary else bool(passed),
            count=len(tested),
        )
    return rows


def contrast(cell: str, frame: pd.DataFrame, n: int) -> list[dict[str, Any]]:
    """The old paired readings stay on the same samples as the reported intervals."""
    if frame.replicate.duplicated().any() or not frame.replicate.between(0, n - 1).all():
        raise ValueError("Invalid keys")
    d = frame[frame.withheld == 0]
    missing = n - len(d)
    rows = []

    def gate(name: str, value: Any, passed: Any) -> None:
        rows.append(
            {
                "cell": cell if name == "floor" else cell + "__" + name,
                "value": value,
                "passed": bool(passed),
                "lost": missing,
            }
        )

    control = cell in CONTROLS
    floor = cell in c.FLOOR_ONLY or control
    if (
        floor or cell in {"rare_tilt", "rare_tilt_down", "small_tilt", "thin_tilt", "two_ways"}
    ) and not d.interval_scale.eq("skew_t").all():
        raise ValueError(f"{cell} kept control outside the new rule")
    prefix = "none_" if cell in MULTI else ""
    iv = cp(d[prefix + "covered"].sum() + (missing if control else 0), n)
    gate("floor", iv.low, iv.low < 0.92 if control else iv.low >= 0.92)
    if not floor:
        gate("ceiling", iv.high, iv.high <= 0.98)
        for side in ("below", "above"):
            low = cp(d[prefix + side].sum() + missing, n).low
            gate(side, low, low <= 0.040)
    if cell in c.FLOOR_ONLY and cell != "two_stochastic":
        low = cp(d.none_covered.sum() + missing, n).low
        gate("none", low, low < 0.92)
    if cell in {"two_stochastic", "low_correlation"}:
        kind = "plain" if cell == "two_stochastic" else "mover"
        low = cp(d[kind + "_covered"].sum() + missing, n).low
        gate(kind, low, low < 0.92)
    if cell in {"hidden_side", "two_ways"}:
        value = (d.length / d.none_length).mean()
        gate("length", value, value <= (1.5 if cell == "hidden_side" else 1.03))
    if cell == "small_tilt":
        value = d.mover_length.mean() / d.length.mean()
        gate("length", value, value > 1.5)
    if cell in {"rare_tilt", "rare_tilt_down"}:
        low = cp(d["mover_below" if cell == "rare_tilt" else "mover_above"].sum(), n).low
        gate("mover", low, low > 0.04)
    if cell == "thin_tilt":
        record = RECORDS[c.STUDY.slug]
        for key, limit in (("wald_above", 0.015), ("reverse_above", 0.010)):
            delta = (d[key].astype(float) - d.above.astype(float)).to_numpy()
            low = mean_difference_interval(
                np.pad(delta, (0, missing)),
                replicates=record.margins.bootstrap_replicates,
                confidence_level=0.99,
                seed=stream_seed(record, "paired", cell, key),
            ).low
            gate(key, low, low > limit)
    return rows


@contextmanager
def original_rules(module: Any, record: StudyRecord) -> Iterator[None]:
    """Use the declared analysis streams inside the inherited summary functions."""
    previous = module.STUDY
    try:
        module.STUDY = record
        yield
    finally:
        module.STUDY = previous


def inherited(
    record: StudyRecord,
    primary: pd.DataFrame,
    properties: pd.DataFrame,
    losses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    performance = independent_performance_tests(primary, record=record, n_jobs=1)
    module = hp if record.slug == h.STUDY.slug else mp
    with original_rules(module, record):
        if module is hp:
            controls = hp.calibration_controls(
                properties,
                record,
                labels=hp.CONTROLLED_LABELS,
                efficiency_bounds=hp.EFFICIENCY_SD,
                calibration_n=hp.CALIBRATION_N,
                shrunken_se_factor=hp.SHRUNKEN_SE_FACTOR,
                critical=hp.CRITICAL,
            )
        else:
            controls = mp.derived_rows(properties)
        complete = pd.concat([properties, controls], ignore_index=True)
        complete = pf.stamp(complete, losses)
        summary = module.summarize_properties(complete)
    return performance, summary, complete


def _draw_frame(key: Any) -> Any:
    spec, i = key
    if spec.study == h.STUDY.slug:
        return hp.draw(spec.fit, spec.n, spec.seed(i))
    return mp.draw_frame(spec.family, spec.label, spec.n, spec.seed(i))


def account(
    groups: Any,
    record: StudyRecord,
    primary: pd.DataFrame,
    complete: pd.DataFrame,
    summary: pd.DataFrame,
    primary_lost: pd.DataFrame,
    prop_lost: pd.DataFrame,
    artifacts: Any,
    rows: Any,
) -> Any:
    from tests.studies.x334_driver import index, scenarios

    if not primary_lost.empty:
        audit = failures.truth_accounting(primary, primary_lost, record=record, n_jobs=1)
        artifacts["primary-accounting.csv"] = audit
        rows.append({"cell": "primary__accounting", "passed": failures.red(audit).empty})
    if not prop_lost.empty:
        module = hp if record.slug == h.STUDY.slug else mp
        keys = [(s, i) for s in groups if s.family != "primary" for i in range(s.count)]
        witnesses = replication._witness_values(
            keys,
            prop_lost,
            cells_of=lambda key: scenarios(key).split(";"),
            replicate_of=index,
            draw=_draw_frame,
            witness=module.PROPERTY_WITNESS,
            n_jobs=1,
        )
        artifacts[pf.PROPERTY_WITNESSES] = witnesses
        with original_rules(module, record):
            audit = pf.property_accounting(
                complete, prop_lost, summary, record=record, module=module, witnesses=witnesses
            )
        artifacts["property-accounting.csv"] = audit
        rows.append({"cell": "properties__accounting", "passed": bool(audit.gate_passed.all())})


def summarize(groups: Any, records: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    record = RECORDS[next(iter(groups)).study]
    rows = []
    artifacts = {}
    details = []
    frames: list[list[pd.DataFrame]] = [[], []]
    failed: list[dict[str, Any]] = []
    for spec, values in groups.items():
        if len(values) != spec.count:
            raise ValueError(spec.key)
        valid = [v for v in values if v is not None]
        lost = spec.count - len(valid)
        failed.extend(
            {"group": spec.key, "replicate": i, "seed": spec.seed(i)}
            for i, v in enumerate(values)
            if v is None
        )
        rows.append(
            {
                "cell": spec.key + "__failure_bound",
                "value": lost,
                "passed": lost <= pf.allowed(0.01, spec.count),
            }
        )
        for side in (0, 1):
            data = pd.DataFrame([row for v in valid for row in v[side]])
            data["requested_replicates"] = spec.count
            data["failed_replicates"] = lost
            frames[side].append(data)
        if record.slug == c.STUDY.slug:
            rows.extend(contrast(spec.label, frames[0][-1], spec.count))
        x = pd.DataFrame([row for v in valid for row in v[2]])
        if len(x):
            for cell, block in x.groupby("cell"):
                rows.extend(extra(cell, block, spec.count))
            details.append(x.assign(group=spec.key))
    artifacts["losses.csv"] = pd.DataFrame(failed, columns=["group", "replicate", "seed"])
    if records is None or records.empty:
        if failed:
            raise ValueError("Missing failure records")
        primary_lost = prop_lost = pd.DataFrame()
    else:
        observed = {
            (r.group, int(i))
            for r in records.itertuples()
            for i in str(r.replicates).split(";")
            if i
        }
        if observed != {(r["group"], r["replicate"]) for r in failed}:
            raise ValueError("Unreconciled losses")
        primary_lost = records[records.phase == "primary"]
        prop_lost = records[records.phase != "primary"]
        artifacts["failure-records.csv"] = records
    artifacts["details.parquet"] = pd.concat(details, ignore_index=True)
    if record.slug == c.STUDY.slug:
        artifacts["replicates.parquet"] = pd.concat(frames[0], ignore_index=True)
    else:
        for side, tag in enumerate(("", "old-")):
            primary = pd.concat([d for d in frames[side] if "scenario" in d], ignore_index=True)
            props = pd.concat([d for d in frames[side] if "property" in d], ignore_index=True)
            perf, summary, complete = inherited(record, primary, props, prop_lost)
            artifacts[tag + "performance-tests.csv"] = perf
            artifacts[tag + "properties.csv"] = summary
            artifacts[tag + "replicates.parquet"] = primary
            artifacts[tag + "property-replicates.parquet"] = complete
            if side:
                continue
            if record.slug == m.STUDY.slug:
                artifacts.update(m.extra_artifacts(primary))
                for r in artifacts["coverage-controls.csv"].itertuples():
                    rows.append(
                        {
                            "cell": r.scenario + "/" + r.estimand + "__coverage_floor_control",
                            "passed": bool(r.passed),
                        }
                    )
                if not primary_lost.empty:
                    audit = m.account_failures(primary_lost, artifacts)
                    artifacts["control-accounting.csv"] = audit
                    rows.append(
                        {"cell": "controls__accounting", "passed": failures.red(audit).empty}
                    )
            account(
                groups, record, primary, complete, summary, primary_lost, prop_lost, artifacts, rows
            )
            for r in perf.itertuples():
                block = primary[(primary.scenario == r.scenario) & (primary.estimand == r.estimand)]
                low = cp(block.covered.sum(), int(block.requested_replicates.iloc[0])).low
                required = r.scenario not in record.reported_scenarios
                rows.append(
                    {
                        "cell": r.scenario + "/" + r.estimand,
                        "lower": low,
                        "passed": bool(r.passed and low >= record.margins.coverage_floor)
                        if required
                        else None,
                    }
                )
            for _, r in summary.iterrows():
                passed = bool(r.passed and r.property_passed)
                if r.role == "positive" and r["property"] in {
                    "interval_calibration",
                    BAND,
                    "policy_calibration",
                    "policy_variance",
                }:
                    block = complete[
                        (complete["property"] == r["property"]) & (complete.cell == r.cell)
                    ]
                    low = cp(block.covered.sum(), int(block.requested_replicates.iloc[0])).low
                    passed &= low >= (
                        0.92
                        if r["property"] in {"interval_calibration", BAND}
                        else record.margins.coverage_floor
                    )
                rows.append(
                    {
                        "cell": r["property"] + "/" + r.cell,
                        "passed": None if r.role == pv.DIAGNOSTIC_ROLE else passed,
                    }
                )
    if record.slug != c.STUDY.slug:
        reported = artifacts["old-performance-tests.csv"]
        old = {r.scenario + "/" + r.estimand: r.passed for r in reported.itertuples()}
        old.update(
            {
                r["property"] + "/" + r.cell: r.passed and r.property_passed
                for _, r in artifacts["old-properties.csv"].iterrows()
            }
        )
        for row in rows:
            row["old_reported_passed"] = old.get(row["cell"])
    artifacts["gates.csv"] = pd.DataFrame(rows)
    return artifacts
