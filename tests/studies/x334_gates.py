"""Read both intervals without mixing the conditional subsets with calibration samples."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tests.studies.evidence import failures, performance, replication
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import property_verdicts as pv
from tests.studies.evidence.comparison import empty_equivalence
from tests.studies.evidence.inference import Interval, clopper_pearson, student_interval
from tests.studies.evidence.performance import independent_performance_tests
from tests.studies.evidence.properties import mean_difference_interval
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import stream_seed

MULTI = {"policy_pair", "none_hidden", "two_stochastic", "half_hidden"}
LENGTH = {
    "none_hidden": 1.25,
    "policy_pair": 1.10,
    "multinode_rule": 1.50,
    "multinode_policy": 1.35,
    "crossfit_policy": 1.40,
    **{x + "__ate__option": 1.35 for x in ("pricing_ltmle_tau5", "pricing_sdr_tau5")},
    **{x + "__ate__option": 1.10 for x in ("boundaries_ltmle_p4", "boundaries_sdr_p4")},
}
CONDITIONAL = (set(LENGTH) | {"half_hidden"}) - {"two_stochastic"}

HAZARD = "hazard-time-varying-multinode"
CORRELATED = "correlated-contrast-interval"
POLICY = "mtp-policy-variance"
FLOOR_ONLY = {
    "hidden_side",
    "empty_side",
    "graded_pair",
    "two_parts",
    "tied_parts",
    "low_correlation",
    "two_stochastic",
}


CONTROLS = {"two_stochastic", "half_hidden"}
BAND = "simultaneous_coverage"
PRIMARY = {"primary_rule", "primary_policy"}


def cp(k: Any, n: int) -> Interval:
    return clopper_pearson(int(k), int(n), confidence_level=0.99)


def conditional(cell: str) -> str:
    return "unflagged" if cell in MULTI or cell.startswith("pricing_ltmle") else "supported"


def supplementary_rule() -> pf.FamilyRule:
    """The supplementary table already includes the loss convention for each reading."""

    def clause(name: str, statistic: str) -> pf.Clause:
        def applies(ctx: Any, row: Any) -> bool:
            return str(row.cell).endswith("__" + name)

        def read(ctx: Any, row: Any) -> pf.Judged:
            if name == "length":
                slack = LENGTH[row.cell.removesuffix("__length")] - row.upper
            elif name == "flag_share":
                slack = 0.45 - row.upper
            elif name == "parts":
                slack = min(row["count"] - 1, float(row.value) - row["count"])
            else:
                slack = row.lower - 0.92
                if name != "reported":
                    slack = min(slack, row["count"] - 2000)
            return pf.Judged(float(slack), bool(slack >= 0))

        def candidates(ctx: Any, row: Any) -> list[tuple[str, pf.Judged]]:
            return [("losses included by reading", read(ctx, row))]

        return pf.Clause(name, statistic, applies, read, candidates, imputation=pf.SUPPORT)

    return pf.FamilyRule(
        families=frozenset({"x334_supplementary"}),
        shared="x334_gates.extra",
        clauses=tuple(
            clause(name, stat)
            for name, stat in (
                ("reported", "S2"),
                ("supported", "S2"),
                ("unflagged", "S2"),
                ("flag_share", "S2"),
                ("length", "S9m"),
                ("parts", "S16"),
            )
        ),
    )


def matrix(x: pd.DataFrame, n: int) -> pd.DataFrame:
    if x.rep.duplicated().any() or not x.rep.between(0, n - 1).all():
        raise ValueError("Unexpected replicate key")
    d = x.set_index("rep").reindex(range(n))
    d["lost"] = d.lost.fillna(1).astype(bool)
    valid = ~d.lost
    if "lo" in d and d.lo.notna().any():
        d["base"] = valid & (d.lower <= d.truth) & (d.truth <= d.upper)
        d["shown"] = valid & (d.lo <= d.truth) & (d.truth <= d.hi)
        d["below"] = d.truth < d.lo
        d["above"] = d.truth > d.hi
        d["error"] = d.estimate - d.truth
    d["supported"] = valid & d.label.eq("supported")
    d["flagged"] = valid & d.flag.eq(True) if "flag" in d else False
    d["unflagged"] = valid & ~d.flagged
    return d


def extra(
    cell: str, x: pd.DataFrame, n: int, *, contrast_cell: bool = False
) -> list[dict[str, Any]]:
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
        err = u.error
        sd = err.std()
        add(
            "__diagnostics",
            len(u),
            se_sd=u.reported.mean() / sd,
            se_rmse=u.reported.mean() / np.sqrt((err**2).mean()),
            shift=err.mean() / sd,
            below=u.below.mean(),
            above=u.above.mean(),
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
    if full or primary or contrast_cell:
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


def check_supplementary(
    module: Any, rows: list[dict[str, Any]], family: str = "x334_supplementary"
) -> None:
    rule = pf.rule_for(family, module)
    if rule is None:
        raise ValueError("Missing supplementary rule")
    for data in rows:
        if data["passed"] is None:
            continue
        row = pd.Series(data, dtype=object)
        checks = [leg.read(None, row).passed for leg in rule.clauses if leg.applies(None, row)]
        if checks != [bool(data["passed"])]:
            raise ValueError(f"Undeclared or inconsistent gate {row.cell}")


def contrast(
    cell: str, frame: pd.DataFrame, n: int, record: StudyRecord | None = None
) -> list[dict[str, Any]]:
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
                "label": cell,
                "gate": name,
                "value": value,
                "passed": bool(passed),
                "lost": missing,
            }
        )

    control = cell in CONTROLS
    floor = cell in FLOOR_ONLY or control
    if (
        floor or cell in {"rare_tilt", "rare_tilt_down", "small_tilt", "thin_tilt", "two_ways"}
    ) and not d.interval_scale.eq("skew_t").all():
        raise ValueError(f"{cell} kept control outside the skew_t rule")
    prefix = "none_" if cell in MULTI else ""
    iv = cp(d[prefix + "covered"].sum() + (missing if control else 0), n)
    gate("floor", iv.low, iv.low < 0.92 if control else iv.low >= 0.92)
    if not floor:
        gate("ceiling", iv.high, iv.high <= 0.98)
        for side in ("below", "above"):
            low = cp(d[prefix + side].astype(bool).sum() + missing, n).low
            gate(side, low, low <= 0.040)
    if cell in FLOOR_ONLY and cell != "two_stochastic":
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
        if record is None:
            raise ValueError("Missing paired analysis stream")
        for key, limit in (("wald_above", 0.015), ("reverse_above", 0.010)):
            delta = (d[key].astype(float) - d.above.astype(float)).to_numpy()
            low = mean_difference_interval(
                np.pad(delta, (0, missing)),
                replicates=record.margins.bootstrap_replicates,
                confidence_level=0.99,
                seed=stream_seed(record, "paired", cell, key),
            ).low
            gate(key, low, low > limit)
    if record is not None:
        check_supplementary(record.properties(), rows, "x334_contrast")
    return rows


def inherited(
    record: StudyRecord,
    primary: pd.DataFrame,
    properties: pd.DataFrame,
    losses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    performance = independent_performance_tests(primary, record=record, n_jobs=1)
    module = record.properties()
    if record.slug == HAZARD:
        controls = module.calibration_controls(
            properties,
            record,
            labels=module.CONTROLLED_LABELS,
            efficiency_bounds=module.EFFICIENCY_SD,
            calibration_n=module.CALIBRATION_N,
            shrunken_se_factor=module.SHRUNKEN_SE_FACTOR,
            critical=module.CRITICAL,
        )
    else:
        controls = module.derived_rows(properties)
    complete = pd.concat([properties, controls], ignore_index=True)
    complete = pf.stamp(complete, losses)
    summary = module.summarize_properties(complete)
    return performance, summary, complete


def _draw_frame(key: Any, module: Any) -> Any:
    spec, i = key
    if spec.study == HAZARD:
        return module.draw(spec.fit, spec.n, spec.seed(i))
    return module.draw_frame(spec.family, spec.label, spec.n, spec.seed(i))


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
    scenarios: Any,
) -> Any:

    if not primary_lost.empty:
        audit = failures.truth_accounting(primary, primary_lost, record=record, n_jobs=1)
        artifacts["primary-accounting.csv"] = audit
        rows.append({"cell": "primary__accounting", "passed": failures.red(audit).empty})
    if not prop_lost.empty:
        module = record.properties()
        keys = [(s, i) for s in groups if s.family != "primary" for i in range(s.count)]
        witnesses = replication._witness_values(
            keys,
            prop_lost,
            cells_of=lambda key: scenarios(key).split(";"),
            replicate_of=lambda key: key[1],
            draw=lambda key: _draw_frame(key, module),
            witness=module.PROPERTY_WITNESS,
            n_jobs=1,
        )
        artifacts[pf.PROPERTY_WITNESSES] = witnesses
        audit = pf.property_accounting(
            complete, prop_lost, summary, record=record, module=module, witnesses=witnesses
        )
        artifacts["property-accounting.csv"] = audit
        rows.append({"cell": "properties__accounting", "passed": bool(audit.gate_passed.all())})


def control_accounting(audit: pd.DataFrame) -> dict[str, Any]:
    """The gate of a study's own audits, which carry ``passed`` and no ``gate_passed``."""
    return {"cell": "controls__accounting", "passed": bool(audit.passed.all())}


def append_inherited(
    rows: list[dict[str, Any]],
    record: StudyRecord,
    primary: pd.DataFrame,
    complete: pd.DataFrame,
    perf: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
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
            block = complete[(complete["property"] == r["property"]) & (complete.cell == r.cell)]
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


def summarize(
    groups: Any, records: pd.DataFrame | None, record: StudyRecord, scenarios: Any
) -> dict[str, pd.DataFrame]:
    if any(spec.study != record.slug for spec in groups):
        raise ValueError("Mixed studies")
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
        if record.slug == CORRELATED:
            rows.extend(contrast(spec.label, frames[0][-1], spec.count, record))
        x = pd.DataFrame([row for v in valid for row in v[2]])
        if len(x):
            for cell, block in x.groupby("cell"):
                readings = extra(cell, block, spec.count, contrast_cell=record.slug == CORRELATED)
                check_supplementary(record.properties(), readings)
                rows.extend(readings)
            details.append(x.assign(group=spec.key))
    if failed:
        artifacts["losses.csv"] = pd.DataFrame(failed)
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
    if record.slug == CORRELATED:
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
            if record.slug == POLICY:
                m = record.runner()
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
                    rows.append(control_accounting(audit))
            account(
                groups,
                record,
                primary,
                complete,
                summary,
                primary_lost,
                prop_lost,
                artifacts,
                rows,
                scenarios,
            )
            append_inherited(rows, record, primary, complete, perf, summary)
    if record.slug != CORRELATED:
        append_comparison(
            rows, artifacts["old-performance-tests.csv"], artifacts["old-properties.csv"]
        )
    artifacts["gates.csv"] = pd.DataFrame(rows)
    return publication(record, artifacts)


def append_comparison(
    rows: list[dict[str, Any]], reported: pd.DataFrame, properties: pd.DataFrame
) -> None:
    old = {r.scenario + "/" + r.estimand: r.passed for r in reported.itertuples()}
    old.update(
        {
            r["property"] + "/" + r.cell: r.passed and r.property_passed
            for _, r in properties.iterrows()
        }
    )
    for row in rows:
        row["old_reported_passed"] = old.get(row["cell"])


def compact(x: pd.DataFrame, correlated: bool) -> pd.DataFrame:
    """Keep the two coverage indicators and the inputs to conditional diagnostics."""
    d = x[["group", "cell", "rep", "flag", "parts"]].copy()
    band = x.cell.eq(BAND)
    d["base"] = x.lower.le(x.truth) & x.upper.ge(x.truth)
    d["below"] = x.lo.gt(x.truth)
    d["above"] = x.hi.lt(x.truth)
    d["shown"] = ~(d.below | d.above | x.lost.astype(bool))
    if band.any():
        d.loc[band, "shown"] = x.loc[band, "shown"].astype(bool)
        d.loc[band, "base"] = x.loc[band, "base"].astype(bool)
    if correlated:
        # The first reading, support and estimation errors live in the fit tables.
        d["label"] = x.label.where(x.cell == "primary")
        multi = x.cell.isin(MULTI)
        d["reported"] = x.reported.where(multi)
        for col in ("below", "above", "shown"):
            d[col] = d[col].astype("boolean").where(multi)
        return d.drop(columns="base")
    d["label"] = x.label
    d["lost"] = x.lost
    d["error"] = (x.estimate - x.truth).where(x.label.eq("supported"))
    d["reported"] = x.reported
    return d


def contrast_tables(fits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = fits.scenario.eq("primary")
    columns = [*REPLICATE_COLUMNS, "requested_replicates", "failed_replicates"]
    p = fits.loc[primary, [*columns, "label", "interval_scale", "withheld", "above", "below"]]
    q = fits.loc[
        ~primary,
        [
            "scenario",
            "replicate",
            "n",
            "requested_replicates",
            "failed_replicates",
            "estimate",
            "truth",
            "std_error",
            "covered",
            "label",
            "interval_scale",
            "withheld",
            "above",
            "below",
            "none_covered",
            "none_above",
            "none_below",
            "plain_covered",
            "mover_covered",
            "mover_below",
            "mover_above",
            "length",
            "none_length",
            "mover_length",
            "wald_above",
            "reverse_above",
        ],
    ].rename(columns={"scenario": "cell"})
    # Store the tail indicators as counts so the differential exercises each tail.
    for column in ("below", "above", "wald_above", "reverse_above"):
        q[column] = q[column].astype(float)
    q["property"] = "contrast_interval"
    q["role"] = np.where(q.cell.isin(CONTROLS), "control", "positive")
    q["rejected"] = 1 - q.covered
    return p.reset_index(drop=True), q.reset_index(drop=True)


def publication(record: StudyRecord, tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Convert a collection to the registered files, without changing a reading."""
    out = {
        k: v
        for k, v in tables.items()
        if not k.startswith("old-") and (k != "losses.csv" or len(v))
    }
    correlated = record.slug == CORRELATED
    out["details.parquet"] = compact(tables["details.parquet"], correlated)
    if record.slug == POLICY:
        # Unflagged SEs and all estimates already live in the option fit rows.
        d = out["details.parquet"]
        unflagged = ~d.flag & d.lost.eq(0)
        if not d.reported[unflagged].eq(tables["details.parquet"].se[unflagged]).all():
            raise ValueError("Unflagged policy SE differs from the option SE")
        d["reported"] = d.reported.where(d.flag)
        out["details.parquet"] = d.drop(columns=["error", "above"])
    primary = tables["replicates.parquet"]
    if correlated:
        primary, props = contrast_tables(primary)
        out["replicates.parquet"] = primary
        out["property-replicates.parquet"] = props
        out["properties.csv"] = record.properties().summarize_properties(props)
        out["performance-tests.csv"] = independent_performance_tests(
            primary, record=record, n_jobs=1
        )
    out["replicates.parquet"] = primary.loc[:, list(REPLICATE_COLUMNS)]
    out["summary.csv"] = performance.summarize(primary)
    out["equivalence.csv"] = empty_equivalence()
    return out


def supplement(
    record: StudyRecord, x: pd.DataFrame, fits: pd.DataFrame, n: int
) -> list[dict[str, Any]]:
    cell = x.cell.iloc[0]
    if record.slug == CORRELATED:
        d = fits.set_index("replicate").loc[x.rep]
        x = x.assign(
            lost=d.withheld.to_numpy(),
            label=d.label.to_numpy(),
            error=(d.estimate - d.truth).to_numpy(),
            se=d.std_error.to_numpy(),
        )
        x["base"] = d.covered.to_numpy(bool)
        if cell not in MULTI:
            x["reported"] = x.se
            x["below"] = d.below.to_numpy(bool)
            x["above"] = d.above.to_numpy(bool)
            x["shown"] = x.base
        else:
            for col in ("below", "above", "shown"):
                x[col] = x[col].astype(bool)
    elif record.slug == POLICY:
        block = fits.loc[fits.cell == cell].set_index("replicate", verify_integrity=True).loc[x.rep]
        x = x.assign(
            se=block.std_error.to_numpy(),
            reported=np.where(x.flag, x.reported, block.std_error),
            error=(block.estimate - block.truth).to_numpy(),
            above=~(x.below | x.shown | x.lost.astype(bool)),
        )
    elif cell in LENGTH or cell in PRIMARY:
        if cell in PRIMARY:
            estimand = record.runner().ARMS[cell.removeprefix("primary_")]
            block = fits.loc[fits.estimand == estimand]
        else:
            key = cell + "__correctly_specified" if record.slug == HAZARD else cell
            block = fits.loc[fits.cell == key]
        se = block.set_index("replicate", verify_integrity=True).loc[x.rep, "std_error"]
        x = x.assign(se=se.to_numpy())
    readings = extra(cell, x, n, contrast_cell=record.slug == CORRELATED)
    check_supplementary(record.properties(), readings)
    return readings


def replay(
    record: StudyRecord,
    specs: Any,
    scenarios: Any,
    primary: pd.DataFrame,
    props: pd.DataFrame,
    details: pd.DataFrame,
) -> pd.DataFrame:
    """Rebuild all decisions from complete collections, including fit counts and pairings."""
    rows = []
    primary = primary.assign(requested_replicates=record.replicates, failed_replicates=0)
    if record.slug == CORRELATED:
        primary = primary.assign(
            label=details.loc[details.cell == "primary"]
            .set_index("rep")
            .label.reindex(primary.replicate)
            .to_numpy(),
            withheld=primary.ci_lower.isna().astype(int),
            below=primary.truth < primary.ci_lower,
            above=primary.truth > primary.ci_upper,
        )
    by_primary = dict(tuple(primary.groupby("scenario")))
    by_prop = {f"{family}/{cell}": b for (family, cell), b in props.groupby(["property", "cell"])}
    by_group = dict(tuple(details.groupby("group")))
    for spec in specs:
        groups = by_primary if spec.family == "primary" else by_prop
        for name in scenarios((spec, 0)).split(";"):
            block = groups[name]
            keys = block.replicate
            if (
                block.duplicated(
                    ["replicate", "estimand"] if "scenario" in block else ["replicate"]
                ).any()
                or not keys.between(0, spec.count - 1).all()
                or not block.requested_replicates.eq(spec.count).all()
            ):
                raise ValueError(f"Invalid draws in {name}")
            lost = spec.count - keys.nunique()
            if lost or not block.failed_replicates.eq(lost).all():
                raise ValueError(f"Expected complete fits for {name}")
        rows.append(
            {
                "cell": spec.key + "__failure_bound",
                "value": lost,
                "passed": lost <= pf.allowed(0.01, spec.count),
            }
        )
        if record.slug == CORRELATED:
            rows.extend(contrast(spec.label, block, spec.count, record))
        if spec.key in by_group:
            for _, x in by_group.pop(spec.key).groupby("cell"):
                if len(x) != spec.count:
                    raise ValueError("Incomplete details")
                fits = block
                if record.slug != CORRELATED:
                    fits = primary if spec.family == "primary" else props
                rows.extend(supplement(record, x, fits, spec.count))
    if by_group:
        raise ValueError("Unknown fit set")
    if record.slug != CORRELATED:
        if record.slug == POLICY:
            for r in record.runner().coverage_controls(primary).itertuples():
                rows.append(
                    {
                        "cell": r.scenario + "/" + r.estimand + "__coverage_floor_control",
                        "passed": bool(r.passed),
                    }
                )
        perf = independent_performance_tests(primary, record=record, n_jobs=1)
        summary = record.properties().summarize_properties(props)
        append_inherited(rows, record, primary, props, perf, summary)
        reported, comparison = reported_tests(record, primary, props, details)
        append_comparison(rows, reported, comparison)
    return pd.DataFrame(rows)


def reported_tests(
    record: StudyRecord, primary: pd.DataFrame, props: pd.DataFrame, details: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the former tests on reported intervals, rebuilding their derived controls."""
    module = record.properties()
    runner = record.runner()
    primary = primary.copy()
    derived = {name for names in module.DERIVED_CELLS.values() for name in names}
    original = props.loc[~(props["property"] + "/" + props.cell).isin(derived)].copy()
    blocks = {k: v.set_index("rep") for k, v in details.groupby("cell")}

    def replace_interval(frame: pd.DataFrame, index: Any, cell: str) -> None:
        d = blocks[cell].loc[frame.loc[index, "replicate"]]
        frame.loc[index, "covered"] = d.shown.to_numpy(int)
        reported = d.reported.to_numpy(float)
        if record.slug == POLICY:
            reported = np.where(d.flag, reported, frame.loc[index, "std_error"])
        frame.loc[index, "std_error"] = reported

    if record.slug == HAZARD:
        labels = {v: "primary_" + k for k, v in runner.ARMS.items()}
        for name, index in primary.groupby("estimand").groups.items():
            if name.startswith("ate"):
                replace_interval(primary, index, labels.get(name, "primary-multinode__" + name))
    for (family, cell), index in original.groupby(["property", "cell"]).groups.items():
        label, _, suffix = cell.partition("__")
        if record.slug == POLICY:
            if cell in blocks:
                replace_interval(original, index, cell)
        elif family == BAND:
            if cell.endswith("__simultaneous_band"):
                original.loc[index, "covered"] = (
                    blocks[BAND].loc[original.loc[index, "replicate"], "shown"].to_numpy(int)
                )
            else:
                # The historical pointwise intersections were not published. Covering
                # every member requires covering all nine contrasts. Even this upper
                # bound must clear the control on the same draws.
                contrasts = details[
                    (details.group == "interval_calibration-multinode") & (details.cell != BAND)
                ]
                joint = contrasts.groupby("rep").shown.all()
                if cp(joint.sum(), len(joint)).high >= 1 - record.margins.alpha:
                    raise ValueError("Cannot establish the reported pointwise control")
        elif family == "interval_calibration" and label in blocks:
            replace_interval(original, index, label)
        elif family in ("double_robustness", "root_n_and_efficiency"):
            key = f"{family}-{suffix}__{label}"
            if key in blocks:
                replace_interval(original, index, key)
    perf, summary, _ = inherited(record, primary, original)
    return perf, summary
