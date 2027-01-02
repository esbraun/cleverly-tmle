"""X54 (l) tests 15 and 17 on S-l1's committed record (``few-cluster-point-estimands``).

S-l1 commits a moments record (``record_kind="moments"``, plan 5.7, rev 6.1): the in-shard
summary ``properties.csv``, the additive cell moments, the audit block of replicates 0 to 99, the
failure accounting and the per-key floors ``point-floors.csv``. These tests read it:

- **Test 15 (post-run).** The floor table recomputes from the committed summary and accounting;
  every red is owned; the package's tables are that floor table: each point kind's entry is its
  measured floor raised to its family's ATE floor, each family's ATE floor is the larger of the
  earlier studies' and S-l1's, and the magnitude bounds are the pilot's declared ones.
- **Test 17 (moment record).** Plan 5.7's fast-suite checks: (1) G1 and G2 recomputed from the
  moments equal the committed summary; (2) the delta-method ratio ends lie within 0.005 of the
  committed bootstrap ends where the SEs are light-tailed, with the exceptions below; (3) the
  audit block rebuilds the committed block-0 moments exactly, the replicate checksums hold, and
  every declared cell appears once; (4) the accounting's lost fits are the moments' lost draws;
  (5) the per-draw truth of a learned-rule kind varies and enters the errors. The constructed
  witnesses of checks 2 and 5 are ``test_few_cluster_moments``'s.

**The exceptions to check 2.** The declared check measured at most 0.002 on part (k). On S-l1's
light-tailed cells the gap exceeds 0.005 in 144 positive SE-ratio ends. All are ratio-scale
working-model coefficients (107 of ``msm_log``, 37 of ``msm_logit``, 38 of them intercepts) at 6 to
10 clusters: their errors are heavy-tailed (error kurtosis up to 219) though their SEs are not, so
the delta method's fourth-moment term is itself noisy. One paired end misses too (0.011, a ``DRTMLE`` arm mean at 10 clusters on the
cluster-randomized law). Every exception lies below its key's floor and reads the same clause
verdict both ways. The test holds each exception to those conditions and pins their count, so a
new one fails.

**The record.** The property shards, the combine and the primary ran under the clustered arm rule
(X313). The ``projection_log_ratio`` keys ran again with X392's interval derivative, and the manifest
records both sources. Every positive passes from its key's package entry up. Four ``DRTMLE`` keys read a floor
above the first run's entry (:data:`RAISED_BY_RERUN`), and the package raised them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import _inference_status as status
from cleverly.estimators import _estimand_kinds
from cleverly.utils.quantiles import beta_quantile
from tests.diagnostics.x313_later_code import run as later_code
from tests.diagnostics.x392_withheld_intervals import run as withheld
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_point_estimands as study
from tests.studies import few_cluster_point_estimands_pilot as pilot
from tests.studies import few_cluster_point_estimands_properties as properties
from tests.studies.evidence import red_cells

pytestmark = pytest.mark.xdist_group("few_cluster_point_estimands_record")

ARTIFACTS = study.STUDY.artifacts
LEVEL = 0.99
#: G2's margin, in spreads (plan 5.0).
MARGIN = 0.25
#: The declared agreement of the delta-method and bootstrap ends at 8,000 draws (plan 5.7).
AGREEMENT = 0.005
#: The heavy-SE flag (plan 5.7): sample kurtosis of the positive arm's SE above this.
HEAVY_KURTOSIS = 20.0
#: The clause-2 threshold of the positive SE ratio and the clause-1 threshold of the paired one.
CLAUSE_TWO = 1.20
CLAUSE_ONE = 0.80
#: The kinds whose light-SE cells may miss the agreement (module docstring), and the count.
RATIO_KINDS = frozenset({"msm_log", "msm_logit"})
SE_EXCEPTIONS = 144
#: The entries the rerun under the clustered arm rule raised, each of declared-mechanism ``DRTMLE``.
RAISED_BY_RERUN = {
    ("drtmle_cross_fitted_known_mechanism", kind): count
    for kind, count in {"arms3_mean": 15, "par": 10, "rr": 10, "stratum_arm_mean": 20}.items()
}
PAIRED_EXCEPTIONS = 1
#: The moment columns that depend on the per-cell shift, compared at plan 5.7's tolerance.
SHIFTED = frozenset({"shift", "pd1", "pd2", "pd3", "pd4"})
#: The audit cells check 3 rebuilds: every 400th declared estimate cell, which spans the fits.
AUDIT_STRIDE = 400


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / "properties.csv", keep_default_na=False, na_values=[""])


@pytest.fixture(scope="module")
def moments() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / "property-moments.parquet")


@pytest.fixture(scope="module")
def cells(moments: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """One row per estimate cell: its moments over every block, its positive and control
    summary rows (``pos_*``, ``ctl_*``), its kind, family and floor."""
    whole = fm.combine([moments], blocks=False).set_index("cell")
    reference = summary.loc[summary["property"] == "few_cluster_reference"]
    stem = reference["cell"].str.rsplit("__", n=1)
    arm = stem.str[1]
    positive = reference.loc[arm == fm.POSITIVE_ARM].set_index(stem.str[0][arm == fm.POSITIVE_ARM])
    control = reference.loc[arm == fm.CONTROL_ARM].set_index(stem.str[0][arm == fm.CONTROL_ARM])
    out = whole.join(positive.add_prefix("pos_"), how="outer").join(
        control.add_prefix("ctl_"), how="outer"
    )
    declared = study.declared_cells()
    names = (
        declared["fit"]
        + "-"
        + declared["option"]
        + "-"
        + declared["estimand"]
        + "__"
        + declared["law"]
        + "__j"
        + declared["clusters"].astype(str)
    )
    out["kind"] = declared.set_index(names)["kind"].reindex(out.index)
    out["clusters"] = out.index.str.rsplit("__j", n=1).str[1].astype(int)
    fit = out.index.str.split("-", n=1).str[0]
    out["package_family"] = fit.map(study.family_of).map(study.PACKAGE_FAMILIES)
    return out


# ------------------------------------------------------------------------------------ test 15


def test_the_floor_table_recomputes_and_every_red_is_owned(summary: pd.DataFrame) -> None:
    """Test 15: ``point-floors.csv`` is the routes recomputed from the committed summary and
    accounting, and no route leaves a red without an owner."""
    committed = pd.read_csv(ARTIFACTS / study.POINT_FLOORS, keep_default_na=False, na_values=[""])
    routes = properties.routes(summary, floor.accounting_failures(ARTIFACTS))
    recomputed = properties.floor_table(routes).reset_index(drop=True)
    assert recomputed.astype(str).equals(committed.astype(str))
    assert (committed["unowned"] == 0).all()
    for route in routes.values():
        assert None not in route.owners.values()


def test_the_package_tables_are_the_largest_reading() -> None:
    """Test 15: each point kind's entry is the larger of the first run's floor
    (``point-floors-registered.csv``) and this record's, raised to its family's ATE floor; each
    family's ATE floor is the largest of the earlier studies' and both records'; every point
    entry is a measured key. A rerun raises an entry and never lowers one."""
    registered, recorded = study.registered_floors(), study.recorded_floors()
    assert set(registered) == set(recorded)
    measured = {key: max(value, recorded[key]) for key, value in registered.items()}
    for family, before in floor.POINT_CONTRAST_FLOORS_BEFORE_L.items():
        assert status.CLUSTER_INTERVAL_FLOORS[family] == max(before, measured[(family, "ate")])
    expected = {
        (family, kind): max(value, status.CLUSTER_INTERVAL_FLOORS[family])
        for (family, kind), value in measured.items()
        if kind != status.MEASURED_POINT_ESTIMAND
    }
    assert dict(status._MEASURED_POINT_FLOORS) == expected
    assert dict(study.measured_floors()) == expected | {
        (f, "ate"): status.CLUSTER_INTERVAL_FLOORS[f] for f in floor.POINT_CONTRAST_FLOORS_BEFORE_L
    }
    raised = {
        ("tmle_fold_evaluated", "learned_rule_contrast_static"),
        ("tmle_fold_evaluated", "learned_rule_mean"),
        ("tmle_fold_evaluated", "regime_contrast"),
        ("tmle_fold_evaluated", "regime_mean"),
        ("tmle_in_sample", "regime_contrast"),
        ("tmle_in_sample", "regime_mean"),
        ("tmle_stacked", "learned_rule_contrast_static"),
        ("tmle_stacked", "regime_contrast"),
        ("tmle_stacked", "regime_mean"),
    }
    assert dict(study.historical_floors()) == dict(study.measured_floors()) | dict.fromkeys(
        raised, 40
    )
    assert raised == status._UNMEASURED_POINT_ENTRIES
    assert dict(status.POINT_ESTIMAND_FLOORS) == expected | dict.fromkeys(raised, 40)


def test_the_rerun_raises_the_named_entries_alone() -> None:
    """The entries that this record reads above the first run's (:data:`RAISED_BY_RERUN`)."""
    registered, recorded = study.registered_floors(), study.recorded_floors()
    raised = {
        (family, kind): study.measured_floors()[family, kind]
        for (family, kind), value in recorded.items()
        if value > max(registered[(family, kind)], study.measured_floors()[family, "ate"])
    }
    assert raised == RAISED_BY_RERUN


def test_the_magnitude_bounds_are_the_pilots() -> None:
    """Test 15, its magnitude half: the follow-share and shift bounds are the pilot's declared
    ones on the point families."""
    _, follow = pilot.follow_table_bounds(pd.read_csv(ARTIFACTS / pilot.FOLLOW))
    point = {key: v for key, v in status.MEASURED_FOLLOW_SHARES.items() if len(key) == 2}
    assert point == follow
    data = pd.read_csv(ARTIFACTS / pilot.DATA)
    shifts = {key: v for key, v in status.MEASURED_SHIFT_BOUNDS.items() if len(key) == 2}
    assert shifts == pilot.shift_bounds(data)
    assert _estimand_kinds.MEASURED_SHIFT_BOUNDS is status.MEASURED_SHIFT_BOUNDS


def test_every_red_from_the_package_entry_up_is_an_unlicensed_control(
    summary: pd.DataFrame,
) -> None:
    """At every count from its key's package entry up, a red is an IID control whose positive
    passes and whose only failing condition is the first control clause, on a ``(law, estimate)``
    its key does not license, so the control has nothing to detect. A red positive, a control that
    fails the second clause on an over-wide positive, or a licensed first-clause failure fails
    here. The first run after X151 held over-wide positives on 62 keys."""
    rows = summary.set_index("cell")
    lost = {name.rsplit("/", 1)[-1] for name in floor.accounting_failures(ARTIFACTS)}
    routes = properties.routes(summary, floor.accounting_failures(ARTIFACTS))
    licensing = pilot.clause_one_licensing(
        pd.read_csv(ARTIFACTS / pilot.CLAUSE_ONE, keep_default_na=False, na_values=[""])
    )
    examined = 0
    for (family, kind), route in routes.items():
        entry = red_cells.package_floor(study.PACKAGE_FAMILIES[family], kind)
        # Continue judging all historical reds even when the new default is higher.
        measured = study.measured_floors()[study.PACKAGE_FAMILIES[family], kind]
        assert measured <= entry
        entry = measured
        assert route.floor <= entry, (family, kind)
        for red in route.owners:
            name = red.split("/", 1)[1]
            stem, arm = name.rsplit("__", 1)
            if int(stem.rsplit("__j", 1)[1]) < entry:
                continue
            examined += 1
            assert arm == properties.CONTROL_ARM, name
            assert name not in lost, name
            assert bool(rows.loc[f"{stem}__{floor.REFERENCE_ARM}", "passed"]), name
            shown, one, two = floor.control_clauses({"cell": name, **rows.loc[name].to_dict()})
            assert (shown, one, two) == (True, False, True), name
            head, law = stem.split("__")[:2]
            licensed = set(licensing.get((family, kind), ()))
            assert (law, head.split("-", 2)[2]) not in licensed, name
    assert examined > 0


# ------------------------------------------------------------------------------------ test 17


def test_coverage_and_bias_recompute_from_the_moments(cells: pd.DataFrame) -> None:
    """Check 1: every cell's kept, shown and lost counts, all-draw coverage and its exact
    interval, and G2's bias, interval, spread and verdict equal the committed summary."""
    assert cells[["present", "pos_cell", "ctl_cell", "kind"]].notna().all().all()
    requested = cells["pos_requested_draws"].astype(int)
    assert (cells["present"] == cells["pos_replicates"]).all()
    assert (requested - cells["present"] == cells["pos_failed_replicates"].fillna(0)).all()
    assert (cells["shown__t_reference"] == cells["pos_shown_draws"]).all()
    hits = cells["hits__t_reference"]
    assert np.array_equal(hits / requested, cells["pos_all_draw_coverage"].to_numpy())
    assert np.allclose(hits / cells["present"], cells["pos_coverage"], rtol=1e-12, atol=0)
    for name, row in cells.iterrows():
        _, low, _ = fm.coverage_reading(
            row["hits__t_reference"], int(row["pos_requested_draws"]), LEVEL
        )
        assert low == pytest.approx(row["pos_all_draw_ci_lower"], rel=1e-12), name
        bias = fm.bias_reading(row, margin=MARGIN, level=LEVEL)
        if row["nonfinite"] > 0:
            assert not bool(row["pos_bias_equivalent"]), name
            continue
        scale = float(row["pos_empirical_se"])
        for field in ("bias", "bias_ci_lower", "bias_ci_upper"):
            assert bias[field] == pytest.approx(
                row[f"pos_{field}"], rel=1e-10, abs=1e-12 * scale
            ), (name, field)
        assert bias["empirical_se"] == pytest.approx(scale, rel=1e-10), name
        assert bias["bias_equivalent"] == bool(row["pos_bias_equivalent"]), name


def _se_kurtosis(cells: pd.DataFrame) -> pd.Series:
    n = cells["np"]
    c1, c2, c3, c4 = (cells[f"pd{k}"] / n for k in (1, 2, 3, 4))
    m2 = c2 - c1**2
    m4 = c4 - 4 * c1 * c3 + 6 * c1**2 * c2 - 3 * c1**4
    return m4 / m2**2


def test_the_delta_ends_agree_with_the_committed_bootstrap(cells: pd.DataFrame) -> None:
    """Check 2: where the positive SE's kurtosis is at most 20, both ratio ends lie within 0.005
    of the delta-method ends, except the declared ratio-slope cells (module docstring), each
    below its floor and reading the same verdict both ways."""
    light = cells.loc[_se_kurtosis(cells) <= HEAVY_KURTOSIS]
    assert len(light) > 0.9 * len(cells)
    exceptions = {"se": 0, "paired": 0}
    for name, row in light.iterrows():
        pairs = (
            ("se", fm.se_ratio(row, LEVEL).high, row["pos_se_ratio_ci_upper"], CLAUSE_TWO),
            (
                "paired",
                fm.paired_ratio(row, LEVEL).high,
                row["ctl_paired_se_ratio_ci_upper"],
                CLAUSE_ONE,
            ),
        )
        for which, delta, committed, threshold in pairs:
            if not (math.isfinite(delta) and math.isfinite(committed)):
                continue
            if abs(delta - committed) <= AGREEMENT:
                continue
            exceptions[which] += 1
            family, kind = row["package_family"], row["kind"]
            if which == "se":
                assert kind in RATIO_KINDS, (name, which)
            assert row["clusters"] < study.measured_floors()[family, kind], (name, which)
            assert (delta <= threshold) == (committed <= threshold), (name, which)
    assert exceptions == {"se": SE_EXCEPTIONS, "paired": PAIRED_EXCEPTIONS}


def _counts(values: np.ndarray) -> bool:
    """Whether a moment column holds counts (whole numbers), compared exactly."""
    numbers = values.astype(float)
    finite = numbers[np.isfinite(numbers)]
    return bool(np.array_equal(finite, np.round(finite)))


def test_the_audit_block_rebuilds_its_moments(moments: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Check 3: on every 400th estimate cell, the arm rows rebuilt from the audit block give the
    committed block-0 moments exactly; every cell's replicate checksums are those of the
    requested draws less the lost ones, and its audit rows are the first ones of them; every declared cell appears once in the summary."""
    audit = pd.read_parquet(ARTIFACTS / "property-audit-rows.parquet")
    block0 = moments.loc[moments["block"] == 0].set_index("cell")
    sample = sorted(block0.index)[::AUDIT_STRIDE]
    rows = study.rebuild_rows(audit.loc[audit["estimate_cell"].isin(sample)])
    rebuilt = study.key_moments(rows, audit=study.AUDIT_REPLICATES)
    rebuilt = rebuilt.loc[rebuilt["block"] == 0].set_index("cell")
    assert sorted(rebuilt.index) == sample
    for column in rebuilt.columns:
        left = rebuilt[column].reindex(sample).to_numpy()
        right = block0.loc[sample, column].to_numpy()
        if column in SHIFTED:
            # The shift is a mean over the cell's block-0 rows, whose last bit depends on
            # their order; the shifted powers carry it.
            scale = block0.loc[sample, "ps2"].to_numpy()
            assert np.allclose(left, right, rtol=1e-10, atol=1e-12 * scale.max()), column
        elif _counts(right):
            assert np.array_equal(left, right, equal_nan=True), column
        else:
            # A sum of powers of the errors or SEs: the CI runner's libm and summation order
            # move its last bits (pe3 differed there), so it is held at plan 5.7's tolerance;
            # every count and extremum above stays exact.
            finite = np.nan_to_num(np.abs(right.astype(float)), nan=0.0)
            atol = 1e-12 * max(float(finite.max()), 1.0)
            assert np.allclose(left, right, rtol=1e-10, atol=atol, equal_nan=True), column

    whole = fm.combine([moments], blocks=False).set_index("cell")
    lost = _lost_replicates()
    replicates = study.PROPERTY_REPLICATES
    full = (sum(range(replicates)), sum(r * r for r in range(replicates)))
    for name, row in whole.iterrows():
        gone = lost.get(name, [])
        assert int(row["rid1"]) == full[0] - sum(gone), name
        assert int(row["rid2"]) == full[1] - sum(r * r for r in gone), name
    held = audit.groupby("estimate_cell")["replicate"].agg(sorted)
    block = range(study.AUDIT_REPLICATES)
    wanted = {name: [r for r in block if r not in set(lost.get(name, []))] for name in whole.index}
    assert held.to_dict() == {name: draws for name, draws in wanted.items() if draws}
    names = summary.loc[summary["property"] == "few_cluster_reference", "cell"]
    assert not names.duplicated().any()
    assert set(names.str.rsplit("__", n=1).str[0]) == set(whole.index)
    declared = study.declared_cells()
    assert len(whole) == len(declared) == len(declared.drop_duplicates())


def test_the_screen_on_later_code_reads_every_cell_it_judges() -> None:
    """The screen behind the study's row in ``recorded-before.md`` holds one row for each cell from
    the package's entry up that a later change moves, and each stands."""
    reading = pd.read_csv(later_code.HERE / "reading.csv")
    current = set(later_code._judged(study.historical_floors()))
    # The historical screen included cells between the measured and default entries.
    historical = set(later_code._judged(study.measured_floors()))
    assert current <= historical
    judged = {cell.removesuffix(later_code.POSITIVE) for cell in historical}
    assert not reading["cell"].duplicated().any()
    assert set(reading["cell"]) == judged
    assert reading["stands"].all()


def _lost_replicates() -> dict[str, list[int]]:
    """Each estimate cell's lost replicate ids, off the per-fit failure records."""
    failures = pd.read_csv(ARTIFACTS / "property-failures.csv")
    prefix, suffix = f"{floor.FAMILY}/", f"__{fm.POSITIVE_ARM}"
    out: dict[str, list[int]] = {}
    for row in failures.itertuples(index=False):
        for scenario in str(row.scenarios).split(";"):
            if scenario.startswith(prefix) and scenario.endswith(suffix):
                cell = scenario[len(prefix) : -len(suffix)]
                out.setdefault(cell, []).append(int(row.replicates))
    return out


def test_the_accounting_lost_fits_are_the_moments(cells: pd.DataFrame) -> None:
    """Check 4: the failure accounting's lost draws per cell equal the requested draws less the
    kept ones the moments count."""
    accounting = pd.read_csv(ARTIFACTS / "property-failure-accounting.csv")
    positive = accounting.loc[accounting["cell"].str.endswith(f"__{fm.POSITIVE_ARM}")]
    stem = positive["cell"].str.rsplit("__", n=1).str[0]
    failed = positive.assign(cell=stem).groupby("cell")["failed"].max()
    kept_lost = (cells["pos_requested_draws"] - cells["present"]).astype(int)
    assert failed.reindex(cells.index, fill_value=0).astype(int).equals(kept_lost)
    lost = _lost_replicates()
    assert {cell: len(ids) for cell, ids in lost.items()} == {
        cell: int(count) for cell, count in kept_lost.items() if count
    }


def test_every_interval_verdict_follows_from_the_moments(cells: pd.DataFrame) -> None:
    """Each positive's withheld count, both ends of its coverage and its verdict, from the moments
    and the accounting: it passes when the lower end is at least 0.90, the bias is within its
    margin and its failure accounting passes. A swap of two cells' verdicts fails here."""
    requested = cells["pos_requested_draws"].astype(int)
    hits = cells["hits__t_reference"].astype(int)
    withheld = cells["present"] - cells["shown__t_reference"]
    assert (withheld == cells["pos_withheld_draws"]).all()
    tail = (1.0 - LEVEL) / 2.0
    missed = requested - hits
    low = np.where(hits == 0, 0.0, beta_quantile(tail, hits.clip(lower=1), missed + 1))
    high = np.where(missed == 0, 1.0, beta_quantile(1.0 - tail, hits + 1, missed.clip(lower=1)))
    assert np.allclose(low, cells["pos_all_draw_ci_lower"], rtol=1e-10, atol=0)
    assert np.allclose(high, cells["pos_all_draw_ci_upper"], rtol=1e-10, atol=0)
    unaccounted = {
        name.rsplit("/", 1)[-1].removesuffix(f"__{fm.POSITIVE_ARM}")
        for name in floor.accounting_failures(ARTIFACTS)
        if name.endswith(f"__{fm.POSITIVE_ARM}")
    }
    accounted = ~cells.index.isin(unaccounted)
    expected = (low >= 0.90) & cells["pos_bias_equivalent"].astype(bool) & accounted
    wrong = cells.index[expected != cells["pos_passed"].astype(bool)]
    assert list(wrong) == []


def test_the_composite_names_both_sources() -> None:
    """The manifest of the partial rerun (X392) names the 63 replaced keys and their revision, the
    earlier run they were put into, and the digest of every inherited row. Damage to any fails."""
    manifest = json.loads((ARTIFACTS / "manifest.json").read_bytes())
    assert study.replacement_findings(manifest) == []

    def damaged(change: Callable[[dict[str, Any]], object]) -> list[str]:
        copy = json.loads(json.dumps(manifest))
        change(copy)
        return study.replacement_findings(copy)

    first = next(iter(manifest["composite"]["selection"]))
    assert damaged(lambda m: m.pop("generation_mode"))
    assert damaged(lambda m: m["composite"]["selection"].pop(first))
    assert damaged(lambda m: m["composite"]["baseline"]["manifest"].update(slug="other"))
    assert damaged(lambda m: m["composite"]["replacement"]["subject"].update(numpy="0"))
    assert damaged(lambda m: m["composite"]["analysis"]["source"]["subject"].update(numpy="0"))

    def corrupt_modules(m: dict[str, Any]) -> None:
        stamp = m["composite"]["replacement"]
        stamp["modules"][next(iter(stamp["modules"]))] = "0" * 64
        m["composite"]["analysis"]["source"] = stamp

    assert damaged(corrupt_modules)
    assert damaged(lambda m: m["configuration"].pop("property_failure_bound"))
    assert damaged(lambda m: m["sha256"].update({"summary.csv": "0"}))
    assert damaged(lambda m: m["composite"]["retained_sha256"].update({"properties.csv": "0"}))


@pytest.mark.parametrize("name", sorted(study.RETAINED_SHA256))
def test_the_partial_rerun_left_the_other_rows_alone(name: str) -> None:
    """The rows outside the replaced option are the earlier run's, by value and in order."""
    frame = study._table(ARTIFACTS / name)
    assert study.replaced_row_findings(name, frame) == []
    if name == study.PROPERTY_TIMING:
        at = frame.index[~study._ratio_rows(frame)][0]
        frame.loc[at, "cpu_seconds"] += 1.0
        assert study.replaced_row_findings(name, frame)


def test_the_diagnosis_reads_every_failing_projection(summary: pd.DataFrame) -> None:
    """The fresh comparison covers each red log-ratio positive, moves no point estimate and
    leaves the fits with estimated probabilities alone."""
    reading = pd.read_csv(withheld.HERE / "reading.csv")
    named = (
        reading["fit"]
        + f"-{withheld.OPTION}-"
        + reading["estimand"]
        + "__"
        + reading["law"]
        + "__j"
        + reading["clusters"].astype(str)
        + f"__{fm.POSITIVE_ARM}"
    )
    positive = summary.loc[summary["role"] == "positive"]
    red = positive.loc[~positive["passed"].astype(bool), "cell"]
    assert set(red[red.str.contains(f"-{withheld.OPTION}-", regex=False)]) == set(
        named[reading["red"]]
    )
    for version in withheld.VERSIONS:
        assert (
            reading[f"shown_{version}"] + reading[f"failed_{version}"] <= reading["draws"]
        ).all()
    assert (reading["withheld_since_record"] == reading["of_few_deciding_units"]).all()
    assert not reading["points_moved_by_x392"].any()
    estimated = reading.loc[reading["fit"].str.endswith("_estimated")]
    moved = [
        "lost_by_x392",
        "gained_by_x392",
        "std_errors_moved_by_x392",
        "lower_changed_by_x392",
        "upper_changed_by_x392",
        "status_changed_by_x392",
    ]
    assert not estimated[moved].any(axis=None)


def test_diagnostic_pairs_do_not_require_the_third_fit(tmp_path, monkeypatch):
    fit = "tmle_stacked_estimated"
    monkeypatch.setattr(withheld, "FITS", (fit,))
    monkeypatch.setattr(withheld, "DESIGNS", (("unequal_share", 6),))
    monkeypatch.setattr(withheld, "DRAWS", 4)
    for lost, version in enumerate(withheld.VERSIONS):
        rows = []
        for draw in range(4):
            key = (fit, "unequal_share", 6, draw)
            if draw == lost:
                rows.append((*key, "", None, None, "DataError", None, None))
                continue
            for term in ("(intercept)", "W1"):
                low = -2 if version == "after" and draw == 0 else -1
                rows.append((*key, f"log_crr_projection[{term}]", draw, 1, "shown", low, 5))
        pd.DataFrame(rows, columns=withheld.COLUMNS).to_csv(
            tmp_path / f"{version}.csv.gz", index=False
        )
    result = withheld.reading(tmp_path)
    assert result.filter(like="failed_").eq(1).all(axis=None)
    assert result.filter(like="paired_").eq(2).all(axis=None)
    assert result["lower_changed_by_x392"].eq(1).all()
    assert result["upper_changed_by_x392"].eq(0).all()


def test_a_learned_rule_truth_varies_and_enters_the_errors() -> None:
    """Check 5: in the audit block each learned-rule kind's per-draw truth varies, and
    replacing it by its cell mean moves the squared-error sum by more than ``1e-6`` relative."""
    audit = pd.read_parquet(
        ARTIFACTS / "property-audit-rows.parquet",
        columns=["estimate_cell", "kind", "truth", "estimate"],
    )
    for kind in sorted(k for k in study.LEARNED_KINDS if k.startswith("learned_rule")):
        rows = audit.loc[(audit["kind"] == kind) & np.isfinite(audit["estimate"])]
        assert len(rows), kind
        assert rows.groupby("estimate_cell")["truth"].var().max() > 0, kind
        mean = rows.groupby("estimate_cell")["truth"].transform("mean")
        exact = float(((rows["estimate"] - rows["truth"]) ** 2).sum())
        flat = float(((rows["estimate"] - mean) ** 2).sum())
        assert abs(flat - exact) > 1e-6 * exact, kind


@pytest.mark.parametrize("extra", [True, False])
def test_ratio_completion(tmp_path, extra):
    keys = [key for shard in study.ratio_shards() for key in shard]
    declared = study.keys()
    assert sorted(keys) == [k for k in declared if k[1] == "projection_log_ratio"]
    for key in keys if extra else keys[:-1]:
        here = tmp_path / study.key_label(key)
        here.mkdir()
        (here / "done").touch()
    if extra:
        (tmp_path / "other").mkdir()
        (tmp_path / "other" / "done").touch()
    with pytest.raises(RuntimeError, match="unfinished keys"):
        study._collect_keys(tmp_path, keys, set())


def test_ratio_replacement_removes_stale_failure_records():
    old = pd.DataFrame({"scenarios": ["a/fit-plain-ate", "a/fit-projection_log_ratio-W1"]})
    kept = study._splice(old, pd.DataFrame())
    pd.testing.assert_frame_equal(kept, old.iloc[:1])
    with pytest.raises(RuntimeError, match="mixed failure"):
        study._splice(pd.DataFrame({"scenarios": [";".join(old.scenarios)]}), pd.DataFrame())


def test_ratio_resume_reuses_the_completed_key(tmp_path, monkeypatch):
    key = study.ratio_shards()[0][0]
    folder = tmp_path / study.key_label(key)
    folder.mkdir()
    (folder / "done").touch()
    monkeypatch.setattr(study, "key_rows", lambda *a, **kw: pytest.fail("refitted completed key"))
    assert study.run_shard(
        stream="property",
        replicates=study.PROPERTY_REPLICATES,
        shard=0,
        shards=1,
        output=tmp_path,
        scratch=tmp_path / "scratch",
        costs={key: 1.0},
    ) == [folder.name]
