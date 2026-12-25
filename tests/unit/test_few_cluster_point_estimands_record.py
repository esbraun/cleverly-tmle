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
light-tailed cells the gap exceeds 0.005 in 148 positive SE-ratio ends. 146 are ratio-scale
working-model and projection slopes (``msm_log``, ``msm_logit``, ``log_crr_projection``) at 6 to
10 clusters: their errors are heavy-tailed (error kurtosis 9 to 145) though their SEs are not, so
the delta method's fourth-moment term is itself noisy. The other two are the in-sample attributable
fraction at 8 clusters on ``equal10`` (:data:`PAF_EXCEPTIONS`, gaps 0.0058 and 0.0051), which the
X151 F1 and F5 regeneration added: its SE-ratio end sits near 1.18, where the leverage widening
puts it. One paired end misses too (0.011, a ``DRTMLE`` arm mean at 10 clusters on the
cluster-randomized law). Every exception lies below its key's floor and reads the same clause
verdict both ways. The test holds each exception to those conditions and pins their count, so a
new one fails.

**Over-width (X313-few-cluster-width).** The X151 F1 and F5 regeneration (property shards at
``9029c60e``, the combine and primary at ``08a5e5ac``) widens many positive intervals past the clause-2 sanity
ceiling of 1.2 on the SE ratio. Under the registered rule those IID controls read red, and the
floor table raises 62 keys above the package tables, up to 30 to 40 clusters. No positive reads
red at or above its package entry. Few-cluster over-width is owned by
X313-few-cluster-width, and this study is not yet rerun at 0.2.12, so the package keeps its tables:
``test_the_package_tables_are_the_floor_table`` is a strict xfail, and
``test_every_raise_over_the_package_tables_is_over_width`` pins the reason.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from cleverly import _inference_status as status
from cleverly.estimators import _estimand_kinds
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
RATIO_SLOPE_KINDS = frozenset({"msm_log", "msm_logit", "log_crr_projection"})
SE_EXCEPTIONS = 148
#: Of them, the ratio-scale slopes; the rest are :data:`PAF_EXCEPTIONS`, every one present.
SLOPE_EXCEPTIONS = 146
#: The two light-tailed SE-ratio exceptions that are not ratio-scale slopes (module docstring).
PAF_EXCEPTIONS = frozenset(
    {
        "tmle_in_sample_estimated-plain-paf__equal10__j8",
        "tmle_in_sample_known-plain-paf__equal10__j8",
    }
)
#: The keys whose recomputed floor exceeds the package entry (over-width, module docstring).
OVER_WIDTH_RAISES = 62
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


@pytest.mark.xfail(
    strict=True,
    reason=(
        "X313-few-cluster-width: the F1/F5 regeneration widens positives past the clause-2 "
        "SE-ratio ceiling of 1.2, so the floor table raises 62 keys (up to 30-40 "
        "clusters) on IID-control reds alone; this study is not yet rerun at 0.2.12. "
        "test_every_raise_over_the_package_tables_is_over_width pins it"
    ),
)
def test_the_package_tables_are_the_floor_table() -> None:
    """Test 15: each point kind's entry is its measured floor raised to its family's ATE floor;
    each family's ATE floor is the larger of the earlier studies' and S-l1's; every point entry
    is a measured key."""
    measured = study.recorded_floors()
    for family, before in floor.POINT_CONTRAST_FLOORS_BEFORE_L.items():
        assert status.CLUSTER_INTERVAL_FLOORS[family] == max(before, measured[(family, "ate")])
    expected = {
        (family, kind): max(value, status.CLUSTER_INTERVAL_FLOORS[family])
        for (family, kind), value in measured.items()
        if kind != status.MEASURED_POINT_ESTIMAND
    }
    assert dict(status.POINT_ESTIMAND_FLOORS) == expected


def test_the_package_tables_are_the_registered_floors() -> None:
    """Test 15 on the registered floors (X313-few-cluster-width): the package tables are the pre-X151 record's
    floor table (``point-floors-registered.csv``), read by the same rule, and that table holds
    the record's keys."""
    registered = study.registered_floors()
    assert set(registered) == set(study.recorded_floors())
    for family, before in floor.POINT_CONTRAST_FLOORS_BEFORE_L.items():
        assert status.CLUSTER_INTERVAL_FLOORS[family] == max(before, registered[(family, "ate")])
    expected = {
        (family, kind): max(value, status.CLUSTER_INTERVAL_FLOORS[family])
        for (family, kind), value in registered.items()
        if kind != status.MEASURED_POINT_ESTIMAND
    }
    assert dict(status.POINT_ESTIMAND_FLOORS) == expected


def test_the_magnitude_bounds_are_the_pilots() -> None:
    """Test 15, its magnitude half: the follow-share and shift bounds are the pilot's declared
    ones on the point families (kept out of the strict xfail above, so their drift still fails)."""
    _, follow = pilot.follow_table_bounds(pd.read_csv(ARTIFACTS / pilot.FOLLOW))
    point = {key: v for key, v in status.MEASURED_FOLLOW_SHARES.items() if len(key) == 2}
    assert point == follow
    data = pd.read_csv(ARTIFACTS / pilot.DATA)
    shifts = {key: v for key, v in status.MEASURED_SHIFT_BOUNDS.items() if len(key) == 2}
    assert shifts == pilot.shift_bounds(data)
    assert _estimand_kinds.MEASURED_SHIFT_BOUNDS is status.MEASURED_SHIFT_BOUNDS


def test_every_raise_over_the_package_tables_is_over_width(summary: pd.DataFrame) -> None:
    """The pin of the strict xfail above (X313-few-cluster-width). Every key whose recomputed floor exceeds its
    package entry is raised by IID-control reds alone, and each raised key holds at least one.
    At every count from the package entry up, each red is a control whose positive passes, and
    the control either fails clause 2 on an over-wide positive (its SE-ratio interval wholly
    above 1, the upper end past the 1.2 ceiling), whether or not its failure accounting also
    failed, or fails clause 1 on a ``(law, estimate)`` its key does not license (held unpowered,
    as before the regeneration). Mutations: a positive red, a licensed clause-1 failure or a
    clause-2 failure on a positive whose SE ratio may be 1 fails here. The raised-key count is
    pinned, so the over-width cannot spread silently."""
    rows = summary.set_index("cell")
    lost = {name.rsplit("/", 1)[-1] for name in floor.accounting_failures(ARTIFACTS)}
    routes = properties.routes(summary, floor.accounting_failures(ARTIFACTS))
    licensing = pilot.clause_one_licensing(
        pd.read_csv(ARTIFACTS / pilot.CLAUSE_ONE, keep_default_na=False, na_values=[""])
    )
    raised = 0
    for (family, kind), route in routes.items():
        entry = red_cells.package_floor(study.PACKAGE_FAMILIES[family], kind)
        if route.floor <= entry:
            continue
        raised += 1
        examined = 0
        for red in route.owners:
            name = red.split("/", 1)[1]
            stem, arm = name.rsplit("__", 1)
            if int(stem.rsplit("__j", 1)[1]) < entry:
                continue
            examined += 1
            assert arm == properties.CONTROL_ARM, (family, kind, name)
            positive = rows.loc[f"{stem}__{floor.REFERENCE_ARM}"]
            assert bool(positive["passed"]), name
            shown, one, two = floor.control_clauses({"cell": name, **rows.loc[name].to_dict()})
            assert shown, name
            head, law = stem.split("__")[:2]
            licensed = (law, head.split("-", 2)[2]) in set(licensing.get((family, kind), ()))
            if not one:
                assert not licensed, name
            if not two:
                assert float(positive["se_ratio_ci_lower"]) > 1.0, name
                continue
            assert name not in lost, name
            assert not one, name
        assert examined > 0, (family, kind)
    assert raised == OVER_WIDTH_RAISES


def test_the_step0_replay_table_covers_every_key() -> None:
    """``step0-replay.csv`` (``provenance-revisions.md``): one row per declared key, every one
    replayed equal, over the whole committed audit block."""
    table = pd.read_csv(ARTIFACTS / "step0-replay.csv")
    assert sorted(table["key"]) == sorted(map(study.key_label, study.keys()))
    assert table["equal"].all()
    audit = pq.ParquetFile(ARTIFACTS / "property-audit-rows.parquet").metadata.num_rows
    assert int(table["audit_rows"].sum()) == audit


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
    paf_seen: set[str] = set()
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
                assert kind in RATIO_SLOPE_KINDS or name in PAF_EXCEPTIONS, (name, which)
                if name in PAF_EXCEPTIONS:
                    paf_seen.add(name)
            assert row["clusters"] < status.POINT_ESTIMAND_FLOORS[(family, kind)], (name, which)
            assert (delta <= threshold) == (committed <= threshold), (name, which)
    assert exceptions == {"se": SE_EXCEPTIONS, "paired": PAIRED_EXCEPTIONS}
    assert paf_seen == PAF_EXCEPTIONS
    assert SE_EXCEPTIONS - len(PAF_EXCEPTIONS) == SLOPE_EXCEPTIONS


def _counts(values: np.ndarray) -> bool:
    """Whether a moment column holds counts (whole numbers), compared exactly."""
    numbers = values.astype(float)
    finite = numbers[np.isfinite(numbers)]
    return bool(np.array_equal(finite, np.round(finite)))


def test_the_audit_block_rebuilds_its_moments(moments: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Check 3: on every 400th estimate cell, the arm rows rebuilt from the audit block give the
    committed block-0 moments exactly; every cell's replicate checksums are those of the
    requested draws less the lost ones; every declared cell appears once in the summary."""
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
    names = summary.loc[summary["property"] == "few_cluster_reference", "cell"]
    assert not names.duplicated().any()
    assert set(names.str.rsplit("__", n=1).str[0]) == set(whole.index)
    declared = study.declared_cells()
    assert len(whole) == len(declared) == len(declared.drop_duplicates())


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
