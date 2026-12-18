"""Test 17's unit witnesses (X54 plan 5.7, rev 6.1): the cell moments and their readings.

On whole committed cells of ``few-cluster-floor-tmle`` (part (k)), the moments reproduce the
registered summary's coverage and bias readings, and the delta-method ratio ends agree with the
committed percentile-bootstrap ends within 0.005 where the standard errors are light-tailed. On
constructed cells: equivariance, the control mutation, block additivity and the checksum.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from tests.studies import few_cluster_moments as fm
from tests.studies.evidence.manifest import row_parts
from tests.studies.evidence.registry import ROOT

ARTIFACTS = ROOT / "tests" / "canonical" / "few_cluster_floor_tmle"
ARMS = (fm.POSITIVE_ARM, fm.CONTROL_ARM)
#: Six light-tailed cells with no lost draw, across the families of part (k).
CELLS = (
    "tmle_fold_evaluated_known__equal10__j9",
    "tmle_in_sample_estimated__equal10__j8",
    "tmle_in_sample_known__unequal_informative__j4",
    "tmle_stacked_known__unequal_informative__j30",
    "ltmle_in_sample__equal10__j20",
    "tmle_stacked_d5_known__unequal_informative__j15",
)
LEVEL = 0.99
#: The declared agreement of the delta-method and bootstrap ends at 6,000 to 8,000 draws.
AGREEMENT = 0.005
#: The heavy-SE flag (plan 5.7): sample kurtosis of either arm's SE above this.
HEAVY_KURTOSIS = 20.0


@pytest.fixture(scope="module")
def committed() -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [f"{cell}__{arm}" for cell in CELLS for arm in ARMS]
    rows = _read_cells(ARTIFACTS / "property-replicates.parquet", names)
    summary = pd.read_csv(ARTIFACTS / "properties.csv")
    summary = summary.loc[summary["property"] == "few_cluster_reference"].set_index("cell")
    return rows, summary


#: The per-draw columns the moments read (``fm.wide``).
COLUMNS = (
    "cell",
    "replicate",
    "truth",
    "estimate",
    "std_error",
    "covered",
    "rejected",
    "withheld",
    "half_width",
)


def _in(column: pa.ChunkedArray, values: list[str]) -> pa.ChunkedArray:
    """``column in values`` on a dictionary column, matched on its dictionary only."""
    chunks = []
    for chunk in column.chunks:
        hit = pc.is_in(chunk.dictionary, value_set=pa.array(values, chunk.dictionary.type))
        chunks.append(pc.fill_null(pc.take(hit, chunk.indices), False))
    return pa.chunked_array(chunks, pa.bool_())


def _read_cells(path: Path, names: list[str]) -> pd.DataFrame:
    """The rows of the cells ``names``, one column at a time, part by part (``row_parts``).

    The file holds about 6 million rows in one row group per part. A filtered read decodes every
    string of the key columns and raised a CI worker past the memory gate
    (``tests/memory_budget.py``). Here the key columns stay dictionaries, the mask is matched on
    their dictionaries, and only the columns the moments read are decoded, each filtered alone.
    """
    return pd.concat([_read_part(part, names) for part in row_parts(path)], ignore_index=True)


def _read_part(path: Path, names: list[str]) -> pd.DataFrame:
    keys = pq.read_table(
        path, columns=["property", "cell"], read_dictionary=["property", "cell"], memory_map=True
    )
    mask = pc.and_(
        _in(keys.column("property"), ["few_cluster_reference"]), _in(keys.column("cell"), names)
    )
    del keys
    columns = {}
    for name in COLUMNS:
        kept = (
            pq.read_table(path, columns=[name], read_dictionary=["cell"], memory_map=True)
            .column(0)
            .filter(mask)
        )
        if pa.types.is_dictionary(kept.type):
            kept = kept.cast(pa.string())
        columns[name] = kept.to_pandas()
    return pd.DataFrame(columns)


def _kurtosis(values: np.ndarray) -> float:
    centred = values - values.mean()
    return float(np.mean(centred**4) / np.mean(centred**2) ** 2)


def test_coverage_and_bias_equal_the_registered_summary(committed):
    rows, summary = committed
    table = fm.combine([fm.from_rows(rows, arms=ARMS)], blocks=False).set_index("cell")
    for cell in CELLS:
        moment = table.loc[cell]
        positive = summary.loc[f"{cell}__{fm.POSITIVE_ARM}"]
        assert int(moment["present"]) == int(positive["replicates"])
        assert moment["hits__t_reference"] / moment["present"] == pytest.approx(
            positive["coverage"], rel=1e-12
        )
        bias = fm.bias_reading(moment, margin=0.25, level=LEVEL)
        scale = float(positive["empirical_se"])
        assert bias["bias"] == pytest.approx(positive["bias"], rel=1e-10, abs=1e-12 * scale)
        assert bias["bias_ci_lower"] == pytest.approx(
            positive["bias_ci_lower"], rel=1e-10, abs=1e-12 * scale
        )
        assert bias["empirical_se"] == pytest.approx(scale, rel=1e-10)
        assert bias["bias_equivalent"] == bool(positive["bias_equivalent"])


def test_delta_ends_agree_with_the_committed_bootstrap(committed):
    rows, summary = committed
    table = fm.combine([fm.from_rows(rows, arms=ARMS)], blocks=False).set_index("cell")
    for cell in CELLS:
        se = rows.loc[rows["cell"] == f"{cell}__{fm.POSITIVE_ARM}", "std_error"].to_numpy(float)
        assert _kurtosis(se) <= HEAVY_KURTOSIS, cell
        ratio = fm.se_ratio(table.loc[cell], LEVEL)
        paired = fm.paired_ratio(table.loc[cell], LEVEL)
        positive = summary.loc[f"{cell}__{fm.POSITIVE_ARM}"]
        control = summary.loc[f"{cell}__{fm.CONTROL_ARM}"]
        assert abs(ratio.high - positive["se_ratio_ci_upper"]) <= AGREEMENT, cell
        assert abs(paired.high - control["paired_se_ratio_ci_upper"]) <= AGREEMENT, cell


def _constructed(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    e = rng.standard_t(8, n) * 0.1
    sc = 0.1 * np.exp(0.2 * rng.standard_normal(n) + 0.5 * np.abs(e))
    si = 0.6 * sc * np.exp(0.1 * rng.standard_normal(n))
    rows = []
    for arm, se in ((fm.POSITIVE_ARM, sc), (fm.CONTROL_ARM, si)):
        half = 2.0 * se
        rows.append(
            pd.DataFrame(
                {
                    "cell": f"fit-plain-ate__law__j10__{arm}",
                    "replicate": np.arange(n),
                    "truth": 0.3,
                    "estimate": 0.3 + e,
                    "std_error": se,
                    "withheld": 0,
                    "covered": (np.abs(e) <= half).astype(int),
                    "rejected": (np.abs(0.3 + e) > half).astype(int),
                    "half_width": half,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_equivariance_and_the_control_mutation():
    rows = _constructed()
    base = fm.from_rows(rows, arms=ARMS).iloc[0]
    scaled_rows = rows.copy()
    positive = scaled_rows["cell"].str.endswith(fm.POSITIVE_ARM)
    scaled_rows.loc[positive, "std_error"] *= 1.3
    scaled = fm.from_rows(scaled_rows, arms=ARMS).iloc[0]
    assert fm.se_ratio(scaled, LEVEL).high == pytest.approx(
        1.3 * fm.se_ratio(base, LEVEL).high, rel=1e-12
    )
    assert fm.paired_ratio(scaled, LEVEL).high == pytest.approx(
        fm.paired_ratio(base, LEVEL).high / 1.3, rel=1e-12
    )
    assert fm.paired_ratio(base, LEVEL).high < 0.80
    mutated_rows = rows.copy()
    control = mutated_rows["cell"].str.endswith(fm.CONTROL_ARM)
    mutated_rows.loc[control, "std_error"] = rows.loc[positive, "std_error"].to_numpy()
    mutated = fm.from_rows(mutated_rows, arms=ARMS).iloc[0]
    assert fm.paired_ratio(mutated, LEVEL).high >= 0.80


def test_each_variance_term_is_witnessed():
    # Dropping a term of the SE-ratio variance moves the end: the covariance and kurtosis
    # terms are nonzero on this law (s_c grows with |e|, errors with t(8) tails).
    row = fm.from_rows(_constructed(), arms=ARMS).iloc[0]
    n = row["np"]
    mean_e = row["pe1"] / n
    m2 = row["pe2"] / n - mean_e**2
    m4 = (
        row["pe4"] / n
        - 4 * mean_e * row["pe3"] / n
        + 6 * mean_e**2 * row["pe2"] / n
        - 3 * mean_e**4
    )
    mean_s = row["ps1"] / n
    cov = row["pse2"] / n - 2 * mean_e * row["pse1"] / n + mean_e**2 * mean_s - mean_s * m2
    assert cov / (mean_s * m2) > 0.05
    assert m4 / m2**2 - 1 > 2.2


def test_blocks_add_and_the_checksum_holds():
    rows = _constructed(n=500)
    whole = fm.from_rows(rows, arms=ARMS, audit=0)
    split = fm.combine([fm.from_rows(rows, arms=ARMS, audit=100)], blocks=False)
    # The SE powers pd1-pd4 take a per-cell shift that depends on the block split.
    sums = [
        c
        for c in whole.columns
        if c not in ("cell", "block", *fm.EXTREMA) and not c.startswith("pd")
    ]
    for column in sums:
        assert split[column].iloc[0] == pytest.approx(whole[column].iloc[0], rel=1e-12, abs=1e-15)
    assert split["rid1"].iloc[0] == sum(range(500))
    assert split["rid2"].iloc[0] == sum(r * r for r in range(500))
    for column in ("emin", "emax", "scmin", "scmax", "sitmax"):
        assert split[column].iloc[0] == whole[column].iloc[0]
    assert math.isfinite(split["shift"].iloc[0])
