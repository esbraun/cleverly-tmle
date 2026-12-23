"""The committed records of S-l2 and S-l3 (X54 (l), plan 5.8), recomputed from their moments.

:func:`~tests.studies.few_cluster_longitudinal_record.record_differences` reads the whole record and
replays six keys at the declared boundaries. ``test_few_cluster_longitudinal_record.py`` shows on a
constructed record that it catches a damaged one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_looks as looks
from tests.studies import few_cluster_longitudinal_msm as msm
from tests.studies import few_cluster_longitudinal_pilot as pilot
from tests.studies import few_cluster_longitudinal_record as record


@pytest.mark.parametrize("spec", [designs.S_L2, msm.S_L3], ids=["s-l2", "s-l3"])
def test_a_committed_record_is_its_moments(spec: designs.Spec) -> None:
    """Until the study has run, its directory must hold none of the record's files."""
    here = record.gates_path(spec).parent
    if not (here / record.PROPERTIES).exists():
        assert not any((here / name).exists() for name in record.FILES)
        return
    table = pd.read_csv(here / pilot.GATES)
    replayed = looks.property_keys(spec, table)[::200]
    assert record.record_differences(here, spec=spec, table=table, replayed=replayed) == []


@pytest.mark.parametrize("spec", [designs.S_L2, msm.S_L3], ids=["s-l2", "s-l3"])
def test_the_declaration_is_its_pilots_reading(spec: designs.Spec) -> None:
    """The declared gates and the sizing table recompute from the committed pilot cells, no key's
    pass probability is below its target, and the chance of any false red is within the study's
    allowance (plan 5.0)."""
    here = record.gates_path(spec).parent
    if not (here / pilot.GATES).exists():
        assert not (here / pilot.SIZING).exists()
        return
    cells = pd.read_csv(here / pilot.CELLS, keep_default_na=False, na_values=[""])
    cells["regimen"] = cells["regimen"].fillna("")
    gates = pilot.gates_table(cells)
    pd.testing.assert_frame_equal(gates, pd.read_csv(here / pilot.GATES), check_dtype=False)
    tables = {
        pilot.CELLS: cells,
        pilot.GATES: gates,
        pilot.LICENSING: pilot.licensing_table(cells),
        pilot.FOLLOW: pd.read_csv(here / pilot.FOLLOW),
        pilot.TIMING: pd.read_csv(here / pilot.TIMING),
    }
    sizing = pilot.sizing(tables, spec)
    committed = pd.read_csv(here / pilot.SIZING, keep_default_na=False, na_values=[""])
    pd.testing.assert_frame_equal(
        sizing.replace("", np.nan), committed, check_dtype=False, rtol=1e-6
    )
    value = sizing.set_index("row")["value"]
    assert value["keys below target"] == 0
    assert value["chance of any false red"] <= pilot.STUDY_ERROR
