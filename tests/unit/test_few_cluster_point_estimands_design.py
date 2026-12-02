"""S-l1 ``few-cluster-point-estimands`` design tests (X54 plan section 4, tests 13 and 17).

This module grows with the design test of the pilot (test 13); here are the structural checks
of the study harness: the declared cells, the key packing, the lost-fit records and the
interval scale of the ratios.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest

from tests.studies import few_cluster_point_estimands as study
from tests.studies import few_cluster_point_estimands_properties as properties


def test_declared_cells_cover_every_fit_of_the_grid():
    cells = study.declared_cells()
    fits = {
        (f, o, n, j)
        for f, o, n, j in zip(cells.fit, cells.option, cells.law, cells.clusters, strict=True)
    }
    assert fits == set(study.grid())
    assert not cells.duplicated(["fit", "option", "law", "clusters", "estimand"]).any()
    assert len(cells) == 22_555


def test_every_key_lands_in_exactly_one_shard():
    costs = study.probe_costs()
    for shards in (1, 16, 160):
        packed = study.pack(costs, shards)
        flat = [key for shard in packed for key in shard]
        assert sorted(flat) == sorted(study.keys())


def test_a_lost_estimate_costs_only_its_own_cells():
    row = study.declared_cells().iloc[0]
    fit, option, law, clusters = row.fit, row.option, row.law, int(row.clusters)
    whole = properties.cells_of_fit(fit, option, law, clusters)
    one = properties.cells_of_fit(fit, option, law, clusters, str(row.estimand))
    assert set(one) < set(whole)
    lost = pd.DataFrame(
        [
            {
                "fit": fit,
                "option": option,
                "law": law,
                "clusters": clusters,
                "replicate": 3,
                "error": "NotReported: x",
                "estimand": str(row.estimand),
            },
            {
                "fit": fit,
                "option": option,
                "law": law,
                "clusters": clusters,
                "replicate": 4,
                "error": "ValueError: y",
                "estimand": "",
            },
        ]
    )
    records = properties.records_of(lost)
    assert records is not None
    by_replicate = dict(
        zip(records["replicates"], records["scenarios"].str.split(";"), strict=True)
    )
    assert len(by_replicate[3]) == len(one)
    assert len(by_replicate[4]) == len(whole)


def test_a_ratio_is_read_on_its_log_interval_scale():
    estimate = SimpleNamespace(psi=1.6, inference_value=math.log(1.6), interval_scale="log")
    read, truth = study.on_interval_scale(estimate, 1.5)
    assert read.psi == pytest.approx(math.log(1.6))
    assert truth == pytest.approx(math.log(1.5))
    assert read.interval_scale == "log"
    same, truth = study.on_interval_scale(SimpleNamespace(psi=0.1, interval_scale="identity"), 0.2)
    assert same.psi == 0.1 and truth == 0.2
    with pytest.raises(ValueError, match="not declared"):
        study.on_interval_scale(SimpleNamespace(psi=0.1, interval_scale="logit"), 0.2)
