"""Route a withheld ParameterEstimate through each study without sampling a study key."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cleverly.exceptions import CapabilityError
from cleverly.inference import ParameterEstimate, RegretAllowance
from cleverly.inference.fold_covariance import FoldTransfer
from tests.studies import (
    canonical_ltmle_repeated as repeated,
)
from tests.studies import (
    learned_regimen_ltmle as regimen,
)
from tests.studies import (
    learned_rule_compositions as compositions,
)
from tests.studies import (
    learned_rule_cvtmle as cv,
)
from tests.studies import (
    learned_rule_cvtmle_boundary as boundary,
)
from tests.studies import (
    learned_rule_ep as ep,
)
from tests.studies import (
    learned_rule_ep_declared as declared,
)
from tests.studies import (
    learned_rule_fold_covariance as fold,
)
from tests.studies import (
    learned_rule_optimal_compositions as optimal,
)
from tests.studies import (
    learned_rule_optimal_regret as regret,
)
from tests.studies.evidence import document, manifest, performance, properties, replication, schema

STUDIES = (regimen, compositions, cv, boundary, ep, declared, fold, optimal, regret, repeated)


def _estimate(status):
    return ParameterEstimate(
        "value",
        0.5,
        np.array([-0.2, 0.2, -0.2, 0.2]),
        0.01,
        4,
        4,
        inference=status,
        folds=FoldTransfer((np.zeros((2, 2)),), (np.array([0, 0, 1, 1]),), 0.01),
        regret=RegretAllowance(0.0, 0.01, 0.1),
    )


def _draw(study, estimate, patch):
    """Supply the fitted parameter, leaving interval reading and row construction live."""
    record = study.STUDY
    scenario = next(iter(record.scenarios))
    frame = pd.DataFrame(index=range(4))
    truth = SimpleNamespace(truth=0.5, oracle_se=0.1, rows_checked=4)
    where = (0, 4, 3)
    family = "interval_calibration"
    cell = "non_exceptional__declared"
    prop = record.properties()
    if study is declared:
        return [study._row(scenario, 0, 4, 0.5, estimate)], [
            prop._base_row(cell, "positive", 0, 3, 4, 0.5, estimate)
        ]
    if study is repeated:
        patch.setattr(study, "fit_cleverly", lambda _: dict.fromkeys(study.ESTIMANDS, estimate))
        primary = study.cleverly_rows(frame, dict.fromkeys(study.ESTIMANDS, 0.5), scenario, 0)
        return primary, [prop._row(family, cell, "positive", 0, 3, 0.5, estimate)]
    law = study.law
    writer = law if study in (cv, boundary) else study
    patch.setattr(writer, "stream_seed", lambda *args: 0)
    if study in (fold, regret):
        if study is fold:
            item = law.reading(estimate, 0.5)
            fitted = law.Measured({"value": item}, {}, 4, 0, 0.49)
            setting = "no_effect_500_rows"
        else:
            item = law.reading(estimate, 0.5, 0.5)
            fitted = law.Measured({"value": item}, 4, 0, 0.49)
            setting = study.PRIMARY_CELL
        other = prop.draw_rows(setting, fitted, (0, 3))
    elif study is optimal:
        scenario = "weighted"
        fitted = SimpleNamespace(setting=scenario, estimate=lambda label: estimate)
        patch.setattr(law, "harness_columns", lambda *args: {})
        patch.setattr(law, "untargeted_estimate", lambda *args: 0.49)
        other = prop.draw_rows(fitted, family, where)
    elif study is regimen:
        fitted = SimpleNamespace(estimate=estimate, truth=truth, result=None, solver_warnings=0)
        patch.setattr(law, "untargeted_estimate", lambda _: 0.49)
        other = [prop._positive(family, cell, where, fitted)]
    else:
        result = SimpleNamespace(estimates={law.ESTIMAND: estimate})
        patch.setattr(cv.law, "untargeted_estimate", lambda _: 0.49)
        if study is ep:
            fitted = SimpleNamespace(
                result=result,
                truth=truth,
                warnings=0,
                plug_in_estimate=0.49,
                plug_in_std_error=0.1,
                plug_in_truth=0.5,
            )
            other = [prop._row(family, cell, "positive", where, 0.5, estimate, (0.1, 4, 0), {})]
        else:
            patch.setattr(law, "fit", lambda *args, **kw: result)
            patch.setattr(law, "harness", lambda *args, **kw: truth)
            other = (
                []
                if study is boundary
                else [prop._row(family, cell, "positive", *where, truth, estimate, 0)]
            )
    if study not in (cv, boundary, compositions):
        patch.setattr(law, "measured", lambda *args: fitted)
    return writer._primary(record, (scenario, 0, 4), frame), other


@pytest.mark.parametrize(
    ("study", "status"),
    [
        pytest.param(study, status, id=f"{study.STUDY.slug}-{status}")
        for study in STUDIES
        for status in (
            "constant_node_plugin",
            "constant_arm_cell_plugin",
            "few_deciding_units_plugin",
            "separated_score_plugin",
        )
        if status != "separated_score_plugin" or study in (fold, regret)
    ],
)
def test_withheld_draw(study, status, monkeypatch, tmp_path):
    estimate = _estimate(status)
    primary, other = _draw(study, estimate, monkeypatch)
    assert primary and replication.invalid_rows(primary) is None
    for row in primary + other:
        assert row["estimate"] == estimate.psi
        assert row["std_error"] == estimate.plugin_std_error
        assert row["withheld"] == 1 and row["covered"] == 0
    row = primary[0]
    assert np.isnan([row["ci_lower"], row["ci_upper"]]).all()
    record = replace(
        study.STUDY,
        scenarios={row["scenario"]: (row["estimand"],)},
        reference=None,
        comparison=None,
        failure_bound={},
        scenario_n={},
        scenario_seed_owners={},
        replicates=60,
        n=4,
    )
    # 59 shown hits. Losing the withheld row or crediting its diagnostic interval gives 1.
    hits = [
        dict(
            row,
            replicate=i,
            estimate=x,
            inference_estimate=x,
            ci_lower=0.0,
            ci_upper=1.0,
            covered=1,
        )
        for i, x in enumerate(np.linspace(0.45, 0.55, 59), 1)
    ]
    frame = pd.DataFrame([row, *hits], columns=schema.REPLICATE_COLUMNS)
    path = tmp_path / "replicates.parquet"
    manifest.write_rows(frame, path)
    rows = manifest.read_rows(path)
    schema.validate_replicates(rows, record=record)
    summary = performance.summarize(rows, truth_varies=record.truth_varies_by_replicate).iloc[0]
    assert summary.withheld_replicates == 1 and summary.replicates == 60
    assert summary.coverage == pytest.approx(59 / 60) and summary.mean_std_error == pytest.approx(
        0.1
    )
    monkeypatch.setattr(performance, "stream_seed", lambda *args: 873905)
    tests = performance.independent_performance_tests(rows, record=record, n_jobs=1)
    assert tests.coverage.item() == pytest.approx(59 / 60) and not tests.coverage_valid.item()
    assert "1 of 60" in "\n".join(document.accuracy_table(record, {"performance": tests}))
    with pytest.raises(ValueError, match="replication count"):
        schema.validate_replicates(rows.iloc[1:], record=record)
    rows.loc[0, "covered"] = 1
    with pytest.raises(ValueError, match="coverage indicator"):
        schema.validate_replicates(rows, record=record)
    if study is boundary:
        return
    assert other and replication.invalid_rows(other) is None
    held = other[0]
    assert held["failed_replicates"] == held["rejected"] == 0
    props = pd.DataFrame(
        [
            held,
            *[
                dict(held, replicate=i, estimate=x, covered=1, withheld=0)
                for i, x in enumerate((0.49, 0.51), 1)
            ],
        ]
    )
    manifest.write_rows(props, tmp_path / "properties.parquet")
    props = manifest.read_rows(tmp_path / "properties.parquet")
    result = properties.summarize_cells(props, margin=0.1, confidence_level=0.99, alpha=0.05)
    properties.count_withheld(result, props)
    assert result.coverage.item() == 2 / 3 and result.withheld_replicates.item() == 1
    with pytest.raises(ValueError):
        properties.require_accounted(props.iloc[1:])
    props.loc[0, "covered"] = 1
    with pytest.raises(ValueError, match="withheld"):
        properties.count_withheld(result, props)


@pytest.mark.parametrize("study", STUDIES, ids=lambda study: study.STUDY.slug)
def test_unexpected_status(study, monkeypatch):
    with pytest.raises((CapabilityError, RuntimeError)):
        _draw(study, _estimate("out_of_range_plugin"), monkeypatch)
    if study not in (fold, regret):
        with pytest.raises(CapabilityError):
            _draw(study, _estimate("separated_score_plugin"), monkeypatch)


@pytest.mark.parametrize("status", ["constant_node_plugin", "few_deciding_units_plugin"])
def test_repeated_joint_claims_need_every_member(monkeypatch, status):
    from cleverly.inference.multiplier import simultaneous_bands

    class Result(dict):
        @property
        def estimates(self):
            return self

    prop = repeated.STUDY.properties()
    rng = np.random.default_rng(873906)
    result = Result(
        {
            name: ParameterEstimate(name, prop.TRUTH[name], rng.normal(size=64), 1 / 64, 64, 64)
            for name in repeated.ESTIMANDS
        }
    )
    result.estimator = SimpleNamespace(
        random_state=873907, n_multiplier=1000, multiplier_kind="rademacher"
    )
    missing = next(iter(result))
    result[missing] = replace(result[missing], inference=status)
    result.simultaneous = simultaneous_bands(
        {k: v for k, v in result.items() if k != missing},
        random_state=873907,
        n_replicates=1000,
        kind="rademacher",
        band_scale="identity",
    )
    monkeypatch.setattr(prop, "fit", lambda *args, **kwargs: result)
    rows = prop._fit_drawn(
        ("interval_calibration", "estimated_mechanisms", 0, 3, 873908), pd.DataFrame()
    )
    joint = [row for row in rows if row["property"] == "simultaneous_coverage"]
    assert len(joint) == 2
    for row in joint:
        assert row["estimate"] > row["std_error"]
        assert row["withheld"] == 1 and row["covered"] == row["rejected"] == 0
    assert sum(row["withheld"] for row in rows) == 3
