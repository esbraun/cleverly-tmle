"""Compare each refuter writer's readings with the trial before encoding."""

import json
import math
from collections import Counter
from copy import deepcopy
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest


def check_trial(writer: Any, cell: str) -> None:
    sampled = cell == "I2-F"
    survival = cell in ("size", "power")
    args = (cell, 0, "smoke") if sampled else (cell, 0)
    owner = writer.study if sampled else writer
    read = owner.trial_readings
    if sampled:
        # The sampled writer itself uses cells_of. Read the study declarations
        # independently, including the full sample's partners and weak controls.
        expected_cells = Counter(
            f"{family}/{key}"
            for family, keys in owner.PROPERTY_CELLS.items()
            for key in keys
            if key.startswith(f"{cell}__")
        )
        expected_cells.update(
            f"{owner.RELATIVE_FAMILY}/{key}{writer.PARTNER}"
            for key in owner.PROPERTY_CELLS[owner.RELATIVE_FAMILY]
            if owner.CELLS[key.split("__")[0]].partner == cell
        )
        expected_cells.update(f"{writer.REPORTED_FAMILY}/{cell}__{d}" for d in owner.WEAK_DEFECTS)
    else:
        expected_cells = Counter(writer._cells_of(args))
    trials = []

    def capture(*args: Any, **kwargs: Any) -> Any:
        result = read(*args, **kwargs)
        trial = result[0] if survival else result
        configurations = trial.configurations if survival else trial.configuration
        readings = {key: (value.rejected, value.statistic) for key, value in trial.readings.items()}
        trials.append((deepcopy(configurations), readings))
        if sampled:
            assert kwargs["fit_seed"] == owner.trial_seed("smoke_fit", cell, 0)
        return result

    with patch.object(owner, "trial_readings", capture):
        rows = writer._replicate(*args, writer._draw(*args))
    ((configurations, readings),) = trials
    assert expected_cells
    assert Counter(f"{row['property']}/{row['cell']}" for row in rows) == expected_cells
    assert all(row["replicate"] == 0 for row in rows)
    if sampled:
        assert all(row["stream"] == "smoke" for row in rows)
        assert any(row["cell"].endswith(writer.PARTNER) for row in rows)
    for row in rows:
        key, reading, *_ = row["cell"].split("__")
        if survival:
            expected = {"law": writer.GROUPS[cell][1], **configurations[key]}
            reading = row["cell"]
        else:
            expected = configurations
        assert isinstance(expected["uncounted_models"], frozenset)
        assert json.loads(row["configuration"]) == json.loads(json.dumps(expected, default=sorted))
        rejected, statistic = readings[reading]
        assert row["rejected"] == rejected
        assert row["estimate"] == (statistic if math.isfinite(statistic) else row["truth"])

    _check_batches(writer, sampled, survival)


def _check_batches(writer: Any, sampled: bool, survival: bool) -> None:
    keys = writer.ESTIMANDS if survival else writer.CELLS
    batches = []
    for extra in ({}, {"uncounted_models": ["fit"]}):
        rows = []
        for key in keys:
            for law in ("size", "power") if survival else ("",):
                for count in (20, 30):
                    fit = {"n": 100, "min_event_count": count, **extra}
                    if survival:
                        fit.update(
                            law=law, event_share=count / 100 + (0.1 if law == "power" else 0)
                        )
                    if sampled:
                        fit["inference"] = (
                            "influence_curve" if count == 30 else writer.SPARSE_ARM_STATUS
                        )
                    rows.append({"cell": f"{key}__placebo", "configuration": json.dumps(fit)})
                if sampled:
                    rows.append({"cell": f"{key}__placebo{writer.PARTNER}", "configuration": "{}"})
        batch = pd.DataFrame(rows)
        table = writer.cell_configurations(batch)
        if survival:
            assert Counter(zip(table["cell"], table["law"], strict=True)) == Counter(
                (key, law) for key in keys for law in ("size", "power")
            )
        else:
            assert Counter(table["cell"]) == Counter(list(keys))
        assert ("uncounted_models" in table) == bool(extra)
        if extra:
            assert all(models == ["fit"] for models in table["uncounted_models"])
        if sampled:
            assert set(table["inference"]) == {"influence_curve"}
        else:
            assert set(table["min_event_count_min"]) == {20}
            assert set(table["min_event_count_max"]) == {30}
        if survival:
            for law, shift in (("size", 0), ("power", 0.1)):
                own = table[table["law"] == law]
                assert set(own["cell"]) == set(keys)
                assert set(own["event_share_min"]) == {0.2 + shift}
                assert set(own["event_share_max"]) == {0.3 + shift}
        varied = batch.copy()
        varied.loc[0, "configuration"] = json.dumps(
            {**json.loads(batch.loc[0, "configuration"]), "n": 101}
        )
        with pytest.raises(RuntimeError):
            writer.cell_configurations(varied)
        batches.append(batch)
    with pytest.raises(RuntimeError):
        writer.cell_configurations(pd.concat(batches, ignore_index=True))
