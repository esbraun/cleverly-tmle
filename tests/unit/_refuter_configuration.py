"""Compare each refuter writer's readings with the trial before encoding."""

import json
import math
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest


def check_trial(writer: Any, cell: str) -> None:
    sampled = cell == "I2-F"
    survival = cell == "size"
    args = (cell, 0, "smoke") if sampled else (cell, 0)
    owner = writer.study if sampled else writer
    read = owner.trial_readings
    trials = []

    def capture(*args: Any, **kwargs: Any) -> Any:
        result = read(*args, **kwargs)
        trials.append(result[0] if survival else result)
        return result

    with patch.object(owner, "trial_readings", capture):
        rows = writer._replicate(*args, writer._draw(*args))
    (trial,) = trials
    assert rows
    for row in rows:
        key, reading, *_ = row["cell"].split("__")
        if survival:
            expected = {"law": writer.GROUPS[cell][1], **trial.configurations[key]}
            reading = row["cell"]
        else:
            expected = trial.configuration
        assert isinstance(expected["uncounted_models"], frozenset)
        assert json.loads(row["configuration"]) == json.loads(json.dumps(expected, default=sorted))
        value = trial.readings[reading]
        assert row["rejected"] == value.rejected
        assert row["estimate"] == (
            value.statistic if math.isfinite(value.statistic) else row["truth"]
        )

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
        assert set(table["cell"]) == set(keys)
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
