"""The comparator standard-error convention of ``weighted-ltmle-crossfit`` (Fix-7 part C).

``cleverly``'s influence-curve variance is centred.  ``lmtp``'s native weighted standard error,
``sd(w * eif) / sqrt(n)``, is not, so a paired comparison that reads it measures the convention
rather than the two implementations.  The primary reference rows read the centred (Hajek) form,
``sd(w * (eif - estimate)) / sqrt(n)``, and the native and Horvitz-Thompson forms stay in
``reference-inference.csv.gz``.  The reference hook refuses a run whose primary rows read any
other column.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.studies import canonical_weighted_ltmle_crossfit as study
from tests.studies.evidence.registry import ROOT

Z = 1.959963984540054
RUNNER = ROOT / "tests" / "canonical" / "weighted_lmtp_ltmle" / "run_study.R"


def _rows(convention: str) -> pd.DataFrame:
    native = np.array([0.031, 0.027, 0.044])
    hajek = np.array([0.025, 0.022, 0.040])
    estimate = np.array([0.40, 0.55, 0.15])
    return pd.DataFrame(
        {
            "implementation": "lmtp-weighted",
            "scenario": "s",
            "replicate": [0, 0, 0],
            "n": 2_000,
            "estimand": ["a", "b", "c"],
            "truth": estimate,
            "estimate": estimate,
            "std_error": hajek if convention != "native" else native,
            "native_std_error": native,
            "ht_std_error": native,
            "hajek_std_error": hajek,
        }
    ).assign(
        ci_lower=lambda f: (
            f["estimate"] - Z * (native if convention == "native_interval" else hajek)
        ),
        ci_upper=lambda f: (
            f["estimate"] + Z * (native if convention == "native_interval" else hajek)
        ),
        covered=1,
    )


def _hook(rows: pd.DataFrame, tmp_path: Path) -> dict[str, pd.DataFrame]:
    path = tmp_path / "reference.csv"
    rows.to_csv(path, index=False)
    return study.reference_artifacts(
        reference=None,
        here=tmp_path,
        samples=tmp_path,
        truths_path=tmp_path,
        reference_results=path,
        output=tmp_path,
        cores=1,
    )


def test_the_hook_accepts_primary_rows_on_the_hajek_convention(tmp_path: Path) -> None:
    frame = _hook(_rows("hajek"), tmp_path)["reference-inference.csv.gz"]
    assert set(frame["inference_method"]) == {"native", "horvitz_thompson", "hajek"}


def test_the_hook_refuses_primary_rows_on_the_native_convention(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Hajek"):
        _hook(_rows("native"), tmp_path)


def test_the_hook_refuses_an_interval_built_from_another_column(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="intervals"):
        _hook(_rows("native_interval"), tmp_path)


def test_the_runner_builds_the_primary_interval_from_the_hajek_form() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "std_error = hajek_standard_error" in source
    assert "low <- estimate - z * hajek_standard_error" in source
    assert "native_std_error = standard_error" in source


def test_the_hook_refuses_coverage_read_from_another_interval(tmp_path: Path) -> None:
    # Row a's truth sits outside the Hajek interval but inside the native one, so ``covered = 1``
    # is the native interval's reading on Hajek bounds.
    rows = _rows("hajek")
    rows.loc[0, "truth"] = 0.40 + Z * 0.028
    with pytest.raises(RuntimeError, match="intervals"):
        _hook(rows, tmp_path)
    rows.loc[0, "covered"] = 0
    _hook(rows, tmp_path)
