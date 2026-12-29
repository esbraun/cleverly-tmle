"""The support label and the shown statuses, at the surfaces a reader meets.

Each class names a component that can vanish and a witness that fails when it does.

* ``TestAGoldenCopy`` pins the numbers and the text of ``TMLE`` fits against copies made on
  ``origin/main`` before the label existed, so a supported fit stays unmarked and no cluster
  count from 10 to 40 moves a number. The copies live in ``tests/unit/golden/rm42b``. The
  script that made them fits the configuration in :func:`golden_fit` on that commit and dumps
  ``summary()``, ``repr``, ``to_dict()`` and ``to_frame()`` of the ``ate`` estimate. The
  summary has its version and time stamp replaced. Today's summary is laid out differently,
  so the test reads the facts, cells and bounds the old text printed and finds each one in
  the structured summary, the raw numbers to ``rel=1e-10``.
* ``TestTheLabelAtEverySurface`` fits one experimental point fit and one experimental
  longitudinal fit and reads the label from every report that prints an estimate.
* ``TestAWithheldStatusWinsOverAShownOne`` pins the two-tier precedence.
* ``TestAShownStatus`` and ``TestFewClusterT`` pin the shown statuses and the t reference.
* ``TestRepeats`` pins the label of a median over fold draws.
* ``TestAContinuousDoseMSMLicensesTheInterval`` pins X158-F2: the stratified continuous-dose
  MSM rows license the Wald interval calibrated at n = 8,000, as the binary-arm twin of the
  same study does.
"""

from __future__ import annotations

import importlib
import json
import re
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import _support
from cleverly._inference_status import NO_T_REFERENCE_BANDS, STATUS_RECORDS, precedent_status
from cleverly._summary._estimates import additional_support_reason
from cleverly._support import CLUSTER_POPULATION, Support, combine_support
from cleverly.data.causal_data import CausalData
from cleverly.datasets import make_binary_outcome, make_clustered, make_linear_ate
from cleverly.estimators import DRTMLE, TMLE
from cleverly.exceptions import CapabilityError
from cleverly.inference import cluster as cluster_module
from cleverly.inference import results as results_module
from cleverly.inference.delta import skew_widened_ci, wald_ci
from cleverly.longitudinal import SDR, SequentialGComputation
from cleverly.longitudinal import estimator as longitudinal_estimator
from cleverly.longitudinal.data import LongitudinalData
from tests.conftest import linear_in_sample
from tests.unit._inference_status_support import assert_shows_interval
from tests.unit.test_event_free_node import CONSTANT_NODE
from tests.unit.test_longitudinal_cluster_status import fit_competing
from tests.unit.test_outcome_tail import BINARY, UNBOUNDED

GOLDEN = json.loads(
    (Path(__file__).parent / "golden" / "rm42b" / "origin_main.json").read_text(encoding="utf-8")
)

#: The golden one-line repr, written before the repr became ``ParameterEstimate(...)``.
_GOLDEN_REPR = re.compile(
    r"^(\w+): (\S+) \(se \S+, (?:t\(\d+\) )?([\d.]+)% CI \[(\S+), (\S+)\], p=\S+\)$"
)


def assert_repr_reads_the_golden(estimate: Any, golden_repr: str) -> None:
    """The repr prints the golden estimate and interval, each to its own last place.

    The golden file keeps the repr of the commit it was written on; the numbers, not the
    layout, are the witness, so the file is not regenerated. A skew-widened estimate reads
    its interval from :func:`skew_reread`.
    """
    match = _GOLDEN_REPR.match(golden_repr)
    assert match is not None, golden_repr
    name, psi, level, low, high = match.groups()
    reread = skew_reread(estimate, {"psi": float(psi), "std_err": float(estimate.std_error)})
    if reread is not None:
        low, high = (f"{reread[0]:.4f}", f"{reread[1]:.4f}")
    shown = re.match(
        rf"ParameterEstimate\({re.escape(name)}=(\S+), {re.escape(level)}% CI "
        r"\[(\S+), (\S+)\], (?:experimental, )?(?:rare costs, )?(?:see cluster note, )?n=",
        repr(estimate),
    )
    assert shown is not None, repr(estimate)
    for text, value in zip(shown.groups(), (psi, low, high), strict=True):
        places = len(text.split(".")[1]) if "." in text else 0
        assert abs(float(text) - float(value)) <= 0.5 * 10**-places + 1e-4 * abs(float(value))


def skew_reread(estimate: Any, golden: dict[str, Any]) -> tuple[float, float] | None:
    """The golden interval re-read under the skew-widened t, or ``None`` for an estimate
    that does not take it.

    The golden copies predate the skew-widened t, so an unclustered estimate of a
    continuous outcome printed the normal interval. Its estimate and standard error stay the
    witness; the interval is the skew-widened t of those golden numbers at the fit's own df
    and acceleration, and it must contain the golden normal interval.
    """
    if estimate.interval_scale != "skew_t":
        return None
    return skew_widened_ci(
        float(golden["psi"]),
        float(golden["std_err"]),
        df=estimate.effective_df,
        acceleration=float(estimate.acceleration),
    )


def skew_pvalue(estimate: Any, golden: dict[str, Any], null: float = 0.0) -> float:
    """The p-value against ``null`` that inverts the golden numbers' skew-widened t: the
    largest ``alpha`` at which ``null`` lies inside the level ``1 - alpha`` interval, by
    bisection.

    It reads the golden estimate and standard error with the fit's df and acceleration, so it
    does not read the fit's own p-value.
    """

    def inside(alpha: float) -> bool:
        low, high = skew_widened_ci(
            float(golden["psi"]),
            float(golden["std_err"]),
            alpha,
            df=estimate.effective_df,
            acceleration=float(estimate.acceleration),
        )
        return low <= null <= high

    if not inside(1e-15):
        return 1e-15
    low, high = 1e-15, 1.0
    while high - low > 1e-13:
        middle = 0.5 * (low + high)
        low, high = (middle, high) if inside(middle) else (low, middle)
    return high


def golden_under_skew(result: Any, golden: dict[str, Any]) -> dict[str, Any]:
    """A golden ``to_dict`` re-read for the skew-widened t (see :func:`skew_reread`).

    The interval and the p-value come from the golden estimate and standard error
    (:func:`skew_pvalue`), and only the two keys the skew reading adds come from the fit.
    The skew-widened t contains the normal interval at every level, so the p-value is at
    least the golden normal one.
    """
    estimate = result[golden["estimand"]]
    reread = skew_reread(estimate, golden)
    if reread is None:
        return golden
    low, high = reread
    assert low <= golden["ci_lower"] and golden["ci_upper"] <= high
    pvalue = skew_pvalue(estimate, golden)
    assert pvalue >= golden["p_value"] * (1 - 1e-9)
    # The golden p-values against 0 sit at the inversion's floor, so the inversion is also
    # pinned where it is informative: at the golden normal interval's lower limit, which the
    # skew-widened t contains, the fit's test equals the inversion of the golden numbers.
    at_limit = skew_pvalue(estimate, golden, null=float(golden["ci_lower"]))
    assert at_limit >= 0.05
    fitted = estimate.wald_test(null=float(golden["ci_lower"])).pvalue
    assert fitted == pytest.approx(at_limit, rel=1e-8)
    return {
        **golden,
        "ci_lower": low,
        "ci_upper": high,
        "interval_scale": "skew_t",
        "effective_df": float(estimate.effective_df),
        "p_value": pvalue,
    }


#: The columns and text that only the label adds.
LABEL_KEYS = ("support", "support_reason", "support_evidence", "support_limits")


def golden_fit(name: str) -> Any:
    """The fit behind a golden copy: ``canonical``, or ``clusters_<J>`` for ``J`` clusters."""
    if name == "canonical":
        frame = make_linear_ate(n=200, seed=1)[0]
        data = CausalData.from_frame(frame, outcome="Y", treatment="A")
    else:
        clusters = int(name.split("_")[1])
        frame = make_clustered(n=4 * clusters, cluster_size=4, seed=5)[0]
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", id="cluster")
    return TMLE(**linear_in_sample()).fit(data).single()


def golden_text(name: str) -> dict[str, Any]:
    """What the old summary text of a golden copy printed, read from its lines.

    Returns the ``n``, ``P(A=1)`` and cluster facts, each row's displayed cells (``psi``,
    ``std_err``, the interval, ``p_value`` and ``df``), the two propensity bounds, and
    whether the text held the t-reference paragraph and the no-band line.
    """
    text = GOLDEN[name]["summary"]
    facts = re.search(r"n = (\d+); covariates = \d+; P\(A=1\) = ([\d.]+)", text)
    assert facts is not None
    clusters = re.search(r"clusters = (\d+)", text)
    bounds = re.search(r"propensity truncated to \[([^]]+)\]; ATT/ATC to \[([^]]+)\]", text)
    assert bounds is not None
    rows = {}
    for line in text.splitlines():
        match = re.match(r"(\w+)\s+(\S+)\s+(\S+)\s+\[(\S+), (\S+)\]\s+(\S+)(?:\s+(\d+))?\s*$", line)
        if match and match[1] != "estimand":
            name_, psi, se, low, high, p, df = match.groups()
            rows[name_] = {"psi": psi, "std_err": se, "ci": (low, high), "p": p, "df": df}
    return {
        "n": int(facts[1]),
        "treated": facts[2],
        "clusters": None if clusters is None else int(clusters[1]),
        "bounds": (bounds[1], bounds[2]),
        "rows": rows,
        "t_reference": "Student t reference" in text,
        "no_band": "no simultaneous bands:" in text,
    }


def agrees(shown: str, golden: str) -> bool:
    """Two displays of one number agree within half a unit of the coarser last place."""
    places = min(len(text.split(".")[1]) if "." in text else 0 for text in (shown, golden))
    return abs(float(shown) - float(golden)) <= 0.5 * 10**-places + 1e-12


def assert_golden_summary(result: Any, name: str) -> None:
    """The structured summary of ``result`` prints what the golden copy ``name`` printed."""
    golden = golden_text(name)
    frame = pd.DataFrame(GOLDEN[name]["frame"]).set_index("estimand")
    summary = result.summary(detail="full")
    header = dict(summary.header)
    assert header["Rows"] == f"{golden['n']:,}"
    assert agrees(header["Treated share"], golden["treated"])
    if golden["clusters"] is None:
        assert "Clusters" not in header
    else:
        assert header["Clusters"] == str(golden["clusters"])
    table = summary.table("estimates")
    columns = list(table.columns)
    rows = {row[0].value: row for row in table.rows}
    assert list(rows) == list(golden["rows"])
    for row_name, shown in golden["rows"].items():
        cells = dict(zip(columns, rows[row_name], strict=True))
        estimate, spread = cells["estimate"], cells["std. error"]
        interval = cells["95% CI"]
        golden_row = {"psi": frame.loc[row_name, "psi"], "std_err": frame.loc[row_name, "std_err"]}
        reread = skew_reread(result[row_name], golden_row)
        limits = (frame.loc[row_name, "ci_lower"], frame.loc[row_name, "ci_upper"])
        assert estimate.value == pytest.approx(golden_row["psi"], rel=1e-10)
        assert spread.value == pytest.approx(golden_row["std_err"], rel=1e-10)
        assert interval.value == pytest.approx(reread or limits, rel=1e-10)
        assert agrees(estimate.text, shown["psi"])
        assert agrees(spread.text, shown["std_err"])
        low, high = interval.text.strip("[]").split(", ")
        want = shown["ci"] if reread is None else (f"{reread[0]:.4f}", f"{reread[1]:.4f}")
        assert agrees(low, want[0])
        assert agrees(high, want[1])
        p_value = cells["p-value"].text
        if shown["p"].startswith("<"):
            assert p_value.startswith("<"), (row_name, p_value)
        else:
            assert agrees(p_value, shown["p"]), (row_name, p_value, shown["p"])
        if shown["df"] is None and reread is not None:
            # The skew-widened t's df, which the golden normal reference never printed.
            if "df" in cells:
                assert cells["df"].value == pytest.approx(result[row_name].effective_df)
        elif shown["df"] is None:
            assert "df" not in cells
        else:
            assert cells["df"].text == shown["df"]
    assert ("t_reference" in summary.note_codes) == golden["t_reference"]
    settings = summary.section("Settings").lines
    mean_bounds, conditional_bounds = golden["bounds"]
    assert any(f"limited to [{mean_bounds}] for the means" in line for line in settings)
    assert any(
        f"limited to [{conditional_bounds}] for the effect among" in line for line in settings
    )
    # The old text printed the no-band line whether or not bands were asked for; these fits
    # ask for none, so the line now prints only where bands were asked for.
    asked = result.estimator.simultaneous is not False
    assert (NO_T_REFERENCE_BANDS in settings) == (golden["no_band"] and asked)


def assert_numbers_equal(actual: dict[str, Any], golden: dict[str, Any]) -> None:
    """Every number of ``actual`` that is not a label key equals the golden one, ``rtol=1e-10``."""
    kept = {key: value for key, value in actual.items() if not key.startswith(LABEL_KEYS)}
    assert set(kept) == set(golden)
    for key, value in kept.items():
        if isinstance(value, float):
            assert value == pytest.approx(golden[key], rel=1e-10), key
        else:
            assert value == golden[key], key


@pytest.mark.usefixtures("without_arm_leverage")
@pytest.mark.usefixtures("without_propensity_calibration")
class TestAGoldenCopy:
    """The golden copies predate the arm leverage correction (X151-F5), which these fits omit."""

    def test_the_continuous_qualification_changes_no_number(self) -> None:
        result = golden_fit("canonical")
        golden = GOLDEN["canonical"]
        estimate = result["ate"]
        assert estimate.support.label == "experimental"
        assert estimate.support.row == "T01.continuous"
        assert estimate.support.reason.startswith(
            "The outcome model fits 5 columns to 200 effective rows (0.025 per row)"
        )
        assert estimate.support.reason.endswith(f" {UNBOUNDED}")
        assert_golden_summary(result, "canonical")
        summary = result.summary(detail="full")
        assert "support" in summary.table("estimates").columns
        assert "experimental" in summary.note_codes
        assert_repr_reads_the_golden(estimate, golden["repr"])
        assert "experimental" in repr(estimate)
        assert_numbers_equal(estimate.to_dict(), golden_under_skew(result, golden["to_dict"]))
        frame = result.to_frame()
        assert list(frame["support"]) == ["experimental"] * len(frame)
        rows = [
            golden_under_skew(result, dict(zip(golden["frame"], values, strict=True)))
            for values in zip(*golden["frame"].values(), strict=True)
        ]
        for column, values in golden["frame"].items():
            if column == "support":
                continue
            values = [row[column] for row in rows]
            # pytest 9 refuses ``approx`` of a string, so text columns compare exactly.
            if all(isinstance(value, str) for value in values):
                assert list(frame[column]) == values
            else:
                assert list(frame[column]) == pytest.approx(values, rel=1e-10)

    def test_deleting_the_row_turns_the_label_experimental(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deleting the row adds an independent cause alongside the tail warning."""
        monkeypatch.setattr(_support, "registered_rows", lambda: ())
        result = golden_fit("canonical")
        support = result["ate"].support
        assert (support.label, support.row) == ("experimental", None)
        assert support.reason.startswith(
            "No registered study covers this configuration. The outcome model fits 5 columns to "
            "200 effective rows (0.025 per row)"
        )
        assert support.reason.endswith(f" {UNBOUNDED}")
        summary = result.summary()
        assert "support" in summary.table("estimates").columns
        assert "experimental" in summary.note_codes
        assert repr(result["ate"]).count(", experimental") == 1
        assert_repr_reads_the_golden(result["ate"], GOLDEN["canonical"]["repr"])

    def test_a_supported_binary_fit_is_unmarked_until_its_row_is_deleted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame = make_binary_outcome(n=2000, seed=2)[0]
        result = TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A").single()
        estimate = result["ate"]
        assert (estimate.support.label, estimate.support.row) == ("supported", "T01.binary")
        assert BINARY in estimate.support.reason
        summary = result.summary(detail="full")
        assert "support" not in summary.table("estimates").columns
        assert "experimental" not in summary.note_codes
        assert "experimental" not in repr(estimate)
        assert set(result.to_frame()["support"]) == {"supported"}

        monkeypatch.setattr(_support, "registered_rows", lambda: ())
        stripped = TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A").single()
        support = stripped["ate"].support
        assert (support.label, support.row) == ("experimental", None)
        assert support.reason == f"No registered study covers this configuration. {BINARY}"
        assert "support" in stripped.summary().table("estimates").columns
        assert "experimental" in stripped.summary().note_codes
        assert repr(stripped["ate"]).count(", experimental") == 1

    @pytest.mark.parametrize("clusters", [10, 20, 39, 40])
    def test_cluster_counts_from_ten_move_no_number(
        self, clusters: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The few-cluster change touches no fit with 10 or more clusters, to the digit.

        The golden copies also predate the delete-one-cluster jackknife (X151-F1), which moves
        the ATT and ATC variances, whose centring masses differ by cluster. The patch restores
        the de-meaned cluster sums those copies recorded; ``tests/unit/
        test_cluster_ratio_variance.py`` tests the jackknife.
        """
        monkeypatch.setattr(cluster_module, "_equal_shares", lambda shares: True)
        result = golden_fit(f"clusters_{clusters}")
        golden = GOLDEN[f"clusters_{clusters}"]
        estimate = result["ate"]
        assert result.inference_status == "influence_curve"
        assert_golden_summary(result, f"clusters_{clusters}")
        summary = result.summary()
        assert [cell.value for cell in summary.table("estimates").column("support")] == [
            "experimental"
        ] * 5
        assert "experimental" in summary.note_codes
        assert repr(estimate).count(", experimental") == 1
        assert_repr_reads_the_golden(estimate, golden["repr"])
        assert_numbers_equal(estimate.to_dict(), golden["to_dict"])


def test_a_few_cluster_fit_that_asks_for_bands_says_why_it_has_none() -> None:
    """The positive witness of the no-band line the golden fits, which ask for no bands,
    leave out."""
    frame = make_clustered(n=80, cluster_size=4, seed=5)[0]
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", id="cluster")
    result = TMLE(**{**linear_in_sample(), "simultaneous": True}).fit(data).single()
    assert result.simultaneous is None
    assert NO_T_REFERENCE_BANDS in result.summary(detail="full").section("Settings").lines


class TestTheLabelAtEverySurface:
    """An experimental point fit and an experimental longitudinal fit show the label."""

    @pytest.fixture(scope="class")
    def point(self) -> Any:
        return golden_fit("clusters_40")

    @pytest.fixture(scope="class")
    def longitudinal(self) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fit_competing(40)

    def test_the_point_fit_shows_the_marker(self, point: Any) -> None:
        estimate = point["ate"]
        assert estimate.support.label == "experimental"
        assert repr(estimate).count(", experimental") == 1
        summary = point.summary()
        assert [cell.value for cell in summary.table("estimates").column("support")] == [
            "experimental"
        ] * 5
        assert "experimental" in summary.note_codes
        full = point.summary(detail="full")
        assert full.note("experimental").text.count(UNBOUNDED) == 1
        settings = full.section("Settings").lines
        assert "cluster_population" in summary.note_codes
        assert all(
            text not in line for line in settings for text in (UNBOUNDED, CLUSTER_POPULATION)
        )
        reason = additional_support_reason(estimate.support.reason)
        assert reason
        assert any(reason in line for line in settings)
        row = estimate.to_dict()
        assert row["support"] == "experimental"
        assert row["support_reason"] == estimate.support.reason
        frame = point.to_frame()
        assert set(frame["support"]) == {"experimental"}
        assert "support_reason" in frame.columns

    def test_the_longitudinal_fit_shows_the_marker(self, longitudinal: Any) -> None:
        for estimate in longitudinal.estimates.values():
            assert estimate.support.label == "experimental"
            assert repr(estimate).count(", experimental") == 1
            assert estimate.to_dict()["support"] == "experimental"
        assert "experimental" in longitudinal.summary()
        assert set(longitudinal.to_frame()["support"]) == {"experimental"}
        assert set(longitudinal.curve()["support"]) == {"experimental"}
        assert set(longitudinal.incidence_total()["support"]) == {"experimental"}

    def test_a_total_is_experimental_when_one_input_is(
        self, longitudinal: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One cause of every total reads a supported record, and the other does not.

        The nonzero witness for ``combine_support``: the right answer is experimental, and a
        combination that returns its first input labels the total supported.
        """
        first_cause = longitudinal.config.causes[0]
        probe = replace(
            longitudinal,
            estimates={
                name: replace_support(estimate, "supported")
                if longitudinal.parameter_index[name][1] == first_cause
                else estimate
                for name, estimate in longitudinal.estimates.items()
            },
        )
        assert set(probe.incidence_total()["support"]) == {"experimental"}
        monkeypatch.setattr(
            results_module, "combine_support", lambda supports, **_: next(iter(supports))
        )
        assert set(probe.incidence_total()["support"]) == {"supported"}


def replace_support(estimate: Any, label: str) -> Any:
    return replace(estimate, support=Support(label, "A study covers it.", ("study-a",), row="R1"))


def single_tier(statuses: Any) -> str:
    """The mutant precedence: the first applied status in table order, shown or withheld."""
    applied = {status for status in statuses if status != "influence_curve"}
    return next((name for name in STATUS_RECORDS if name in applied), "influence_curve")


def constant_node_fit(clusters: int) -> Any:
    """The event-free-node law of ``test_event_free_node`` with ``clusters`` clusters.

    Fitted by ``SDR``, which keeps ``constant_node_plugin``: an ``LTMLE`` fit adds the
    boundary-node supplement instead (X54 part (i)).
    """
    rng = np.random.default_rng(1)
    n = 600
    w = rng.integers(0, 2, n)
    a = rng.binomial(1, 0.5, n)
    time = rng.integers(1, 5, n).astype(float)
    event = rng.binomial(1, 0.6, n)
    event[(a == 0) & (time <= 2)] = 0
    frame = pd.DataFrame(
        {"time": time, "event": event, "A": a, "W": w, "cluster": np.arange(n) % clusters}
    )
    data = LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="A",
        baseline=["W"],
        grid=[1, 2, 3, 4],
        id="cluster",
    )
    estimator = SDR(
        {"treated": 1, "control": 0},
        outcome_learner=LogisticRegression(max_iter=1000),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        random_state=0,
        n_folds=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data)


def adaptive_weighted_fit() -> Any:
    """A sequential g-computation with a data-adaptive learner and estimated weights."""
    from sklearn.tree import DecisionTreeRegressor

    from tests.unit.test_sequential_baselines import _small

    frame, columns = _small()
    frame["wt"] = np.random.default_rng(0).uniform(0.5, 2.0, len(frame))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SequentialGComputation(
            {"always": 1},
            outcome_learner=DecisionTreeRegressor(max_depth=2, random_state=0),
            simultaneous=False,
        ).fit(frame, **columns, weights="wt", weights_estimated=True)


class TestAWithheldStatusWinsOverAShownOne:
    """B1: a fit that loses an interval for one reason does not regain it for another.

    ``estimated_weight_plugin`` and ``few_cluster_plugin`` show their intervals. Each witness
    below applies one of them beside a status that withholds, and the withheld one wins. The
    mutant takes the first applied status in table order, which is the shown one in each case.
    """

    def test_a_data_adaptive_learner_beside_estimated_weights(self) -> None:
        result = adaptive_weighted_fit()
        assert result.inference_status == "adaptive_baseline_plugin"
        with pytest.raises(CapabilityError):
            _ = result["ey_regimen[always]"].ci

    def test_a_constant_node_at_fifteen_clusters(self) -> None:
        result = constant_node_fit(15)
        assert result.inference_status == "few_cluster_plugin"
        for name in CONSTANT_NODE:
            assert result[name].inference == "constant_node_plugin"
            with pytest.raises(CapabilityError):
                _ = result[name].ci
        shown = result["risk_regimen[control @ t=3]"]
        assert shown.inference == "few_cluster_plugin"
        low, high = shown.ci
        quantile = stats.t.ppf(0.975, 13)
        assert low == pytest.approx(shown.psi - quantile * shown.plugin_std_error)
        assert high == pytest.approx(shown.psi + quantile * shown.plugin_std_error)

    def test_a_contrast_of_the_constant_node_parameter(self) -> None:
        result = constant_node_fit(15)
        contrast = result.contrast(
            lambda psi: psi[0] - psi[1],
            ["risk_regimen[control @ t=1]", "risk_regimen[control @ t=3]"],
        )
        assert contrast.inference == "constant_node_plugin"
        with pytest.raises(CapabilityError):
            _ = contrast.ci

    def test_the_single_tier_mutant_fails_each_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(longitudinal_estimator, "precedent_status", single_tier)
        monkeypatch.setattr(results_module, "precedent_status", single_tier)
        assert adaptive_weighted_fit().inference_status == "estimated_weight_plugin"
        result = constant_node_fit(15)
        # The mutant drops the constant-node status. The level then sits on its bound 0, so
        # the range check stamps the bounded status over the shown cluster status.
        level = result["risk_regimen[control @ t=1]"]
        assert level.psi == 0.0
        assert level.inference == "out_of_range_plugin"
        contrast = result.contrast(
            lambda psi: psi[0] - psi[1],
            ["risk_regimen[control @ t=1]", "risk_regimen[control @ t=3]"],
        )
        assert contrast.inference == "few_cluster_plugin"

    def test_the_real_precedence_is_the_registry_precedence(self) -> None:
        assert precedent_status(["estimated_weight_plugin", "adaptive_baseline_plugin"]) == (
            "adaptive_baseline_plugin"
        )
        assert single_tier(["estimated_weight_plugin", "adaptive_baseline_plugin"]) == (
            "estimated_weight_plugin"
        )


class TestAShownStatus:
    """A shown status answers ``ci`` and labels the fit with the record's reason."""

    @pytest.fixture(scope="class")
    def weighted(self) -> Any:
        frame = make_binary_outcome(n=500, seed=3)[0]
        frame["w"] = np.random.default_rng(3).uniform(0.5, 2.0, len(frame))
        return (
            DRTMLE(**linear_in_sample(estimands=("ate", "ey0")))
            .fit(frame, outcome="Y", treatment="A", weights="w", weights_estimated=True)
            .single()
        )

    def test_the_interval_answers_and_the_label_gives_the_reason(self, weighted: Any) -> None:
        assert_shows_interval(weighted, "estimated_weight_plugin", None)
        support = weighted["ate"].support
        assert support.label == "experimental"
        assert STATUS_RECORDS["estimated_weight_plugin"].shown_reason in support.reason

    def test_a_withheld_record_makes_the_same_fit_refuse(self, weighted: Any) -> None:
        """The mutation control: ``interval="withheld"`` makes ``ci`` raise."""
        record = STATUS_RECORDS["estimated_weight_plugin"]
        object.__setattr__(record, "interval", "withheld")
        try:
            with pytest.raises(CapabilityError):
                _ = weighted["ate"].ci
        finally:
            object.__setattr__(record, "interval", "shown")
        assert weighted["ate"].ci

    def test_two_shown_statuses_name_both_in_the_reason(self) -> None:
        """Estimated weights at 7 clusters apply two shown statuses, and the label names both."""
        frame = make_clustered(n=360, cluster_size=40, seed=7)[0].iloc[:280]
        frame = frame.assign(w=np.random.default_rng(3).uniform(0.5, 2.0, len(frame)))
        result = (
            DRTMLE(**linear_in_sample(estimands=("ate", "ey0")))
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                id="cluster",
                weights="w",
                weights_estimated=True,
            )
            .single()
        )
        assert result.data.n_clusters == 7
        reason = result["ate"].support.reason
        assert STATUS_RECORDS["estimated_weight_plugin"].shown_reason in reason
        assert STATUS_RECORDS["few_cluster_plugin"].shown_reason in reason
        assert {"X50", "F28"} <= set(result["ate"].support.evidence)


class TestFewClusterT:
    """B2: three to nine clusters read t(J - 2), and fewer than three withhold."""

    @staticmethod
    def fit(clusters: int, *, size: int = 4, **settings: Any) -> Any:
        frame = make_clustered(n=size * clusters, cluster_size=size, seed=5)[0]
        return (
            TMLE(**linear_in_sample(**settings))
            .fit(frame, outcome="Y", treatment="A", id="cluster")
            .single()
        )

    def test_five_clusters_read_t_with_three_degrees_of_freedom(self) -> None:
        result = self.fit(5)
        estimate = result["ate"]
        assert result.inference_status == "few_cluster_plugin"
        assert estimate.reference_df == 3
        low, high = estimate.ci
        normal = wald_ci(estimate.psi, estimate.plugin_std_error, df=None)
        assert low < normal[0] and high > normal[1]
        assert (high - low) / 2 == pytest.approx(
            stats.t.ppf(0.975, 3) * estimate.plugin_std_error, rel=1e-9
        )

    def test_two_clusters_withhold_the_interval(self) -> None:
        result = self.fit(2, size=6)
        assert result.inference_status == "no_cluster_variance_plugin"
        with pytest.raises(CapabilityError):
            _ = result["ate"].ci

    def test_fold_evaluated_targeting_at_five_clusters_keeps_its_refusal(self) -> None:
        """Five whole-cluster folds leave one cluster per fold, which the preflight refuses.

        The ATE alone at equal sizes, so the unequal-mass refusal of ``att`` cannot answer first.
        """
        with pytest.raises(CapabilityError, match="needs at least 2 clusters in every validation"):
            self.fit(
                5,
                cross_fit=True,
                n_folds=5,
                cv_evaluation=True,
                q_bounds=(-15.0, 15.0),
                estimands=("ate",),
            )

    def test_a_floor_of_ten_fails_the_five_cluster_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation control: the point-treatment floor of 10 as the t floor withholds J=5."""
        from cleverly.inference import cluster as cluster_module

        monkeypatch.setattr(cluster_module, "MINIMUM_T_REFERENCE_CLUSTERS", 10)
        result = self.fit(5)
        assert result.inference_status == "no_cluster_variance_plugin"
        with pytest.raises(CapabilityError):
            _ = result["ate"].ci


class TestRepeats:
    """M1: a median over fold draws keeps its row's label."""

    @staticmethod
    def fit_repeats(**settings: Any) -> Any:
        frame = make_binary_outcome(n=300, seed=2)[0]
        return (
            TMLE(
                **linear_in_sample(
                    cross_fit=True,
                    n_folds=3,
                    repeats=3,
                    estimands=("ey1", "ey0", "ate"),
                    **settings,
                )
            )
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )

    def test_every_estimate_keeps_the_label_of_its_row(self) -> None:
        result = self.fit_repeats()
        assert {estimate.support.row for estimate in result.estimates.values()} == {"T05.binary"}
        assert {estimate.support.label for estimate in result.estimates.values()} == {"supported"}

    def test_dropping_the_support_copy_leaves_the_label_unclassified(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation control: a median that drops ``support`` leaves ``UNCLASSIFIED``."""
        from cleverly._support import UNCLASSIFIED

        tmle_module = importlib.import_module("cleverly.estimators.tmle")
        original = tmle_module.median_estimates

        def without_support(reports: Any) -> Any:
            return {
                name: replace(estimate, support=UNCLASSIFIED)
                for name, estimate in original(reports).items()
            }

        monkeypatch.setattr(tmle_module, "median_estimates", without_support)
        result = self.fit_repeats()
        assert {estimate.support for estimate in result.estimates.values()} == {UNCLASSIFIED}


class TestADerivedEstimate:
    """M5: a ratio takes the combination of its parents' labels."""

    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_a_ratio_of_a_supported_fit_is_supported(self) -> None:
        frame = make_binary_outcome(n=300, seed=2)[0]
        result = (
            TMLE(**linear_in_sample(estimands=("ey1", "ey0")))
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )
        ratio = result.ratio("ey1", "ey0")
        parent = result["ey1"].support
        assert ratio.support.reason.count(BINARY) == parent.reason.count(BINARY) == 1
        assert ratio.support.row == parent.row == "T01.binary"
        assert ratio.support.limits == parent.limits
        assert ratio.support.evidence == ("canonical-tmle",)
        bootstrap = "full-refit-bootstrap-and-derived-contrasts"
        assert bootstrap in parent.evidence
        assert bootstrap not in ratio.support.evidence
        assert ratio.support.label == "supported"

    def test_a_ratio_of_an_experimental_fit_is_experimental(self) -> None:
        # 40 clusters whose largest holds 100 rows, 4.55 times the mean: past the imbalance T12
        # measured (X182-F13), so no row covers the fit.
        frame = make_clustered(n=880, cluster_size=20, seed=5, family="binomial")[0]
        frame["cluster"] = np.maximum(frame["cluster"].to_numpy() - 4, 0)
        result = (
            TMLE(**linear_in_sample(estimands=("ey1", "ey0")))
            .fit(frame, outcome="Y", treatment="A", id="cluster")
            .single()
        )
        ratio = result.ratio("ey1", "ey0")
        assert ratio.support.label == "experimental"
        assert ratio.support == combine_support([result["ey1"].support, result["ey0"].support])


class TestAContinuousDoseMSMLicensesTheInterval:
    """X158-F2: the interval-calibration family measures the dose MSM interval, and every
    n = 8,000 cell and control passes on both links, so each continuous-dose MSM coefficient
    reads ``supported`` under its own row, with the calibration sample size in its limits.  The
    binary-arm twin (row T17) pins that the dose fit resolves to the dose rows, not to T17."""

    @staticmethod
    def _fit(link: str, *, dose: bool, dense: bool = True) -> Any:
        """A stratified fit. ``dense`` gives each coefficient 40 rows or more that decide it."""
        from cleverly import CausalStudy, MSMProjection, PointTreatment
        from cleverly.msm import MSM

        rng = np.random.default_rng(158)
        n, pull = (2_000, 0.2) if dense else (400, 1.0)
        v = rng.integers(0, 3, n)
        w = rng.normal(size=n)
        a = pull * (0.5 * w - 0.4 * v) + rng.normal(size=n)
        if not dose:
            a = (a > 0).astype(float)
        eta = 0.2 + 0.4 * a + 0.3 * w - 0.2 * v
        y = rng.binomial(1, 1 / (1 + np.exp(-eta))) if link == "logit" else eta + rng.normal(size=n)
        frame = pd.DataFrame({"V": v.astype(str), "W": w, "A": a, "Y": y})
        design = PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=["W", "V"],
            strata=["V"],
            treatment_kind="continuous" if dose else "discrete",
        )
        model = MSM.linear(doses=(-1.0, 0.0, 1.0) if dose else (), link=link)
        outcome = (
            LogisticRegression(C=1e6, max_iter=5000) if link == "logit" else LinearRegression()
        )
        return CausalStudy(frame, design=design).estimate(
            MSMProjection(model),
            outcome_learner=outcome,
            treatment_learner=LogisticRegression(C=1e6, max_iter=5000),
            density_bins=5,
            cross_fit=False,
            random_state=0,
        )

    @pytest.mark.parametrize(
        ("link", "row"), [("identity", "T16.dose_identity"), ("logit", "T16.dose_logit")]
    )
    def test_each_dose_coefficient_reads_supported(self, link: str, row: str) -> None:
        result = self._fit(link, dose=True)
        assert len(result) > 0
        for name in result:
            support = result[name].support
            assert support.label == "supported", name
            assert f"Row {row} covers this configuration" in support.reason
            assert any(
                "The interval is calibrated at n = 8,000" in limit for limit in support.limits
            )

    # The in-sample binary fit's arms sit under the in-sample floor, so the MSM composition's
    # sparse-arm label (X151-F5 0.2.12, I10) would mask the row this test reads.
    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_the_binary_arm_twin_reads_supported_with_the_arm_floors_lifted(self) -> None:
        result = self._fit("identity", dose=False)
        for name in result:
            assert result[name].support.label == "supported", name
            assert "Row T17 covers this configuration" in result[name].support.reason

    def test_the_shipped_binary_arm_twin_takes_the_sparse_arm_label(self) -> None:
        """The shipped fit of the twin above: its arms sit under the in-sample floor, so the MSM
        composition reads ``sparse_arm_plugin`` with the count of the arms (I10). The curve of a
        coefficient carries the leverage correction, so the reason does not say it is missing."""
        from cleverly._inference_status import SPARSE_ARM_STATUS
        from cleverly.estimators._arm_leverage import UNCORRECTED_ARM_REASON

        result = self._fit("identity", dose=False, dense=False)
        assert len(result) > 0
        for name in result:
            assert result[name].inference == SPARSE_ARM_STATUS, name
            assert "weighted by w / g" in result[name].support.reason, name
            assert UNCORRECTED_ARM_REASON not in result[name].support.reason, name


def test_binary_submodel_alpha_changes_interval_and_support() -> None:
    from cleverly import ATE, CausalStudy, PointTreatment, Targeting, TMLEMethod

    rng = np.random.default_rng(712)
    x = rng.normal(size=(1000, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-0.3 * x[:, 0])))
    y = rng.binomial(1, 1 / (1 + np.exp(-0.4 * x[:, 1] - 0.3 * a)))
    frame = pd.DataFrame(x, columns=["x0", "x1"]).assign(A=a, Y=y)
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("x0", "x1"))
    ).identify(ATE(reference=0))

    def fit(**kwargs: Any) -> Any:
        return study.estimate(
            outcome_learner=LogisticRegression(C=np.inf),
            treatment_learner=LogisticRegression(C=np.inf),
            cross_fit=False,
            random_state=712,
            g_bounds=kwargs.pop("g_bounds", (0.01, 0.99)),
            **kwargs,
        )

    default = fit()
    clipped = fit(submodel_alpha=0.65)
    assert default["ate"].support.label == "supported"
    assert default["ate"].support.row == "T01.binary"
    assert "canonical-tmle" in default["ate"].support.evidence
    nested = TMLEMethod(targeting=Targeting(submodel_alpha="auto"))
    for same in (fit(submodel_alpha="auto"), fit(method=nested)):
        assert same.config.support_key == default.config.support_key
        assert same["ate"].support == default["ate"].support
        assert same["ate"].ci == default["ate"].ci
        assert same["ate"].psi == default["ate"].psi

    # No prediction reaches .9995, so the fixed number changes the label alone.
    fixed = fit(submodel_alpha=0.9995)["ate"]
    assert fixed.ci == default["ate"].ci and fixed.psi == default["ate"].psi
    assert fixed.support.label == "experimental" and "submodel_alpha" in fixed.support.reason

    assert clipped.config.targeting_spec.alpha == 0.65
    initial = clipped.nuisance.outcome.observed
    assert initial.min() < 0.35 and initial.max() > 0.65
    direct = (
        TMLE(
            outcome_learner=LogisticRegression(C=np.inf),
            treatment_learner=LogisticRegression(C=np.inf),
            cross_fit=False,
            random_state=712,
            g_bounds=(0.01, 0.99),
            alpha=0.65,
        )
        .fit(default.data)
        .single()
    )
    estimate = clipped["ate"]
    assert estimate.ci == pytest.approx(direct["ate"].ci)
    assert estimate.psi == pytest.approx(direct["ate"].psi)
    assert abs(estimate.ci[0] - default["ate"].ci[0]) > 1e-5
    assert estimate.supplies_inference
    assert estimate.support.label == "experimental"
    assert estimate.support.row is None and not estimate.support.evidence
    assert "options (submodel_alpha)" in estimate.support.reason
    for report in (clipped.summary(), clipped.summary(detail="full")):
        summary = str(report)
        assert "experimental" in summary.lower() and "submodel_alpha" in summary
    from cleverly.estimators.serialize import dumps, loads

    assert loads(dumps(clipped))["ate"].support == estimate.support
    sweep = clipped.diagnostics.truncation_curve([0.01, 0.2]).to_frame()
    assert set(sweep["support"]) == {"experimental"}
    assert sweep["support_reason"].str.contains("submodel_alpha").all()

    truncated = fit(g_bounds=(0.35, 0.65))["ate"]
    assert truncated.support.label == "experimental" and "g_bounds" in truncated.support.reason
    wider = fit(alpha=0.01)["ate"]
    assert wider.ci[0] < default["ate"].ci[0]
    for control in (truncated, wider):
        assert "submodel_alpha" not in control.support.reason


@pytest.mark.parametrize("fluctuation", ["logistic", "linear"])
def test_public_derivative_submodel_alpha(fluctuation: Any) -> None:
    from cleverly import ATE, CausalStudy, CollaborativeTMLEMethod, PointTreatment
    from tests.studies import canonical_ctmle_derivative as derivative
    from tests.studies.support_cases import frame

    study = CausalStudy(
        frame(500), design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    ).identify(ATE(reference=0))
    bounds = ("auto", 0.995, 0.9995) if fluctuation == "logistic" else ("auto", 0.995, 0.65)
    for alpha in bounds:
        result = study.estimate(
            method=CollaborativeTMLEMethod(
                strategy="derivative", lambdas=derivative.declared_pair()
            ),
            fluctuation=fluctuation,
            submodel_alpha=alpha,
            cross_fit=False,
            g_bounds=derivative.laws.G_BOUNDS,
            outcome_learner=derivative.outcome_learner(),
            treatment_learner=LogisticRegression(max_iter=1000),
            random_state=0,
        )
        record = result["ate"].support
        mismatch = fluctuation == "logistic" and alpha != "auto"
        if fluctuation == "linear":
            assert record.label == "experimental" and record.row is None and not record.evidence
            assert "fluctuation" in record.reason and "submodel_alpha" not in record.reason
        elif alpha == "auto":
            assert record.label == "supported" and record.row == "C10.in_sample"
            assert "ctmle-derivative" in record.evidence
        else:
            assert record.label == "experimental" and record.row is None and not record.evidence
            assert "submodel_alpha" in record.reason
        for report in (result.summary(), result.summary(detail="full")):
            assert ("submodel_alpha" in str(report)) == mismatch
