"""The share laws of X54 (l) and the confirmation's readings and defect check (plan 5.1, tests 10, 16)."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import t

from tests.studies import clustered_unequal_laws as laws
from tests.studies import few_cluster_confirm as confirm
from tests.studies.evidence.registry import registered

#: Rows of each truth's Monte Carlo (plan test 10), drawn in chunks.
MC_ROWS = 4_000_000
MC_CHUNK = 500_000

# --------------------------------------------------------------------------- registered draws

#: Digests of one draw of each registered law at the default share keywords, taken on main
#: before the keywords landed: the keywords leave every committed draw unchanged.
REGISTERED_DRAWS = {
    "equal10": (
        {"sizes": np.full(7, 10), "delta": 0.0, "gamma": 0.0, "effect_modifier": 8.0},
        "2a644a1ea1ab3a8b",
    ),
    "unequal_informative": ({}, "4db33f8a0fdb2fb4"),
    "unequal_arms": ({"latent": 3.0}, "f3d863cce0815aa0"),
    "equal10_arms": (
        {
            "sizes": np.full(7, 10),
            "delta": 0.0,
            "gamma": 0.0,
            "effect_modifier": 8.0,
            "latent": -4.0,
        },
        "3f115df92f8f066a",
    ),
}


def _digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256(",".join(frame.columns).encode())
    digest.update(np.ascontiguousarray(frame.to_numpy(dtype=float)).tobytes())
    return digest.hexdigest()[:16]


@pytest.mark.parametrize("law", sorted(REGISTERED_DRAWS))
def test_the_default_keywords_reproduce_each_registered_draw(law: str) -> None:
    keywords, expected = REGISTERED_DRAWS[law]
    frame = laws.draw_informative(7, np.random.default_rng(20261130), **keywords)
    assert "V" not in frame
    assert _digest(frame) == expected


def test_the_share_covariate_is_cluster_level_or_row_level() -> None:
    by_cluster = confirm.draw("unequal_share", 8, 0)
    assert (by_cluster.groupby("cluster")["V"].nunique() == 1).all()
    by_row = confirm.draw("unequal_share", 8, 0, level="row")
    assert (by_row.groupby("cluster")["V"].nunique() == by_row.groupby("cluster").size()).all()
    with pytest.raises(ValueError, match="share_level"):
        laws.draw_informative(3, np.random.default_rng(0), share_outcome=0.5, share_level="node")


def test_the_known_propensity_reads_the_share_covariate() -> None:
    frame = confirm.draw("equal10_share", 6, 1)
    expected = expit(0.3 * frame["W1"] + 0.6 * frame["W2"] + 0.8 * frame["V"])
    np.testing.assert_allclose(frame["g1"], expected, rtol=0, atol=1e-15)


# --------------------------------------------------------------------------------- the truths


def _monte_carlo(law: str, seed: int) -> dict[str, tuple[float, float]]:
    """Each truth and its MC standard error, on :data:`MC_ROWS` rows with the latent drawn.

    A row's cluster size is size-biased on the unequal law (a row-weighted truth). Each row
    contributes its exact conditional means, so the error is the covariates' and latent's alone.
    """
    keywords = confirm.law_keywords(law)
    rng = np.random.default_rng(seed)
    sizes = laws.SIZES.astype(float)
    sums = {key: [] for key in ("g", "q0", "q1", "gd", "cd")}
    for _ in range(MC_ROWS // MC_CHUNK):
        n = MC_CHUNK
        if law.startswith("equal"):
            size = np.full(n, 10.0)
        else:
            size = rng.choice(sizes, size=n, p=sizes / sizes.sum())
        w1, w2, v, u = rng.normal(size=(4, n))
        g = expit(0.3 * w1 + 0.6 * w2 + keywords["share_propensity"] * v)
        q = []
        for arm in (0.0, 1.0):
            logit = (
                -0.4
                + 0.8 * arm
                + 0.5 * w1
                + 0.3 * w2
                + (keywords["share_outcome"] + keywords["share_modifier"] * arm) * v
                + (keywords["latent"] + keywords["effect_modifier"] * arm) * u
                + (keywords["delta"] + keywords["gamma"] * arm) * laws.size_score(size)
            )
            q.append(expit(logit))
        sums["g"].append(g)
        sums["q0"].append(q[0])
        sums["q1"].append(q[1])
        sums["gd"].append(g * (q[1] - q[0]))
        sums["cd"].append((1.0 - g) * (q[1] - q[0]))
    g, q0, q1, gd, cd = (np.concatenate(sums[key]) for key in ("g", "q0", "q1", "gd", "cd"))
    n = g.size

    def mean(x: np.ndarray) -> tuple[float, float]:
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))

    def ratio(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
        value = float(num.mean() / den.mean())
        residual = (num - value * den) / den.mean()
        return value, float(residual.std(ddof=1) / np.sqrt(n))

    return {
        "ey0": mean(q0),
        "ey1": mean(q1),
        "ate": mean(q1 - q0),
        "att": ratio(gd, g),
        "atc": ratio(cd, 1.0 - g),
    }


@pytest.mark.parametrize("law", sorted(confirm.LAWS))
def test_each_truth_agrees_with_a_monte_carlo(law: str) -> None:
    keywords = confirm.law_keywords(law)
    exact = {**confirm.law_truth(law), "atc": laws.treated_truth(**keywords)["atc"]}
    estimated = _monte_carlo(law, seed=4_054 + len(law))
    for name, (value, se) in estimated.items():
        assert abs(exact[name] - value) <= 4.0 * se, (name, exact[name], value, se)


def test_two_node_counts_of_the_treated_truth_agree() -> None:
    keywords = confirm.law_keywords("unequal_share")
    coarse = laws.treated_truth(**keywords)
    fine = laws.treated_truth(**keywords, nodes=600)
    for name in ("att", "atc"):
        assert coarse[name] == pytest.approx(fine[name], abs=1e-12)


@pytest.mark.parametrize("law", sorted(confirm.LAWS))
def test_the_ate_is_the_treated_share_mixture_of_the_att_and_the_atc(law: str) -> None:
    r"""The propensity is independent of the size, so the row-weighted ATE is exactly
    :math:`p\,\mathrm{ATT} + (1 - p)\,\mathrm{ATC}` with :math:`p` the treated share."""
    keywords = confirm.law_keywords(law)
    treated = laws.treated_truth(**keywords)
    share = confirm.treated_share()
    mixture = share * treated["att"] + (1.0 - share) * treated["atc"]
    assert mixture == pytest.approx(confirm.law_truth(law)["ate"], abs=1e-12)


@pytest.mark.parametrize("law", sorted(confirm.LAWS))
def test_the_att_and_atc_differ_and_the_att_reads_the_propensity(law: str) -> None:
    """Nonzero witnesses of plan test 10: the aV term separates the ATT from the ATC, and a truth
    computed without V in the propensity moves the ATT by at least 0.01."""
    keywords = confirm.law_keywords(law)
    truth = laws.treated_truth(**keywords)
    assert abs(truth["att"] - truth["atc"]) >= 0.02
    blind = laws.treated_truth(**{**keywords, "share_propensity": 0.0})
    assert abs(blind["att"] - truth["att"]) >= 0.01


def test_the_oracle_regression_is_the_latent_and_size_average() -> None:
    frame = confirm.draw("unequal_share", 6, 2).head(5)
    q0, q1 = confirm.oracle_regression(frame, "unequal_share")
    keywords = confirm.law_keywords("unequal_share")
    sizes = laws.SIZES.astype(float)
    for i, row in enumerate(frame.itertuples()):
        for arm, value in ((0.0, q0[i]), (1.0, q1[i])):
            scale = abs(keywords["latent"] + keywords["effect_modifier"] * arm)
            expected = sum(
                size
                / sizes.sum()
                * laws.logistic_normal_mean(
                    -0.4
                    + 0.8 * arm
                    + 0.5 * row.W1
                    + 0.3 * row.W2
                    + (0.5 + 0.8 * arm) * row.V
                    + (keywords["delta"] + keywords["gamma"] * arm) * float(laws.size_score(size)),
                    scale,
                )
                for size in sizes
            )
            assert value == pytest.approx(expected, abs=1e-10)


# ------------------------------------------------------------------------------- declaration


def test_the_gating_cells_are_112() -> None:
    cells = [
        (fit, estimand, law, clusters)
        for fit in confirm.FITS
        for estimand in confirm.ESTIMANDS
        for law in confirm.LAWS
        for clusters in confirm.COUNTS
        if confirm.gated(estimand, clusters)
    ]
    assert len(cells) == 112
    assert not confirm.gated("ey0", 10, level="row")
    assert not confirm.gated("att", 20)


def test_the_seed_is_the_confirmation_s_own() -> None:
    seeds = {
        s for record in registered() for s in (record.seed, record.resampling_seed) if s is not None
    }
    assert confirm.CONFIRM_SEED not in seeds
    draws = {confirm.draw_seed(*unit[:2], unit[2], unit[3]) for unit in confirm.units(50)}
    assert len(draws) == len(confirm.units(50))


# ------------------------------------------------------------------- readings (plan test 16)


def test_holm_s_first_step_fails_at_2633_of_3000_and_not_at_2634() -> None:
    totals = {f"c{i}": 3_000 for i in range(112)}
    clean = {f"c{i}": 2_775 for i in range(112)}
    at = confirm.readings({**clean, "c0": 2_633}, totals).set_index("cell")
    above = confirm.readings({**clean, "c0": 2_634}, totals).set_index("cell")
    assert at.loc["c0", "reading"] == "fail"
    assert above.loc["c0", "reading"] != "fail"
    assert confirm.verdict(at.reset_index()) == "confirmed"
    assert confirm.verdict(above.reset_index()) == "not confirmed"


def test_holm_steps_after_the_first() -> None:
    p = [0.001, 0.0012, 0.04, 0.5]
    assert confirm.holm_adjusted(p).tolist() == pytest.approx([0.004, 0.004, 0.08, 0.5])
    # The step-down is monotone: a later p-value never reads below an earlier adjusted one.
    assert confirm.holm_adjusted([0.003, 0.0001]).tolist() == pytest.approx([0.003, 0.0002])
    totals = dict.fromkeys(("a", "b", "c"), 3000)
    # Three cells near the boundary: with three cells the first step's level is 0.005 / 3.
    first = int(
        next(k for k in range(2_600, 2_700) if confirm.upper_test_p(k + 1, 3_000) > 0.005 / 3)
    )
    second = int(
        next(k for k in range(2_600, 2_700) if confirm.upper_test_p(k + 1, 3_000) > 0.005 / 2)
    )
    table = confirm.readings({"a": first, "b": second, "c": 2_800}, totals).set_index("cell")
    assert table.loc["a", "reading"] == "fail"
    assert table.loc["b", "reading"] == "fail"  # the second step, at 0.005 / 2
    table = confirm.readings({"a": first + 1, "b": second, "c": 2_800}, totals).set_index("cell")
    assert table.loc["a", "reading"] != "fail"
    assert table.loc["b", "reading"] != "fail"  # Holm stops at its first acceptance


def test_the_adequate_and_inconclusive_readings_at_the_lower_end() -> None:
    adequate = next(k for k in range(2_700, 3_000) if confirm.lower_end(k, 3_000) >= 0.90)
    table = confirm.readings({"a": adequate, "b": adequate - 1}, {"a": 3_000, "b": 3_000})
    table = table.set_index("cell")
    assert table.loc["a", "reading"] == "adequate"
    assert table.loc["b", "reading"] == "inconclusive"
    assert confirm.lower_end(adequate - 1, 3_000) < 0.90


# ------------------------------------------------------------------ defect (plan test 16)


@pytest.fixture(scope="module")
def smoke_rows() -> pd.DataFrame:
    rows = []
    for replicate in range(20):
        rows += confirm.draw_rows("unequal_share", "cluster", 10, replicate)
    return pd.DataFrame(rows)


def test_the_recomputed_sandwich_equals_the_package_se_before_arm_leverage(
    smoke_rows: pd.DataFrame,
) -> None:
    kept = smoke_rows[~smoke_rows["lost"]]
    assert set(kept["fit"]) == set(confirm.FITS)
    assert (kept.groupby("fit").size() == 20 * len(confirm.ESTIMANDS)).all()
    assert (kept["variance_multiplier"] > 1).any()
    raw_se = kept["std_error"] / np.sqrt(kept["variance_multiplier"])
    np.testing.assert_allclose(kept["sandwich_se"], raw_se, rtol=1e-10, atol=0)
    assert confirm.defect(smoke_rows).empty


def test_coverage_reads_the_effective_reference_and_keeps_the_nominal_diagnostic(
    smoke_rows: pd.DataFrame,
) -> None:
    rows = smoke_rows.loc[~smoke_rows["lost"]]
    shown = rows["trigger"] == ""
    assert (shown & (rows["effective_df"] < rows["reference_df"])).any()
    gap = (rows["psi"] - rows["truth"]).abs()
    critical = t.ppf(0.975, rows["effective_df"])
    diagnostic = t.ppf(0.975, rows["clusters"] - 2 - confirm.CLUSTER_TERMS)
    assert (rows["covered"] == (shown & (gap <= critical * rows["std_error"]))).all()
    assert (rows["covered_reduced_df"] == (shown & (gap <= diagnostic * rows["std_error"]))).all()


def test_a_sandwich_that_drops_one_cluster_s_sum_fails() -> None:
    frame = confirm.draw("unequal_share", 10, 0)
    result = confirm.fit_result("tmle_in_sample_known", frame, 10)
    estimate = result["ate"]
    curve = np.asarray(estimate.influence_curve)
    cluster = frame["cluster"].to_numpy()
    assert estimate.leverage is not None and estimate.leverage.scales_variance
    se = float(estimate.plugin_std_error) / np.sqrt(estimate.leverage.multiplier)
    assert confirm.cluster_sandwich_se(curve, cluster) == pytest.approx(se, rel=1e-10)
    dropped = np.where(cluster == 0, 0.0, curve)
    mutated = confirm.cluster_sandwich_se(dropped, cluster)
    assert abs(mutated - se) / se > confirm.DEFECT_RTOL
    row = pd.DataFrame([{"lost": False, "sandwich_gap": abs(mutated - se) / se}])
    assert len(confirm.defect(row)) == 1


def test_the_summary_reads_the_rows(smoke_rows: pd.DataFrame) -> None:
    cells, table, paired = confirm.summarize(smoke_rows)
    assert set(cells["estimand"]) == set(confirm.ESTIMANDS)
    assert set(table["cell"]) == set(cells.loc[cells["gated"], "cell"])
    assert len(table) == len(confirm.FITS) * 3
    assert set(paired["mechanism"]) == {"known", "estimated"}
    assert (cells["draws"] == 20).all()
