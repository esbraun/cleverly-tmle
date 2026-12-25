"""Test 10 (X54 (l) S-l2/S-l3): the panel laws' exact truths against Monte Carlo.

Every declared regimen of every design is drawn as its counterfactual (treatments set by the
regimen, nobody censored, the cluster latents drawn as declared), and each truth must lie within
five cluster-level Monte Carlo SEs of the draw's mean. The shared-latent mutation, one latent for
every perturbed factor of a cluster, must move a curve design's later risk outside that band:
the truths rest on the latents' independence across nodes. The observed draw keeps the panel
shape the fit reads: missing after an event or a censoring, carried events, monotone censoring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.studies import clustered_panel_laws as law

CLUSTERS = 2_000
SES = 5.0


def _column(key: str) -> str:
    if key == "mean":
        return "Y"
    stem, node = key.split("_")
    return {"risk": "Y", "relapse": "R", "death": "D"}[stem] + node


def _z(frame: pd.DataFrame, column: str, truth: float) -> float:
    means = frame.groupby(law.ID)[column].mean()
    return (float(frame[column].mean()) - truth) / float(means.std() / np.sqrt(means.size))


def test_there_are_thirty_designs() -> None:
    assert len(law.DESIGNS) == 30
    assert len({design.name for design in law.DESIGNS}) == 30
    assert sum(design.continuous for design in law.DESIGNS) == 2


@pytest.mark.parametrize("design", law.DESIGNS, ids=lambda design: design.name)
def test_truths_match_monte_carlo(design: law.PanelDesign) -> None:
    truths = law.design_truths(design.name)
    for seed, regimen in enumerate(law.regimens(design)):
        frame = law.draw(design, CLUSTERS, "equal40", 900 + seed, regimen=regimen)
        for key, truth in truths[regimen.name].items():
            assert abs(_z(frame, _column(key), truth)) <= SES, (regimen.name, key, truth)


def test_the_shared_latent_mutation_moves_a_later_risk() -> None:
    design = law.DESIGNS_BY_NAME["k3_l2_none_survival"]
    regimen = law.regimens(design)[0]
    truth = law.design_truths(design.name)[regimen.name]["risk_3"]
    frame = law.draw(design, 20_000, "equal40", 5, regimen=regimen, shared_latent=True)
    assert abs(_z(frame, "Y3", truth)) > SES
    honest = law.draw(design, 20_000, "equal40", 5, regimen=regimen)
    assert abs(_z(honest, "Y3", truth)) <= SES


@pytest.mark.parametrize("design", law.DESIGNS, ids=lambda design: design.name)
def test_the_observed_panel_shape(design: law.PanelDesign) -> None:
    frame = law.draw(design, 30, "unequal40", 3)
    sizes = frame.groupby(law.ID).size()
    assert sizes.between(*law.UNEQUAL_RANGE).all()
    k = design.nodes
    if design.censoring == "censored":
        observed = frame[[f"C{j}" for j in range(1, k + 1)]].fillna(0.0).to_numpy()
        assert (np.diff(observed, axis=1) <= 0).all(), "censoring is monotone"
        assert (observed == 0).any(), "a censored design realizes censoring"
    if design.outcome == "survival":
        events = frame[[f"Y{j}" for j in range(1, k + 1)]].to_numpy()
        for j in range(1, k):
            after = events[:, j - 1] == 1
            assert (events[after, j] == 1).all(), "an event carries forward"
            assert frame.loc[after, f"A{j + 1}"].isna().all(), "no treatment after an event"
    nodes = law.columns(design)
    for name in nodes["treatment"]:
        assert name in frame


CATEGORICAL = [design for design in law.DESIGNS if not design.continuous]


@pytest.mark.parametrize("design", CATEGORICAL, ids=lambda design: design.name)
def test_the_known_mechanism_reads_the_generating_probabilities(design: law.PanelDesign) -> None:
    """Test 11: on the package's own history design, at every node, to 1e-12."""
    from cleverly.longitudinal.data import LongitudinalData

    frame = law.draw(design, 12, "equal40", 21)
    nodes = law.columns(design)
    data = LongitudinalData.from_frame(frame, id=law.ID, **nodes)
    for node in range(1, design.nodes + 1):
        kinds = ["treatment"] + (["censoring"] if design.censoring == "censored" else [])
        for kind in kinds:
            matrix = data.history_design(node, include_current=kind == "censoring")
            rows = frame[f"A{node}"].notna().to_numpy()
            l_t = frame[f"L{node}"].to_numpy()[rows] if node >= 2 else np.zeros(rows.sum())
            mechanism = law.PanelKnownMechanism(kind, design.name)
            classes = np.arange(int(design.levels)) if kind == "treatment" else np.array([0.0, 1.0])
            mechanism.fit(None, classes)
            got = mechanism.predict_proba(np.asarray(matrix)[rows])
            if kind == "treatment":
                want = law.treatment_probabilities(design, frame["W2"].to_numpy()[rows], l_t)
            else:
                cens = law.censoring_probability(frame["W1"].to_numpy()[rows], l_t)
                want = np.column_stack([cens, 1.0 - cens])
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
