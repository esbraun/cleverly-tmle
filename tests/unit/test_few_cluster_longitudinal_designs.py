"""X54 (l) S-l2 and S-l3 cells (plan section 4, tests 14 and the S-l3 truths).

Test 14: a contrast against ``always``, composed from one ``reference="never"`` fit's levels,
equals the package's ``reference="always"`` fit in estimate, plug-in standard error, degrees of
freedom and withheld trigger. The declared names equal the names a fit reports. The S-l3
working-model truths solve their normal equations, and the identity link's equals least
squares on the same grid.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as study
from tests.studies import few_cluster_longitudinal_msm as msm

pytestmark = pytest.mark.xdist_group("few_cluster_longitudinal_designs")

#: One design per outcome type, the deepest categorical shape included, at a small count.
CASES = (
    ("k2_l2_censored_end", 6, "equal40"),
    ("k3_l3_none_survival", 12, "unequal40"),
    ("k2_l3_censored_competing", 8, "unequal40"),
)


def _reference_fit(
    design: law.PanelDesign, clusters: int, fit: str, frame: pd.DataFrame, dropped: tuple[str, ...]
) -> object:
    estimator = study.subject(
        design,
        clusters,
        study.family_of(fit),
        study.mechanism_of(fit),
        exclude=dropped,
        reference=study.ALWAYS,
    )
    nodes = law.columns(design)
    outcome = nodes.pop("outcome")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, outcome=outcome, id=law.ID, **nodes)


@pytest.mark.parametrize(("name", "clusters", "sizes"), CASES)
@pytest.mark.parametrize("fit", ["ltmle_in_sample_estimated", "ltmle_cross_fitted_known"])
def test_composed_always_contrasts_equal_the_package_reference_fit(
    name: str, clusters: int, sizes: str, fit: str
) -> None:
    design = law.DESIGNS_BY_NAME[name]
    frame = law.draw(design, clusters, sizes, 41)
    result, dropped = study.fit_draw(
        design, frame, clusters, study.family_of(fit), study.mechanism_of(fit)
    )
    assert study.ALWAYS not in dropped
    reported = {
        e.name
        for e in study.estimands(name)
        if not e.composed and e.regimen not in dropped and e.versus not in dropped
    }
    assert reported == set(result.estimates)
    reference = _reference_fit(design, clusters, fit, frame, dropped)
    composed = [e for e in study.estimands(name) if e.composed and e.regimen not in dropped]
    assert composed
    for estimand in composed:
        built = study.compose_always(result, estimand)
        package = reference.estimates[estimand.name]
        assert built.psi == pytest.approx(package.psi, abs=1e-12)
        assert floor.trigger_of(built) == floor.trigger_of(package)
        if package.supplies_inference:
            assert built.plugin_std_error == pytest.approx(package.plugin_std_error, rel=1e-9)
            assert built.reference_df == pytest.approx(package.reference_df, rel=1e-9)


def test_composition_reads_the_contrasts_own_degrees_of_freedom() -> None:
    """Witness: without the restamp the composed contrast keeps a level's degrees of freedom,
    which the package's contrast does not (the effective count reads both regimens)."""
    name, clusters, sizes = CASES[1]
    design = law.DESIGNS_BY_NAME[name]
    frame = law.draw(design, clusters, sizes, 41)
    fit = "ltmle_in_sample_estimated"
    result, dropped = study.fit_draw(design, frame, clusters, "ltmle_in_sample", "estimated")
    reference = _reference_fit(design, clusters, fit, frame, dropped)
    moved = 0
    for estimand in study.estimands(name):
        if not estimand.composed or estimand.regimen in dropped:
            continue
        levels = {
            k: n for n, k in result.parameter_index.items() if result.estimates[n].scale == "level"
        }
        raw = result.contrast(
            lambda v: float(v[0] - v[1]),
            [
                levels[(estimand.regimen, estimand.cause, estimand.horizon)],
                levels[(study.ALWAYS, estimand.cause, estimand.horizon)],
            ],
            name=estimand.name,
        )
        package = reference.estimates[estimand.name]
        if package.supplies_inference and not math.isclose(
            raw.reference_df, package.reference_df, rel_tol=1e-9
        ):
            moved += 1
    assert moved > 0


def test_declared_kinds_and_truths_cover_every_estimate() -> None:
    for design in law.DESIGNS:
        truths = study.estimand_truths(design.name)
        names = [e.name for e in study.estimands(design.name)]
        assert len(names) == len(set(names))
        assert set(truths) == set(names)
        assert all(math.isfinite(value) for value in truths.values())
    kinds = {e.kind for d in law.DESIGNS for e in study.estimands(d.name)}
    assert kinds == {
        "arm_mean_always_never",
        "arm_mean_static",
        "contrast_always_never",
        "contrast_static",
        "rule_mean",
        "rule_contrast",
        "stochastic_mean",
        "stochastic_contrast",
        "policy_mean",
        "policy_contrast",
    }


@pytest.mark.parametrize(
    "name", ["k2_l3_censored_end", "k3_l2_none_survival", "k2_l2_censored_competing"]
)
@pytest.mark.parametrize("link", msm.LINKS)
def test_working_model_truths_solve_their_normal_equations(name: str, link: str) -> None:
    design = law.DESIGNS_BY_NAME[name]
    for cause, beta in msm.coefficient_truths(name, link).items():
        score = np.zeros(beta.size)
        rows, targets, masses = [], [], []
        for regimen in msm.regimens(design):
            w1, _, mass, values = law.grid_values(design, regimen)
            for horizon in study.horizons(design):
                x = msm._row(design, regimen, horizon, w1)
                g = values[msm._key(design, cause, horizon)].reshape(-1)
                score += x.T @ (g - mass.reshape(-1) * msm._INVERSE[link](x @ beta))
                rows.append(x)
                targets.append(g / mass.reshape(-1))
                masses.append(mass.reshape(-1))
        assert np.max(np.abs(score)) < 1e-10
        if link == "identity":
            x, y, w = np.vstack(rows), np.concatenate(targets), np.concatenate(masses)
            least = np.linalg.solve(x.T @ (w[:, None] * x), x.T @ (w * y))
            np.testing.assert_allclose(beta, least, rtol=1e-9, atol=1e-12)


def test_working_model_names_equal_a_fit() -> None:
    design = law.DESIGNS_BY_NAME["k2_l2_censored_competing"]
    frame = law.draw(design, 10, "equal40", 3)
    rows, _ = msm.fit_rows(
        "ltmle_in_sample_known_logit", design, "equal40", 10, 0, frame, requested=1
    )
    cells = {r["cell"].split("__")[0].split("-", 2)[2] for r in rows}
    assert cells == {e.name for e in msm.estimands(design.name)}
