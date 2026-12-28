r"""X54 (l) S-l3, ``few-cluster-longitudinal-msm``: the working-model coefficients (step 6).

Plan 5.3 (plans repo ``rows/X54/plan.md``). S-l2's law, mechanisms, fits and ladders
(:mod:`tests.studies.few_cluster_longitudinal_designs`), on the 28 categorical designs and on
this study's own seed streams. One ``LTMLE`` fit per draw and link, over S-l2's regimens other
than the adverse rule, without ``reference=``.

**Working model** :math:`(1, s, r, q, W_1 s)`, plus the horizon :math:`t` on a curve design:
:math:`s` the mean level of a static plan over :math:`\ell - 1` (``middle`` reads 0.5, ``never``
0, 0 for the rule and the stochastic regimen), :math:`r` the rule indicator, :math:`q` the
stochastic indicator. A competing design reports each cause's coefficients.

**Truths.** The population normal equations of the working model, with
:math:`E[Y^d_t \mid W]` from S-l2's truth machinery
(:func:`~tests.studies.clustered_panel_laws.grid_values`), solved exactly for the identity
link and by Newton steps for the log and logit links.

**Continuous designs.** The three shifts of S-l2 with the five-term model
:math:`(1, \delta, \delta^2, W_1, W_1 \delta)`, estimated configuration only (S-l2's reason).

**Lost fits.** A regimen no unit follows makes the fit refuse; S-l2 refits without it, but here
dropping a regimen would change the projection's estimand, so the whole fit is lost.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable, Mapping
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit

from cleverly.msm import MSM
from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord

LINKS: Final[tuple[str, ...]] = ("identity", "log", "logit")
#: Every fit configuration: ``<family>_<mechanism>_<link>``.
FITS: Final[dict[str, tuple[str, str, str]]] = {
    f"{family}_{mechanism}_{link}": (family, mechanism, link)
    for family in designs.FAMILIES
    for mechanism in designs.MECHANISMS
    for link in LINKS
}
#: The regimen S-l2 fits that the working model leaves out (plan 5.3).
EXCLUDED: Final[tuple[str, ...]] = ("adverse",)
#: Every design: the 28 categorical ones and the two continuous ones, since ``msm=`` composes
#: with a node ``Shift`` (plan 5.3; probe of rev 7.3).
DESIGNS: Final[tuple[str, ...]] = tuple(d.name for d in law.DESIGNS)
SEED: Final[int] = 20261232
RESAMPLING_SEED: Final[int] = 20261233
#: The kinds whose per-draw pilot rows the design test reads (none: MSM kinds have no follow
#: share).
PILOT_DRAW_KINDS: Final[frozenset[str]] = frozenset()


def family_of(fit: str) -> str:
    """The family of a fit configuration."""
    return FITS[fit][0]


def fits_of(design: law.PanelDesign, clusters: int) -> tuple[str, ...]:
    """The configurations fitting ``design`` at ``clusters``: every family on its ladder and
    the three links, both mechanisms on a categorical design and the estimated one on a
    continuous design (as S-l2)."""
    return tuple(
        fit
        for fit, (family, mechanism, _) in FITS.items()
        if clusters in designs.LADDERS[family]
        and (mechanism == "estimated" or not design.continuous)
    )


def regimens(design: law.PanelDesign) -> tuple[law.Regimen, ...]:
    """The regimens of the working model."""
    return tuple(r for r in law.regimens(design) if r.name not in EXCLUDED)


def terms(design: law.PanelDesign) -> tuple[str, ...]:
    r"""The working model's terms (5 at the end of study, 6 on a curve). A continuous design's
    shifts :math:`\delta \in \{0, \pm 0.5\}` take :math:`(1, \delta, \delta^2, W_1, W_1
    \delta)`, five terms identified by the three shifts and :math:`W_1`."""
    if design.continuous:
        return ("1", "d", "d2", "W1", "W1_d")
    return ("1", "s", "r", "q", "W1_s") + (("t",) if design.outcome != "end" else ())


def _features(design: law.PanelDesign, regimen: law.Regimen) -> tuple[float, float, float]:
    s = float(np.mean(regimen.level)) / design.top if regimen.kind == "static" else 0.0
    return s, float(regimen.kind == "rule"), float(regimen.kind == "stochastic")


def _row(design: law.PanelDesign, regimen: law.Regimen, horizon: int, w1: np.ndarray) -> np.ndarray:
    if design.continuous:
        n = np.asarray(w1).size
        w = np.asarray(w1, float).reshape(-1)
        d = regimen.shift
        return np.column_stack([np.ones(n), np.full(n, d), np.full(n, d * d), w, w * d])
    s, r, q = _features(design, regimen)
    n = np.asarray(w1).size
    cols = [
        np.ones(n),
        np.full(n, s),
        np.full(n, r),
        np.full(n, q),
        np.asarray(w1, float).reshape(-1) * s,
    ]
    if design.outcome != "end":
        cols.append(np.full(n, float(horizon)))
    return np.column_stack(cols)


def working_model(design: law.PanelDesign, link: str) -> MSM:
    """The declared working model of ``design`` with ``link``."""
    by_name = {r.name: r for r in regimens(design)}

    def matrix(label: Any, horizon: int, frame: Any) -> np.ndarray:
        return _row(design, by_name[str(label)], int(horizon), np.asarray(frame["W1"], float))

    return MSM(design=matrix, terms=terms(design), link=link, design_kind="known")


def subject(design: law.PanelDesign, clusters: int, fit: str) -> Any:
    """The ``LTMLE`` of one configuration: S-l2's, with the working model and no reference."""
    family, mechanism, link = FITS[fit]
    return designs.subject(
        design,
        clusters,
        family,
        mechanism,
        exclude=EXCLUDED,
        reference=None,
        msm=working_model(design, link),
    )


_INVERSE: Final[dict[str, Callable[[np.ndarray], np.ndarray]]] = {
    "identity": lambda eta: eta,
    "log": np.exp,
    "logit": expit,
}
_DERIVATIVE: Final[dict[str, Callable[[np.ndarray], np.ndarray]]] = {
    "identity": np.ones_like,
    "log": np.exp,
    "logit": lambda eta: expit(eta) * (1.0 - expit(eta)),
}


def _key(design: law.PanelDesign, cause: str | None, horizon: int) -> str:
    if design.outcome == "end":
        return "mean"
    return f"risk_{horizon}" if design.outcome == "survival" else f"{cause}_{horizon}"


@functools.cache
def coefficient_truths(design_name: str, link: str) -> dict[str | None, np.ndarray]:
    """The working model's population coefficients per cause (``None`` without causes): the root
    of :math:`\\sum_{d, t} E[x_{d,t}(W) \\{E[Y^d_t \\mid W] - h(x_{d,t}(W)'\\beta)\\}] = 0`."""
    design = law.DESIGNS_BY_NAME[design_name]
    grids = {r.name: law.grid_values(design, r) for r in regimens(design)}
    out: dict[str | None, np.ndarray] = {}
    for cause in designs.causes(design):
        blocks = []
        for regimen in regimens(design):
            w1, _, mass, values = grids[regimen.name]
            for horizon in designs.horizons(design):
                x = _row(design, regimen, horizon, w1)
                blocks.append(
                    (x, mass.reshape(-1), values[_key(design, cause, horizon)].reshape(-1))
                )
        width = blocks[0][0].shape[1]
        beta = np.zeros(width)
        if link != "identity":
            total = sum(float(g.sum()) for _, _, g in blocks)
            weight = sum(float(m.sum()) for _, m, _ in blocks)
            mean = total / weight
            beta[0] = math.log(mean) if link == "log" else math.log(mean / (1.0 - mean))
        for _ in range(100):
            score = np.zeros(width)
            information = np.zeros((width, width))
            for x, mass, g in blocks:
                eta = x @ beta
                score += x.T @ (g - mass * _INVERSE[link](eta))
                information += x.T @ (x * (mass * _DERIVATIVE[link](eta))[:, None])
            step = np.linalg.solve(information, score)
            beta = beta + step
            if float(np.max(np.abs(step))) < 1e-13:
                break
        else:  # pragma: no cover - the declared links converge in a few steps
            raise RuntimeError(f"{design_name} {link}: the projection did not converge")
        out[cause] = beta
    return out


@functools.cache
def estimands(design_name: str) -> tuple[designs.Estimand, ...]:
    """Every coefficient the fit reports, by cause (the kind is set per link at the cell)."""
    design = law.DESIGNS_BY_NAME[design_name]
    out = []
    for cause in designs.causes(design):
        for term in terms(design):
            label = term if cause is None else f"{term}, {cause}"
            out.append(
                designs.Estimand(f"msm_regimen[{label}]", term, None, cause, 0, "msm")
            )  # the link sits in the fit: the rows read msm_<link>
    return tuple(out)


#: The floor reason ``LTMLE._msm_estimates`` gives a coefficient whose model has no kind.
UNMEASURED_REASON: Final = "outside the measured magnitudes"


def fit_draw(fit: str, design: law.PanelDesign, clusters: int, frame: pd.DataFrame) -> Any:
    """One configuration's result on one draw. A fit that refuses raises."""
    nodes = law.columns(design)
    outcome = nodes.pop("outcome")
    if design.continuous:
        nodes["continuous_treatment"] = list(nodes["treatment"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return subject(design, clusters, fit).fit(frame, outcome=outcome, id=law.ID, **nodes)


def fit_rows(
    fit: str,
    design: law.PanelDesign,
    sizes: str,
    clusters: int,
    replicate: int,
    frame: Any,
    *,
    requested: int,
    exclude: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    """Every arm row of one configuration's fit of one draw. A fit that raises (a regimen no
    unit follows included) raises out: a lost draw of every cell of the fit."""
    if exclude:
        raise ValueError("a working model's projection reads every regimen; none can be left out")
    link = FITS[fit][2]
    result = fit_draw(fit, design, clusters, frame)
    truths = coefficient_truths(design.name, link)
    index = {term: i for i, term in enumerate(terms(design))}
    # The package's kind (``LTMLE._msm_estimates``), read from the fit (re-review n-b): the
    # link at the measured term count, which the floor records with no reason of its own, and
    # no kind "outside the measured magnitudes".
    rows: list[dict[str, Any]] = []
    for estimand in estimands(design.name):
        estimate = result.estimates[estimand.name]
        package_kind = None if estimate.floor_reason == UNMEASURED_REASON else f"msm_{link}"
        truth = float(truths[estimand.cause][index[estimand.regimen]])
        read = designs.readings(estimate, clusters)
        for arm, role in designs.ARMS:
            row = floor.arm_row(
                read[arm],
                cell=designs.cell_name(fit, design.name, estimand.name, sizes, clusters, arm),
                role=role,
                replicate=replicate,
                n=len(frame),
                requested=requested,
                truth=truth,
                clusters=clusters,
            )
            row.update(
                kind=f"msm_{link}",
                package_kind=package_kind,
                follow_share=math.nan,
                dropped=0,
            )
            rows.append(row)
    return rows, ()


def _units(fit: str, design: law.PanelDesign) -> float:
    weight = 1.15 if FITS[fit][1] == "estimated" else 1.0
    return len(regimens(design)) * design.nodes * weight * (3 if design.continuous else 1)


#: S-l3's specification for the shared runner.
S_L3: Final[designs.Spec] = designs.Spec(
    slug="few-cluster-longitudinal-msm",
    designs=DESIGNS,
    fits_of=fits_of,
    estimands=estimands,
    fit_rows=fit_rows,
    family_of=family_of,
    units=_units,
    seed=SEED,
    pilot_kinds=PILOT_DRAW_KINDS,
)


#: The primary (plan 5.3): cross-fitted ``msm_identity``'s coefficient on ``s`` on
#: (2, 2, censored, end), ``equal40``, known mechanism. The pilot kept its first candidate count.
PRIMARY_REPLICATES: Final[int] = 8_000
PRIMARY_FIT: Final[str] = "ltmle_cross_fitted_known_identity"
PRIMARY_DESIGN: Final[str] = "k2_l2_censored_end"
PRIMARY_SIZES: Final[str] = "equal40"
PRIMARY_ESTIMAND: Final[str] = "msm_regimen[s]"
PRIMARY_CANDIDATES: Final[tuple[int, ...]] = (10, 20, 39)
PRIMARY_CLUSTERS: Final[int] = PRIMARY_CANDIDATES[0]
SCENARIO: Final[str] = f"longitudinal_msm_{PRIMARY_DESIGN}_j{PRIMARY_CLUSTERS}"
PRIMARY_N: Final[int] = law.CLUSTER_SIZE * PRIMARY_CLUSTERS

#: The commit the committed property record's shards ran at.
PROPERTY_RUN_COMMIT: Final[str] = "e5c227d3f537193dc0a74cd1540916cc70b0762f"
#: The commits of the reruns whose configurations replaced the run's, with X319 in the package.
PROPERTY_RERUN_COMMITS: Final[tuple[str, ...]] = (
    "54a175bc1513982ff132ae654584789a8c20b3d3",
    "3bfad3c251a3a097cfe9a181a655f14524a8ced3",
)


STUDY: Final[StudyRecord] = StudyRecord(
    name="the clustered interval floors of the longitudinal working models",
    slug=S_L3.slug,
    artifacts=ROOT / "tests" / "canonical" / "few_cluster_longitudinal_msm",
    document="docs/technical-reference/method-evidence/few-cluster-longitudinal-msm.md",
    anchor="the-clustered-interval-floors-of-the-longitudinal-working-models",
    scenarios={SCENARIO: (PRIMARY_ESTIMAND,)},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly",
    reference=None,
    failure_bound={"cleverly": floor.PRIMARY_FAILURE_BOUND},
    modules=(
        "tests/studies/few_cluster_longitudinal_msm.py",
        "tests/studies/few_cluster_longitudinal_msm_properties.py",
        "tests/studies/few_cluster_longitudinal_designs.py",
        "tests/studies/few_cluster_longitudinal_looks.py",
        "tests/studies/few_cluster_longitudinal_pilot.py",
        "tests/studies/few_cluster_longitudinal_record.py",
        "tests/studies/few_cluster_sequential.py",
        "tests/studies/clustered_panel_laws.py",
        "tests/studies/few_cluster_moments.py",
        "tests/studies/few_cluster_floor.py",
        "tests/studies/clustered_few_cluster_tmle.py",
        "tests/studies/clustered_unequal_laws.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/canonical_tmle.py",
        "tests/studies/canonical_cvtmle.py",
        "tests/studies/point_study_helpers.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_failures.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.few_cluster_longitudinal_msm",
    properties_module="tests.studies.few_cluster_longitudinal_msm_properties",
    property_cells=designs.PublishedCells(S_L3),
    publication_policy="reporting",
    record_kind="moments",
    moment_files=designs.STUDY.moment_files,
)

#: The declared configuration the manifest records beside the run.
CONFIGURATION: Final[dict[str, Any]] = {
    "fits": {fit: list(names) for fit, names in FITS.items()},
    "designs": list(DESIGNS),
    "size_laws": list(designs.SIZE_LAWS),
    "ladders": {family: list(counts) for family, counts in designs.LADDERS.items()},
    "property_replicates": designs.PROPERTY_REPLICATES,
    "audit_replicates": designs.AUDIT_REPLICATES,
    "record_kind": "moments",
    "primary": f"{SCENARIO}: {PRIMARY_FIT}, {PRIMARY_ESTIMAND}, {PRIMARY_CLUSTERS} clusters",
    # The commits the property shards ran at; ``property-run.json`` holds each run's own stamp and
    # the configurations of the reruns.
    "property_run_commit": PROPERTY_RUN_COMMIT,
    "property_rerun_commits": list(PROPERTY_RERUN_COMMITS),
}


# ------------------------------------------------------------------------------------ primary


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary draw: ``n // CLUSTER_SIZE`` clusters of :data:`PRIMARY_DESIGN` (plan 5.3)."""
    if scenario != SCENARIO:
        raise KeyError(scenario)
    design = law.DESIGNS_BY_NAME[PRIMARY_DESIGN]
    frame = law.draw(design, n // law.CLUSTER_SIZE, PRIMARY_SIZES, seed)
    (estimand,) = (e for e in estimands(PRIMARY_DESIGN) if e.name == PRIMARY_ESTIMAND)
    beta = coefficient_truths(PRIMARY_DESIGN, FITS[PRIMARY_FIT][2])[estimand.cause]
    return frame, {PRIMARY_ESTIMAND: float(beta[terms(design).index(estimand.regimen)])}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary from this study's seed stream."""
    from tests.studies.evidence.seeds import draw_replicate

    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """The primary row of one draw: the package's interval of :data:`PRIMARY_ESTIMAND` from
    :data:`PRIMARY_FIT`, as a user receives it. A withheld interval is a miss
    (:func:`~tests.studies.few_cluster_longitudinal_designs.primary_row`), and a fit that raises is
    a failed draw."""
    clusters = len(frame) // law.CLUSTER_SIZE
    result = fit_draw(PRIMARY_FIT, law.DESIGNS_BY_NAME[PRIMARY_DESIGN], clusters, frame)
    estimate = result.estimates[PRIMARY_ESTIMAND]
    return designs.primary_row(STUDY, estimate, len(frame), truth, scenario, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = 1) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    from tests.studies.canonical_cvtmle import fitted_rows

    return fitted_rows(
        STUDY, draw_scenario, cleverly_rows, replicates=replicates, n=n, n_jobs=n_jobs
    )


def main() -> None:
    """Run one shard of the pilot (or of a fixed-``R`` run) and write its keys' outputs."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stream", default="pilot")
    parser.add_argument("--replicates", type=int, default=designs.PILOT_REPLICATES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=None)
    parser.add_argument("--latent", default="scaled", choices=sorted(law.LATENT_LOWER))
    parser.add_argument("--only", action="append", default=None, metavar="DESIGN:SIZES")
    args = parser.parse_args()
    scratch = args.scratch or args.output.parent / f"{args.output.name}-scratch"
    labels = designs.run_shard(
        costs=designs.chain_costs(args.only, S_L3) if args.only else None,
        stream=args.stream,
        replicates=args.replicates,
        shard=args.shard,
        shards=args.shards,
        output=args.output,
        scratch=scratch,
        spec=S_L3,
        latent=args.latent,
    )
    print(f"shard {args.shard} of {args.shards}: {len(labels)} keys done")


if __name__ == "__main__":
    main()
