"""Equivalent inputs must agree on subjects, estimates, uncertainty and refusals.

B binary storage, S row order, W weight units, Z zero mass, U covariate units,
Y outcome units and origin, A treatment names, T clock units. Each design owns
one ingestion check. Extra pairs isolate boundaries and transformations that
are meaningful only at a specific interface.
"""

import inspect
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit, ndtri
from sklearn.exceptions import ConvergenceWarning as LearnerConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cleverly as c
import cleverly.estimators as point
import cleverly.longitudinal as longitudinal
import cleverly.survival as survival
from cleverly import msm
from cleverly.bases import Additive, Cosine, Linear, Modifiers, Sieve
from cleverly.estimators.dose_response import DoseResponse
from cleverly.exceptions import CapabilityError, ConvergenceWarning, DataError
from cleverly.inference.influence import (
    _range_logit_limits,
    implied_correlation,
    make_estimate,
    mover_ci,
)
from cleverly.learners import GLM, random_partition
from cleverly.learners.crossfit import Folds
from cleverly.methods import CollaborativeTMLEMethod, DRTMLEMethod, EPMethod
from cleverly.riesz import AnalyticRepresenter, DirectRiesz
from tests.discrete_law_longitudinal import CellMeans
from tests.unit import _capability_sweep_support as s
from tests.unit import test_drtmle_projection_coding as basis
from tests.unit import test_projection_units as units
from tests.unit import test_riesz_direct as direct
from tests.unit import test_riesz_longitudinal as nested
from tests.unit import test_score_silent_cells as scores
from tests.unit._continuous_longitudinal_support import CT_COLUMNS, simulate_ct
from tests.unit.test_survival_drtmle import sample_frame
from tests.unit.test_sweep_coverage import covered, universe


@dataclass(frozen=True)
class Route:
    name: str
    cells: str
    container: str
    omissions: str
    tags: str


ROUTES = (
    Route("ordinary", "BSWZUYA", "point", "", "engine:tmle method:point/tmle result:TMLEResult"),
    Route(
        "ctmle_ordered",
        "SWZUYA",
        "point",
        "",
        "engine:collaborative_tmle/ordered/None method:point/collaborative_tmle result:TMLEResult",
    ),
    Route(
        "drtmle", "SWZUA", "point", "binary", "engine:drtmle method:point/drtmle result:TMLEResult"
    ),
    Route(
        "iptw",
        "SWZUA",
        "point",
        "targeted_origin",
        "engine:adaptive_iptw method:point/adaptive_iptw result:TMLEResult",
    ),
    Route(
        "analytic_ate",
        "SWZUA",
        "point",
        "binary",
        "engine:riesz_tmle method:point/riesz_tmle result:RieszResult",
    ),
    Route(
        "direct_ate",
        "SWZUA",
        "point",
        "binary",
        "engine:riesz_tmle method:point/riesz_tmle result:RieszResult",
    ),
    Route(
        "ltmle",
        "BSWZU",
        "panel",
        "regime",
        "engine:tmle method:longitudinal/tmle result:LongitudinalResult",
    ),
    Route(
        "sdr",
        "SWZU",
        "panel",
        "regime",
        "engine:sdr method:longitudinal/sdr result:LongitudinalResult",
    ),
    Route(
        "ipsi",
        "SWZU",
        "panel",
        "regime",
        "engine:ipsi method:longitudinal/ipsi result:LongitudinalResult",
    ),
    Route(
        "gcomp",
        "SWZU",
        "panel",
        "regime",
        "engine:gcomp method:longitudinal/gcomp result:LongitudinalResult",
    ),
    Route(
        "ipw",
        "SWZU",
        "panel",
        "regime",
        "engine:ipw method:longitudinal/ipw result:LongitudinalResult",
    ),
    Route(
        "gformula",
        "WZU",
        "panel",
        "regime histories",
        "engine:parametric_gformula method:longitudinal/parametric_gformula result:LongitudinalResult",
    ),
    Route(
        "analytic_regimen",
        "SWZ",
        "panel",
        "regime rule",
        "engine:riesz_tmle method:longitudinal/riesz_tmle result:LongitudinalResult",
    ),
    Route(
        "survival_drtmle",
        "SU",
        "panel",
        "regime refuses",
        "engine:drtmle/univariate method:longitudinal/tmle result:LongitudinalResult",
    ),
    Route(
        "survival_ctmle",
        "SWZU",
        "panel",
        "regime",
        "engine:collaborative_tmle/greedy method:longitudinal/tmle result:LongitudinalResult",
    ),
    Route(
        "snmm",
        "SWZU",
        "panel",
        "regime",
        "engine:snmm method:structural/snmm result:StructuralNestedMeanResult",
    ),
    Route(
        "blip_projection",
        "SWZU",
        "panel",
        "regime",
        "engine:blip_tmle method:blip/tmle result:BlipProjectionResult",
    ),
    Route(
        "atmle",
        "BSUYA",
        "trial",
        "refuses",
        "method:augmented_trial/atmle result:AdaptiveTMLEResult",
    ),
    Route(
        "mediation_interventional",
        "BSU",
        "mediation",
        "refuses mediator",
        "method:mediation/tmle result:MediationResult",
    ),
    Route(
        "dose_response",
        "SWZU",
        "point",
        "dose",
        "method:dose_response/tmle result:DoseResponseResult",
    ),
    Route(
        "continuous_survival",
        "BSUT",
        "continuous survival",
        "time",
        "method:continuous_survival/tmle result:ContinuousSurvivalResult",
    ),
    Route(
        "continuous_longitudinal",
        "BST",
        "continuous panel",
        "time penalized",
        "method:continuous_longitudinal/tmle result:ContinuousLongitudinalResult",
    ),
    Route(
        "curve_projection",
        "SWZU",
        "point",
        "modifier",
        "method:effect_modification/tmle result:EffectCurveResult",
    ),
    Route(
        "curve_projection_drtmle",
        "SWZU",
        "point",
        "modifier",
        "method:effect_modification/drtmle result:EffectCurveResult",
    ),
    Route(
        "curve_projection_ctmle_oat",
        "SWZU",
        "point",
        "modifier",
        "method:effect_modification/collaborative_tmle result:EffectCurveResult",
    ),
    Route(
        "curve_ep",
        "SWZ",
        "point",
        "modifier domain",
        "method:effect_modification/ep result:EffectCurveResult",
    ),
    Route(
        "exposure_ranking",
        "SWZU",
        "point",
        "candidates",
        "method:exposure_ranking/tmle result:ExposureRankingResult",
    ),
    Route(
        "exposure_ranking_drtmle",
        "SWZU",
        "point",
        "candidates",
        "method:exposure_ranking/drtmle result:ExposureRankingResult",
    ),
    Route(
        "exposure_ranking_ctmle",
        "SWZU",
        "point",
        "candidates",
        "method:exposure_ranking/collaborative_tmle result:ExposureRankingResult",
    ),
)
EXPECTED_ROUTES = {
    "ordinary",
    "ctmle_ordered",
    "drtmle",
    "iptw",
    "analytic_ate",
    "direct_ate",
    "ltmle",
    "sdr",
    "ipsi",
    "gcomp",
    "ipw",
    "gformula",
    "analytic_regimen",
    "survival_drtmle",
    "survival_ctmle",
    "snmm",
    "blip_projection",
    "atmle",
    "mediation_interventional",
    "dose_response",
    "continuous_survival",
    "continuous_longitudinal",
    "curve_projection",
    "curve_projection_drtmle",
    "curve_projection_ctmle_oat",
    "curve_ep",
    "exposure_ranking",
    "exposure_ranking_drtmle",
    "exposure_ranking_ctmle",
}
PUBLIC = [
    {"TMLE", "DRTMLE", "DoseResponseTMLE", "CTMLE", "AdaptiveIPTW", "MediationTMLE"},
    {
        "SDR",
        "LTMLE",
        "SurvivalDRTMLE",
        "BlipProjection",
        "ParametricGFormula",
        "SurvivalCTMLE",
        "IPSI",
        "SequentialIPW",
        "SequentialGComputation",
        "StructuralNestedMean",
    },
    {"ContinuousSurvivalTMLE", "ContinuousLongitudinalTMLE"},
]
# Codes omitted, and the reason for each omission.
OMISSIONS = {
    "targeted_origin": (
        "Y",
        "Adding a constant changes the single Q_r/g tilt direction. The score does not "
        "normalize each arm's weights. See docs/technical-reference/adaptive-iptw.md#the-estimator",
    ),
    "binary": ("Y", "binary outcome"),
    "regime": ("YA", "binary outcome or event and named node codes"),
    "mediator": ("YA", "binary outcome and numeric interventions"),
    "dose": ("YA", "binary outcome and continuous exposure"),
    "modifier": ("YA", "binary outcome and fixed contrast codes"),
    "candidates": ("YA", "binary outcome and indicators also used for adjustment"),
    "time": ("WZYA", "no weights, event codes and indexed regimens"),
    "refuses": ("WZ", "weights refused on both sides"),
    "histories": ("S", "draws follow positions"),
    "rule": ("U", "dynamic rule reads original units"),
    "domain": ("U", "cosine domain reads original units"),
    "penalized": ("U", "default continuous panel fits depend on units"),
}
INGESTION = {
    "point": "ordinary",
    "panel": "ltmle",
    "trial": "atmle",
    "mediation": "mediation_interventional",
    "continuous survival": "continuous_survival",
    "continuous panel": "continuous_longitudinal",
}
HIDDEN = {
    "derivative/None": "ranking hides its engine",
    "oat/per_arm": "curve hides its engine",
    **dict.fromkeys(
        ("discrete/None", "greedy/None", "lasso/None", "learners/None"),
        "ordered represents point search, survival greedy has its own tag",
    ),
    **dict.fromkeys(
        ("oat/shared", "oat/per_arm/parametric_stack"),
        "only simple per-arm adaptation in the curve",
    ),
}
ENGINES = {
    "tmle",
    "drtmle",
    "drtmle/univariate",
    "adaptive_iptw",
    "riesz_tmle",
    "sdr",
    "ipsi",
    "gcomp",
    "ipw",
    "parametric_gformula",
    "snmm",
    "blip_tmle",
    "collaborative_tmle/ordered/None",
    "collaborative_tmle/greedy",
}
ISSUES = {
    ("drtmle", "Z"): "X423 stopping",
    ("direct_ate", "Zdefault"): "X423 empirical dictionary",
    ("dose_response", "Z"): "X421 dose edges",
    (
        "node",
        "shuffle",
    ): "X410 documented rounding limit, docs/technical-reference/longitudinal-tmle.md#a-node-with-no-event",
}


class KnownGap(AssertionError):
    """Only a fully checked numerical discrepancy may reach this exception."""


def case(name, change, *args):
    issue = ISSUES.get((name, change))
    marks = () if not issue else (pytest.mark.xfail(strict=True, raises=KnownGap, reason=issue),)
    return pytest.param(*args, id=f"{name}-{change}", marks=marks)


def test_coverage():
    assert {r.name for r in ROUTES} == EXPECTED_ROUTES
    assert len(ROUTES) == len(EXPECTED_ROUTES)
    assert all(INGESTION[r.container] in EXPECTED_ROUTES for r in ROUTES)
    for r in ROUTES:
        missing = "" if INGESTION[r.container] == r.name else "B"
        if not r.container.startswith("continuous"):
            missing += "T"  # visit indices change the grid
        for reason in r.omissions.split():
            codes, why = OMISSIONS[reason]
            assert why
            missing += codes
        assert r.cells and Counter(r.cells + missing) == Counter("BSWZUYAT"), r
    for mod, expected in zip((point, longitudinal, survival), PUBLIC, strict=True):
        assert {
            k
            for k in mod.__all__
            if inspect.isclass(getattr(mod, k)) and callable(getattr(getattr(mod, k), "fit", None))
        } - {"CoxHazard", "StratifiedNelsonAalen"} == expected
    declared = {t for r in ROUTES for t in r.tags.split()}
    required = universe()
    for prefix in ("method:", "result:"):
        assert {t for t in declared if t.startswith(prefix)} == {
            t for t in required if t.startswith(prefix)
        }
    engines = {t for t in declared if t.startswith("engine:")}
    assert engines <= required
    assert engines == {"engine:" + x for x in ENGINES}
    assert {t for t in required if t.startswith("engine:")} - engines == {
        "engine:collaborative_tmle/" + x for x in HIDDEN
    }


class StandardizedLogistic(LogisticRegression):
    def fit(self, X, y, sample_weight=None):
        self.center_ = np.average(X, axis=0, weights=sample_weight)
        diff = np.asarray(X) - self.center_
        sd = np.sqrt(np.average(diff**2, axis=0, weights=sample_weight))
        self.scale_ = np.where(sd <= 1e-12, 1.0, sd)
        return super().fit(diff / self.scale_, y, sample_weight=sample_weight)

    def decision_function(self, X):
        return super().decision_function((np.asarray(X) - self.center_) / self.scale_)


def frame(name, change):
    if name in ("ordinary", "iptw"):
        return s._linear_frame()
    if name == "ctmle_ordered":
        return s.make_instrument(n=500, seed=44)[0]
    if name in ("drtmle", "curve_projection_drtmle"):
        return s.make_binary_outcome(n=240, seed=11)[0]
    if name == "curve_projection_ctmle_oat":
        return s.make_binary_outcome(n=400, seed=17)[0]
    if name.startswith("curve"):
        return s._modifier_frame()
    if name.startswith("exposure"):
        return s._exposure_ranking_frame()
    if name in ("direct_ate", "analytic_ate"):
        return direct._arm_law(400, 3)[0]
    if name == "analytic_regimen":
        return nested.law.nested_sample(600, 17)
    if name.startswith("survival"):
        return sample_frame(300 if name == "survival_ctmle" else 600, 21, n_times=3)
    if name in ("snmm", "blip_projection"):
        return s.make_longitudinal(n=300, seed=0, censoring=False)[0]
    if name == "continuous_survival":
        return s._continuous_frame()
    if name == "continuous_longitudinal":
        return simulate_ct(300, 3, end=20.0)
    if name == "mediation_interventional":
        return s._mediation_frame()
    if name == "clustered":
        return s.make_clustered(n=400, cluster_size=10, seed=7)[0]
    if name == "multi_arm":
        return s.make_multi_arm(n=600, seed=0)[0]
    if name == "atmle":
        rng = np.random.default_rng(0)
        trial = rng.binomial(1, 0.5, 300)
        w = rng.normal(size=300)
        a = np.where(trial == 1, rng.binomial(1, 0.5, 300), rng.binomial(1, 0.3, 300))
        y = 1.0 + a + w + 0.5 * (1 - trial) * (1 + a) + rng.normal(size=300)
        return pd.DataFrame({"Y": y, "A": a, "W": w, "S": trial})
    if name == "dose_response":
        rng = np.random.default_rng(4 if change == "Z" else 0)
        w = rng.normal(size=500)
        a = rng.normal(2.5 + 0.6 * w, 1.2)
        y = rng.binomial(1, expit(-1 + 0.5 * a - 0.08 * a * a + 0.4 * w))
        return pd.DataFrame({"Y": y, "A": a, "W": w})
    return s.make_longitudinal(n=400, seed=12)[0]


def build(name, ch, d, outer):
    """Fit the sweep design on the supplied rows, without the sweep’s warning filters."""
    weight = {"weights": "wt_"} if ch in ("W", "Z", "Zdefault") else {}
    zero = ch.startswith("Z")

    def lr():
        if name == "dose_response" and zero:
            return LogisticRegression(C=np.inf, tol=1e-10, max_iter=5000)
        if zero or ch == "U" or (name == "dose_response" and ch == "S"):
            return StandardizedLogistic(C=np.inf, tol=1e-11, max_iter=5000)
        return LogisticRegression(max_iter=1000)

    linear = s.linear_in_sample(treatment_learner=lr())
    dr = s.linear_drtmle(n_folds=3, treatment_learner=lr(), reduced_treatment_learner=lr())
    xy = dict(outcome="Y", treatment="A", **weight)
    if name in ("ordinary", "clustered", "multi_arm"):
        if name == "clustered":
            xy["id"] = "cluster"
        return point.TMLE(**linear).fit(d, **xy).single()
    if name == "iptw":
        options = {"tol": 1e-12, "max_iter": 1000} if ch in ("Y", "scale") else {}
        if ch == "Y":
            options["form"] = "one_step"
        return (
            point.AdaptiveIPTW(**linear, missingness_learner=lr(), **options).fit(d, **xy).single()
        )
    if name == "ctmle_ordered":
        selection = (
            {"selection_folds": 2, "selection_split": np.arange(len(d)) % 2}
            if zero
            else {"selection_folds": s.SELECTOR_CONFIGS["ordered"]["selection_folds"]}
        )
        return (
            point.CTMLE(
                strategy="ordered",
                ordering=s.INSTRUMENT_ORDERING,
                estimands=("ate",),
                **linear,
                **selection,
            )
            .fit(d, **xy)
            .single()
        )
    if name == "drtmle":
        if zero:
            dr.update(cross_fit=False)
        return point.DRTMLE(**dr, estimands=("ate",)).fit(d, **xy).single()
    if name.startswith("exposure"):
        if name.endswith("_drtmle"):
            est = point.DRTMLE(**dr)
        elif name.endswith("_ctmle"):
            est = point.CTMLE(strategy="derivative", lambdas=(0.01, 0.03), **linear)
        else:
            est = point.TMLE(**linear)
        return c.rank_exposures(
            d, outcome="Y", candidates=("X1", "X2"), covariates=("W",), estimator=est, **weight
        )
    if name == "curve_projection_drtmle":
        return (
            point.DRTMLE(**dr, effect_modification=s._projection())
            .fit(d, **xy)
            .single()
            .effect_curve()
        )
    if name == "curve_projection_ctmle_oat":
        return (
            point.CTMLE(
                strategy="oat",
                oat_design="per_arm",
                **(linear | {"outcome_learner": lr()}),
                effect_modification=s._projection(),
            )
            .fit(d, **xy)
            .single()
            .effect_curve()
        )
    if name in ("analytic_ate", "direct_ate", "curve_projection", "curve_ep"):
        study = c.CausalStudy(d, design=c.PointTreatment(**xy, adjustment=("W1", "W2")))
        models = {"outcome_learner": lr(), "treatment_learner": lr(), "random_state": 0}
        if name == "curve_projection":
            contrast = c.ConditionalContrast(
                Modifiers(["W1", "W2"]), scale="difference", model=Linear(["W1", "W2"])
            )
            return (
                study.identify(contrast)
                .estimate(**models, n_folds=5, simultaneous=False)
                .effect_curve()
            )
        if name == "curve_ep":
            method = EPMethod(sieve=Sieve(Cosine(["W1"], size=3), size=2)).with_overrides(**models)
            return study.identify(
                c.ConditionalContrast(Modifiers(["W1"], domains={"W1": (-1, 1)}))
            ).estimate(method)
        if name == "analytic_ate":
            models.update(representer=AnalyticRepresenter())
        else:
            del models["treatment_learner"]
            if zero or ch == "S":
                # Match the effective penalty across 320 and 368 training rows.
                level = 0.75 * np.sqrt(368 / 320) if len(d) == 460 else 0.75
                dictionary = Additive(*direct.COSINES.values()) if ch == "Z" else None
                models.update(representer=DirectRiesz(penalty=level, dictionary=dictionary))
        return study.identify(c.ATE()).estimate(method="riesz_tmle", n_folds=5, **models)
    if name == "dose_response":
        opts = {"cross_fit": False, "density_bins": 20} if zero else {"n_folds": 2}
        return point.DoseResponseTMLE(
            DoseResponse.spanning((1.0, 4.0), 3, fractions=(0.25,)),
            outcome_learner=lr(),
            treatment_learner=lr(),
            random_state=0,
            **opts,
        ).fit(d, covariates=["W"], **xy)
    if name == "atmle":
        method = c.AdaptiveTMLEMethod(
            form="pooled",
            models=c.ModelSpec(
                outcome_learner=LinearRegression(),
                treatment_learner=lr() if ch == "U" else LogisticRegression(),
            ),
            cross_fitting=c.CrossFitting(enabled=False, learner_folds=3),
        ).with_overrides(random_state=7)
        design = c.TrialWithExternalData(**xy, adjustment=("W",), source="S")
        return (
            c.CausalStudy(d, design=design)
            .identify(c.TrialATE(population="trial"))
            .estimate(method=method)
        )
    if name == "mediation_interventional":
        design = c.MediatedTreatment(
            **xy, mediators=("M1", "M2"), adjustment=("W",), intermediate_confounder="Z"
        )
        return (
            c.CausalStudy(d, design=design)
            .identify(c.InterventionalMediation())
            .estimate(
                outcome_learner=lr(),
                treatment_learner=lr(),
                intermediate_learner=lr(),
                pseudo_learner=LinearRegression(),
                n_folds=10,
                random_state=0,
            )
        )
    if name.startswith("continuous"):
        u = 8.0 if ch == "T8" else 1.0
        cox = [survival.CoxHazard("main")]
        settings = {
            "hazard_library": cox,
            "censoring_library": cox,
            "random_state": 0,
            "cross_fit": False,
        }
        if name == "continuous_longitudinal":
            return survival.ContinuousLongitudinalTMLE(
                [8 * u, 16 * u],
                regimens={"always": 1, "never": 0},
                reference="never",
                visit_library=cox,
                **settings,
            ).fit(d, **CT_COLUMNS)
        if ch == "S":
            settings.update(
                cross_fit=True,
                n_folds=5,
                treatment_learner=LogisticRegression(C=np.inf, tol=1e-11, max_iter=5000),
            )
        est = survival.ContinuousSurvivalTMLE(
            [0.5 * u, u],
            restricted_horizons=(u,),
            variance="switched",
            n_bootstrap=0,
            simultaneous=False,
            **settings,
        )
        result = est.fit(d, time="time", event="event", treatment="A", baseline=["W"])
        if ch == "S":
            outer.append(result.estimator._fold_plan.outer.copy())
        return result
    if name.startswith("survival"):
        study = c.CausalStudy(
            d,
            design=c.TimeToEvent(
                time="time", event="event", treatment="A", baseline=["W1", "W2"], **weight
            ),
        )
        effect = study.identify(c.RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0"))
        method = CollaborativeTMLEMethod(selection_folds=2)
        extra = {}
        if name == "survival_drtmle":
            method = DRTMLEMethod()
            extra = {"treatment_learner": lr(), "censoring_learner": lr()}
        return effect.estimate(
            method=method, cross_fit=False, random_state=0, outcome_learner=lr(), **extra
        )
    regimes = {"always": 1, "never": 0}
    columns = dict(
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W1", "W2"],
        time_varying=[[], ["L2"]],
        **weight,
    )
    if name in ("snmm", "blip_projection"):
        glms = {
            "outcome_learner": GLM(family="binomial"),
            "treatment_learner": GLM(family="binomial"),
            "random_state": 0,
        }
        if name == "snmm":
            return longitudinal.StructuralNestedMean(regimes, n_folds=5, **glms).fit(d, **columns)
        return longitudinal.BlipProjection(
            features={2: ["L2"]}, n_folds=1 if zero else 2, **glms
        ).fit(d, **columns)
    learners = {
        "outcome_learner": lr(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": lr(),
        "censoring_learner": lr(),
        "simultaneous": False,
    }
    if name == "analytic_regimen":
        design = c.LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2", "A3"],
            baseline=["W"],
            time_varying=[[], ["L2"], ["L3"]],
            censoring=["O1", "O2", "O3"],
            **weight,
        )
        return (
            c.CausalStudy(d, design=design)
            .identify(c.RegimeMean({"d": nested.DYNAMIC}))
            .estimate(
                method="riesz_tmle",
                n_folds=2,
                random_state=3,
                representer=AnalyticRepresenter(),
                **learners,
            )
        )
    if name == "sdr":
        return longitudinal.SDR(
            regimes,
            reference="never",
            n_folds=1 if zero else 5,
            learner_folds=2,
            random_state=5,
            **learners,
        ).fit(d, **s.LONGITUDINAL_COLUMNS, **weight)
    study = c.CausalStudy(d, design=c.LongitudinalTreatment(**columns, censoring=["C1", "C2"]))
    if name in ("ltmle", "ipsi"):
        learners.update(
            outcome_learner=LinearRegression(), learner_folds=2, random_state=5, cross_fit=False
        )
        if name == "ipsi":
            return study.identify(
                c.IncrementalEffect([s.Incremental(1.0), s.Incremental(2.0)])
            ).estimate(method="ipsi", **learners)
        return study.identify(c.RegimeMean(regimes)).estimate(n_folds=3, **learners)
    assert name in ("gcomp", "ipw", "gformula")
    method = (
        c.ParametricGFormulaMethod(covariate_types={"L2": "normal"}) if name == "gformula" else name
    )
    return study.identify(c.RegimeMean(regimes)).estimate(
        method=method, random_state=5, simultaneous=False
    )


def observe(call, size, allowed=0):
    """Copy distinct full-size assignments after construction, including validation sentinels."""
    assignments = []
    original = Folds.__post_init__

    def record(f):
        original(f)
        a = np.asarray(f.assignment)
        if (
            len(a) == size
            and np.unique(a).size > 1
            and not any(np.array_equal(a, b) for b in assignments)
        ):
            assignments.append(a.copy())

    with (
        patch.object(Folds, "__post_init__", record),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        result = call()
    emitted = Counter(w.category for w in caught if w.category.__module__.startswith("cleverly"))
    assert not any(issubclass(w.category, LearnerConvergenceWarning) for w in caught)
    assert emitted[ConvergenceWarning] <= allowed
    return result, emitted, assignments


def fit(name, ch, d):
    outer = []
    size = d.id.nunique() if name == "continuous_longitudinal" else len(d)
    # BASE already warns once on the a0 drift at horizon 3 under U.
    # A second warning or a difference between the two sides must fail.
    result, emitted, assignments = observe(
        lambda: build(name, ch, d, outer), size, int((name, ch) == ("survival_drtmle", "U"))
    )
    plans = []
    for obj in (result, getattr(result, "fit", None)):
        plan = getattr(obj, "split_plan", None)
        if plan is not None:
            plans.extend(np.array(f.assignment) for f in plan.to_folds())
    return result, emitted, assignments + outer + plans


def groups(n, vectors):
    indices = defaultdict(list)
    for i in range(n):
        indices[tuple(a[i] for a in vectors)].append(i)
    return indices


def permutation(name, d, vectors):
    if name == "clustered":
        return d.sample(frac=1, random_state=23).index.to_numpy()
    if name == "continuous_longitudinal":
        columns = [d.id.to_numpy()]
    else:
        columns = list(vectors)
        for k in d:
            if set(d[k].dropna()) <= {0, 1} or (name == "continuous_survival" and k == "event"):
                columns.append(pd.factorize(d[k])[0])
    order = np.arange(len(d))
    for ix in groups(len(d), columns).values():
        order[ix] = ix[::-1]
    assert np.any(order != np.arange(len(d)))
    return order


def match(k, n, before, after):
    """Fill matching fold slots with survivors first, then zero-mass rows in tuple order."""
    source = groups(k, before)
    target = groups(n, after)
    assert source.keys() <= target.keys()
    order = np.empty(n, dtype=int)
    extra = k
    for key, slots in sorted(target.items()):
        rows = source[key]
        stop = extra + len(slots) - len(rows)
        assert stop >= extra, key
        order[slots] = rows + list(range(extra, stop))
        extra = stop
    assert extra == n
    return order


def prepare(name, ch):
    d = frame(name, ch).reset_index(drop=True)
    if ch in ("W", "Z", "Zdefault"):
        d["wt_"] = 1.05 + 0.3 * (np.arange(len(d)) % 3)
    return d


def pair(name, ch, factor=4):
    """Track subjects outside the fitted frame and verify every realized split after inversion."""
    base = prepare(name, ch)
    a, wa, va = fit(name, ch, base)
    d = prepare(name, ch)
    k = len(d)
    order = np.arange(k)
    if ch == "B":
        col = next(
            x
            for x in ("A", "A1", "Y", "X1", "W", "event")
            if x in d and set(d[x].dropna()) == {0, 1}
        )
        old = d[col].copy()
        d[col] = old.astype("boolean" if old.isna().any() else bool)
        assert old.dtype != d[col].dtype
        pd.testing.assert_series_equal(old.isna(), d[col].isna())
        np.testing.assert_array_equal(old.dropna(), d[col].dropna())
    elif ch == "A":
        d["A"] = d.A.map(
            dict(zip(sorted(d.A.unique()), "abc" if name == "multi_arm" else "ab", strict=True))
        )
    elif ch == "S":
        order = permutation(name, d, va)
    elif ch == "C":
        order = d.sort_values("cluster", ascending=False, kind="stable").index.to_numpy()
    elif ch == "W":
        d.wt_ *= 7
    elif ch.startswith("Z"):
        pool = d
        if name == "dose_response":
            pool = d[(d.A.quantile(0.1) < d.A) & (d.A.quantile(0.9) > d.A)]
        extra = pool.sample(60, random_state=1).assign(wt_=0.0)
        if name == "dose_response":
            extra.A += 1e-7
        d = pd.concat([d, extra], ignore_index=True)
        order = match(k, len(d), va, fit(name, ch, d)[2]) if va else np.arange(len(d))
    elif ch == "U":
        cols = d.columns.intersection(["W", "W1", "W2", "W3", "L2"])
        assert len(cols)
        d[cols] = 3 + 8 * d[cols]
    elif ch == "T":
        for col in ("time", "start", "stop"):
            if col in d:
                d[col] *= 8
    else:
        assert ch in ("Y", "scale")
        d.Y = (7 if ch == "Y" else 0) + factor * d.Y
    np.testing.assert_array_equal(np.sort(order), np.arange(len(d)))
    if ch in ("S", "C"):
        assert (order != np.arange(k)).any()
    changed = d.iloc[order].reset_index(drop=True)
    b, wb, vb = fit(name, "T8" if ch == "T" else ch, changed)
    inverse = np.argsort(order)[:k]
    if name == "continuous_longitudinal":
        inverse = pd.Index(changed.id.unique()).get_indexer(base.id.unique())
        assert (inverse >= 0).all()
    for x, y in zip(va, vb, strict=True):
        np.testing.assert_array_equal(x, y[inverse])
    assert wa == wb
    return a, b, inverse


def metadata(obj):
    return (
        getattr(obj, "status", None),
        getattr(obj, "inference_status", None),
        getattr(obj, "supplies_inference", None),
        getattr(obj, "inference", None),
        getattr(obj, "interval_scale", None),
        getattr(getattr(obj, "support", None), "label", None),
    )


def stored(obj):
    return Counter((w.category, w.count) for w in getattr(obj, "fit_warnings", ()))


def compare_result(a, b, *, skip_status=False):
    # Only the aggregate blip status follows the shifted A2 intercept.
    start = 2 if skip_status else 0
    assert metadata(a)[start:] == metadata(b)[start:]
    assert stored(a) == stored(b)


def values(e):
    if e.supplies_inference:
        return np.array([e.psi, e.std_error, *e.ci]), ()
    reasons = []
    for attr in ("std_error", "ci"):
        with pytest.raises(CapabilityError) as exc:
            getattr(e, attr)
        reasons.append(exc.value.refusal.reason)
    return np.array([e.psi]), tuple(reasons)


def mover(e, multiplier):
    one, zero = e.components

    def limits(arm):
        return _range_logit_limits(
            arm.psi, e._arm_std_error(arm) * multiplier, e.alpha, df=e._mover_arm_df(arm)
        )

    rho = implied_correlation(e._default_variance(), e._arm_variance(one), e._arm_variance(zero))
    return mover_ci(one.psi, limits(one), zero.psi, limits(zero), correlation=rho)


def padded(name, key, e, raw, k):
    """Predict uncertainty at the padded size from the original influence curve and arms."""
    n = k + 60
    psi, se, lo, hi = raw
    factor = np.sqrt(n * (k - 1) / (k * (n - 1)))
    # These curves may have nonzero means. Center after padding.
    if name in ("snmm", "blip_projection", "curve_projection", "dose_response"):
        curve = np.r_[e.influence_curve * (n / k), np.zeros(60)]
        assert curve.shape == (n,)
        if name == "dose_response":
            prediction = make_estimate(
                key,
                psi,
                curve,
                n=n,
                scale="level",
                alpha=e.alpha,
                inference=e.inference,
                support=e.support,
                rule_widened=False,
                skew_interval=True,
            )
            return values(prediction)[0]
        predicted = curve.std(ddof=1) / np.sqrt(n)
        if se == 0:
            assert predicted == 0
        else:
            factor = predicted / se
    limits = np.array([lo, hi])
    if e.interval_scale in ("identity", "skew_t"):
        limits = psi + factor * (limits - psi)
    elif e.interval_scale == "range_logit":
        limits = expit(logit(psi) + factor * (logit(limits) - logit(psi)))
    else:
        assert e.interval_scale == "mover"
        np.testing.assert_allclose(mover(e, 1.0), limits, atol=1e-12, rtol=0)
        limits = mover(e, factor)
    return np.array([psi, se * factor, *limits])


@dataclass
class Comparison:
    key: str
    expected: np.ndarray
    actual: np.ndarray
    allowance: np.ndarray

    @property
    def delta(self):
        return self.actual - self.expected

    def failures(self):
        return [
            (
                self.key,
                ("psi", "se", "lower", "upper")[i],
                self.expected[i],
                self.actual[i],
                self.delta[i],
                self.allowance[i],
            )
            for i in np.flatnonzero(abs(self.delta) > self.allowance)
        ]


def comparison(key, x, y, e):
    assert x.shape == y.shape
    assert np.isfinite(x).all() and np.isfinite(y).all(), (key, x, y)
    se = e.std_error if e.supplies_inference else 0
    allowance = np.full_like(x, 1e-6 * se, dtype=float) if se > 0 else 1e-8 * np.maximum(1, abs(x))
    return Comparison(key, x, y, allowance)


def mapped_key(name, ch, key):
    if ch == "T":
        return re.sub(r"@ t=([0-9.]+)", lambda m: f"@ t={float(m[1]) / 8:g}", key)
    if ch == "B":
        return re.sub(r"\b(True|False)\b", lambda m: str(int(m[1] == "True")), key)
    if ch == "A":
        tokens = (
            {"a": "high", "b": "low", "c": "medium"}
            if name == "multi_arm"
            else {"a": "0", "b": "1"}
        )
        return re.sub(r"\b[abc]\b", lambda m: tokens[m[0]], key)
    return key


def estimates(obj):
    if hasattr(obj, "entries"):
        result = {(x.candidate, x.parameter): x.estimate for x in obj.entries}
        assert len(result) == len(obj.entries)
        return result
    return obj.estimates


def compare(name, ch, a, b, inverse, factor=4):
    compare_result(a, b, skip_status=(name, ch) == ("blip_projection", "U"))
    if hasattr(a, "in_sample"):
        x, y = np.asarray(a.in_sample), np.asarray(b.in_sample)
        assert y.shape == (len(x) + (60 if ch == "Z" else 0), *x.shape[1:])
        assert np.isfinite(x).all() and np.isfinite(y).all()
        tolerance = 1e-8 * np.maximum(1, abs(x))
        delta = abs(y[inverse] - x)
        if (delta > tolerance).any():
            i = np.unravel_index(delta.argmax(), delta.shape)
            pytest.fail(
                str((name, ch, i, "in_sample", x[i], y[inverse][i], delta[i], tolerance[i]))
            )
        if name == "curve_ep":
            assert not hasattr(a.fit, "estimates") and not hasattr(b.fit, "estimates")
            return []
        a, b = a.fit, b.fit
        compare_result(a, b)
    left = estimates(a)
    raw = estimates(b)
    right = {mapped_key(name, ch, key): v for key, v in raw.items()}
    assert len(raw) == len(right) and left and left.keys() == right.keys()
    checks = []
    for key, e in left.items():
        f = right[key]
        shifted = ch == "U" and (name.startswith("curve_projection") or name == "blip_projection")
        if shifted and ("intercept" in key and "A1:" not in key):
            slopes = [v.psi for j, v in right.items() if "intercept" not in j]
            assert slopes
            checks.append(
                comparison(key, np.array([e.psi]), np.array([f.psi + 3 * sum(slopes)]), e)
            )
            continue
        compare_result(e, f)
        x, reason = values(e)
        y, other = values(f)
        assert reason == other
        if ch.startswith("Z") and e.supplies_inference:
            x = padded(name, key, e, x, len(inverse))
        if ch in ("Y", "scale"):
            if key.startswith("ey") and ch == "Y":
                y[0] -= 7
                y[2:] -= 7
            y /= factor
        if ch == "T" and key.startswith(("rmst", "rmtl")):
            y /= 8
        if shifted and "A1:" not in key:
            y *= 8
        checks.append(comparison(key, x, y, e))
    return checks


def finish(name, ch, checks):
    """Accept equality first. Only a known numerical signature may raise KnownGap."""
    bad = [failure for check in checks for failure in check.failures()]
    if not bad:
        return
    issue = ISSUES.get((name, ch))
    assert issue, (name, ch, bad)
    if name == "dose_response":
        signs = {
            "dose_response[h=0.75,a=1]": -1,
            "dose_response[h=0.75,a=2.5]": -1,
            "dose_response[h=0.75,a=4]": 1,
        }
        assert {x.key for x in checks} == signs.keys()
        for x in checks:
            se = x.allowance[0] * 1e6
            assert 10 * x.allowance[0] < signs[x.key] * x.delta[0] < 0.07 * se, bad
            assert abs(x.delta[1]) < 0.012 * x.expected[1], bad
            assert max(abs(x.delta[2:])) < 0.2 * se, bad
    elif name == "node":
        for x in checks:
            if x.failures():
                assert abs(x.delta[0]) <= x.allowance[0]
                assert x.delta[1] < 0 and x.delta[2] > 0 and x.delta[3] < 0, bad
                assert abs(x.actual[1] - 0.03142739) <= 1e-6
    else:
        (x,) = checks
        assert x.key == "ate"
        se = x.allowance[0] * 1e6
        if name == "drtmle":
            assert 10 * x.allowance[0] < x.delta[0] < 11e-6, bad
            assert max(abs(x.delta[1:])) < 0.001 * se, bad
        else:
            assert name == "direct_ate"
            assert 10 * x.allowance[0] < -x.delta[0] < 0.021 * se, bad
            assert max(abs(x.delta[1:])) < 0.03 * se, bad
    raise KnownGap(issue, bad)


@pytest.mark.parametrize(
    "name,ch",
    [case(r.name, ch, r.name, ch) for r in ROUTES for ch in r.cells]
    + [pytest.param("iptw", "Y", id="iptw-one_step-Y")]
    + [
        case(n, ch, n, ch)
        for n, ch in [
            ("direct_ate", "Zdefault"),
            ("iptw", "scale"),
            ("clustered", "S"),
            ("clustered", "C"),
            ("multi_arm", "A"),
        ]
    ],
)
def test_invariance(name, ch):
    a, b, inverse = pair(name, ch)
    check_pair(name, ch, a, b, inverse)


@pytest.mark.parametrize("name", ["ordinary", "ctmle_ordered", "iptw", "atmle"])
def test_small_units(name):
    a, b, inverse = pair(name, "scale", factor=1e-4)
    check_pair(name, "scale", a, b, inverse, factor=1e-4)


def check_pair(name, ch, a, b, inverse, factor=4):
    if name not in ("multi_arm", "clustered"):
        tags = next(r.tags for r in ROUTES if r.name == name)
        for obj in (a, b):
            assert {
                t for t in covered(obj) if t.startswith(("method:", "result:", "engine:"))
            } == set(tags.split())
    finish(name, ch, compare(name, ch, a, b, inverse, factor))


def selected(call, key, scale=1.0):
    (a, wa, _), (b, wb, _) = [observe(lambda flag=flag: call(flag), 0) for flag in (False, True)]
    assert wa == wb
    compare_result(a, b)
    e, f = a[key], b[key]
    compare_result(e, f)
    x, rx = values(e)
    y, ry = values(f)
    assert rx == ry
    if scale < 0:
        assert len(y) == 4
        y = np.array([-y[0], y[1], -y[3], -y[2]])
    else:
        y *= scale
    return comparison(key, x, y, e), e, f


def test_point_swap():
    def call(swap):
        d = s._linear_frame()
        if swap:
            d.A = 1 - d.A
        opts = s.linear_in_sample(
            estimands=("ate",),
            treatment_learner=make_pipeline(
                StandardScaler(), LogisticRegression(tol=1e-11, max_iter=500)
            ),
        )
        return (
            point.TMLE(**opts).fit(d, outcome="Y", treatment="A", covariates=["W1", "W2"]).single()
        )

    finish("point", "swap", [selected(call, "ate", -1)[0]])


def test_matched_fold():
    def call(reverse):
        d = s.make_binary_outcome(n=400, seed=17)[0]
        folds = random_partition(len(d), 5, seed=23)
        order = np.arange(len(d))
        if reverse:
            for group in range(5):
                ix = np.flatnonzero(np.asarray(folds.assignment) == group)
                order[ix] = ix[::-1]
            assert (order != np.arange(len(d))).any()
        opts = s.linear_in_sample(
            cross_fit=True,
            n_folds=5,
            split_plan=c.SplitPlan.from_folds([folds]),
            estimands=("ate",),
            outcome_learner=LogisticRegression(),
        )
        result = (
            point.TMLE(**opts)
            .fit(d.iloc[order].reset_index(drop=True), outcome="Y", treatment="A")
            .single()
        )
        actual = result.split_plan.to_folds()[0]
        np.testing.assert_array_equal(
            np.asarray(actual.assignment)[np.argsort(order)], folds.assignment
        )
        return result

    finish("point", "fold", [selected(call, "ate")[0]])


def test_X356_basis():
    def call(change):
        return basis.fit(basis.score_sample(5), origin=98.2 * change, unit=0.9 if change else 1)

    finish("X356", "basis", [selected(call, "cate_projection[v]", 0.9)[0]])


def test_X388_term():
    finish(
        "X388",
        "term",
        [selected(lambda change: units._point(0, 1e-6 if change else 1), "msm[V]", 1e-6)[0]],
    )


@pytest.mark.parametrize("origin", [49999, 50001])
def test_X388_rank(origin):
    z = np.tile([-1.0, 1.0], 600)
    for scale in (1, 8):
        x = np.column_stack((np.ones_like(z), scale * (origin + z)))
        if origin == 49999:
            msm.check_projection_rank(x.T @ x, ("1", "V"))
        else:
            with pytest.raises(DataError):
                msm.check_projection_rank(x.T @ x, ("1", "V"))


@pytest.fixture(scope="module")
def held():
    with pytest.MonkeyPatch.context() as mp:
        call, q, _ = scores.held(scores.frame(scores.pattern(600, 0.0, 1.0)), "difference", mp)
        yield call, q


@pytest.mark.parametrize("steps", [16, 17, "floor"])
def test_X381_score(held, steps):
    call, q = held
    if steps == "floor":
        assert np.isfinite(values(call(q * 2.00001e-30)["calibration[S]"])[0]).all()
        with pytest.raises(DataError):
            call(q * 1.99999e-30)
        return
    z = 1 + steps * np.spacing(1.0) * q
    if steps == 16:
        for scale in (1, 8):
            with pytest.raises(DataError):
                call(z * scale)
    else:
        finish(
            "X381",
            "score",
            [selected(lambda change: call(z * (8 if change else 1)), "calibration[S]", 8)[0]],
        )


def node(groups, h, extra=0, order=None, model="iterated_mean"):
    rows = [
        (
            g % 2,
            a,
            j % 2 if j else np.nan,
            float(j == 0),
            float(j == 0 or (a == 0 and j == 1)),
            (h if j in (2, 4) else 1.0),
        )
        for g in range(groups)
        for a in (0, 1)
        for j in range(6)
    ]
    rows += [(i % 2, 1, 1, 0.0, 1.0, 0.0) for i in range(extra)]
    d = pd.DataFrame(rows, columns=["W", "A", "B", "Y1", "Y2", "wt"])
    if order:
        d = d.sample(frac=1, random_state=order).reset_index(drop=True)
    kw = {"pseudo_learner": CellMeans()} if model == "iterated_mean" else {}
    return longitudinal.LTMLE(
        {"a": 1, "b": 0},
        reference="b",
        horizons=[2],
        n_folds=1,
        random_state=31,
        simultaneous=False,
        survival_model=model,
        outcome_learner=CellMeans(),
        treatment_learner=CellMeans(),
        **kw,
    ).fit(d, outcome=["Y1", "Y2"], treatment=["A", "B"], baseline=["W"], weights="wt")


RISK = "risk_regimen[a @ t=2]"
MODELS = ("iterated_mean", "hazard")


@pytest.mark.parametrize("model", MODELS)
def test_X382_deletion(model):
    check, e, f = selected(
        lambda delete: node(39, 1.000000001, 0 if delete else 117, model=model), RISK
    )
    for estimate in (e, f):
        record = estimate.node
        assert (
            abs(estimate.std_error**2 - record.node_variance - record.influence_variance) <= 1e-12
        )
        boundary = next(n for n in record.loadings.nodes if n.level == RISK)
        assert abs(boundary.reach - (1 / 3 if model == "iterated_mean" else 5 / 18)) <= 1e-8
    psi, se, lo, hi = check.expected

    def ci(error):
        return expit(logit(psi) + np.array([-1, 1]) * ndtri(0.975) * error / (psi * (1 - psi)))

    np.testing.assert_allclose([lo, hi], ci(se), rtol=0, atol=1e-11)
    corrected = np.sqrt(
        e.node.node_variance + e.node.influence_variance * (584 / 585) * (468 / 467)
    )
    check.expected[1:] = [corrected, *ci(corrected)]
    finish("X382", model, [check])


@pytest.mark.parametrize("issue", [case("node", "shuffle", "X410")])
def test_node_shuffle(issue):
    # A documented limit of rounding near-tied weights, in either recursion.
    checks = []
    for model in MODELS:
        for order in range(1, 5):
            check, e, f = selected(
                lambda change, m=model, o=order: node(
                    32, 1.000000000468753, order=o if change else None, model=m
                ),
                RISK,
            )
            assert abs(e.psi - 1 / 6) < 1e-9 and abs(f.psi - 1 / 6) < 1e-9
            check.key = f"{issue} {model} {order} {RISK}"
            checks.append(check)
    finish("node", "shuffle", checks)
