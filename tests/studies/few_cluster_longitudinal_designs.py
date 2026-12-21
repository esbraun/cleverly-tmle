r"""X54 (l) S-l2, ``few-cluster-longitudinal-designs``: fits, cells and rows (step 6).

Plan 5.2 (plans repo ``rows/X54/plan.md``). This module holds the regimens of a design as
``LTMLE`` plans, the subject of each fit configuration, the declared estimate cells with their
exact truths and kinds, and the arm rows of one draw. The shard runner, the sequential driver
(5.8) and the ``StudyRecord`` are in :mod:`tests.studies.few_cluster_longitudinal_runs`.

**Continuous designs.** A shift is fitted on the classifier ratio route, whose classifier is
the ratio estimator itself, so the continuous designs run the estimated configuration only, as
S-l1's shift option does (``few_cluster_point_estimands.options_of``); their ``policy_*`` keys
gate on it alone.

**One fit per draw.** Every declared regimen of a design is fitted in one ``LTMLE`` with
``reference="never"`` (the continuous designs: ``"natural"``); the contrasts against
``always`` are composed from that fit's levels (test 14).

**Families.** In-sample (``n_folds=1``) and cross-fitted (:math:`V = \min(5, J)` whole-cluster
folds), the study quasibinomial GLM for every node regression with
``numerical_separation=True``, as S-b. **Mechanisms.** ``"known"``:
:class:`~tests.studies.clustered_panel_laws.PanelKnownMechanism`; ``"estimated"``: the package
``GLM`` for treatment and censoring.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
import re
import warnings
from collections.abc import Callable
from typing import Any, Final

import numpy as np
from sklearn.linear_model import LogisticRegression

from cleverly._inference_status import cluster_interval_floor, estimand_interval_floor
from cleverly.exceptions import LongitudinalError
from cleverly.inference.influence import restamp_cluster_reference
from cleverly.interventions import Shift, Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.longitudinal import estimator as _estimator
from cleverly.longitudinal._estimand_kinds import contrast_kind, level_kind, panel_design
from cleverly.targets.base import parameter_name
from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor

FAMILIES: Final[tuple[str, ...]] = ("ltmle_in_sample", "ltmle_cross_fitted")
MECHANISMS: Final[tuple[str, ...]] = ("known", "estimated")
#: Every fit configuration: ``<family>_<mechanism>``.
FITS: Final[dict[str, tuple[str, str]]] = {
    f"{family}_{mechanism}": (family, mechanism) for family in FAMILIES for mechanism in MECHANISMS
}
LADDERS: Final[dict[str, tuple[int, ...]]] = {
    "ltmle_in_sample": (*range(6, 21), 30, 39),
    "ltmle_cross_fitted": (*range(4, 21), 30, 39),
}
SIZE_LAWS: Final[tuple[str, ...]] = ("equal40", "unequal40")
G_BOUNDS: Final[tuple[float, float]] = (1e-8, 1.0)
RANDOM_STATE: Final[int] = 0
#: The baseline covariates, for (B)'s :math:`p = \max(2, d)`.
BASELINE_COVARIATES: Final[int] = 2
#: The reference of a continuous design's fit.
NATURAL: Final[str] = "natural"
#: The static plan every composed contrast is taken against (test 14).
ALWAYS: Final[str] = "always"
ZERO_SE: Final[str] = "zero standard error"


def family_of(fit: str) -> str:
    """The family of a fit configuration."""
    return FITS[fit][0]


def mechanism_of(fit: str) -> str:
    """The mechanism of a fit configuration."""
    return FITS[fit][1]


def fits_of(design: law.PanelDesign, clusters: int) -> tuple[str, ...]:
    """The configurations that fit ``design`` at ``clusters``: both mechanisms on a categorical
    design, the estimated one on a continuous design, each family on its ladder."""
    return tuple(
        fit
        for fit, (family, mechanism) in FITS.items()
        if clusters in LADDERS[family] and (mechanism == "estimated" or not design.continuous)
    )


class SeparationTolerantLogit:
    """The estimated censoring model: the main-effects logit over the history, fitted by the
    study's unpenalized quasibinomial IRLS with ``numerical_separation=True``.

    The law's censoring model, ``expit(-2.5 + 0.3 W1 + 0.3 L_k)``, is a main-effects logit, so
    the model is correctly specified. On a censored curve design the at-risk set of a late node
    is small, a history cell often holds no censoring event, and the package ``GLM`` refuses
    there (its MLE is not finite): at 10 clusters it lost 20% to 90% of the estimated fits of
    the censored curve designs (``diag/l-step6``). That is a learner refusing, not an interval
    failing, and the library leaves the learner to the user. This learner keeps the last
    iterate, which approaches the MLE's limit (an uncensored probability near 1 on the cell
    with no event, weight near 1), as S-b's node regressions do. A fit that still fails raises
    the recordable ``QuasiBinomialConvergenceError``, a lost fit.
    """

    cleverly_learner_family = "parametric"

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """No parameters (scikit-learn protocol)."""
        del deep
        return {}

    def set_params(self, **params: Any) -> SeparationTolerantLogit:
        """No parameters (scikit-learn protocol)."""
        if params:
            raise ValueError(f"unknown parameters {sorted(params)}")
        return self

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> SeparationTolerantLogit:
        """Fit the logit of class 1 (``C = 1``, uncensored)."""
        target = np.asarray(y, dtype=float).reshape(-1)
        self.classes_ = np.unique(target)
        if set(self.classes_.tolist()) - {0.0, 1.0}:
            raise ValueError(f"a binary target is required, not classes {self.classes_}")
        self.model_ = floor.ParametricQuasiBinomialGLM(numerical_separation=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(X, target, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """One column per class in :attr:`classes_`."""
        one = np.clip(np.asarray(self.model_.predict(X), dtype=float).reshape(-1), 0.0, 1.0)
        both = np.column_stack([1.0 - one, one])
        return both[:, self.classes_.astype(int)]


def shift_classifier() -> LogisticRegression:
    """The classifier of the shift fits' ratio route, S-l1's (``few_cluster_point_estimands``):
    a near-unpenalized logistic regression, an estimator-isolating arm."""
    return LogisticRegression(C=1e6, max_iter=5000)


def _rule(regimen: law.Regimen, design: law.PanelDesign, node: int) -> Any:
    def level(history: Any) -> np.ndarray:
        l_k = history[f"L{node}"].to_numpy() if node >= 2 else 0.0
        return law.rule_level(
            regimen, design, node, history["W1"].to_numpy(), history["W2"].to_numpy(), l_k
        )

    return level


def _stochastic(design: law.PanelDesign, node: int) -> Stochastic:
    def density(history: Any) -> np.ndarray:
        l_k = history[f"L{node}"].to_numpy() if node >= 2 else np.zeros(len(history))
        q = law.stochastic_top(l_k)
        out = np.zeros((len(history), int(design.levels)))
        out[:, design.top] = q
        out[:, 0] = 1.0 - q
        return out

    return Stochastic(density, "q", density_kind="known")


def plan(design: law.PanelDesign, regimen: law.Regimen) -> Any:
    """``regimen`` as an ``LTMLE`` plan on ``design``."""
    if regimen.kind == "shift":
        return DynamicRegimen(regimen.name, (Shift(regimen.shift, cap=None),) * design.nodes)
    if regimen.kind == "static":
        levels = set(regimen.level)
        if len(levels) == 1:
            return regimen.level[0]
        return DynamicRegimen(regimen.name, tuple(regimen.level), rule_kind="known")
    if regimen.kind in ("rule", "adverse"):
        nodes = tuple(_rule(regimen, design, node) for node in range(1, design.nodes + 1))
        return DynamicRegimen(regimen.name, nodes, rule_kind="known")
    if regimen.kind == "stochastic":
        nodes = tuple(_stochastic(design, node) for node in range(1, design.nodes + 1))
        return DynamicRegimen(regimen.name, nodes)
    raise ValueError(f"unknown regimen kind {regimen.kind!r}")


def subject(design: law.PanelDesign, clusters: int, family: str, mechanism: str) -> LTMLE:
    """The ``LTMLE`` of one fit configuration."""
    plans = {regimen.name: plan(design, regimen) for regimen in law.regimens(design)}
    extra: dict[str, Any] = {}
    if design.continuous:
        if mechanism != "estimated":
            raise ValueError("a continuous design runs the estimated configuration only")
        treatment: Any = shift_classifier()
        censoring: Any = SeparationTolerantLogit()
        extra["ratio"] = "classifier"
    elif mechanism == "known":
        treatment = law.PanelKnownMechanism("treatment", design.name)
        censoring = law.PanelKnownMechanism("censoring", design.name)
    else:
        treatment, censoring = GLM(), SeparationTolerantLogit()
    return LTMLE(
        plans,
        reference=NATURAL if design.continuous else "never",
        n_folds=1 if family == "ltmle_in_sample" else min(5, clusters),
        outcome_learner=floor.ParametricQuasiBinomialGLM(numerical_separation=True),
        pseudo_learner=floor.ParametricQuasiBinomialGLM(numerical_separation=True),
        treatment_learner=treatment,
        censoring_learner=censoring,
        g_bounds=G_BOUNDS,
        simultaneous=False,
        max_iter=100,
        tol=1e-10,
        random_state=RANDOM_STATE,
        **extra,
    )


_UNFOLLOWED = re.compile(r"no unit followed regimen '([^']+)'")


def fit_draw(
    design: law.PanelDesign, frame: Any, clusters: int, family: str, mechanism: str
) -> tuple[Any, tuple[str, ...]]:
    """One draw's fit, and the regimens it had to drop.

    ``LTMLE`` refuses the whole fit when one regimen has no follower in a fold or at a node
    ("no unit followed regimen ..."). Each regimen's estimate does not depend on the other
    regimens of the fit (checked exactly by the design test), so the draw is refitted without
    the named regimen, whose cells record a lost draw, and the other regimens keep theirs.
    The reference (``never``, or ``natural`` on a continuous design) is never dropped: if it is
    the one refused, the refusal propagates and the whole draw is lost.
    """
    nodes = law.columns(design)
    outcome = nodes.pop("outcome")
    if design.continuous:
        nodes["continuous_treatment"] = list(nodes["treatment"])
    estimator = subject(design, clusters, family, mechanism)
    dropped: list[str] = []
    while True:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return estimator.fit(frame, outcome=outcome, id=law.ID, **nodes), tuple(dropped)
        except LongitudinalError as error:
            match = _UNFOLLOWED.search(str(error))
            if match is None or match.group(1) in (reference_of(design), *dropped):
                raise
            dropped.append(match.group(1))
            estimator.regimens = {
                name: plan for name, plan in estimator.regimens.items() if name not in dropped
            }


def reference_of(design: law.PanelDesign) -> str:
    """The regimen every reported contrast of ``design``'s fit is taken against."""
    return NATURAL if design.continuous else "never"


# ------------------------------------------------------------------------------------ cells


@dataclasses.dataclass(frozen=True)
class Estimand:
    """One declared estimate of a design's fit.

    ``versus`` is ``None`` for a level. ``composed`` marks a contrast against ``always``, which
    the fit does not report (its reference is ``never``) and :func:`compose_always` builds from
    the fit's levels as the package builds a contrast (test 14).
    """

    name: str
    regimen: str
    versus: str | None
    cause: str | None
    horizon: int
    kind: str
    composed: bool = False


_STATIC: Final[frozenset[str]] = frozenset({"static"})


def _class(regimen: law.Regimen) -> str:
    if regimen.kind == "static":
        return "always_never" if regimen.name in ("always", "never") else "static"
    if regimen.kind in ("rule", "adverse"):
        return "rule"
    return "stochastic" if regimen.kind == "stochastic" else "policy"


def level_kind_of(regimen: law.Regimen) -> str:
    """The declared kind of a regimen's level (plan 1.2 item 3)."""
    return {
        "always_never": "arm_mean_always_never",
        "static": "arm_mean_static",
        "rule": "rule_mean",
        "stochastic": "stochastic_mean",
        "policy": "policy_mean",
    }[_class(regimen)]


def contrast_kind_of(regimen: law.Regimen, versus: law.Regimen) -> str:
    """The declared kind of ``regimen`` against ``versus`` (plan 1.2 item 3)."""
    one, other = _class(regimen), _class(versus)
    if {regimen.name, versus.name} == {"always", "never"}:
        return "contrast_always_never"
    if one == "policy":
        return "policy_contrast"
    if one in ("always_never", "static"):
        return "contrast_static"
    if other not in ("always_never", "static"):
        raise ValueError(f"{regimen.name} against {versus.name}: two non-static regimens")
    return f"{one}_contrast"


def causes(design: law.PanelDesign) -> tuple[str | None, ...]:
    """The causes a design's fit reports a level of."""
    return law.CAUSES if design.outcome == "competing" else (None,)


def horizons(design: law.PanelDesign) -> tuple[int, ...]:
    """The horizons a design's fit reports: every node on a curve, the last one otherwise."""
    return tuple(range(1, design.nodes + 1)) if design.outcome != "end" else (design.nodes,)


def _names(design: law.PanelDesign) -> tuple[str, Callable[..., str]]:
    curve = design.outcome != "end"
    head = _estimator._level_head(
        survival=design.outcome != "end", competing=design.outcome == "competing", complement=False
    )

    def index(label: str, cause: str | None, horizon: int) -> str:
        return _estimator._index(label, cause, horizon, curve)

    return head, index


@functools.cache
def estimands(design_name: str) -> tuple[Estimand, ...]:
    """Every declared estimate of a design's fit, in report order: each regimen's levels, each
    regimen against the reference, then each categorical regimen other than ``never`` and
    ``always`` against ``always`` (composed, plan 5.2)."""
    design = law.DESIGNS_BY_NAME[design_name]
    head, index = _names(design)
    declared = law.regimens(design)
    by_name = {regimen.name: regimen for regimen in declared}
    reference = by_name[reference_of(design)]
    out: list[Estimand] = []
    for regimen in declared:
        for cause in causes(design):
            for horizon in horizons(design):
                name = parameter_name(head, arm=index(regimen.name, cause, horizon))
                out.append(
                    Estimand(name, regimen.name, None, cause, horizon, level_kind_of(regimen))
                )
    pairs = [(regimen, reference, False) for regimen in declared if regimen is not reference]
    if not design.continuous:
        pairs += [
            (regimen, by_name[ALWAYS], True)
            for regimen in declared
            if regimen.name not in ("never", ALWAYS)
        ]
    for regimen, versus, composed in pairs:
        for cause in causes(design):
            for horizon in horizons(design):
                label = f"{regimen.name} vs {versus.name}"
                name = parameter_name(_estimator.CONTRAST_HEAD, arm=index(label, cause, horizon))
                kind = contrast_kind_of(regimen, versus)
                out.append(
                    Estimand(name, regimen.name, versus.name, cause, horizon, kind, composed)
                )
    return tuple(out)


def level_truth(design: law.PanelDesign, regimen: str, cause: str | None, horizon: int) -> float:
    """The exact truth of one regimen's level (:func:`~tests.studies.clustered_panel_laws.truths`)."""
    values = law.design_truths(design.name)[regimen]
    if design.outcome == "end":
        return float(values["mean"])
    if design.outcome == "survival":
        return float(values[f"risk_{horizon}"])
    return float(values[f"{cause}_{horizon}"])


@functools.cache
def estimand_truths(design_name: str) -> dict[str, float]:
    """The exact truth of every declared estimate of a design."""
    design = law.DESIGNS_BY_NAME[design_name]
    out = {}
    for estimand in estimands(design_name):
        value = level_truth(design, estimand.regimen, estimand.cause, estimand.horizon)
        if estimand.versus is not None:
            value -= level_truth(design, estimand.versus, estimand.cause, estimand.horizon)
        out[estimand.name] = value
    return out


# ------------------------------------------------------------------------------- one draw


def _fits_by_index(result: Any) -> dict[tuple[str, str | None, int], Any]:
    return {(fit.regimen.label, fit.cause, fit.horizon): fit for fit in result.fits.values()}


def _level_names(result: Any) -> dict[tuple[str, str | None, int], str]:
    return {
        key: name
        for name, key in (result.parameter_index or {}).items()
        if name in result.estimates and result.estimates[name].scale == "level"
    }


def compose_always(result: Any, estimand: Estimand) -> Any:
    """``estimand``, a regimen against ``always``, built from the fit's two levels as
    ``LTMLE._estimates`` builds a reported contrast (test 14 checks it against the package's
    ``reference="always"`` fit): the difference of the levels and of their curves with the
    joint delta method, then the clustered reference the contrast reads (its own effective
    count over the follow indicators of both regimens, its degrees of freedom, and the status
    it takes below three effective clusters)."""
    levels = _level_names(result)
    fits = _fits_by_index(result)
    key = (estimand.regimen, estimand.cause, estimand.horizon)
    base = (ALWAYS, estimand.cause, estimand.horizon)
    derived = result.contrast(
        lambda values: float(values[0] - values[1]),
        [levels[key], levels[base]],
        name=estimand.name,
        gradient=lambda values: np.array([1.0, -1.0]),
    )
    data = result.data
    pair = (fits[key], fits[base])
    family = result.estimates[levels[key]].floor_family
    kind, reason, follow = contrast_kind(
        pair[0].regimen, pair[1].regimen, panel_design(data), data, pair
    )
    own_floor = estimand_interval_floor(
        family, kind, longitudinal=True, design=panel_design(data), follow=follow, reason=reason
    )[0]
    reference = _estimator._cluster_reference(
        data, {estimand.name: _estimator._follow_arms(data, pair)}
    )
    return restamp_cluster_reference(
        {estimand.name: derived},
        reference,
        minimum=cluster_interval_floor(family, longitudinal=True),
        floors={estimand.name: own_floor},
    )[estimand.name]


def package_kind(result: Any, estimand: Estimand) -> tuple[str | None, float | None]:
    """The package's kind of one estimate on this draw and its follow share
    (:mod:`cleverly.longitudinal._estimand_kinds`); the cell keeps its declared kind."""
    data = result.data
    design = panel_design(data)
    fits = _fits_by_index(result)
    fit = fits[(estimand.regimen, estimand.cause, estimand.horizon)]
    if estimand.versus is None:
        kind, _, follow = level_kind(fit.regimen, design, data, fit)
    else:
        base = fits[(estimand.versus, estimand.cause, estimand.horizon)]
        kind, _, follow = contrast_kind(fit.regimen, base.regimen, design, data, (fit, base))
    return kind, follow


#: The ``few_cluster_reference`` arms of every fit, each with its role (S-b's arms).
ARMS: Final[tuple[tuple[str, str], ...]] = (
    (floor.REFERENCE_ARM, floor.POSITIVE),
    ("iid_t_control", floor.CONTROL),
    ("normal_reference", floor.DIAGNOSTIC),
    ("t_j_minus_1_reference", floor.DIAGNOSTIC),
    (floor.WANG_ARM, floor.DIAGNOSTIC),
)


def readings(estimate: Any, clusters: int) -> dict[str, floor.Reading]:
    """Every arm's reading of one estimate. A shown estimate with a standard error of exactly
    0 is withheld for that estimate alone (plan 5.0, as S-l1's ``_readings``)."""
    arms = [arm for arm, _ in ARMS]
    se = float(estimate.plugin_std_error)
    if math.isfinite(se) and se == 0.0 and not floor.trigger_of(estimate):
        df = float(estimate.reference_df) if estimate.reference_df is not None else math.inf
        reading = floor.Reading(float(estimate.psi), float("nan"), math.nan, df, ZERO_SE)
        return dict.fromkeys(arms, reading)
    return floor.reference_readings(
        estimate, clusters=clusters, covariates=BASELINE_COVARIATES, arms=arms
    )


def cell_name(fit: str, design: str, estimand: str, sizes: str, clusters: int, arm: str) -> str:
    """The published name of one cell."""
    return f"{fit}-{design}-{estimand}__{sizes}__j{clusters}__{arm}"


def fit_rows(
    fit: str,
    design: law.PanelDesign,
    sizes: str,
    clusters: int,
    replicate: int,
    frame: Any,
    *,
    requested: int,
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    """Every arm row of one fit of one draw, and the regimens the fit dropped
    (:func:`fit_draw`). An estimate reading a dropped regimen writes no row; the caller records
    it as a lost draw of that estimate's cells."""
    result, dropped = fit_draw(design, frame, clusters, family_of(fit), mechanism_of(fit))
    truths = estimand_truths(design.name)
    rows: list[dict[str, Any]] = []
    for estimand in estimands(design.name):
        if estimand.regimen in dropped or estimand.versus in dropped:
            continue
        estimate = (
            compose_always(result, estimand)
            if estimand.composed
            else result.estimates[estimand.name]
        )
        kind, follow = package_kind(result, estimand)
        read = readings(estimate, clusters)
        for arm, role in ARMS:
            row = floor.arm_row(
                read[arm],
                cell=cell_name(fit, design.name, estimand.name, sizes, clusters, arm),
                role=role,
                replicate=replicate,
                n=len(frame),
                requested=requested,
                truth=truths[estimand.name],
                clusters=clusters,
            )
            row.update(
                kind=estimand.kind,
                package_kind=kind,
                follow_share=math.nan if follow is None else follow,
                dropped=len(dropped),
            )
            rows.append(row)
    return rows, dropped


# --------------------------------------------------------------------------------- draws

#: The study's seed (declared before any pilot; distinct from every registered study's).
SEED: Final[int] = 20261230
#: The resampling seed of the study's bootstrap streams.
RESAMPLING_SEED: Final[int] = 20261231


def draw_seed(design: str, sizes: str, clusters: int, replicate: int, stream: str) -> int:
    """The seed of one draw, a child of :data:`SEED` keyed on the hashed labels. Every fit
    configuration of one ``(design, sizes, J, replicate)`` reads the same draw."""
    joined = "\x1f".join((stream, design, sizes, str(clusters), str(replicate)))
    digest = hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest()
    sequence = np.random.SeedSequence(entropy=SEED, spawn_key=(int.from_bytes(digest, "big"),))
    return int(sequence.generate_state(1)[0])


def keys() -> list[tuple[str, str, int]]:
    """Every draw key ``(design, sizes, J)`` in a fixed order. A key holds every draw of each
    of its cells, which is why a shard takes whole keys (plan 5.7)."""
    counts = sorted({c for ladder in LADDERS.values() for c in ladder})
    return [
        (design.name, sizes, clusters)
        for design in law.DESIGNS
        for sizes in SIZE_LAWS
        for clusters in counts
    ]


def declared_cells() -> list[tuple[str, str, str, int, Estimand]]:
    """Every declared estimate cell: ``(fit, design, sizes, J, estimand)``."""
    return [
        (fit, name, sizes, clusters, estimand)
        for name, sizes, clusters in keys()
        for fit in fits_of(law.DESIGNS_BY_NAME[name], clusters)
        for estimand in estimands(name)
    ]
