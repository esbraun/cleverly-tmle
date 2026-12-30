r"""X54 (l) S-l2, ``few-cluster-longitudinal-designs``: fits, cells and rows (step 6).

Plan 5.2 (plans repo ``rows/X54/plan.md``). This module holds the regimens of a design as
``LTMLE`` plans, the subject of each fit configuration, the declared estimate cells with their
exact truths and kinds, and the arm rows of one draw. The shard runner, the sequential driver
(5.8) and the ``StudyRecord`` follow below.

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
:class:`~tests.studies.clustered_panel_laws.PanelKnownMechanism`; ``"estimated"``: correctly
specified main-effects logits that tend to the MLE's limit at separation, where the package
``GLM`` refuses (:class:`ParametricMultinomialLogit` for treatment, :class:`SeparationTolerantLogit`
for censoring; design review B4 and ``diag/l-step6``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import math
import re
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cleverly.exceptions import LongitudinalError
from cleverly.interventions import Shift, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.longitudinal import estimator as _estimator
from cleverly.longitudinal._estimand_kinds import contrast_kind, level_kind, panel_design
from cleverly.targets.base import parameter_name
from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_floor as floor
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.fold_floor import few_folds_allowed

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
#: Each mechanism's cumulative bound, as S-l1 declares it: the known mechanism is not truncated
#: (S-b's bound), and the estimated one takes the package's default, ``"auto"``, 0.01 on these
#: row counts. An estimated censoring or treatment model near separation can put a cumulative
#: probability at zero, which the known law never does; without the default bound one such
#: draw gives a weight near 1e8 and a standard error in the thousands (plan 5.9, rev 7.4).
G_BOUNDS: Final[dict[str, Any]] = {"known": (1e-8, 1.0), "estimated": "auto"}
RANDOM_STATE: Final[int] = 0


def bound_label(fit: str) -> str:
    """The declared cumulative bound of a configuration, as a key's ``key.csv`` records it."""
    return str(G_BOUNDS["known" if "_known" in fit else "estimated"])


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


class ParametricMultinomialLogit(LogisticRegression):
    """The estimated treatment model: the main-effects multinomial logit over the history,
    near-unpenalized (``C=1e6``), declared parametric.

    The law's treatment probabilities are a main-effects multinomial logit in the history, so
    the model is correctly specified. The package ``GLM`` refuses at separation, which a
    three-level node meets on the deep designs at a few clusters (17 of 40 fits on
    ``k3_l3_censored_survival`` at 4 clusters, design review B4): a learner refusing, not an
    interval failing. The near-unpenalized fit tends to the MLE's limit there instead.
    """

    cleverly_learner_family = "parametric"

    def __init__(self, C: float = 1e6, max_iter: int = 5000) -> None:
        super().__init__(C=C, max_iter=max_iter)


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


def subject(
    design: law.PanelDesign,
    clusters: int,
    family: str,
    mechanism: str,
    *,
    exclude: tuple[str, ...] = (),
    **overrides: Any,
) -> LTMLE:
    """The ``LTMLE`` of one fit configuration; ``exclude`` leaves regimens out and
    ``overrides`` replaces settings (S-l3's working model and ``reference=None``)."""
    plans = {
        regimen.name: plan(design, regimen)
        for regimen in law.regimens(design)
        if regimen.name not in exclude
    }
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
        treatment, censoring = ParametricMultinomialLogit(), SeparationTolerantLogit()
    return LTMLE(
        plans,
        **{
            "reference": NATURAL if design.continuous else "never",
            "g_bounds": G_BOUNDS[mechanism],
            **extra,
            **overrides,
        },
        n_folds=1 if family == "ltmle_in_sample" else min(5, clusters),
        outcome_learner=floor.ParametricQuasiBinomialGLM(numerical_separation=True),
        pseudo_learner=floor.ParametricQuasiBinomialGLM(numerical_separation=True),
        treatment_learner=treatment,
        censoring_learner=censoring,
        simultaneous=False,
        max_iter=100,
        tol=1e-10,
        random_state=RANDOM_STATE,
    )


#: The regimen a follower or support refusal names (every such message also says "no unit").
_UNFOLLOWED = re.compile(r"regimen '([^']+)'")


@few_folds_allowed()
def fit_draw(
    design: law.PanelDesign,
    frame: Any,
    clusters: int,
    family: str,
    mechanism: str,
    *,
    exclude: tuple[str, ...] = (),
) -> tuple[Any, tuple[str, ...]]:
    """One draw's fit without the ``exclude`` regimens, and the regimens it had to drop.

    ``LTMLE`` refuses the whole fit when one regimen has no follower, or no unit with positive
    probability under a policy regimen, in a fold or at a node. Each regimen's estimate does
    not depend on the other regimens of the fit (test: ``test_estimates_do_not_read_other_regimens``),
    so the draw is refitted without the named regimen, whose cells record a lost draw, and the
    other regimens keep theirs. When the refused regimen is the reference, the refit takes
    ``reference=None`` (the first remaining regimen, ``always`` on a categorical design), and
    :func:`fit_rows` composes the declared contrasts from the levels (design review B3).
    """
    nodes = law.columns(design)
    outcome = nodes.pop("outcome")
    if design.continuous:
        nodes["continuous_treatment"] = list(nodes["treatment"])
    estimator = subject(design, clusters, family, mechanism, exclude=exclude)
    dropped: list[str] = []
    while True:
        try:
            with warnings.catch_warnings(), _recorded_composition() as call:
                warnings.simplefilter("ignore")
                result = estimator.fit(frame, outcome=outcome, id=law.ID, **nodes)
            # The study's own record on the (frozen) result: the builder's first call.
            object.__setattr__(result, COMPOSITION, call[0])
            return result, tuple(dropped)
        except LongitudinalError as error:
            text = str(error)
            match = _UNFOLLOWED.search(text) if "no unit" in text else None
            if (
                match is None
                or match.group(1) in dropped
                or match.group(1) not in estimator.regimens
            ):
                raise
            dropped.append(match.group(1))
            estimator.regimens = {
                name: plan for name, plan in estimator.regimens.items() if name not in dropped
            }
            if not estimator.regimens:
                raise
            if estimator.reference == match.group(1):
                estimator.reference = None


#: The attribute holding the arguments of a fit's first call of the package's contrast builder
#: (``_estimator._estimates``), so :func:`compose` rebuilds its contrasts against another
#: reference from the same fits, status and classification (re-review R1).
COMPOSITION: Final = "_study_composition"


@contextlib.contextmanager
def _recorded_composition() -> Iterator[list[tuple[tuple[Any, ...], dict[str, Any]]]]:
    """Record the arguments of the fit's calls of ``_estimator._estimates``."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    builder = _estimator._estimates

    def recording(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, dict(kwargs)))
        return builder(*args, **kwargs)

    _estimator._estimates = recording
    try:
        yield calls
    finally:
        _estimator._estimates = builder


def reference_of(design: law.PanelDesign) -> str:
    """The regimen every reported contrast of ``design``'s fit is taken against."""
    return NATURAL if design.continuous else "never"


# ------------------------------------------------------------------------------------ cells


@dataclasses.dataclass(frozen=True)
class Estimand:
    """One declared estimate of a design's fit.

    ``versus`` is ``None`` for a level. ``composed`` marks a contrast against ``always``, which
    the fit does not report (its reference is ``never``) and :func:`compose` builds from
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


def _assigned(design: law.PanelDesign, regimen: law.Regimen, node: int) -> int | None:
    """The level ``regimen`` assigns at ``node`` whatever the history, or ``None``."""
    if regimen.kind == "static":
        return regimen.level[node - 1]
    if regimen.kind == "rule" and design.nodes > 1 and node == 1:
        return design.top
    return None


def agrees(design: law.PanelDesign, one: law.Regimen, other: law.Regimen, horizon: int) -> bool:
    """Whether two plans assign the same level at every node through ``horizon``: their
    contrast there is 0 with standard error 0 by construction (design review B2)."""
    for node in range(1, horizon + 1):
        level = _assigned(design, one, node)
        if level is None or level != _assigned(design, other, node):
            return False
    return True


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
                if agrees(design, regimen, versus, horizon):
                    continue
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


def compose(result: Any, estimand: Estimand) -> Any:
    """``estimand``, a contrast the fit does not report (against ``always`` while ``never`` is
    the reference), from the package's own contrast builder: the fit's recorded call of
    ``_estimator._estimates`` again with ``estimand.versus`` as the reference. The fits,
    status, classification, design, floor family and truncation are the fit's, so the
    contrast is the one a ``reference=estimand.versus`` fit of the draw reports, its status
    built from the levels' fit-level statuses and restamped with its own arms (test 14,
    with draws whose levels read different restamped statuses: re-review R1)."""
    return _recomposed(result, str(estimand.versus)).estimates[estimand.name]


def _recomposed(result: Any, reference: str) -> Any:
    """The package's reported estimates of ``result``'s fits against ``reference``."""
    cache = result.__dict__.setdefault("_study_recomposed", {})
    if reference not in cache:
        args, kwargs = getattr(result, COMPOSITION)
        fits = args[1]
        spec = next(fit.regimen for fit in fits.values() if fit.regimen.label == reference)
        cache[reference] = _estimator._estimates(*args[:3], spec, *args[4:], **kwargs)
    return cache[reference]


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


FAMILY: Final[str] = floor.FAMILY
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
    exclude: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    """Every arm row of one fit of one draw, and the regimens the fit dropped
    (:func:`fit_draw`). The ``exclude`` regimens are not fitted. An estimate reading a dropped regimen writes no row; the caller records
    it as a lost draw of that estimate's cells."""
    result, dropped = fit_draw(
        design, frame, clusters, family_of(fit), mechanism_of(fit), exclude=exclude
    )
    absent = {*dropped, *exclude}
    truths = estimand_truths(design.name)
    rows: list[dict[str, Any]] = []
    for estimand in estimands(design.name):
        if estimand.regimen in absent or estimand.versus in absent:
            continue
        estimate = result.estimates.get(estimand.name)
        if estimate is None:
            estimate = compose(result, estimand)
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


# ---------------------------------------------------------------------------------- spec


@dataclasses.dataclass(frozen=True)
class Spec:
    """What the shared runner reads of one study: S-l2 (:data:`S_L2`) or S-l3
    (``few_cluster_longitudinal_msm.S_L3``).

    ``fits_of(design, J)`` names the configurations fitting a key, ``estimands(design)`` the
    declared estimates of each, ``fit_rows`` one configuration's arm rows of one draw, ``units``
    a configuration's planning cost in node-regimen units.
    """

    slug: str
    designs: tuple[str, ...]
    fits_of: Callable[[law.PanelDesign, int], tuple[str, ...]]
    estimands: Callable[[str], tuple[Estimand, ...]]
    fit_rows: Callable[..., tuple[list[dict[str, Any]], tuple[str, ...]]]
    family_of: Callable[[str], str]
    units: Callable[[str, law.PanelDesign], float]
    seed: int
    pilot_kinds: frozenset[str]


def _units(fit: str, design: law.PanelDesign) -> float:
    weight = 1.15 if mechanism_of(fit) == "estimated" else 1.0
    return len(law.regimens(design)) * design.nodes * (3 if design.continuous else 1) * weight


# ---------------------------------------------------------------------------- follow shares


def draw_follow(design: law.PanelDesign, frame: Any) -> dict[str, float]:
    r"""The follow share of each rule and stochastic regimen on one draw, read from the frame
    and the declared regimen alone (plan 1.2 item 3; ``cleverly.inference.cluster.follow_share``),
    so a draw whose fit dropped or lost the regimen still records it (design review M1). On a
    continuous design, ``"shift_ratio"``: :math:`\max_k |\delta| / \mathrm{sd}(A_k)` over the
    rows reaching node :math:`k`, the magnitude the policy kinds key on."""
    from cleverly.inference.cluster import follow_share

    k = design.nodes
    treatment = np.column_stack([frame[f"A{j}"].to_numpy(dtype=float) for j in range(1, k + 1)])
    reached = np.isfinite(treatment)
    if design.continuous:
        spreads = [np.std(treatment[reached[:, j], j], ddof=1) for j in range(k)]
        return {"shift_ratio": max(abs(s) for s in law.SHIFTS) / min(spreads)}
    last = k - 1 - np.argmax(reached[:, ::-1], axis=1)
    if design.censoring == "censored":
        censoring = np.column_stack([frame[f"C{j}"].to_numpy(dtype=float) for j in range(1, k + 1)])
        counted = censoring[np.arange(len(frame)), last] == 1.0
    else:
        counted = np.ones(len(frame), dtype=bool)
    w1, w2 = frame["W1"].to_numpy(dtype=float), frame["W2"].to_numpy(dtype=float)
    out: dict[str, float] = {}
    for regimen in law.regimens(design):
        if regimen.kind not in ("rule", "adverse", "stochastic"):
            continue
        q = np.full(treatment.shape, np.nan)
        for node in range(1, k + 1):
            rows = reached[:, node - 1]
            a = treatment[rows, node - 1]
            l_k = frame[f"L{node}"].to_numpy(dtype=float)[rows] if node >= 2 else np.zeros(a.size)
            if regimen.kind == "stochastic":
                top = law.stochastic_top(l_k)
                q[rows, node - 1] = np.where(a == design.top, top, np.where(a == 0, 1.0 - top, 0.0))
            else:
                level = law.rule_level(regimen, design, node, w1[rows], w2[rows], l_k)
                q[rows, node - 1] = (a == level).astype(float)
        out[regimen.name] = follow_share(q, counted=counted)
    return out


# --------------------------------------------------------------------------------- draws

#: The study's seed (declared before any pilot; distinct from every registered study's).
SEED: Final[int] = 20261230
#: The resampling seed of the study's bootstrap streams.
RESAMPLING_SEED: Final[int] = 20261231


#: The stream of the clause-1 step pilot (plan 5.0, 5.2), the one stream on the step latent.
STEP_STREAM: Final = "step"
#: The property run's step keys (plan 5.2, rev 7.8): the size-law name of a draw key on the step
#: latent, and the size law it draws. They have a stream of their own, because the step pilot's
#: draws chose them.
STEP_LAWS: Final[dict[str, str]] = {f"{sizes}_step": sizes for sizes in SIZE_LAWS}
PROPERTY_STREAM: Final = "property"
PROPERTY_STEP_STREAM: Final = "property-step"


def step_name(sizes: str) -> str:
    """The size-law name of ``sizes`` on the step latent."""
    return next(name for name, base in STEP_LAWS.items() if base == sizes)


def draw_seed(
    design: str, sizes: str, clusters: int, replicate: int, stream: str, seed: int = SEED
) -> int:
    """The seed of one draw, a child of ``seed`` (the study's) keyed on the hashed labels.
    Every fit configuration of one ``(design, sizes, J, replicate)`` reads the same draw."""
    joined = "\x1f".join((stream, design, sizes, str(clusters), str(replicate)))
    digest = hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest()
    sequence = np.random.SeedSequence(entropy=seed, spawn_key=(int.from_bytes(digest, "big"),))
    return int(sequence.generate_state(1)[0])


def keys(spec: Spec | None = None) -> list[tuple[str, str, int]]:
    """Every draw key ``(design, sizes, J)`` in a fixed order. A key holds every draw of each
    of its cells, which is why a shard takes whole keys (plan 5.7)."""
    spec = spec or S_L2
    counts = sorted({c for ladder in LADDERS.values() for c in ladder})
    return [
        (name, sizes, clusters)
        for name in spec.designs
        for sizes in SIZE_LAWS
        for clusters in counts
    ]


def chain_costs(chains: Iterable[str], spec: Spec | None = None) -> dict[Any, float]:
    """The estimated cost of every key of the named ``DESIGN:SIZES`` chains, for :func:`pack`."""
    spec = spec or S_L2
    wanted = {tuple(chain.split(":")) for chain in chains}
    known = {key[:2] for key in keys(spec)}
    if not wanted <= known:
        raise ValueError(f"unknown design and size law: {sorted(wanted - known)}")
    return {key: estimated_cost(key, spec) for key in keys(spec) if key[:2] in wanted}


def declared_cells(
    spec: Spec | None = None, chosen: Iterable[tuple[str, str, int]] | None = None
) -> list[tuple[str, str, str, int, Estimand]]:
    """Every declared estimate cell of the ``chosen`` draw keys (:func:`keys` by default):
    ``(fit, design, sizes, J, estimand)``."""
    spec = spec or S_L2
    return [
        (fit, name, sizes, clusters, estimand)
        for name, sizes, clusters in (keys(spec) if chosen is None else chosen)
        for fit in spec.fits_of(law.DESIGNS_BY_NAME[name], clusters)
        for estimand in spec.estimands(name)
    ]


# --------------------------------------------------------------------------------- the runs

#: The pilot's draws per cell (plan 5.0).
PILOT_REPLICATES: Final[int] = 400
#: The property run's cap on draws per cell (plan 5.0; the looks of 5.8 stop earlier).
PROPERTY_REPLICATES: Final[int] = 8_000
#: The audit block: replicates below this keep their per-draw rows (plan 5.7).
AUDIT_REPLICATES: Final[int] = 100
#: Replicates per checkpointed block of a key's rows.
ROW_CHUNK: Final[int] = 200
#: The columns of a key's lost-fit table: a whole fit (``estimand`` empty) or one estimate.
LOST_COLUMNS: Final[tuple[str, ...]] = (
    "fit",
    "design",
    "sizes",
    "clusters",
    "replicate",
    "error",
    "estimand",
)
#: The kinds whose per-draw pilot rows the design test reads (follow shares, withheld shares).
PILOT_DRAW_KINDS: Final[frozenset[str]] = frozenset(
    {
        "rule_mean",
        "rule_contrast",
        "stochastic_mean",
        "stochastic_contrast",
        "policy_mean",
        "policy_contrast",
    }
)

#: CPU seconds per node-regimen unit at 10 clusters of 40 rows (plan 5.2's planning rates), and
#: the one-thread rate of a fit at each count relative to 10 (review 2 D5), times 1.45.
_UNIT_RATES: Final[dict[str, float]] = {"ltmle_in_sample": 0.0063, "ltmle_cross_fitted": 0.012}
_COUNT_SCALE: Final[dict[str, tuple[tuple[int, float], ...]]] = {
    "ltmle_in_sample": ((4, 1.14), (10, 1.0), (20, 1.16), (39, 1.30)),
    "ltmle_cross_fitted": ((4, 1.07), (10, 1.0), (20, 1.15), (39, 1.43)),
}


def estimated_cost(key: tuple[str, str, int], spec: Spec | None = None) -> float:
    """A key's CPU seconds per replicate before the pilot measures it (plan 5.2's planning
    rates). Packs the pilot's shards only; the property run packs by the pilot's timings."""
    spec = spec or S_L2
    name, _, clusters = key
    design = law.DESIGNS_BY_NAME[name]
    total = 0.0
    for fit in spec.fits_of(design, clusters):
        family = spec.family_of(fit)
        points = _COUNT_SCALE[family]
        scale = float(np.interp(clusters, [c for c, _ in points], [r for _, r in points]))
        total += _UNIT_RATES[family] * spec.units(fit, design) * scale * 1.45
    return total


def pack(costs: dict[tuple[str, str, int], float], shards: int) -> list[list[tuple[str, str, int]]]:
    """Whole keys into ``shards`` bins, largest first into the lightest bin (ties by index)."""
    bins: list[list[tuple[str, str, int]]] = [[] for _ in range(shards)]
    loads = [0.0] * shards
    for key in sorted(costs, key=lambda k: (-costs[k], k)):
        at = min(range(shards), key=lambda i: (loads[i], i))
        bins[at].append(key)
        loads[at] += costs[key]
    return [sorted(b) for b in bins]


def key_label(key: tuple[str, str, int]) -> str:
    """A file-safe label of a draw key."""
    name, sizes, clusters = key
    return f"{name}__{sizes}__j{clusters}"


def _lost(
    fit: str, key: tuple[str, str, int], replicate: int, error: str, estimand: str = ""
) -> dict[str, Any]:
    name, sizes, clusters = key
    return {
        "fit": fit,
        "design": name,
        "sizes": sizes,
        "clusters": clusters,
        "replicate": replicate,
        "error": error,
        "estimand": estimand,
    }


def key_rows(
    key: tuple[str, str, int],
    *,
    stream: str,
    replicates: int,
    first: int = 0,
    fits: tuple[str, ...] | None = None,
    requested: int | None = None,
    checkpoint: Any = None,
    spec: Spec | None = None,
    latent: str = "scaled",
    exclude: Mapping[str, tuple[str, ...]] | None = None,
) -> Any:
    """Every arm row of draws ``first`` to ``replicates - 1`` of one key, each draw fitted by
    every configuration in ``fits`` (default: every configuration that fits the key), with each
    fit's CPU seconds. A key named in :data:`STEP_LAWS` draws its size law on the step latent,
    whatever ``latent`` says. ``requested`` (default ``replicates``) is the rows' requested count. ``exclude`` names, per
    configuration, the regimens the declaration removed from it: they are neither fitted nor lost.

    A fit that raises writes no row at that draw and one lost record (``estimand`` empty); an
    estimate the fit did not report (a regimen it dropped, :func:`fit_draw`) one lost record
    naming the estimate. With a ``checkpoint`` directory each block of :data:`ROW_CHUNK`
    replicates is written there when it completes (``chunk-<start>.json``, its lost records, then
    ``chunk-<start>.parquet`` as the completion mark) and a call resumes from the first missing
    block. Every draw is seeded by its replicate, so a resumed key reads the same rows."""
    import json
    import time
    from pathlib import Path

    spec = spec or S_L2
    name, sizes, clusters = key
    design = law.DESIGNS_BY_NAME[name]
    drawn, latent = (STEP_LAWS[sizes], "step") if sizes in STEP_LAWS else (sizes, latent)
    chosen = spec.fits_of(design, clusters) if fits is None else fits
    wanted = replicates if requested is None else requested
    left_out = {fit: (exclude or {}).get(fit, ()) for fit in chosen}
    declared = {
        fit: {
            e.name
            for e in spec.estimands(name)
            if e.regimen not in left_out[fit] and e.versus not in left_out[fit]
        }
        for fit in chosen
    }
    rows: list[dict[str, Any]] = []
    lost: list[dict[str, Any]] = []
    follow: list[dict[str, Any]] = []
    spent_by: list[dict[str, Any]] = []
    frames: list[Any] = []
    folder = None if checkpoint is None else Path(checkpoint)
    start = first
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        while start < replicates and (folder / f"chunk-{start:06d}.parquet").exists():
            frames.append(pd.read_parquet(folder / f"chunk-{start:06d}.parquet"))
            records = json.loads((folder / f"chunk-{start:06d}.json").read_text())
            lost += records["lost"]
            follow += records["follow"]
            spent_by += records["cpu"]
            start += ROW_CHUNK
    marks = (len(lost), len(follow), len(spent_by))

    def flush(block_start: int) -> None:
        nonlocal rows, marks
        block = pd.DataFrame(rows)
        frames.append(block)
        rows = []
        if folder is not None:
            stem = folder / f"chunk-{block_start:06d}"
            records = {
                "lost": lost[marks[0] :],
                "follow": follow[marks[1] :],
                "cpu": spent_by[marks[2] :],
            }
            stem.with_suffix(".json").write_text(json.dumps(records))
            block.to_parquet(stem.with_suffix(".partial"), index=False)
            stem.with_suffix(".partial").replace(stem.with_suffix(".parquet"))
        marks = (len(lost), len(follow), len(spent_by))

    for replicate in range(start, replicates):
        if replicate > start and (replicate - first) % ROW_CHUNK == 0:
            flush(replicate - ROW_CHUNK)
        seed = draw_seed(name, sizes, clusters, replicate, stream, spec.seed)
        frame = law.draw(design, clusters, drawn, seed, latent=latent)
        follow += [
            {"replicate": replicate, "regimen": regimen, "follow_share": value}
            for regimen, value in draw_follow(design, frame).items()
        ]
        for fit in chosen:
            started = time.process_time()
            try:
                fitted, _ = spec.fit_rows(
                    fit, design, sizes, clusters, replicate, frame, requested=wanted,
                    exclude=left_out[fit],
                )  # fmt: skip
            except (MemoryError, OSError):  # the machine's failure, never the method's
                raise
            except Exception as error:  # a lost fit is a miss; the accounting reads it
                lost.append(
                    _lost(fit, key, replicate, f"{type(error).__name__}: {str(error)[:200]}")
                )
                spent_by.append(
                    {
                        "fit": fit,
                        "replicate": replicate,
                        "cpu_seconds": time.process_time() - started,
                    }
                )
                continue
            spent = time.process_time() - started
            spent_by.append({"fit": fit, "replicate": replicate, "cpu_seconds": spent})
            for row in fitted:
                row["cpu_seconds"] = spent
            rows += fitted
            prefix = f"{fit}-{name}-"
            reported = {str(row["cell"]).split("__")[0].removeprefix(prefix) for row in fitted}
            for estimand in sorted(declared[fit] - reported):
                lost.append(
                    _lost(
                        fit,
                        key,
                        replicate,
                        f"NotReported: the fit did not report {estimand}",
                        estimand,
                    )
                )
    if start < replicates:
        flush(start + (replicates - 1 - start) // ROW_CHUNK * ROW_CHUNK)
    out = pd.concat([f for f in frames if not f.empty] or frames, ignore_index=True)
    out.attrs["lost"] = lost
    out.attrs["follow"] = follow
    out.attrs["cpu"] = spent_by
    return out


def failure_records(lost: Any, stream: str, spec: Spec) -> Any:
    """The property failure records of a key's lost fits, one per fit (or estimate) and draw,
    each costing its arm cells one replicate; ``None`` when nothing was lost."""

    from tests.studies.evidence.failures import FAILURE_COLUMNS

    if lost.empty:
        return None
    out: list[dict[str, Any]] = []
    ordered = lost.sort_values(["fit", "design", "sizes", "clusters", "replicate", "estimand"])
    for index, row in enumerate(ordered.itertuples()):
        fit, name, sizes = str(row.fit), str(row.design), str(row.sizes)
        clusters, replicate, error = int(row.clusters), int(row.replicate), str(row.error)
        alone = row.estimand if isinstance(row.estimand, str) else ""
        cells = [
            cell_name(fit, name, e.name, sizes, clusters, arm)
            for e in spec.estimands(name)
            if not alone or e.name == alone
            for arm, _ in ARMS
        ]
        out.append(
            {
                "implementation": "cleverly",
                "group_id": index,
                "scenarios": ";".join(f"{FAMILY}/{cell}" for cell in cells),
                "replicates": replicate,
                "attempt": 1,
                "class": error.split(":", 1)[0],
                "stage": "property",
                "call": fit,
                "message": error,
                "seed": draw_seed(name, sizes, clusters, replicate, stream, spec.seed),
            }
        )
    return pd.DataFrame(out, columns=list(FAILURE_COLUMNS))


def check_rows(rows: Any, lost: Any, stream: str, spec: Spec) -> tuple[Any, Any]:
    """Check one key's rows against its lost records, and return the failure records and the
    unreadable cells.

    A cell that keeps fewer than two draws (a regimen no unit follows at a few clusters, plan
    5.2 "What the pilot must show") is listed in the second frame with its requested and kept
    draws, and left out of the check. Rows that miss a draw with no record are refused."""

    from tests.studies.evidence import property_failures

    columns = ["property", "cell", "requested", "kept"]
    records = failure_records(lost, stream, spec)
    if rows.empty:  # every fit of the key was lost: every cell is unreadable
        named = [] if records is None else records["scenarios"].str.split(";").explode()
        cells = sorted({str(c).split("/", 1)[1] for c in named})
        requested = int(lost["replicate"].nunique()) if len(lost) else 0
        frame = [{"property": FAMILY, "cell": c, "requested": requested, "kept": 0} for c in cells]
        return records, pd.DataFrame(frame, columns=columns)
    rows = rows.sort_values(["property", "cell", "replicate"], ignore_index=True)
    stamped = property_failures.stamp(rows, records)
    gone = {cell for _, cell in property_failures.exhausted(stamped, records)}
    unreadable = pd.DataFrame(columns=columns)
    checked = records
    if gone:
        counts = rows.loc[rows["cell"].isin(gone)].groupby("cell")["replicate"].nunique()
        requested = int(rows["requested_replicates"].max())
        unreadable = pd.DataFrame(
            [
                {
                    "property": FAMILY,
                    "cell": cell,
                    "requested": requested,
                    "kept": int(counts.get(cell, 0)),
                }
                for cell in sorted(gone)
            ],
            columns=columns,
        )
        rows = rows.loc[~rows["cell"].isin(gone)].reset_index(drop=True)
        names = {f"{FAMILY}/{cell}" for cell in gone}
        assert records is not None  # an unreadable cell lost draws
        checked = records.assign(
            scenarios=records["scenarios"].map(
                lambda joined: ";".join(c for c in str(joined).split(";") if c not in names)
            )
        )
        checked = checked.loc[checked["scenarios"] != ""].reset_index(drop=True)
        checked = None if checked.empty else checked
        stamped = property_failures.stamp(rows, checked)
    property_failures.reconcile(stamped, checked)
    return records, unreadable


#: The columns of an audit row (plan 5.7: one row per estimate and draw), those no arm row
#: derives; every arm row is rebuilt from them by :func:`rebuild_rows`.
AUDIT_FIELDS: Final[tuple[str, ...]] = (
    "n",
    "requested_replicates",
    "truth",
    "estimate",
    "kind",
    "package_kind",
    "follow_share",
    "dropped",
    "std_error",
    "reference_df",
    "trigger",
)
AUDIT_CONTROL_FIELD: Final[str] = "iid_std_error"


def _split(rows: Any) -> Any:
    stems = rows["cell"].str.rsplit("__", n=1)
    return rows.assign(estimate_cell=stems.str[0], arm=stems.str[1])


def audit_rows(rows: Any, *, below: int) -> Any:
    """One row per estimate cell and draw of replicates ``< below`` (plan 5.7)."""
    frame = _split(rows.loc[rows["replicate"] < below])
    keys_ = ["estimate_cell", "replicate"]
    base = frame.loc[frame["arm"] == floor.REFERENCE_ARM, [*keys_, *AUDIT_FIELDS]]
    control = frame.loc[frame["role"] == floor.CONTROL, [*keys_, "std_error"]].rename(
        columns={"std_error": AUDIT_CONTROL_FIELD}
    )
    out = base.merge(control, on=keys_, how="left", validate="one_to_one")
    return out.sort_values(keys_, ignore_index=True)


def rebuild_rows(audit: Any) -> Any:
    """Every arm row of the audit block, rebuilt from :func:`audit_rows` through the readings
    :func:`fit_rows` takes."""

    out: list[dict[str, Any]] = []
    for row in audit.itertuples(index=False):
        cell = str(row.estimate_cell)
        clusters = int(cell.rsplit("__j", 1)[1])
        trigger = "" if not isinstance(row.trigger, str) else row.trigger
        df = float(row.reference_df)
        arms = [arm for arm, _ in ARMS]
        if trigger == ZERO_SE:
            read = {
                arm: floor.Reading(float(row.estimate), math.nan, math.nan, df, ZERO_SE)
                for arm in arms
            }
        else:
            read = floor.readings_of(
                float(row.estimate),
                float(row.std_error),
                df,
                trigger,
                iid=float(getattr(row, AUDIT_CONTROL_FIELD)),
                clusters=clusters,
                covariates=BASELINE_COVARIATES,
                arms=arms,
            )
        for arm, role in ARMS:
            built = floor.arm_row(
                read[arm],
                cell=f"{cell}__{arm}",
                role=role,
                replicate=int(row.replicate),
                n=int(row.n),
                requested=int(row.requested_replicates),
                truth=float(row.truth),
                clusters=clusters,
            )
            built.update(
                kind=row.kind,
                package_kind=row.package_kind,
                follow_share=row.follow_share,
                dropped=row.dropped,
            )
            out.append(built)
    return pd.DataFrame(out)


def pilot_draws(rows: Any, kinds: frozenset[str] = PILOT_DRAW_KINDS) -> Any:
    """The compact per-draw pilot file of the rule and stochastic cells (plan 5.2: follow
    shares and withheld shares per design, kind and count)."""
    frame = _split(rows.loc[rows["kind"].isin(kinds)])
    frame = frame.loc[frame["arm"] == floor.REFERENCE_ARM]
    return frame[
        [
            "estimate_cell",
            "replicate",
            "kind",
            "package_kind",
            "follow_share",
            "withheld",
            "trigger",
            "dropped",
        ]
    ].reset_index(drop=True)


def key_moments(rows: Any, *, audit: int) -> Any:
    """The cell moments of one key's rows (plan 5.7)."""
    from tests.studies import few_cluster_moments as moments

    return moments.from_rows(rows, arms=[arm for arm, _ in ARMS], audit=audit)


def check_bounds(timing: Any, where: str) -> None:
    """Refuse ``key.csv`` rows whose recorded bound is not the declared one of their fit."""
    if "g_bounds" not in timing or any(
        str(bound) != bound_label(str(fit))
        for fit, bound in zip(timing["fit"], timing["g_bounds"], strict=True)
    ):
        raise ValueError(
            f"{where}: a configuration ran at another g_bounds than the study declares; "
            "use a new output and scratch directory"
        )


def run_shard(
    *,
    stream: str,
    replicates: int,
    shard: int,
    shards: int,
    output: Any,
    scratch: Any,
    costs: dict[tuple[str, str, int], float] | None = None,
    spec: Spec | None = None,
    latent: str = "scaled",
) -> list[str]:
    """Fit and record every key of one shard at a fixed ``replicates`` (the pilot, plan 5.0;
    the property run reads the looks of 5.8).

    Per key: fit every draw (the per-draw rows go to ``scratch``, outside ``output``, checkpointed
    by block), check the key's complete rows against its lost records (:func:`check_rows`), and
    write to ``output/<label>/``: ``property-failures.csv`` (when a fit was lost),
    ``property-lost.csv``, ``property-unreadable.csv``,
    ``property-moments.parquet``, ``pilot-draws.parquet`` on the pilot stream (the audit block
    ``property-audit-rows.parquet`` otherwise), and ``key.csv`` (CPU seconds). A key whose
    ``output/<label>/done`` exists is skipped, so a stopped shard resumes."""
    import json
    import shutil
    from pathlib import Path

    from tests.studies.evidence.manifest import write_csv

    spec = spec or S_L2
    # A latent other than the scaled law draws on its own stream, so its draws, cells' seeds
    # and failure records never coincide with the scaled pilot's (re-review R4).
    if (latent == "scaled") == (stream == STEP_STREAM):
        raise ValueError(
            f"the {STEP_STREAM!r} stream draws the step latent and only it does; "
            f"got stream {stream!r} with latent {latent!r}"
        )
    out_root, scratch_root = Path(output), Path(scratch)
    scratch_root.mkdir(parents=True, exist_ok=True)
    chosen = pack(costs or {k: estimated_cost(k, spec) for k in keys(spec)}, shards)[shard]
    audit = min(AUDIT_REPLICATES, replicates)
    for key in chosen:
        label = key_label(key)
        here = out_root / label
        if (here / "done").exists():
            # A key finished at another bound must not pass for one of this run's.
            check_bounds(pd.read_csv(here / "key.csv"), label)
            continue
        rows_path = scratch_root / f"{label}.parquet"
        lost_path = scratch_root / f"{label}.lost.csv"
        extra_path = scratch_root / f"{label}.extra.json"
        if rows_path.exists() and lost_path.exists() and extra_path.exists():
            rows = pd.read_parquet(rows_path)
            rows.attrs = {}
            lost = pd.read_csv(lost_path, keep_default_na=False, na_values=[""])
            extra = json.loads(extra_path.read_text())
        else:
            rows = key_rows(
                key,
                stream=stream,
                replicates=replicates,
                checkpoint=scratch_root / f"{label}.chunks",
                spec=spec,
                latent=latent,
            )
            lost = pd.DataFrame(rows.attrs["lost"], columns=list(LOST_COLUMNS))
            extra = {"follow": rows.attrs["follow"], "cpu": rows.attrs["cpu"]}
            # pandas copies attrs deeply at every operation, and these hold a record per draw.
            rows.attrs = {}
            rows.to_parquet(rows_path.with_suffix(".partial"), index=False)
            lost.to_csv(lost_path, index=False)
            extra_path.write_text(json.dumps(extra))
            rows_path.with_suffix(".partial").replace(rows_path)
        records, unreadable = check_rows(rows, lost, stream, spec)
        here.mkdir(parents=True, exist_ok=True)
        lost.to_csv(here / "property-lost.csv", index=False)
        unreadable.to_csv(here / "property-unreadable.csv", index=False)
        if records is not None:
            write_csv(records, here / "property-failures.csv")
        name, sizes, clusters = key
        spent = pd.DataFrame(extra["cpu"], columns=["fit", "replicate", "cpu_seconds"])
        per_fit = spent.groupby("fit")["cpu_seconds"].sum()
        whole = lost.loc[lost["estimand"].fillna("") == ""]
        pd.DataFrame(
            [
                {
                    "design": name,
                    "sizes": sizes,
                    "clusters": clusters,
                    "fit": fit,
                    "replicates": replicates,
                    "lost_fits": int((whole["fit"] == fit).sum()),
                    "cpu_seconds": float(per_fit.get(fit, 0.0)),
                    "g_bounds": bound_label(fit),
                }
                for fit in spec.fits_of(law.DESIGNS_BY_NAME[name], clusters)
            ]
        ).to_csv(here / "key.csv", index=False)
        if stream == "pilot":
            follow = pd.DataFrame(extra["follow"], columns=["replicate", "regimen", "follow_share"])
            follow.assign(design=name, sizes=sizes, clusters=clusters).to_csv(
                here / "pilot-follow.csv", index=False
            )
        if rows.empty:  # every fit lost: no moments, no draws, no timing
            (here / "done").write_text("done\n")
            for path in (rows_path, lost_path, extra_path):
                path.unlink(missing_ok=True)
            shutil.rmtree(scratch_root / f"{label}.chunks", ignore_errors=True)
            continue
        key_moments(rows, audit=audit).to_parquet(here / "property-moments.parquet", index=False)
        if stream == "pilot":
            pilot_draws(rows, spec.pilot_kinds).to_parquet(
                here / "pilot-draws.parquet", index=False
            )
        else:
            audit_rows(rows, below=audit).to_parquet(
                here / "property-audit-rows.parquet", index=False
            )
        (here / "done").write_text("done\n")
        rows_path.unlink(missing_ok=True)
        lost_path.unlink(missing_ok=True)
        extra_path.unlink(missing_ok=True)
        shutil.rmtree(scratch_root / f"{label}.chunks", ignore_errors=True)
    return [key_label(k) for k in chosen]


#: S-l2's specification for the shared runner.
S_L2: Final[Spec] = Spec(
    slug="few-cluster-longitudinal-designs",
    designs=tuple(design.name for design in law.DESIGNS),
    fits_of=fits_of,
    estimands=estimands,
    fit_rows=fit_rows,
    family_of=family_of,
    units=_units,
    seed=SEED,
    pilot_kinds=PILOT_DRAW_KINDS,
)


# --------------------------------------------------------------------------------- the record

#: The owner of the study's reds below a kind's floor (plan 5.5).
RED_OWNER: Final[str] = "X54-estimand-floor"
#: The primary (plan 5.2): the first of cross-fitted rule against never on (2, 2, censored,
#: end), ``equal40``, known mechanism, at 10, 20 and 39 clusters whose pilot predictive G1 pass
#: probability at 8,000 reaches 0.95. Declared at its first candidate; the pilot's design test
#: confirms or moves it before the declaration.
PRIMARY_REPLICATES: Final[int] = 8_000
PRIMARY_FIT: Final[str] = "ltmle_cross_fitted_known"
PRIMARY_DESIGN: Final[str] = "k2_l2_censored_end"
PRIMARY_SIZES: Final[str] = "equal40"
PRIMARY_ESTIMAND: Final[str] = "ate_regimen[rule vs never]"
PRIMARY_CANDIDATES: Final[tuple[int, ...]] = (10, 20, 39)
PRIMARY_CLUSTERS: Final[int] = PRIMARY_CANDIDATES[0]
SCENARIO: Final[str] = f"longitudinal_designs_{PRIMARY_DESIGN}_j{PRIMARY_CLUSTERS}"
PRIMARY_N: Final[int] = law.CLUSTER_SIZE * PRIMARY_CLUSTERS


#: The commit the committed property record's shards ran at.
PROPERTY_RUN_COMMIT: Final[str] = "3d1c9e1f34ad57aac856ee3ed1c3ccea9b055a21"


class PublishedCells(Mapping[str, tuple[str, ...]]):
    """A study's ``property_cells``, built on first use: about 300,000 published rows for this one,
    which an import of the registry must not pay for."""

    def __init__(self, spec: Spec) -> None:
        self._spec = spec

    def __iter__(self) -> Iterator[str]:
        return iter((FAMILY,))

    def __len__(self) -> int:
        return 1

    def __getitem__(self, key: str) -> tuple[str, ...]:
        if key != FAMILY:
            raise KeyError(key)
        from tests.studies.few_cluster_longitudinal_record import published_cells

        return published_cells(self._spec)


STUDY: Final[StudyRecord] = StudyRecord(
    name="the clustered interval floors of the longitudinal designs",
    slug=S_L2.slug,
    artifacts=ROOT / "tests" / "canonical" / "few_cluster_longitudinal_designs",
    document="docs/technical-reference/method-evidence/few-cluster-longitudinal-designs.md",
    anchor="the-clustered-interval-floors-of-the-longitudinal-designs",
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
        "tests/studies/few_cluster_longitudinal_designs.py",
        "tests/studies/few_cluster_longitudinal_designs_properties.py",
        "tests/studies/few_cluster_longitudinal_msm.py",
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
    runner_module="tests.studies.few_cluster_longitudinal_designs",
    properties_module="tests.studies.few_cluster_longitudinal_designs_properties",
    property_cells=PublishedCells(S_L2),
    publication_policy="reporting",
    record_kind="moments",
    # ``few_cluster_longitudinal_record.MOMENT_FILES``, which imports this module.
    moment_files=(
        "property-not-decided.csv",
        "property-unreadable.csv",
        "point-floors.csv",
        "property-looks.parquet",
        "property-lost.parquet",
        "property-moments.parquet",
        "property-audit-rows.parquet",
        "property-timing.csv",
        "property-run.json",
    ),
)

#: The declared configuration the manifest records beside the run.
CONFIGURATION: Final[dict[str, Any]] = {
    "fits": {fit: list(names) for fit, names in FITS.items()},
    "designs": [design.name for design in law.DESIGNS],
    "size_laws": list(SIZE_LAWS),
    "ladders": {family: list(counts) for family, counts in LADDERS.items()},
    "property_replicates": PROPERTY_REPLICATES,
    "audit_replicates": AUDIT_REPLICATES,
    "record_kind": "moments",
    "primary": f"{SCENARIO}: {PRIMARY_FIT}, {PRIMARY_ESTIMAND}, {PRIMARY_CLUSTERS} clusters",
    # The commit the property shards ran at; ``property-run.json`` holds the run's own stamp.
    "property_run_commit": PROPERTY_RUN_COMMIT,
}


# ------------------------------------------------------------------------------------ primary


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary draw: ``n // CLUSTER_SIZE`` clusters of :data:`PRIMARY_DESIGN` (plan 5.2)."""
    if scenario != SCENARIO:
        raise KeyError(scenario)
    design = law.DESIGNS_BY_NAME[PRIMARY_DESIGN]
    frame = law.draw(design, n // law.CLUSTER_SIZE, PRIMARY_SIZES, seed)
    return frame, {PRIMARY_ESTIMAND: estimand_truths(PRIMARY_DESIGN)[PRIMARY_ESTIMAND]}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary from this study's seed stream."""
    from tests.studies.evidence.seeds import draw_replicate

    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_row(
    record: StudyRecord,
    estimate: Any,
    n: int,
    truth: Mapping[str, float],
    scenario: str,
    replicate: int,
) -> list[dict[str, Any]]:
    """The one row of a primary draw, S-l2's or S-l3's: the shipped interval of ``estimate``.

    A draw whose estimate withholds its interval is a miss (plan 5.0). Its row carries the
    degenerate interval at the point, which covers only a truth equal to the point, and the
    retained plug-in standard error, as ``few-cluster-point-estimands`` publishes one.
    """
    import types

    from tests.studies.canonical_cvtmle import rows_from_result

    name = estimate.name
    if estimate.supplies_inference:
        chosen = types.SimpleNamespace(estimates={name: estimate}, n=n)
        return rows_from_result(record, chosen, truth, scenario, replicate)
    psi, reference = float(estimate.psi), float(truth[name])
    return [
        {
            "implementation": record.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": n,
            "estimand": name,
            "truth": reference,
            "estimate": psi,
            "inference_estimate": psi,
            "std_error": float(estimate.plugin_std_error),
            "ci_lower": psi,
            "ci_upper": psi,
            "inference_scale": "identity",
            "covered": int(psi == reference),
            "initial_estimate": math.nan,
        }
    ]


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """The primary row of one draw: the package's interval of :data:`PRIMARY_ESTIMAND` from
    :data:`PRIMARY_FIT`, as a user receives it.

    A withheld interval is a miss (:func:`primary_row`), and a draw whose fit had to drop the rule
    or its reference (:func:`fit_draw`) is a failed one.
    """
    result, dropped = fit_draw(
        law.DESIGNS_BY_NAME[PRIMARY_DESIGN],
        frame,
        len(frame) // law.CLUSTER_SIZE,
        family_of(PRIMARY_FIT),
        mechanism_of(PRIMARY_FIT),
    )
    estimate = result.estimates.get(PRIMARY_ESTIMAND)
    if estimate is None:
        raise LongitudinalError(f"the fit dropped {dropped}, which {PRIMARY_ESTIMAND} reads")
    return primary_row(STUDY, estimate, len(frame), truth, scenario, replicate)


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
    parser.add_argument("--replicates", type=int, default=PILOT_REPLICATES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=None)
    parser.add_argument(
        "--latent",
        default="scaled",
        choices=sorted(law.LATENT_LOWER),
        help="the clause-1 step pilot passes 'step' (plan 5.0, 5.2), with --stream step",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="DESIGN:SIZES",
        help="run only this design and size law, at every count (repeatable)",
    )
    args = parser.parse_args()
    scratch = args.scratch or args.output.parent / f"{args.output.name}-scratch"
    labels = run_shard(
        costs=chain_costs(args.only) if args.only else None,
        latent=args.latent,
        stream=args.stream,
        replicates=args.replicates,
        shard=args.shard,
        shards=args.shards,
        output=args.output,
        scratch=scratch,
    )
    print(f"shard {args.shard} of {args.shards}: {len(labels)} keys done")


if __name__ == "__main__":
    main()
