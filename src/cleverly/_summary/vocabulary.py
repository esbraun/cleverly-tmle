"""Every word a result summary shares with another summary.

A summary is printed by several modules, and two modules that spell one fact two ways
teach a reader that they are two facts. Each label, column name, method name, learner
name, note code and evidence phrase that more than one summary can print lives here once.
A seam that needs a new shared word adds it here, with its test, in its own change.

Nothing here is public. Users meet these strings in printed summaries only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

# ----------------------------------------------------------------- header labels

QUESTION: Final = "Question"
OUTCOME: Final = "Outcome"
ADJUSTED_FOR: Final = "Adjusted for"
METHOD: Final = "Method"
ROWS: Final = "Rows"
#: The unit count of a fit read from a long panel, which has one row per unit and time.
UNITS: Final = "Units"
TREATED_SHARE: Final = "Treated share"
ARM_SHARES: Final = "Arm shares"
DOSE: Final = "Dose"
OUT_OF_FOLD: Final = "Out-of-fold predictions"
OUTCOME_MODEL: Final = "Outcome model"
TREATMENT_MODEL: Final = "Treatment model"
PROBABILITY_LIMITS: Final = "Probability limits"
MISSINGNESS_MODEL: Final = "Missingness model"
#: Appended to a share label on weighted data, whose shares the weights tilt.
WEIGHTED: Final = " (weighted)"
#: The model of whether a row's treatment was recorded.
RECORDING_MODEL: Final = "Recording model"
#: The route a policy fit estimates its density ratio by, and the rule that chose it.
POLICY_RATIO: Final = "Policy ratio"
#: The model of the intermediate variable a controlled direct effect holds fixed.
INTERMEDIATE_MODEL: Final = "Intermediate model"
CLUSTERS: Final = "Clusters"
FEWEST_IN_STRATUM: Final = "Fewest in a stratum"
WEIGHTS: Final = "Weights"
#: Foreseen for the longitudinal and sensitivity summaries.
TIME_POINTS: Final = "Time points"
HORIZON: Final = "Horizon"
CENSORING_MODEL: Final = "Censoring model"
#: The header fact that names the eliminated causes and how the fit reads them.
PREVENTED: Final = "Prevented"
PREVENTED_FACT: Final = "{causes}; each plan also prevents it, so its events count as censoring"
#: The model of an eliminated competing cause, beside the censoring model.
PREVENTED_MODEL: Final = "Prevented-event model"
#: The censoring indicators of a longitudinal fit, and what every plan does with them.
CENSORING: Final = "Censoring"
ANALYSIS: Final = "Analysis"
#: Shared with the study-setup summaries (X89 T5).
DESIGN: Final = "Design"
TREATMENT: Final = "Treatment"
STRATA: Final = "Strata"
#: The longitudinal and structural summaries (X89 T2).
COVARIATE_MODELS: Final = "Covariate models"
CONTRASTS: Final = "Contrasts"
FOLD_SPLITS: Final = "Fold splits"
TEST: Final = "Test"
DRAWS: Final = "Draws per unit"
DERIVATIVE_DRAWS: Final = "Draws per unit (derivatives)"
MODELS: Final = "Models"
ALL_PARAMETRIC: Final = "All models parametric"
REGIMES: Final = "Regimes"
LEAST_SUPPORTED: Final = "Least supported"
POLICY: Final = "Policy"
MOVED: Final = "Rows moved"
CAPPED: Final = "Rows held by the cap"
SMALLEST_DENSITY: Final = "Smallest density"
FACTORS: Final = "Factors"
WEIGHT_BOUND: Final = "Weight bound"
SMALLEST_PROBABILITY: Final = "Smallest probability"

#: Every header label above, so a test can check a summary uses only shared labels.
HEADER_LABELS: frozenset[str] = frozenset(
    {
        QUESTION,
        UNITS,
        CENSORING,
        OUTCOME,
        ADJUSTED_FOR,
        METHOD,
        ROWS,
        TREATED_SHARE,
        ARM_SHARES,
        DOSE,
        OUT_OF_FOLD,
        OUTCOME_MODEL,
        TREATMENT_MODEL,
        PROBABILITY_LIMITS,
        MISSINGNESS_MODEL,
        CLUSTERS,
        FEWEST_IN_STRATUM,
        WEIGHTS,
        TIME_POINTS,
        HORIZON,
        CENSORING_MODEL,
        PREVENTED_MODEL,
        PREVENTED,
        ANALYSIS,
        DESIGN,
        TREATMENT,
        STRATA,
        COVARIATE_MODELS,
        CONTRASTS,
        FOLD_SPLITS,
        TEST,
        DRAWS,
        DERIVATIVE_DRAWS,
        MODELS,
        ALL_PARAMETRIC,
        REGIMES,
        LEAST_SUPPORTED,
        POLICY,
        MOVED,
        CAPPED,
        SMALLEST_DENSITY,
        FACTORS,
        WEIGHT_BOUND,
        SMALLEST_PROBABILITY,
    }
)

# ----------------------------------------------------------------- column labels

ESTIMATE: Final = "estimate"
P_VALUE: Final = "p-value"
DF: Final = "df"

#: The plain sentences of a ``sparse_arm_plugin`` estimate by case
#: (:func:`~cleverly._summary._estimates.plain_status_reason`).
SPARSE_ARM_WIDENED: Final = (
    "The inverse-propensity weights behind this estimate sit on few effective rows of one "
    "treatment arm, or mostly on one row or cluster, so cleverly widens its interval for the "
    "leverage of those rows and still marks it experimental: no validation study supports the "
    "widened interval there."
)
SPARSE_ARM_UNCORRECTED: Final = (
    "The inverse-propensity weights behind this estimate sit on few effective rows of one "
    "treatment arm, or mostly on one row or cluster, so cleverly marks its interval experimental: "
    "no validation study supports it there. Its standard error carries no correction for the "
    "leverage of those rows."
)
SPARSE_RULE_UNCORRECTED: Final = (
    "The inverse-propensity weights behind this estimate sit on few effective rows of those that "
    "follow the treatment rule, so cleverly marks its interval experimental: no validation study "
    "supports it there. Its standard error carries no correction for the leverage of those rows."
)
#: Opens the support reason of a contrast of an adaptive TMLE estimate. The summary, which reads
#: ``support.reason``, recognizes the case by this text.
WORKING_MODEL_CONTRAST_REASON: Final = (
    "The interval targets the supplied function of the working-model projection."
)
WORKING_MODEL_CONTRAST: Final = (
    "The interval is valid for the supplied function of the effect within the model the fit "
    "selected. It is valid for that function of the trial effect itself only if that model is "
    "rich enough to describe how the external data differ from the trial, which the data cannot "
    "confirm."
)
SPARSE_ARM_OWN_VARIANCE: Final = (
    "The inverse-propensity weights behind this estimate sit on few effective rows of one "
    "treatment arm, or mostly on one row or cluster, so cleverly marks its interval experimental: "
    "no validation study supports it there. It keeps its jackknife or replicate-weight standard "
    "error, without a separate correction for the leverage of those rows."
)
SPARSE_ROWS: Final = (
    "Few rows decide this coefficient. cleverly widens its interval "
    "for the leverage of those rows and marks it experimental: validation studies checked the "
    "widened interval in a few settings at most."
)
CONSTANT_OUTCOME: Final = (
    "A small part of the variance of this estimate, 1% to 10%, comes from groups of rows whose "
    "outcome never varies, such as groups with no event. The data cannot show the variance there, "
    "so the interval can be slightly too short. It can be far too short when such a group could "
    "have had a value far from all the others, such as one very large cost. cleverly marks it "
    "experimental."
)
SPARSE_ARM_PROJECTION: Final = (
    "The inverse-propensity weights behind this coefficient sit on few effective rows of one "
    "treatment arm, or mostly on one row or cluster. Its standard error carries the leverage "
    "correction of a projection coefficient, and cleverly marks its interval experimental: no "
    "validation study supports it there."
)
SPARSE_ARM_UNCOUNTED: Final = (
    "This fit has no count of the effective rows behind its inverse-propensity weights, so "
    "cleverly cannot check that enough rows support the interval, does not correct it for their "
    "leverage, and marks it experimental."
)
SUPPORT: Final = "support"
EXPERIMENTAL: Final = "experimental"
MEANING: Final = "meaning"
BAND: Final = "band"
#: The suffix a row label takes when its estimate supplies no inference in a table whose
#: other rows do (docs/architecture-invariants.md, inference status).
NO_INFERENCE_MARK: Final = "*"
#: The cell a table prints where a value does not apply.
MISSING: Final = "-"


def interval_label(level: float) -> str:
    """The interval column label for a confidence level such as ``0.95``.

    Parameters
    ----------
    level : float
        The confidence level, between 0 and 1.

    Returns
    -------
    str
        For example ``"95% CI"``.
    """
    return f"{level * 100:g}% CI"


#: Plain column labels for the spread names :func:`~cleverly.inference.influence.spread_name`,
#: ``spread_columns()`` and :func:`~cleverly.inference.influence.bootstrap_column` publish.
#: A diagnostic name says so in its label, so no diagnostic reads as a standard error.
SPREAD_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "std_err": "std. error",
        # A repeated projection fit's standard error without the spread between splits.
        "se_without_displacement": "std. error without split spread",
        "plugin_std_err": "plug-in SE (diagnostic)",
        "ci_lower": "CI lower",
        "ci_upper": "CI upper",
        "plugin_interval_lower": "plug-in range lower (diagnostic)",
        "plugin_interval_upper": "plug-in range upper (diagnostic)",
        "plugin_interval": "plug-in range (diagnostic)",
        "p_value": "p-value",
        "plugin_p_value": "plug-in p-value (diagnostic)",
        "bootstrap se": "bootstrap SE",
        "bootstrap sd": "bootstrap SD (diagnostic)",
        "bootstrap_se": "bootstrap SE",
        "bootstrap_sd": "bootstrap SD (diagnostic)",
        "bootstrap_ci_lower": "bootstrap CI lower",
        "bootstrap_ci_upper": "bootstrap CI upper",
        "bootstrap_range_lower": "bootstrap range lower (diagnostic)",
        "bootstrap_range_upper": "bootstrap range upper (diagnostic)",
        "robustness_value_ci": "limit robustness value",
        "rva": "limit robustness value",
        "robustness_value_plugin_interval": "plug-in limit robustness value (diagnostic)",
        "rv_plugin_interval": "plug-in limit robustness value (diagnostic)",
    }
)

# ----------------------------------------------------------------- methods

#: The plain name of each fitted method, keyed by ``fitted_method``.
METHOD_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tmle": "targeted maximum likelihood (TMLE)",
        "collaborative_tmle": "collaborative TMLE (C-TMLE)",
        "drtmle": "doubly robust TMLE (DR-TMLE)",
        "adaptive_iptw": "adaptive-propensity inverse probability weighting",
        "sdr": "sequentially doubly robust regression (SDR)",
        "ipsi": "incremental propensity score intervention (IPSI)",
        "gcomp": "sequential g-computation",
        "ipw": "sequential inverse probability weighting",
        "parametric_gformula": "parametric g-formula",
        "riesz_tmle": "Riesz-representer TMLE",
        "ep": "efficient plug-in learner",
        "atmle": "adaptive TMLE for a trial with external data",
    }
)

#: The short name a summary title carries, keyed by ``fitted_method``.
METHOD_SHORT_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tmle": "TMLE",
        "collaborative_tmle": "C-TMLE",
        "drtmle": "DR-TMLE",
        "adaptive_iptw": "adaptive IPTW",
        "atmle": "adaptive TMLE",
        "riesz_tmle": "Riesz TMLE",
    }
)


def method_name(fitted_method: str) -> str:
    """The plain method name, with TMLE for a method this table does not list yet."""
    return METHOD_NAMES.get(fitted_method, METHOD_NAMES["tmle"])


def method_short_name(fitted_method: str) -> str:
    """The short method name, with TMLE for a method this table does not list yet."""
    return METHOD_SHORT_NAMES.get(fitted_method, METHOD_SHORT_NAMES["tmle"])


#: The title of a point-treatment estimate summary, filled with the short method name.
ESTIMATE_TITLE: Final = "Effect estimate ({method})"

# ----------------------------------------------------------------- learners

#: Plain learner names, keyed by class name.
LEARNER_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "LinearRegression": "linear regression",
        "LogisticRegression": "logistic regression",
        "LogisticRegressionCV": "logistic regression (tuned penalty)",
        "Ridge": "ridge regression",
        "RidgeCV": "ridge regression (tuned penalty)",
        "Lasso": "lasso",
        "LassoCV": "lasso",
        "ElasticNet": "elastic net",
        "ElasticNetCV": "elastic net",
        "PoissonRegressor": "Poisson regression",
        "GammaRegressor": "gamma regression",
        "TweedieRegressor": "Tweedie regression",
        "GLM": "generalized linear model",
        "ParametricOutcome": "parametric logistic model",
        "ParametricMechanism": "parametric logistic model",
        "L1Logistic": "lasso logistic regression",
        "RandomForestRegressor": "random forest",
        "RandomForestClassifier": "random forest",
        "ExtraTreesRegressor": "extra trees",
        "ExtraTreesClassifier": "extra trees",
        "HistGradientBoostingRegressor": "gradient boosting",
        "HistGradientBoostingClassifier": "gradient boosting",
        "GradientBoostingRegressor": "gradient boosting",
        "GradientBoostingClassifier": "gradient boosting",
        "KNeighborsRegressor": "nearest neighbours",
        "KNeighborsClassifier": "nearest neighbours",
        "DecisionTreeRegressor": "decision tree",
        "DecisionTreeClassifier": "decision tree",
        "StandardScaler": "scaling",
        "PolynomialFeatures": "polynomial terms",
        "SplineTransformer": "splines",
        "OneHotEncoder": "one-hot coding",
        "MLPRegressor": "neural network",
        "MLPClassifier": "neural network",
    }
)

#: The name of the learner a fit uses when the caller passes none.
DEFAULT_LEARNER: Final = "super learner (default library)"
#: The name of an ensemble, filled with its candidate count.
SUPER_LEARNER: Final = "super learner ({k} candidates)"
#: The name of a model the data declares known rather than one the fit estimated.
KNOWN_MECHANISM: Final = "known (declared)"

#: The learner classes whose in-sample fit cannot make an interval too narrow through
#: overfitting: fixed-dimension parametric models, matched by exact class name. Seeded from
#: ``PER_ARM_PARAMETRIC_OPTIONS`` (``ParametricOutcome``, ``ParametricMechanism``), the only
#: classification the package had. Lasso-type learners select terms from the data and are
#: left out; so is every class not named here, which counts as flexible.
PARAMETRIC_LEARNERS: Final[frozenset[str]] = frozenset(
    {
        "ParametricOutcome",
        "ParametricMechanism",
        "GLM",
        "LinearRegression",
        "LogisticRegression",
        "Ridge",
        "PoissonRegressor",
        "GammaRegressor",
        "TweedieRegressor",
    }
)

#: Pipeline steps that leave a parametric final step parametric.
PARAMETRIC_STEPS: Final[frozenset[str]] = frozenset({"StandardScaler"})

# ----------------------------------------------------------------- estimands

#: What one row of a point-treatment table estimates, keyed by target name. ``{Y}`` is the
#: outcome, ``{A}`` the treatment, ``{v}`` the row's arm and ``{r}`` the reference arm.
ESTIMAND_MEANINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "ate": (
            "average effect: mean {Y} if every unit had {A} = {v}, minus the mean if every "
            "unit had {A} = {r}"
        ),
        "att": (
            "average effect among units that had {A} = {v}: their mean {Y} with {A} = {v}, "
            "minus their mean if they had had {A} = {r}"
        ),
        "atc": (
            "average effect among units that had {A} = {r}: their mean {Y} if they had had "
            "{A} = {v}, minus their mean with {A} = {r}"
        ),
        "ey": "mean {Y} if every unit had {A} = {v}",
        "ey1": "mean {Y} if every unit had {A} = {v}",
        "ey0": "mean {Y} if every unit had {A} = {v}",
        "ey_obs": "mean {Y} with each unit's treatment as received",
        "rr": (
            "risk ratio: mean {Y} if every unit had {A} = {v}, divided by the mean if every "
            "unit had {A} = {r}"
        ),
        "or": (
            "odds ratio: odds of {Y} if every unit had {A} = {v}, divided by the odds if "
            "every unit had {A} = {r}"
        ),
        "par": (
            "mean {Y} with each unit's treatment as received, minus the mean if every unit "
            "had {A} = {r}"
        ),
        "paf": (
            "share of the mean {Y} with treatment as received that would go away if every "
            "unit had {A} = {r}"
        ),
    }
)

#: The Question fact of a single-row table: the meaning's opening words, keyed by target.
QUESTION_PHRASES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "ate": "average effect of {A} on {Y} ({v} compared with {r})",
        "att": "average effect of {A} on {Y} among units with {A} = {v} ({v} compared with {r})",
        "atc": "average effect of {A} on {Y} among units with {A} = {r} ({v} compared with {r})",
        "ey": "mean {Y} if every unit had {A} = {v}",
        "ey1": "mean {Y} if every unit had {A} = {v}",
        "ey0": "mean {Y} if every unit had {A} = {v}",
        "ey_obs": "mean {Y} with treatment as received",
        "rr": "risk ratio of {Y} for {A} ({v} compared with {r})",
        "or": "odds ratio of {Y} for {A} ({v} compared with {r})",
        "par": "mean {Y} as treated, minus the mean if every unit had {A} = {r}",
        "paf": "share of mean {Y} that would go if every unit had {A} = {r}",
    }
)

#: The Question fact when a table reports several rows; the key table says what each is.
SEVERAL_ROWS_QUESTION: Final = "effect of {A} on {Y}; each row is defined below"
SEVERAL_ROWS_PAIR_QUESTION: Final = (
    "effect of {A} on {Y} ({t} compared with {r}); each row is defined below"
)
#: The Question fact of a controlled direct effect.
DIRECT_EFFECT_QUESTION: Final = "effect of {A} on {Y} with {Z} held at {z} for every unit"
#: The meaning of a projection coefficient of a controlled direct effect (P1 PR 2), which the
#: target registry's level-free description would misstate as the total conditional effect.
CDE_PROJECTION_MEANINGS: Final = {
    "cate_projection": (
        "coefficients of the best linear projection of the controlled direct effect "
        "E[Y(t, {z}) - Y(r, {z}) | V], with {Z} held at {z}, onto a declared basis phi(V)"
    ),
    "log_crr_projection": (
        "coefficients of the projection of the conditional log risk ratio "
        "log E[Y(t, {z}) | V] - log E[Y(r, {z}) | V], with {Z} held at {z}, onto a declared "
        "basis phi(V)"
    ),
}
#: The Question fact of a learned-rule fit, whose target the data chose.
LEARNED_RULE_QUESTION: Final = "value of a treatment rule learned from the data"
#: The Question fact of a fit of the value of the optimal rule (X11 (f)), a fixed parameter.
OPTIMAL_RULE_QUESTION: Final = "value of the best treatment rule, from rules learned on the data"
#: The title of the key table.
KEY_TITLE: Final = "What each row estimates"
#: A per-stratum row: the row's meaning restricted to the units of one baseline stratum.
STRATUM_MEANING: Final = "{meaning}, among units with {stratum}"

# ----------------------------------------------------------------- notes

NoteKind = Literal["warning", "note"]

#: Every note code, with its kind. A ``warning`` changes how to read a number; a ``note``
#: explains one. A summary may only print a code listed here.
NOTE_CODES: Mapping[str, NoteKind] = MappingProxyType(
    {
        "interval_scenarios": "note",
        "interval_assumptions": "note",
        "interval_omitted": "note",
        "no_inference": "warning",
        "experimental": "note",
        "outcome_assumption": "note",
        "cluster_population": "note",
        "policy_tie": "warning",
        "one_sided_rule": "warning",
        "one_treatment_rule": "note",
        "in_sample_flexible": "warning",
        "wide_design": "warning",
        "weights_capped": "note",
        "weighted_population": "note",
        "t_reference": "note",
        "spread_scale": "note",
        "interval_scale": "note",
        "skew_widened": "note",
        "curve_t": "note",
        "mover": "note",
        "regret_allowance": "note",
        "regret_copied": "note",
        "copied_comparator": "note",
        "fold_covariance": "note",
        "repeated_splits": "note",
        "simultaneous_bands": "note",
        "dose_few_rows": "note",
        "dose_past_band": "note",
        "bootstrap_diagnostic": "note",
        "bootstrap_experimental": "note",
        "score_unsolved": "warning",
        "stopping_rule": "note",
        "survival_selection": "note",
        "folds_reduced": "note",
        "fit_warning_positivity": "warning",
        "fit_warning_convergence": "warning",
        "fit_warning_weighting": "warning",
        "fit_warning_sparse_influence": "warning",
        "fit_warning_monte_carlo": "warning",
        "fit_warning_parameter_space": "warning",
        "fit_warning_data": "warning",
        "fit_warning_other": "warning",
        # The longitudinal, structural and support summaries (X89 T2).
        "bootstrap_bands": "note",
        "model_based_interval": "note",
        "working_model": "note",
        "isotonic_moves": "note",
        "model_reliance": "note",
    }
)

#: How a cross-fitted fit built its estimate, from its targeting scheme and evaluation.
CROSS_FIT_CONSTRUCTION: Final = (
    "The models predict each row from the folds that leave it out; {targeting}, and {evaluation}."
)
#: Keyed by whether one targeting step serves every fold (``targeting_scheme="pooled"``).
CROSS_FIT_TARGETING: Final[Mapping[bool, str]] = MappingProxyType(
    {
        True: "one final adjustment of the outcome predictions serves every fold",
        False: "each fold gets its own final adjustment of the outcome predictions",
    }
)
#: Keyed by ``cv_evaluation``.
CROSS_FIT_EVALUATION: Final[Mapping[bool, str]] = MappingProxyType(
    {
        False: "each estimate is computed once on all rows",
        True: "each estimate is the average of its estimates in the held-out folds",
    }
)

#: What a score-check row that belongs to no reported row covers.
SCORE_MODEL_ROW: Final = "the fitted models"

#: Plain names of the axes a support reason says the nearest validated fit differs on, keyed
#: by the names in ``cleverly._support.KEY_AXES``.
SUPPORT_AXES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "kind": "the kind of estimator",
        "engine": "the estimation method",
        "family": "the estimands",
        "outcome": "the outcome type or its declared range",
        "missing": "missing data or a declared intermediate variable",
        "treatment": "the treatment type",
        "weighting": "observation weights",
        "splitting": "how the sample is split for the models",
        "dependence": "clustering or the number of clusters",
        "qualifiers": "strata or a known treatment mechanism",
        "options": "estimator options",
    }
)

#: Plain names of the missing-data structures a support reason says the nearest validated fit
#: differs on, keyed by the names of ``cleverly._support.SupportKey.missing``. A declared
#: intermediate shares the axis but is not missing data. A reason that names none reads
#: ``SUPPORT_AXES["missing"]``.
SUPPORT_MISSING: Final[Mapping[str, str]] = MappingProxyType(
    {
        "outcome": "missing outcomes",
        "treatment": "missing treatments",
        "intermediate": "a declared intermediate variable",
        "censoring": "censoring",
        "eliminated": "an eliminated competing event",
    }
)

#: Plain names of the key options a support reason names outside "estimator options": a
#: setting of the data, or a realized count of the splits, not a keyword of the estimator, keyed
#: by the option names of ``cleverly._support.SupportKey.options``.
SUPPORT_OPTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "cluster_count": "cluster count",
        "cluster_size": "cluster sizes",
        "single_split_folds": "the number of cross-fitting folds",
        "evaluation_folds": "the number of cross-fitting folds",
        "outer_folds": "the number of cross-fitting folds",
        "repeats": "the number of repeated splits",
        "mean_repeats": "the number of repeated splits",
    }
)

#: Plain names of the qualifiers a support reason says the nearest validated fit differs
#: on, keyed by the qualifier names of ``cleverly._support._point_key``. A reason that names
#: no qualifier reads ``SUPPORT_AXES["qualifiers"]``.
SUPPORT_QUALIFIERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "strata": "baseline strata",
        "known_mechanism": "a known treatment mechanism",
        "tilted_mechanism": "a known treatment mechanism read in the weighted sample",
        "unequal_clusters": "clusters of unequal size",
        "unbalanced_psu_folds": (
            "cross-fitting folds that do not spread the PSUs evenly within the design strata"
        ),
        "no_fold_covariance": (
            "a standard error without the covariance between the folds that learned the rule"
        ),
        "unmeasured_truncation": "fixed treatment bounds narrower than the measured ones",
        "raw_propensity_variance": (
            "a standard error read at the fitted treatment probabilities, not the calibrated ones"
        ),
        "in_sample_adaptive": "a flexible learner fitted and evaluated on the same rows",
        "adaptive_nuisance": "a flexible learner below 40 clusters",
        "known_regimes": "the fixed rules reported beside the learned rule",
        "known_stochastic_regimes": "a random treatment plan reported beside the learned rule",
        "natural_course": "current practice (the observed treatment) beside the learned rule",
        "rule_learner_blip": "a rule learner",
        "rule_learner_weighted_classification": "a rule learner",
        "rule_learner_ep": "a rule learner",
    }
)

#: Plain words for the qualifiers of a longitudinal fit, which name each treatment and
#: censoring factor the data declares known by role and node (``known_treatment@1``), and the
#: censoring factors estimated beside declared ones (``estimated_censoring@1``).
SUPPORT_KNOWN_FACTORS: Final = "which treatment and censoring mechanisms are declared known"

#: Fit-time warnings a note already states, by that note's code: when the note prints, a
#: recorded warning whose message holds one of these phrases is left out of the Warnings
#: block, and the note prints among the warnings in its place. The phrases are filled with
#: the fit's folds (``declared``, ``used``) and mean treatment bounds (``low``, ``high``),
#: so a warning about other folds or other bounds stays.
RESTATED_WARNINGS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "folds_reduced": ("reducing n_folds from {declared} to", "to {used}: only"),
        "weights_capped": (
            "treatment probability outside the truncation bounds [{low}, {high}]",
            "values fall below the nuisance bound",
            "Cumulative mechanism truncation exceeded",
        ),
    }
)

#: The note code of a recorded fit-time warning, keyed by the warning class name.
WARNING_NOTE_CODES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "PositivityWarning": "fit_warning_positivity",
        "ConvergenceWarning": "fit_warning_convergence",
        "WeightingWarning": "fit_warning_weighting",
        "SparseInfluenceWarning": "fit_warning_sparse_influence",
        "MonteCarloWarning": "fit_warning_monte_carlo",
        "ParameterSpaceWarning": "fit_warning_parameter_space",
        "DataWarning": "fit_warning_data",
    }
)

#: Why a row is experimental, by the kind of gap its support reason names
#: (``_estimates.reason_kind``). The full summary prints the reason itself under Settings.
EXPERIMENTAL_REASONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "no_row": (
            "No validation study covers this kind of fit, so cleverly marks {names} experimental."
        ),
        "family": (
            "The validation study of this kind of fit covers other outcome types or another "
            "kind of interval, so cleverly marks {names} experimental."
        ),
        "target": (
            "cleverly marks {names} experimental, because the validation study of this kind of "
            "fit measured other estimates."
        ),
        "condition": (
            "This fit has a feature the validation study of its kind does not cover, so "
            "cleverly marks {names} experimental."
        ),
        "optimal_rule": (
            "When treatment effects are small, an interval for the value of the best rule can "
            "miss it more often than its level says, and much more often with an outcome model "
            "that picks its own terms. Nothing in the fit shows when, so cleverly marks {names} "
            "experimental."
        ),
        "theory": (
            "The method's published theory does not cover a sieve size chosen by "
            "cross-validation or a final learner you supply, so cleverly marks {names} "
            "experimental whatever a study shows."
        ),
        "learned_rule": (
            "When treatment effects are small, an interval for the value of a learned rule can "
            "miss it more often than its level says, and nothing in the fit shows when, so "
            "cleverly marks {names} experimental."
        ),
        "beside_learned_rule": (
            "cleverly gives no validated label to a fixed plan or current practice in a fit that "
            "also learns a rule, so it marks {names} experimental. A fit of that plan alone "
            "shows the plan's own label."
        ),
    }
)

SUBMODEL_ALPHA_NOTE: Final = (
    "The validation studies cover the default logistic outcome bound only, submodel_alpha='auto'."
)

#: Why a bootstrap range is a diagnostic, by its source (``bootstrap_is_diagnostic``).
BOOTSTRAP_DIAGNOSTIC: Final[Mapping[str, str]] = MappingProxyType(
    {
        "withheld": (
            "The bootstrap range of {names} is a diagnostic, not a confidence interval, as "
            "the fit withholds that interval."
        ),
        "below_floor": (
            "The bootstrap range of {names} is a diagnostic, not a confidence interval, "
            "because the fit reads fewer than {clusters} clusters, and no validation study "
            "measures a bootstrap interval at so few."
        ),
        "hidden_variance": (
            "The bootstrap range of {names} is a diagnostic. Resampling the observed rows "
            "cannot recover the variance added for outcomes the policies may have missed."
        ),
        "boundary_node": (
            "The bootstrap range of {names} is a diagnostic, not a confidence interval: every "
            "resample of rows keeps the flagged node's one value, so the bootstrap cannot see "
            "the variance that the boundary-node supplement adds."
        ),
        "declared": (
            "The bootstrap range of {names} is a diagnostic, not a confidence interval: the "
            "collaborative fit builds its treatment model from the data again on each "
            "resample, and no result shows that this range has its stated coverage."
        ),
    }
)

#: The ``weighted_population`` note of a fit whose weights a sampling design builds (X7).
WEIGHTED_POPULATION_DESIGN: Final[Mapping[str, str]] = MappingProxyType(
    {
        "two_phase": (
            "The estimate describes the whole cohort, which the two-phase design weights "
            "C / pi* represent, not the phase-two rows as drawn. "
            "result.data.weight_report() describes the weights."
        ),
        "case_control": (
            "The estimate describes the source population, at the declared case "
            "prevalence that the case-control design weights represent, not the cases and "
            "controls as drawn. result.data.weight_report() describes the weights."
        ),
    }
)
#: Appended to a quoted warning the fit raised more than once.
REPEATS: Final = " ({count} times)"

#: The samples that miss a kind of cluster with the share the cluster note prints
#: (:func:`~cleverly.inference.cluster.absent_cluster_share` at its default level).
ABSENT_SAMPLES: Final = "1 in 20"
#: The rare cells of the study clustered-site-composition: the share of clusters that respond,
#: the interval's level, its lowest coverage and the design that coverage was read at.
RARE_CLUSTER_READING: Final[Mapping[str, str]] = MappingProxyType(
    {
        "rare": "10%",
        "level": "95%",
        "coverage": "86.6%",
        "design": "26 clusters of unequal size",
    }
)
#: The clusters an estimate's interval reads, by ``SampledClusters.group``.
SAMPLED_CLUSTERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "all": "{count} sampled ones with observed outcomes",
        "arm": "{count} sampled clusters with observed outcomes in that treatment group",
        "smallest_arm": (
            "{count} sampled clusters with observed outcomes in the group that has the fewest"
        ),
        "regimen": "{count} sampled clusters with observed outcomes under the regimen",
    }
)

NOTE_TEXTS: Mapping[str, str] = MappingProxyType(
    {
        "interval_scenarios": (
            "The interval is meant to cover {level}%. Each row says how often the interval "
            "would hold the truth if these people had the average risk shown. The range gives "
            "the {range_level}% limits for simulation error among intervals shown. A low row "
            "does not say that your interval is wrong, and high rows do not say that it is right."
        ),
        "interval_assumptions": (
            "The check assumes that your models describe everyone else, that rows are "
            "independent and that no confounder is missing. If your outcome model leaves out "
            "a difference between these people and the others, the check can miss it."
        ),
        "interval_omitted": "Left out: {rows}.",
        "no_inference": (
            "No confidence interval or p-value for {names}. {reason} The {label} column is "
            "a diagnostic, not a standard error."
        ),
        "survival_selection": (
            "Each plan and time point has its own selected treatment and censoring models, so "
            "the risk curve is not forced to rise over time. The model facts above describe "
            "the selection at time {horizon}; result.selection holds every one."
        ),
        "no_inference_row": (
            "No confidence interval or p-value for {names}, marked *. {reason} Their "
            "{label}: {spreads}."
        ),
        "experimental": (
            "The numbers are computed as for a validated fit; read {what} with more caution. "
            "The full summary gives the reason."
        ),
        "cluster_population": (
            "{names}: this interval describes a population of clusters from {clusters}. A kind "
            "of cluster that makes up {share} of the clusters in the population is absent from "
            "{absent} such samples."
        ),
        "cluster_population_limit": (
            "This is not a safe limit. A more common kind can be drawn too few times, and the "
            "interval can still miss too often: in simulations where {rare} of clusters responded, "
            "{level} intervals covered as little as {coverage} ({design}). "
            "More rows in the same clusters do not help."
        ),
        "in_sample_flexible": (
            "The models were fitted and evaluated on the same rows. With flexible learners "
            "this can make the interval too narrow; cross-fitting (cross_fit=True, or "
            "CrossFitting() in a study method) gives out-of-fold predictions."
        ),
        "wide_design": (
            "The outcome model has too many columns for the rows, clusters or events it was both "
            "fitted and evaluated on, so the support label does not extend to the interval of "
            "{names}. {advice}"
        ),
        "unread_design": (
            "cleverly could not count the columns of the outcome model, which was fitted and "
            "evaluated on the same rows, so the support label does not extend to the interval of "
            "{names}. {advice}"
        ),
        "wide_design_longitudinal": (
            "An outcome or hazard model has too many columns for the rows, clusters or events it "
            "was both fitted and evaluated on, so the support label does not extend to the "
            "interval of {names}. {advice}"
        ),
        "unread_design_longitudinal": (
            "cleverly could not count the columns of the outcome or hazard models, which were "
            "fitted and evaluated on the same rows, so the support label does not extend to the "
            "interval of {names}. {advice}"
        ),
        "in_sample_flexible_bounds": (
            "Cross-fitting a continuous outcome also needs the lowest and highest values it can "
            "take, declared as q_bounds=(lower, upper). They come from how the outcome is "
            "measured, not from the smallest and largest values in the data. Without them "
            "cleverly refuses to cross-fit it."
        ),
        "weights_capped": (
            "cleverly limited the estimated treatment probabilities to [{low}, {high}] for "
            "{count} of {n} rows{split} ({reads})."
        ),
        "weights_capped_missingness": (
            "cleverly raised {share} of the estimated probabilities {what}, counted over "
            "every arm, to {bound}."
        ),
        "weights_capped_effect": (
            "Each limit caps the weight of the rows it moves. That steadies the estimate, "
            "and it can move the estimate if the true probabilities lie outside the limits. "
            "result.diagnostics.truncation_curve() shows the estimate under other limits."
        ),
        "weighted_population": (
            "The estimate describes the population that the observation weights represent, "
            "not the sample as drawn. result.data.weight_report() describes the weights."
        ),
        "t_reference": (
            "A row based on fewer than {threshold} effective clusters, in the fit or in its "
            "stratum, or decided by fewer than that many rows or clusters in a structural nested "
            "mean model, a projection or a working model, or averaged over cross-fitting folds, "
            "takes its interval and p-value from a t distribution with the degrees of freedom in "
            "the df column, which widens them. The effective count is the number of clusters "
            "with positive weight mass when their masses are equal, and fewer when the mass is "
            "concentrated in some of them. A row marked "
            "normal uses the normal distribution. The full summary gives the rule and its "
            "sources."
        ),
        "spread_scale": (
            "The std. error of {names} is on the log scale, where the interval is computed "
            "before it is turned back to the scale of the estimate."
        ),
        "interval_scale": (
            "The interval of {names} is built on the log-odds scale and turned back, so it "
            "stays inside the possible range of a proportion and need not be centred on the "
            "estimate."
        ),
        "skew_widened": (
            "The interval of {names} is built from a t distribution with the degrees of freedom "
            "in the df column, which widens it when a few rows carry most of the uncertainty, "
            "and it is widened further on the side where {cause} makes misses more "
            "likely, so it need not be centred on the estimate. The p-value is the level at "
            "which the interval would just reach the null value."
        ),
        "regret_allowance": (
            "Some intervals include an estimate of the gap between the learned rules and the "
            "best rule: {rows}. Unsettled means that the folds disagree so much that the rule "
            "could go either way."
        ),
        "regret_copied": (
            "{names}: every learned rule gave the comparator's treatment to every row, so the "
            "estimate, its std. error and its interval are zero. That says nothing about how much "
            "a better rule could gain."
        ),
        "skew_widened_large_df": (
            "The interval of {names} is widened on the side where {cause} makes misses "
            "more likely, so it need not be centred on the estimate. Its t distribution has "
            "{df_floor} or more degrees of freedom, so it is close to the normal one. The "
            "p-value is the level at which the interval would just reach the null value."
        ),
        "curve_t": (
            "The interval of {names} is built from a t distribution whose degrees of freedom "
            "fall as fewer rows carry the estimate's uncertainty (the df column shows them below "
            "{df_floor}), so it is wider than a normal interval where events are few."
        ),
        "curve_t_clusters": (
            "The interval of {names} is built from a t distribution whose degrees of freedom "
            "fall as fewer clusters carry the estimate's uncertainty (the df column shows them "
            "below {df_floor}), so it is wider than a normal interval where few clusters hold a "
            "treatment group."
        ),
        "mover": (
            "The interval of {names}, a difference of two proportions, is built from the two "
            "proportions' log-odds intervals, so it need not be centred on the estimate. The "
            "p-value is the level at which the interval would just reach the null value."
        ),
        "spread_scale_transform": (
            "The std. error of {names} is on the transformed scale, where the interval is "
            "computed before it is turned back to the scale of the estimate."
        ),
        "repeated_splits": (
            "Each row is the median over {repeats} random splits into folds, and its "
            "{spread} includes the spread between splits. Rows are combined one at a time, "
            "so a difference of two rows need not equal a third."
        ),
        "repeated_splits_mean": (
            "Each row is the mean over {repeats} random splits into folds. Each split learns "
            "its own treatment rules, so each split has its own target, and the row estimates "
            "the mean of those targets. Its {spread} starts from each observation's "
            "contribution to the estimate, averaged over the splits."
        ),
        "fold_covariance": (
            "The {spread} of {names} allows for treatment rules that change with the rows they "
            "are learned from. Without that part it would be {curves}."
        ),
        "copied_comparator": (
            "{names}: The learned rule gave the same treatment as the comparator on every row "
            "of this fit, so their difference is zero in this fit."
        ),
        "copied_comparator_stratum": (
            "{names}: The learned rule gave the same treatment as the comparator on every row "
            "of the stratum, so their difference is zero in this fit."
        ),
        "repeated_splits_mean_known": (
            "Each row is the mean over {repeats} random splits into folds. Each split learns "
            "its own treatment rules, so the learned rule's value and each difference with it "
            "have their own target in each split, and the row estimates the mean of those "
            "targets. A fixed rule's value has the same target in every split. Its {spread} "
            "starts from each observation's contribution to the estimate, averaged over the "
            "splits."
        ),
        "dose_few_rows": (
            "A few rows carry most of the uncertainty of the interval of {names}, because of a "
            "large dose weight or an uncommon or extreme outcome, so its coverage can stay "
            "below its level. More rows near the dose help; a wider bandwidth can also help, but "
            "it estimates a more smoothed mean."
        ),
        "dose_past_band": (
            "At {names} the row's own interval reaches past the simultaneous band on at least "
            "one side, because the band carries no small-sample correction. For a statement "
            "about all rows, take the further limit on each side there. For one row chosen "
            "before the fit, read its own interval."
        ),
        "simultaneous_bands": (
            "The bands cover all {count} rows at once with {level} probability; use them "
            "when you read several rows together."
        ),
        "score_unsolved": (
            "The fit did not solve its estimating equation for {names} within tolerance, so "
            "the {spread} may be wrong. result.diagnostics.score_equations() gives the "
            "numbers."
        ),
        "score_rule_unmet": (
            "The fit did not meet its declared stopping rule for {names}, so the {spread} "
            "may be off by more than the rule allows. result.diagnostics.score_equations() "
            "gives the numbers."
        ),
        "stopping_rule_plain": (
            "The fit stopped at its declared stopping rule, which leaves the estimating "
            "equation solved up to the remainder the rule allows."
        ),
        "stopping_rule": (
            "Under the declared stopping rule the estimating equation is solved up to a "
            "remainder worth {b} standard errors (on {name}). Each Wald interval and band "
            "adds the remainder of its own quantity to its half-width."
        ),
        "bootstrap_experimental": (
            "No validation study covers the bootstrap interval of {names} for this kind of "
            "fit, so cleverly marks it experimental."
        ),
        "experimental_joint_coverage": (
            "These experimental bands target {level} joint coverage across {count} rows. {reason}"
        ),
        "bands_experimental": (
            "No validation study covers the bands for this kind of fit, so cleverly marks "
            "them experimental."
        ),
        "bands_leave_out": "The bands leave out {names}, which have no interval.",
        "bands_outside_family": (
            "The bands leave out {names}, which each have an interval but lie outside the "
            "family the bands cover."
        ),
        "bands_t_reference": (
            "Each band takes the critical value's tail probability on its own Student t "
            "reference, whose degrees of freedom the df column gives; a row with few large "
            "contributions to its estimate gets a lower df and a wider band."
        ),
        "folds_reduced": (
            "The fit asked for {declared} folds and used {used}, because the rarest group "
            "or the cluster count allowed no more."
        ),
        "folds_reduced_strata": (
            "The fit asked for {declared} folds and used {used}: replicates= declares "
            "strata, so the folds deal whole PSUs within each stratum, and the smallest "
            "stratum holds {used} PSUs with positive weight. The cross-fitted estimate is "
            "this split's, so it can differ from the same fit without replicates=."
        ),
        "fit_warning": "During the fit cleverly warned: {messages}",
        "fit_warning_more": (
            "It also gave {count} more warnings of this kind; result.fit_warnings lists them."
        ),
        # The longitudinal, structural and support summaries (X89 T2).
        "in_sample_flexible_longitudinal": (
            "The models were fitted and evaluated on the same rows. With flexible learners "
            "this can make the interval too narrow; cross-fitting (n_folds of five or more, or "
            "cross_fitting=CrossFitting() on a study) gives out-of-fold predictions."
        ),
        "weights_capped_cumulative": (
            "cleverly limited the estimated probability of following plan {plan} through "
            "time {time} to [{low}, {high}] for {share} of the units still following it "
            "then{split}."
        ),
        "weights_capped_paths": (
            "The probability limits [{low}, {high}] moved {share} of the followed paths of "
            "plan {plan} that start at time {time}{split}."
        ),
        "weights_capped_cumulative_effect": (
            "A limited probability caps the weight of the unit it moves. That steadies the "
            "estimate, and it can move the estimate if the true probabilities lie outside the "
            "limits. result.diagnostics.truncation_curve(bounds) refits under other limits."
        ),
        "score_unsolved_longitudinal": (
            "At some time point the fit did not solve its estimating equation within "
            "tolerance{draw}, so the estimate and its {what} may be off. "
            "result.diagnostics.score_equations() gives each time point."
        ),
        "score_rule_unmet_longitudinal": (
            "The fit did not meet its declared stopping rule{draw}: {misses}. The estimate and "
            "its {what} may be off by more than the rule allows; "
            "result.diagnostics.score_equations() gives each time point."
        ),
        "bootstrap_bands": (
            "The bootstrap bands cover all {count} rows at once with {level} probability. They "
            "come from {replicates} resamples."
        ),
        "model_based_interval_gcomp": (
            "The interval holds only if every outcome model is correctly specified. Under a "
            "wrong model it covers the limit of that model, not the plan mean. LTMLE and SDR "
            "stay consistent when either all outcome models or all treatment and censoring "
            "models are right."
        ),
        "model_based_interval_ipw": (
            "The interval holds only if every treatment and censoring model is correctly "
            "specified. Under a wrong model it covers the limit of that model, not the plan "
            "mean. LTMLE and SDR stay consistent when either all outcome models or all "
            "treatment and censoring models are right."
        ),
        "model_based_interval_gformula": (
            "The interval holds only if every covariate model, outcome (or event-hazard) model "
            "and natural-treatment model the simulation reads is correctly specified. It "
            "includes the simulation error."
        ),
        "known_factors": (
            "The factors declared known ({factors}) use the declared probabilities and need no "
            "model."
        ),
        "working_model": (
            "Each coefficient comes from projecting the plan means onto the working model "
            "{terms} ({link} link). The coefficients are defined whether or not that model "
            "holds, and they are its causal coefficients only when it does."
        ),
        "isotonic_moves": (
            "cleverly made each curve non-decreasing, which moved {count} {levels} ({names}). "
            "The standard errors are unchanged; an interval at a moved level is valid only "
            "where the true curve strictly increases."
        ),
        "model_reliance": "{statement}",
    }
)

# ----------------------------------------------------------------- full detail

SECTION_ASSUMPTIONS: Final = "Assumptions"
SECTION_SETTINGS: Final = "Settings"
SECTION_METHOD: Final = "Method details"
SECTION_STUDY: Final = "Study description"
ASSUMPTIONS_LEAD: Final = "The estimate equals {functional} when these hold:"
ASSUMPTIONS_LEAD_GENERIC: Final = "The estimate has its causal meaning when these hold:"
#: The conditions a fit with no study adds for a partly recorded outcome.
MISSING_OUTCOME_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "outcome missing at random: whether {Y} is recorded is independent of {Y} given {A} and W",
    "recording positivity: P({Y} recorded | {A}, W) > 0 almost surely",
)
#: The conditions a fit with no study adds for a partly recorded treatment.
MISSING_TREATMENT_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "treatment missing at random: the potential outcome is independent of whether {A} is "
    "recorded given {A} and W",
    "recording positivity: P({A} = a and {A} recorded | W) > 0 almost surely for every arm a",
)
#: The conditions a fit with no study adds when it holds an intermediate at one value.
INTERMEDIATE_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "no unmeasured intermediate confounding: {Y}(a, {z}) is independent of {Z} given {A} and W",
    "intermediate positivity: P({Z} = {z} | {A} = a, W) > 0 almost surely for every arm a "
    "(for a continuous {Z}, a positive density at {z})",
)
SENSITIVITY_POINTER: Final = (
    "result.sensitivity.omitted_confounding() shows how strong an unmeasured cause would "
    "need to be to change the conclusion."
)
#: The pointer of a fit whose bound answers for one named row at a time.
SENSITIVITY_POINTER_ONE_ROW: Final = (
    "result.sensitivity.omitted_confounding(estimand=...) shows, for one row at a time, how "
    "strong an unmeasured cause would need to be to change the conclusion."
)
#: The Method details line of a learned-rule fit with fixed rules beside it (X11 (c)).
LEARNED_RULE_KNOWN_REGIMES: Final = (
    "Fixed rules beside the learned one: {names}. Each is estimated on the same folds with "
    "the same models, and its target does not depend on the data. {contrast} The interval "
    "of each difference uses the correlation between the two estimates, measured on the "
    "same rows. The bound on unmeasured confounding runs for each value, not for a "
    "difference."
)
#: How a learned-rule fit's contrasts read, keyed by whether ``reference=`` names the rule.
LEARNED_RULE_CONTRAST_DIRECTION: Final[Mapping[bool, str]] = MappingProxyType(
    {
        False: "Each difference is the learned rule's value minus the fixed rule's.",
        True: "Each difference is the fixed rule's value minus the learned rule's.",
    }
)
NO_PROTOCOL: Final = "No study protocol was recorded."

# ----------------------------------------------------------------- internals

#: Words that name the package's internals rather than the analysis. No summary prints
#: them, at either detail (Eric, 2026-10-24: "dont include library arcana like hashes etc
#: - just the parts relevant to the analysis"). The contract test reads this list.
INTERNAL_TERMS: Final[tuple[str, ...]] = (
    "fluctuation",
    "iterative",
    "pooled",
    "fingerprint",
    "schema",
    "nuisance",
    "registry",
    "rung",
    "cache",
    "targeting",
    "submodel",
    "Levy",
    "run_id",
    "docs/roadmap.md",
    "clever covariate",
    "Kish",
)

# ----------------------------------------------------------------- checks (T3)

#: Header labels of the check and refutation summaries.
RESULT: Final = "Result"
ESTIMATE_TESTED: Final = "Estimate tested"
TESTS_RUN: Final = "Tests run"
REPEATS_PER_TEST: Final = "Repeats per test"
UNITS_REFUTED: Final = "Units refuted"
HEADER_LABELS = HEADER_LABELS | {
    RESULT,
    ESTIMATE_TESTED,
    TESTS_RUN,
    REPEATS_PER_TEST,
    UNITS_REFUTED,
}

#: The notes of a refutation report: one per test, a warning when that test failed.
T3_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "test_placebo": "note",
        "test_random_common_cause": "note",
        "test_subset": "note",
        "test_negative_control_outcome": "note",
        "test_dummy_outcome": "note",
        "test_simulated_outcome": "note",
        "test_bootstrap_measurement_error": "note",
        "test_bootstrap_stability": "note",
        "test_plasmode": "note",
        "test_future_treatment": "note",
        "test_reassignment": "note",
        "refit_failures": "warning",
        "refit_spread_diagnostic": "warning",
        "ratio_scale": "note",
        "sampled_refutation": "warning",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_NOTE_CODES})

T3_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "refutation_test": (
            "{name}: {purpose}{conditions} For this kind of fit the test {evidence}."
        ),
        "refit_failures": (
            "{failed} of {total} repeats of the {name} test failed and are left out of its "
            'row; report.draws_frame("{test}") lists why.'
        ),
        "refit_spread_diagnostic": (
            "The refits of {names} have no valid standard error, only a plug-in diagnostic, "
            "so their statistics read the {label}."
        ),
        "ratio_scale": "For a ratio, {parts}.",
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_NOTE_TEXTS})

#: What a check found, in the words every check summary prints for it: in the ``Result``
#: header fact and in a table's ``result`` column. The keys are what the code decides.
CHECK_RESULTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "passed": "passed",
        "failed": "failed",
        "descriptive": "no pass or fail",
        "no_confident_fail": "no confident fail",
        "no_verdict": "no verdict",
        "warning": "needs attention",
    }
)

#: Plain evidence words for each refutation evidence level (X89 plan 6.6), as a verb phrase
#: that completes "For this kind of fit the test ...". A pass or fail needs the third or
#: fourth level (``validation/refute.py``).
EVIDENCE_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "L0": "gives a description only, with no pass or fail",
        "L1": (
            "compares the refits with a stated reference, but how often it fails a correct "
            "fit is not measured, so it gives no pass or fail"
        ),
        "L2": (
            "gives a pass or fail backed by an exact reference or by a simulation study of "
            "this kind of fit"
        ),
        "L3": (
            "gives a pass or fail backed the same way, with an external package's result beside it"
        ),
        "withheld": "is studied, but gives no pass or fail here because {reason}",
        "studied": "is studied, but gives no pass or fail on this report",
        "not_run": "gives no pass or fail, because no refit ran",
        "fail_only": (
            "reports a confident fail or nothing, never a pass, and here no reading is "
            "confidently outside its band"
        ),
        "fail_only_failed": (
            "reports a confident fail or nothing, never a pass, and here a reading is "
            "confidently outside its band"
        ),
        "fail_only_withheld": (
            "reports a confident fail or nothing, and gives neither here because {reason}"
        ),
    }
)

#: Each refutation test by what it does, for the ``test`` column.
REFUTATION_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "placebo": "shuffled treatment",
        "random_common_cause": "added noise column",
        "subset": "random subsamples",
        "negative_control_outcome": "negative-control outcome",
        "dummy_outcome": "noise outcome",
        "simulated_outcome": "simulated outcome",
        "bootstrap_measurement_error": "measurement error",
        "bootstrap_stability": "bootstrap stability",
        "plasmode": "plasmode outcome",
        "future_treatment": "future treatment",
        "reassignment": "reassigned treatment",
    }
)

#: What cleverly does in each refutation test, the lead of that test's note. ``{null}`` is
#: the value the test expects with no effect, read from the test itself.
REFUTATION_PURPOSES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "placebo": (
            "cleverly replaces the treatment with a shuffled or independently drawn copy, so "
            "the treatment has no effect and the estimate should be about {null}."
        ),
        "random_common_cause": (
            "cleverly adds a column of pure noise to the adjustment set, so the estimate "
            "should barely move."
        ),
        "placebo_band_position": (
            "cleverly replaces the treatment with placebo doses that keep to their declared "
            "bands and do not read the outcome, so the treatment has no effect and the estimate "
            "should be about {null}."
        ),
        "random_common_cause_baseline_and_visits": (
            "cleverly adds a column of pure noise at baseline and another at each visit, so the "
            "estimate should barely move."
        ),
        "random_common_cause_unrecorded": (
            "cleverly adds pure noise to the adjustment set, so the estimate should barely move. "
            "This report does not record whether each visit took a noise column too."
        ),
        "subset": (
            "cleverly refits on random subsamples of the rows. If the standard error is "
            "right, the refits spread about as much as the expected SD."
        ),
        "negative_control_outcome": (
            "cleverly refits with the control outcome you gave, which you assume the "
            "treatment cannot affect, so the estimate should be about {null}."
        ),
        "dummy_outcome": (
            "cleverly replaces the outcome with random noise unrelated to the treatment and "
            "the covariates, so the true effect is known, and checks {readings} against it."
        ),
        "simulated_outcome": (
            "cleverly replaces the outcome with one simulated from the process you declared, "
            "with a known effect, and checks {readings} against it."
        ),
        "plasmode": (
            "cleverly resamples your covariates, draws treatment from a frozen treatment "
            "model and the outcome from the process you declared, with a known effect, and "
            "checks {readings} against it."
        ),
        "reassignment": (
            "cleverly keeps your rows and outcomes, draws a new treatment from a propensity "
            "model fitted to yours, fills in each row's other outcome from a reference effect, "
            "refits your pipeline on every draw, and checks {readings} against the exact truth."
        ),
        "bootstrap_measurement_error": (
            "cleverly resamples the rows, adds the measurement error you declared to "
            "{variables}, and refits."
        ),
        "bootstrap_stability": (
            "cleverly resamples units, keeping their folds, and refits, to show how far the "
            "estimate moves."
        ),
        "placebo_not_run": (
            "cleverly would replace the treatment with a shuffled copy, but runs no refit here."
        ),
        "future_treatment": (
            "cleverly estimates the effect of a later treatment on a control you measured "
            "before it, which the later treatment cannot cause, so the estimate should be "
            "about {null}."
        ),
    }
)

#: Plain names of a refutation statistic, keyed by the test's ``statistic_name`` or the
#: label of one of its extra numbers.
STATISTIC_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "t": "t of the refits against {null}",
        "z": "z of the estimate against {null}",
        "scatter ratio rho": "spread ratio (refit SD / expected SD)",
        "paired shift in standard errors": "shift, in std. errors",
        "paired shift in plug-in standard errors": "shift, in plug-in SEs (diagnostic)",
        "mean reported SE over SD of the draws": "mean std. error / refit SD",
        "mean plug-in SE over SD of the draws": "mean plug-in SE (diagnostic) / refit SD",
        "spread of the paired differences (SE units)": "SD of the shifts, in std. errors",
        "spread across seeds with no noise column (SE units)": (
            "SD across seeds without noise, in std. errors"
        ),
        "shift against the original fit": "shift from the original fit",
        "standardized bias": "standardized bias",
        "bias": "std. bias",
        "se_ratio": "SE ratio",
        "coverage": "coverage",
        "original estimate": "original estimate, ranked among the draws",
    }
)

#: The reading sentence of a refutation report, by its result.
REFUTATION_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "passed": "Every test that gives a pass or fail passed.",
        "failed": (
            "{names} failed. A failure points to the kind of defect the test is built to "
            "find, but a correct fit also fails by chance, at about the rate its evidence "
            "measured or its exact reference sets; the note for each test says what it "
            "can show."
        ),
        "descriptive_all": (
            "No test failed, and none of the {n} tests gives a pass or fail for this kind of fit, "
            "so compare each mean with the expected column."
        ),
        "descriptive_one": (
            "The test gives no pass or fail for this kind of fit, so compare its mean with "
            "the expected column."
        ),
        "descriptive_both": (
            "No test failed, and neither test gives a pass or fail for this kind of fit, so "
            "compare each mean with the expected column."
        ),
        "descriptive_some": (
            "No test failed. {k} of the {n} tests {verb} no pass or fail for this kind of "
            "fit, so compare their means with the expected column."
        ),
        "no_confident_fail": (
            "No reading is confidently outside its band. This check never reports a pass."
        ),
        "no_confident_fail_named": (
            "The {names} check shows no reading confidently outside its band, and it never "
            "reports a pass."
        ),
        "no_verdict_one": (
            "The check gives no verdict for this fit, so compare its readings with their bands."
        ),
        "no_verdict_named": (
            "The {names} check gives no verdict for this fit, so compare its readings with "
            "their bands."
        ),
    }
)

#: The outcome processes a generated-outcome test can declare, in plain words, keyed by the
#: process's ``name``.
PROCESS_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "gaussian_independent_noise": "Gaussian noise unrelated to the data",
        "gaussian_adjustment_dependent": "a Gaussian outcome built from your covariates",
        "bernoulli_adjustment_dependent": "a binary outcome built from your covariates",
        "bounded_beta_adjustment_dependent": "a bounded outcome built from your covariates",
        "logistic_hazard": "event times from a logistic hazard",
        "multinomial_hazard": "competing event times from a multinomial hazard",
    }
)

#: What a generated-outcome test reads, by reading name, for its note.
READING_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {"bias": "the bias", "se_ratio": "the std. error", "coverage": "the coverage"}
)

#: The two parts of the ``ratio_scale`` note, each naming the tests it applies to.
RATIO_GEOMETRIC: Final = "the mean of the {names} is the geometric mean of the refits"
RATIO_LOG: Final = "the SD of the {names} is on the log scale"

#: How a resampling test drew its rows, by the report's ``resampling``.
REFIT_RESAMPLING_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {"iid": "rows resampled one at a time", "cluster": "whole clusters resampled"}
)

#: Section titles of a refutation report's full detail.
SECTION_COMPARED: Final = "What each test was compared with"
SECTION_DRAWS: Final = "Repeats"
SECTION_SAMPLE: Final = "Sampled analysis"
REFUTATION_TITLE: Final = "Refutation tests"
STATISTICS_TITLE: Final = "Test statistics"
READINGS_TITLE: Final = "Readings against their allowed bands"

# ------------------------------------------- checks (T3): equations solved, DR-TMLE corrections

#: Header labels of the equation and correction checks.
EQUATIONS: Final = "Equations"
ALLOWED_ERROR: Final = "Allowed error"
PREDICTIONS: Final = "Predictions"
HEADER_LABELS = HEADER_LABELS | {EQUATIONS, ALLOWED_ERROR, PREDICTIONS}

#: The notes of the equation check (``ScoreCheck``) and the correction check
#: (``CorrectionCheck``).
T3_EQUATION_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "identity_failure": "warning",
        "row_not_converged": "warning",
        "equations_only": "note",
        "dr_curve": "note",
        "natural_course_no_equation": "note",
        "held_to_nothing": "note",
        "correction_rows": "note",
        "default_bar": "note",
        "correction_scale": "note",
        "theorem_in_sample": "note",
        "theorem_cross_fitted": "note",
        "cap_active": "note",
        "unsolved_guard": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_EQUATION_NOTE_CODES})

T3_EQUATION_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "identity_failure": (
            "{count} of the failed rows {verb} two computations of the same expression, "
            "and they disagree. That is a defect in cleverly, not in your data; please "
            "report it. Running the correction step longer will not fix it."
        ),
        "row_not_converged": "{sentences}",
        "equations_only": (
            "This fit reports no interval, so the check verifies the equations only. {reason}"
        ),
        "dr_curve": (
            "The standard error comes from the doubly robust estimator's own curve. Under "
            "the method's conditions its interval is valid; with one of the two models wrong "
            "it holds only in the cases cleverly.estimators.drtmle lists."
        ),
        "held_to_nothing": "Rows marked described are held to no allowed error: {reasons}",
        "natural_course_no_equation": (
            "{name} has no equation the correction step solves: its value is the mean of the "
            "observed outcome, which uses no treatment model, so only its estimate's equation "
            "({estimand}) is checked."
        ),
        "correction_rows": (
            "In the corrections table, a size row holds the mean of a DR-TMLE correction to "
            "its allowed error, and an identity row checks that the value the correction "
            "step solved equals the value the standard error uses."
        ),
        "default_bar": (
            "The declared rule judges only the equations it stopped; {names} {verb} held to "
            "the default allowed error, {allowed}."
        ),
        "correction_scale": (
            "{scale}A correction is allowed an error of {threshold}, and a solved value and "
            "the value the standard error uses must agree to within {identity}."
        ),
        "theorem_in_sample": (
            "No cap binds, so this in-sample fit is the estimator the DR-TMLE theorem "
            "covers, under the theorem's conditions."
        ),
        "theorem_cross_fitted": (
            "No cap binds, so this fit uses the theorem's construction, but the theorem does "
            "not cover cross-fitted (out-of-fold) predictions."
        ),
        "cap_active": (
            "A cap is active ({which}). Simulation studies support such fits, but the "
            "theorem does not cover them. This is not a failure, and the result above does "
            "not read it."
        ),
        "unsolved_guard": (
            "The {equations} {verb} not among the equations this fit's guard= solves, so the "
            "reported standard error does not subtract {pronoun}; {rows} a description, "
            "held to nothing."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_EQUATION_NOTE_TEXTS})

#: Plain names of the equations a fit solves, keyed by the group or estimand name the
#: equation check's rows carry. An estimand alias the caller chose prints as written.
EQUATION_GROUPS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "mean": "outcome means",
        "regime": "rule means",
        "msm": "projection",
        "mtp": "shifted-treatment mean",
        "effect_modification": "conditional-contrast projection",
        "effect_modification_ratio": "log-ratio conditional-contrast projection",
        "effect_modification_ratio_strata": "log-ratio conditional-contrast projection by stratum",
    }
)

#: Plain names of the parts of an equation, keyed by the qualifier in a row name.
EQUATION_PARTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "mechanism": "treatment model",
        "reduced": "reduced regression",
        "strata": "strata",
        "D*_Q": "outcome correction",
        "D*_Y": "outcome correction",
        "D*_g": "treatment correction",
        "D*_A": "treatment correction",
        "D*_M": "recording correction",
        "point_correction": "total correction",
        "nearest_distance": "distance",
    }
)

#: What each row of the equation check's corrections table checks, for its ``check``
#: column, keyed by the row's ``kind``.
CORRECTION_ROW_KINDS: Final[Mapping[str, str]] = MappingProxyType(
    {"correction": "size", "identity": "identity", "diagnostic": "described"}
)

#: The ``Allowed error`` fact of the equation check, by the rule the fit declared.
ALLOWED_RELATIVE: Final = "{tolerance:g} x SE / sqrt(n)"
ALLOWED_DECLARED: Final = "{rule} rule"

#: Why a step of the correction stopped short, keyed by the code the step records.
STEP_FAILURES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "max_iter_reached": "it reached its iteration limit",
        "nonfinite_step": "a step gave a value that is not finite",
        "line_search_exhausted": "no step size reduced the error",
        "singular_hessian": "the step's curvature matrix was singular",
        "bounds_pinned": "too many predictions sat at the ends of the outcome range",
        "separation_suspected": (
            "its step size grew without limit, the sign of treatment groups that the "
            "covariates separate almost perfectly"
        ),
        "bound_excludes_data": "the outcome bound excludes some of the data",
        "newton_stalled": "its last steps stopped reducing the error",
        "cell_separated": (
            "a hazard could solve its equation only at zero or one, outside its bound, as "
            "when one group of rows held no event of a cause, or only such events"
        ),
    }
)

#: The sentences of the ``row_not_converged`` note, one per finding.
ROW_STOPPED: Final = "{name}: the correction step stopped because {reason}."
ROW_FOLDS: Final = "{name}: {failed} of {total} folds did not converge."
ROW_CONDITION: Final = (
    "{name}: the step's curvature matrix has condition number {condition}, so the step "
    "size is barely determined and a solved equation may still be fragile."
)

#: Why a diagnostic row of the equation check is held to nothing.
HELD_UNSOLVED: Final = "{names} {verb} not among the equations this fit's guard= solves"
HELD_BY_RULE: Final = (
    "{names} restate{s} outcome equations that the reduced-regression row judges by the "
    "declared stopping rule"
)
HELD_SUBTRACTED: Final = (
    "a total is the treated group's mean correction minus the reference group's, and the estimate "
    "already subtracts the totals, solved jointly into coefficients, so no size here is an error"
)
HELD_DISTANCE: Final = (
    "a distance is the largest gap, over a group's rows with positive weight, between a row's "
    "probability and the nearest one the extra regression was fitted on"
)

#: The reading sentence of the equation check, by its result.
EQUATION_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "passed": (
            "The correction step solved every estimating equation to within its allowed "
            "error. That is needed for the {spread} to describe this estimate, but solving "
            "them does not show that the {spread} is right."
        ),
        "passed_declared": (
            "The correction step met its declared stopping rule on every equation it judges "
            "by that rule; those equations are solved to the rule's bound, not to machine "
            "precision."
        ),
        "failed": (
            "{count} of {total} equations {verb} not solved within {its} allowed error "
            "({names}), so the {spread} may be wrong."
        ),
        "failed_rule": (
            "The correction step did not meet its declared stopping rule on {names}, so the "
            "{spread} may be off by more than the rule allows."
        ),
        "none": "This fit reports no estimating equations.",
        "failed_identity": (
            "Two computations of the same expression disagree ({names}), so the {spread} "
            "does not describe this estimate."
        ),
    }
)

#: Plain names of the caps the DR-TMLE contract reads, keyed by the names
#: ``CorrectionCheck.truncations_active`` returns.
CAP_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "g-hat at the initial fit": "the initial treatment model",
        "pi-hat at the initial fit": "the initial recording model",
        "g* at the exit": "the treatment model at the end",
        "pi* at the exit": "the recording model at the end",
        "g_r1": "the reduced regression",
        "gamma_a / gamma_m": "the reduced regressions",
    }
)

#: The reading sentence of the correction check, by its result.
CORRECTION_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "subtracted": (
            "Each total is the treated group's mean correction minus the reference group's. The "
            "estimate subtracts the totals after one joint solve, so a coefficient's change can "
            "depend on several totals. The standard error's curve subtracts each row's own part "
            "in the same way."
        ),
        "passed": (
            "Every correction is a negligible mean of the same expression the correction "
            "step solved."
        ),
        "passed_partial": (
            "Every correction this fit solves is a negligible mean of the same expression "
            "the correction step solved; the others are described only."
        ),
        "none": "This fit reports no corrections.",
        "identity": (
            "{count} identity {checks} failed: a solved value and the value the standard "
            "error uses differ. That is a defect in cleverly, not in your data, and the "
            "standard error does not describe this estimate."
        ),
        "correction": (
            "{count} {corrections} above the allowed error at the fit's final state, so the "
            "standard error may be wrong."
        ),
    }
)

#: The first sentence of the ``correction_scale`` note, when the fit rescaled its outcome.
RESCALED: Final = (
    "Corrections are on the outcome's own scale, {scale} times the scale they were solved on. "
)

#: The ``Predictions`` fact of the correction check.
PREDICTION_WORDS: Final[Mapping[bool, str]] = MappingProxyType(
    {True: "cross-fitted", False: "in-sample"}
)

#: A line of the correction check's full detail, one per split.
CORRECTION_MARGINS: Final = (
    "{split}the cap binds on {clipped} of {n} rows at the end; the treatment model comes "
    "within {margin} of its limits{observation}{reduced}."
)
CORRECTION_REDUCED_MARGIN: Final = ", and the reduced {regression} within {reduced}"

#: Titles of the equation and correction checks and their full-detail sections.
EQUATION_TITLE: Final = "Check of the estimating equations"
STEP_EQUATIONS_TITLE: Final = "Equations the correction step solves"
CORRECTIONS_TITLE: Final = "DR-TMLE corrections"
ESTIMATE_EQUATIONS_TITLE: Final = "Each estimate's equation"
CORRECTION_TITLE: Final = "Check of the DR-TMLE corrections"
SECTION_DETAILS: Final = "Details"


# -------------------------------------- checks (T3): influence measures, observation weights

#: Header labels of the influence report and the weight report.
ESTIMATES_MEASURED: Final = "Estimates"
WEIGHT_COLUMN: Final = "Weight column"
WEIGHT_KIND: Final = "Weight type"
WEIGHTS_TREATED: Final = "Treated as"
EFFECTIVE_ROWS: Final = "Effective rows"
HEADER_LABELS = HEADER_LABELS | {
    ESTIMATES_MEASURED,
    WEIGHT_COLUMN,
    WEIGHT_KIND,
    WEIGHTS_TREATED,
    EFFECTIVE_ROWS,
}

#: The notes of the influence report (``InfluenceReport``) and the weight report
#: (``WeightReport``).
T3_SPREAD_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "influence_terms": "note",
        "cluster_unit": "note",
        "sparse_warning_pointer": "note",
        "weights_population": "note",
        "weights_fixed": "note",
        "weights_estimated": "note",
        "zero_weights": "note",
        "outcome_adaptive_weighted": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_SPREAD_NOTE_CODES})

#: The sentence on survey designs that both weight notes end with.
_DESIGN_SENTENCE: Final = (
    "Stratification and finite-population corrections are ignored, which is conservative; "
    "a multi-stage design must give its sampling units with id=."
)

T3_SPREAD_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "influence_terms": (
            "Each estimate is an average of one contribution per {unit}. Effective {units} is "
            "how many equal contributions would give the same spread; it is the {units} over "
            "the contributions' kurtosis. Skewness measures their asymmetry, which a "
            "symmetric shape lacks. SE uncertainty "
            "is the relative standard deviation of the variance estimate. Coverage loss is "
            "predicted from the shape for the {level}% interval: positive means the interval "
            "covers less than its level, negative more."
        ),
        "cluster_unit": (
            "The fit has clusters, so each measure reads the sum of each cluster's "
            "contributions and counts clusters, not rows."
        ),
        "sparse_warning_pointer": (
            "The fit's warning names the interval to prefer for this kind of fit."
        ),
        "weights_population": (
            "An estimate on these weights describes the population they represent: each row "
            "counts in proportion to its weight, not once."
        ),
        "weights_fixed": (
            "The standard error treats the weights as fixed known numbers. " + _DESIGN_SENTENCE
        ),
        "weights_estimated": (
            "The weights were declared estimated, so an interval a fit reports treats the "
            "fitted weights as known. For weights fitted by maximum likelihood in a correct "
            "selection model that is conservative for the whole population; for calibrated, "
            "raked or trimmed weights there is no general guarantee. The bootstrap "
            "(n_bootstrap=) does not close the gap: it resamples rows and keeps the weights "
            "it was given. A DRTMLE fit with a non-empty guard, and an AdaptiveIPTW fit with "
            "a known treatment mechanism, show an interval on estimated weights under the "
            "experimental label. " + _DESIGN_SENTENCE
        ),
        "zero_weights": (
            "{count} rows carry zero weight: they do not enter the estimate but count "
            "toward the rows."
        ),
        "outcome_adaptive_weighted": (
            "An outcome-adaptive C-TMLE fit reports no standard error on weighted data. "
            "Under the default per-arm design, its diagnostic standard error reads the curve "
            "of {source}, which is not the efficient one."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_SPREAD_NOTE_TEXTS})

#: The source the ``outcome_adaptive_weighted`` note cites.
CTMLE_CURVE_SOURCE: Final = "Benkeser, Cai and van der Laan (2020), Theorem 1"

#: Titles of the influence report, its table and its full-detail sections.
INFLUENCE_TITLE: Final = "How single {units} move the estimate"
INFLUENCE_DEFINITIONS: Final = "How these are measured"
INFLUENCE_BOOTSTRAP: Final = "Bootstrap shape"
INFLUENCE_KURTOSIS: Final = "Kurtosis of each estimate"

#: A line of the kurtosis section, one per estimate. The table leaves kurtosis out: it is
#: the units over the effective units.
INFLUENCE_KURTOSIS_LINE: Final = "{name}: {kurtosis}"

#: The definitions the influence report's full detail prints, one line each.
INFLUENCE_DEFINITION_LINES: Final[tuple[str, ...]] = (
    "effective {units}: (sum of squared contributions)^2 / sum of fourth powers, which is "
    "the {units} divided by the kurtosis",
    "skewness: third central moment over the second to the power 1.5",
    "kurtosis: fourth central moment over the second squared (3 for a normal shape)",
    "SE uncertainty: sqrt((kurtosis - 1) / {units}), the relative standard deviation of the "
    "variance estimate; the fit warns above {threshold}",
    "coverage loss: the second-order Edgeworth term of the studentized statistic "
    "(Hall 1992), positive for a predicted shortfall",
)

#: A line of the bootstrap section, one per estimate with an attached bootstrap.
INFLUENCE_BOOTSTRAP_LINE: Final = "{name}: bias correction {z0}, acceleration {acceleration}"

#: The flag column of the influence report.
INFLUENCE_FLAG: Final = "noisy"

#: The reading of the influence report.
INFLUENCE_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "none": (
            "No estimate's standard error is itself noisy: every SE uncertainty is at most "
            "{threshold}, the value that triggers the warning."
        ),
        "one": (
            "{names}: the variance estimate is itself noisy (relative SD {value}, above the "
            "{threshold} that triggers the warning), so a Wald interval can miss its level."
        ),
        "several": (
            "{names}: each variance estimate is itself noisy (relative SD up to {value}, "
            "above the {threshold} that triggers the warning), so a Wald interval can miss "
            "its level."
        ),
        "empty": "This fit reports no estimate with a curve, so there is nothing to measure.",
    }
)

#: Titles of the weight report and its full-detail section.
WEIGHT_TITLE: Final = "Observation weights"
WEIGHT_ESTIMAND: Final = "Estimand"

#: The ``Treated as`` fact of the weight report.
WEIGHT_TREATMENT: Final[Mapping[bool, str]] = MappingProxyType({True: "estimated", False: "fixed"})

#: The rows of the weight report's table, in printed order.
WEIGHT_MEASURES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "design_effect": "design effect",
        "min_ratio": "smallest weight / mean",
        "max_ratio": "largest weight / mean",
        "cv": "variation (CV)",
        "top_1pct": "share held by the top 1%",
        "top_5pct": "share held by the top 5%",
        "n_zero": "rows with zero weight",
    }
)

#: The reading of the weight report.
WEIGHT_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "constant": "The weights are constant, so the fit is the unweighted one.",
        "dominant": (
            "The weights dominate: the effective rows are under 1/{limit:g} of the rows, so "
            "estimates rest on a few heavily weighted rows and the interval's large-sample "
            "argument works from that smaller number."
        ),
    }
)

#: The full-detail estimand lines of the weight report.
WEIGHT_ESTIMAND_LINES: Final[tuple[str, ...]] = (
    "Estimand: the requested causal parameter in the weight-tilted population "
    "dP_w = w dP / E[w], estimated on the weighted sample (weighted model fits, a weighted "
    "correction step and a weighted plug-in).",
    "Standard errors: the influence curve (w / E[w]) times the efficient influence function "
    "of that parameter, which is its efficient influence function when the weights are "
    "observed data.",
)


# ------------------------------------------- checks (T3): outcome and treatment models

#: Header labels of the model check.
SPLIT_SHOWN: Final = "Split shown"
HEADER_LABELS = HEADER_LABELS | {SPLIT_SHOWN}

#: The notes of the model check (``NuisanceDiagnostics``). Each finding the code makes has
#: its own warning; the ``findings`` property keeps the sentences as data.
T3_MODEL_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "separation": "warning",
        "recording_separation": "warning",
        "calibration_finding": "warning",
        "mean_only": "warning",
        "weak_outcome_model": "warning",
        "weak_treatment_model": "note",
        "calibration": "note",
        "collaborative_model": "note",
        "declared_treatment": "note",
        "classifier_ratio": "note",
        "fit_status": "note",
        "selection": "note",
        "split_ratio": "note",
        "representer": "note",
        "representer_flag": "warning",
        "representer_only": "note",
        "inverse_weight_finding": "warning",
        "inverse_weight": "note",
        "inverse_weight_cannot_show": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_MODEL_NOTE_CODES})

T3_MODEL_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "separation": (
            "The treatment model separates the arms almost perfectly (AUC {auc}). That "
            "signals an overlap problem, not a good fit."
        ),
        "recording_separation": (
            "The recording model predicts almost perfectly (AUC {auc}): some units had almost "
            "no chance of a recorded outcome, so their weights are extreme. See "
            "result.diagnostics.support()."
        ),
        "calibration_finding": (
            "The {model}'s out-of-fold predictions are {direction} than the observed {observed} "
            "(calibration slope {slope}, {level} interval {low} to {high}{extra}).{noise} "
            "Review the learner before you change the model."
        ),
        "mean_only": (
            "The {model} put {share} of its weight on the overall mean: no candidate beat "
            "predicting the average."
        ),
        "weak_outcome_model": (
            "The outcome model explains little of the outcome (R squared {r2}), so the estimate "
            "behaves like inverse-probability weighting and is correspondingly noisy."
        ),
        "weak_treatment_model": (
            "The treatment model predicts treatment barely better than chance (AUC {auc}). If "
            "the model captures how treatment was assigned, treated and untreated rows look "
            "alike on these covariates, which favours overlap."
        ),
        "calibration": "{sentences}",
        "collaborative_model": (
            "The treatment model here is the one the collaborative search chose, so its "
            "metrics describe that working model, not treatment given all covariates."
        ),
        "declared_treatment": (
            "The treatment probabilities were declared, not fitted, so the treatment rows "
            "compare the declaration with the treatment each row received."
        ),
        "classifier_ratio": (
            "The policy weights come from a classifier that tells each row's policy dose from "
            "its observed dose, so the fit has no separate treatment model to check here."
        ),
        "fit_status": "{sentences}",
        "selection": "{sentence}",
        "split_ratio": (
            "Each split fits its own models. The SD between splits and the reported {label} "
            "are on the estimate's inference scale (the log scale for a ratio); their ratio "
            "is a description, and no threshold applies."
        ),
        "representer": (
            "The Riesz representer, the weight on each stage's residual, is described in "
            "representer_frame(), one row per member and stage: its largest weight is {largest} "
            "and its smallest effective sample share {share}."
        ),
        "representer_flag": "{sentences}",
        "representer_only": (
            "A direct Riesz representer is learned without a treatment, censoring or "
            "missingness model, so none is listed; representer_frame() describes the weights."
        ),
        "inverse_weight_finding": "{sentences}",
        "inverse_weight": "{sentences}",
        "inverse_weight_cannot_show": "{sentences}",
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_MODEL_NOTE_TEXTS})

#: Sentences of the ``inverse_weight_finding`` warning, one per member that is a finding.
WEIGHT_FINDING: Final = (
    "The {model}'s inverse weights are not calibrated within groups of its score (Wald "
    "{statistic} on {df} groups, p-value {p}{by}, below the family level {level}){where}. "
    "Review the learner before you change the model."
)
WEIGHT_FINDING_WHERE: Final = "; the largest departure, z {z}, is at scores {lower} to {upper}"
WEIGHT_CONTRADICTION: Final = (
    "The {model}'s score is 0 or 1 at {count} rows whose observed level it rules out, so it "
    "cannot be the probability of that level. Review the learner before you change the model."
)

#: Sentences of the ``inverse_weight`` note.
WEIGHT_METHOD: Final = (
    "The inverse-weight rows test whether one over each score is calibrated within groups of "
    "that score: in each group the weighted mean of the level's indicator over the score, "
    "minus {one}, is {zero} when it is. The error column is the binned chi-square calibration "
    "error and null is its expected value when the score is calibrated; neither is tested."
)
WEIGHT_FAMILY: Final = (
    "A finding needs a p-value below {level}, a Bonferroni level over {family} tested "
    "{models}, the calibration slopes and the inverse-weight rows together."
)
WEIGHT_REDRAW: Final = (
    "The p-values count the redraws of each level's indicator from its score, {draws} per "
    "model, whose statistic reaches the observed one (resolution {resolution}, seed {seed}; "
    "pass the seed to inverse_weight_calibration as random_state= to replay them)."
)
WEIGHT_CHI_SQUARE: Final = (
    "The p-values use the chi-square reference with the within-cluster term, because "
    "independent redraws would ignore the dependence within a cluster."
)
WEIGHT_REPLICATE: Final = (
    "The p-values use the replicate variance of the design and an F reference on its degrees "
    "of freedom, because independent redraws would ignore the sampling design."
)
WEIGHT_TWO_PHASE: Final = (
    "The p-values use the chi-square reference of the augmented two-phase moment, whose "
    "variance adds the phase-two sampling term to the indicator's, because the phase-two rows "
    "alone do not stand for the cohort."
)
WEIGHT_CASE_CONTROL_BOOTSTRAP: Final = (
    "The p-values use a bootstrap-t reference that resamples within the outcome strata, or "
    "whole matched sets, because the case-control rows were sampled on the outcome."
)
WEIGHT_CASE_CONTROL_SANDWICH: Final = (
    "The p-values use the chi-square reference of the stratified case-control sandwich, "
    "because the case-control rows were sampled on the outcome."
)
WEIGHT_NO_REFERENCE: Final = "The statistics carry no p-value: draws=0 was passed."
WEIGHT_BY: Final[Mapping[str, str]] = MappingProxyType(
    {
        "redraw": " by {draws} redraws",
        "chi_square_clustered": " by the chi-square reference",
        "chi_square_large": " by the chi-square reference above the redraw cap",
        "endpoint_redraw": " by {draws} endpoint redraws",
        "replicate_f": " by the replicate F reference",
        "chi_square_two_phase": " by the two-phase chi-square reference",
        "case_control_bootstrap": " by {draws} case-control bootstrap-t replicates",
        "case_control_sandwich": " by the case-control sandwich chi-square reference",
    }
)
WEIGHT_REFERENCE_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "redraw": "redraws",
        "chi_square_clustered": "chi-square, clustered",
        "chi_square_large": "chi-square, above the cap",
        "endpoint_redraw": "endpoint redraws",
        "replicate_f": "replicate F",
        "chi_square_two_phase": "chi-square, two-phase",
        "case_control_bootstrap": "case-control bootstrap-t",
        "case_control_sandwich": "chi-square, case-control sandwich",
    }
)
WEIGHT_UNTESTED: Final = "The {model}'s inverse weights are not in the family: {reason}."
WEIGHT_NOT_PSD: Final = (
    "The {model}'s inverse weights stay in the family with no finding: {reason}."
)
WEIGHT_DECLARED: Final = (
    "The declared treatment probabilities are tested against the treatment each row received, "
    "on every fit, because nothing was fitted."
)
WEIGHT_CLIPPED: Final = (
    "The bound [{low}, {high}] moved {share} of the {model}'s rows; the clipped column gives "
    "the share."
)
WEIGHT_ABSENT: Final = "The {model} has no inverse-weight row: {reason}."

#: Table title and columns of the inverse-weight rows.
WEIGHT_TABLE: Final = "Inverse-weight calibration"
WEIGHT_COLUMNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "statistic": "Wald",
        "df": "df",
        "p_value": "p-value",
        "reference": "reference",
        "largest_z": "largest z",
        "chi_square_error": "error",
        "chi_square_error_null": "null",
        "clipped_share": "clipped",
    }
)

#: The standalone reading's title, header labels and group lines.
INVERSE_WEIGHT_TITLE: Final = "Inverse-weight calibration"
FAMILY_LEVEL: Final = "Family level"
HEADER_LABELS = HEADER_LABELS | {FAMILY_LEVEL}
WEIGHT_GROUPS: Final = "Groups of the score"
WEIGHT_GROUP_LINE: Final = (
    "{model}: scores {lower} to {upper}, {n} rows, expected {expected}, observed {observed}, z {z}"
)
WEIGHT_NO_GROUPS: Final = "No member formed a group."

#: Sentences of the ``calibration`` note.
CALIBRATION_IN_SAMPLE: Final = (
    "Calibration slopes are in sample and carry no test: a slope read on the rows a model "
    "was fitted to says nothing about how it predicts new rows."
)
CALIBRATION_SLOPE_ONE: Final[Mapping[bool, str]] = MappingProxyType(
    {
        False: (
            "The {models} is an unpenalized logistic regression with an intercept, so its "
            "in-sample slope is {one} by construction."
        ),
        True: (
            "The {models} are unpenalized logistic regressions with an intercept, so their "
            "in-sample slopes are {one} by construction."
        ),
    }
)
CALIBRATION_OUT_OF_FOLD: Final = (
    "The calibration slope refits the out-of-fold predictions by logistic regression with "
    "one intercept per fold; {one} means the predictions are as spread as the outcomes."
)
CALIBRATION_OUT_OF_FOLD_REGRESSION: Final = (
    "The outcome regression's calibration slope refits the outcome on its out-of-fold "
    "predictions by least squares with one intercept per fold; {one} means the predictions "
    "are as spread as the conditional means."
)
CALIBRATION_RULE: Final = (
    "A finding needs the {level} interval to lie above {zero} and exclude {one}, a "
    "Bonferroni level over {tested} tested {models}."
)
CALIBRATION_MISSING: Final = "The {model} has no calibration slope: {reason}."
CALIBRATION_NOISE: Final = (
    " Estimation noise can cause this even in a correctly specified model when the signal "
    "is weak or the model has many covariates."
)
CALIBRATION_DIRECTIONS: Final[Mapping[bool, str]] = MappingProxyType(
    {True: "more extreme", False: "more moderate"}
)

#: The first sentence of the ``fit_status`` note on a fit that reports no interval.
NO_INTERVAL: Final = "This fit reports no confidence interval or p-value."

#: The ``selection`` note of a collaborative selector fit.
SELECTION_SENTENCE: Final = (
    "The collaborative search chose candidate {selected} of {count} for {estimand}{more}."
)
SELECTION_STOPPED: Final = "; it stopped after candidate {stopped}"
SELECTION_FINAL: Final = "; the final step used candidate {final}"

#: Plain names of the fitted models, by report name (an arm label follows in brackets).
MODEL_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "propensity": "treatment model",
        "outcome": "outcome model",
        "missingness": "recording model",
        "intermediate": "intermediate model",
        "treatment_observation": "treatment-recording model",
    }
)

#: Table titles and columns of the model check.
MODEL_TITLE: Final = "Outcome and treatment model check"
PROBABILITY_TABLE: Final = "Models that predict a probability"
REGRESSION_TABLE: Final = "Models that predict a mean"
PROBABILITY_COLUMNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "auc": "AUC",
        "brier": "Brier score",
        "log_loss": "log loss",
        "calibration_slope": "calib. slope",
        "calibration_slope_se": "slope SE",
    }
)
REGRESSION_COLUMNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "r2": "R2",
        "mse": "MSE",
        "regression_slope": "regression slope",
        "calibration_slope": "calib. slope",
        "calibration_slope_se": "slope SE",
    }
)
LEARNER_TABLE: Final = "Super learner weights"
SPREAD_TABLE: Final = "Spread between splits"

#: The ``Predictions`` fact of the model check, by ``evaluation``.
EVALUATION_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {"out_of_fold": "out of fold", "in_sample": "in sample"}
)

#: The ``Split shown`` fact of a repeated fit.
SPLIT_OF: Final = "split {split} of {total}"

#: The reading of the model check.
MODEL_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "clear": "The models show no problem these metrics can detect.",
        "findings": "{count} {findings} about the models; see the warnings.",
    }
)

#: Lines of the model check's full detail, for what the fit could not report.
MODEL_OMISSIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "selection": "The collaborative selection is not available: {reason}.",
        "outcome": "No outcome model was fitted: {reason}.",
        "treatment": "No treatment model was fitted: {reason}.",
        "spread": "No spread between splits is available: {reason}.",
        "folds": (
            "The {model} fitted no learner in fold {folds}: {reason}. Its log loss reads "
            "those predictions clipped at 1e-12, so each held-out row of the other class "
            "adds log(1e12), about 27.6, to the row's sum."
        ),
        "weights": "The inverse weights are not tested: {reason}",
    }
)
MODEL_NOTHING_OMITTED: Final = "The fit reported every model this check reads."


# ------------------------------------------------------- checks (T3): overlap of the weights

#: Header labels of the overlap check.
UNITS_CAPPED: Final = "Units capped"
HEADER_LABELS = HEADER_LABELS | {UNITS_CAPPED}

#: The notes of the overlap check. None is a warning: the reading carries the graded tier.
T3_OVERLAP_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "effective_share": "note",
        "equation_concentration": "note",
        "simplex": "note",
        "composed_excluded": "note",
        "group_omitted": "note",
        "first_split": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_OVERLAP_NOTE_CODES})

T3_OVERLAP_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "effective_share": (
            "The smallest arm keeps an effective {share} of its rows after weighting. That "
            "share describes how concentrated the weights are; it is not a test, and no "
            "threshold applies. Effective rows count how many equally weighted rows would "
            "carry the same weight, and the top shares are the part of the total weight "
            "that the largest {top_small} and {top_large} of the weights hold."
        ),
        "equation_concentration": (
            "In the estimating equation the weights concentrate most for {group}: {effective} "
            "effective rows of {rows} ({share}), counting the rows with a nonzero weight in "
            "that equation. This describes how unevenly rows are weighted; it is not the "
            "estimator's sample size, its precision or a test of overlap."
        ),
        "equation_concentration_empty": (
            "In the estimating equation no row carries weight for {group}: every row's term "
            "in equation {equation} is zero."
        ),
        "simplex": (
            "With more than two arms each arm's probability is capped on its own and not "
            "rescaled, so a row's capped probabilities can sum to other than one, here by up "
            "to {deviation}. A large value means the limits bind hard."
        ),
        "composed_excluded": (
            "{lead} {groups}. Read the single-probability rows for those estimates.{pointer}"
        ),
        "group_omitted": "{sentences}",
        "first_split": (
            "Overlap is shown for split {split} of {total}; each split fits its own "
            "treatment model."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_OVERLAP_NOTE_TEXTS})

#: The sentences of the ``group_omitted`` note: a group with no equation row, and a group
#: whose row lacks its capped count (an omission keyed ``"{group}.clipping"``).
GROUP_OMISSION_ROW: Final = "No equation row for {group}: {reason}."
GROUP_OMISSION_CAP: Final = "The capped count for {group} is not available: {reason}."

#: Pieces of the ``composed_excluded`` note.
COMPOSED_LEAD: Final = "The {name} row does not describe"
COMPOSED_LEAD_NONE: Final = "No joint-probability row is reported for"
COMPOSED_GROUP: Final = "{group}, which divides by {what}"
COMPOSED_POINTER: Final = " Their weights in the estimating equation are in the equation table."

#: What each estimand the joint-probability row leaves out divides by instead.
COMPOSED_EXCLUSION_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "att": (
            "the share treated rather than each row's treatment probability, and reweights "
            "the comparison arm by the odds of treatment"
        ),
        "atc": (
            "the share untreated rather than each row's treatment probability, and "
            "reweights the other arm by the odds of treatment"
        ),
        "ipsi": "a tilted treatment probability that drops the fitted one",
        "mtp": "a density ratio rather than a treatment probability",
    }
)
COMPOSED_EXCLUSION_OTHER: Final = "a quantity this row does not form"

#: Plain names of the other probabilities the weights divide by. A name not listed prints
#: as written.
MECHANISM_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "P(Delta=1|A,W)": "probability that the outcome is recorded",
        "P(Z=z|A,W)": "probability of the held intermediate value",
        "P(Delta_A=1|W)": "probability that the treatment is recorded",
        "P(A=a,Delta=1|W)": "joint probability of the treatment and a recorded outcome",
        "P(A=a,Z=z|W)": "joint probability of the treatment and the held intermediate value",
        "P(A=a,Delta=1,Z=z|W)": (
            "joint probability of the treatment, a recorded outcome and the held intermediate value"
        ),
        "P(A=a,Delta_A=1|W)": "joint probability of the treatment and its recording",
        "P(A=a,Delta_A=1,Delta=1|W)": (
            "joint probability of the treatment, its recording and a recorded outcome"
        ),
    }
)
#: Short row labels of the same probabilities, for the table, completing "probability of".
MECHANISM_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "P(Delta=1|A,W)": "outcome recorded",
        "P(Z=z|A,W)": "intermediate value",
        "P(Delta_A=1|W)": "treatment recorded",
        "P(A=a,Delta=1|W)": "arm and outcome recorded",
        "P(A=a,Z=z|W)": "arm and intermediate value",
        "P(A=a,Delta=1,Z=z|W)": "arm, outcome recorded, intermediate value",
        "P(A=a,Delta_A=1|W)": "arm and treatment recorded",
        "P(A=a,Delta_A=1,Delta=1|W)": "arm, treatment and outcome recorded",
    }
)
#: The condition a per-arm outcome-adaptive design puts in place of the covariates.
MECHANISM_DESIGN: Final = "{name}, given the fitted outcome means"
MECHANISM_DESIGN_STRATA: Final = "{name}, given the fitted outcome means and the strata"

#: The ``Result`` fact of the overlap check, worded from the branch that fired. The shares
#: come from the constants the tiers read. On a branch another probability fired, the
#: reading names it; the fact stays short enough for its half of the header.
OVERLAP_RESULTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "adequate": "at most {strain} of units capped",
        "strain": "{strain} to {serious} of units capped",
        "serious": "over {serious} of units capped",
        "mechanism_capped": "another probability capped",
        "mechanism_concentrated": "weights concentrated",
    }
)

#: The reading of the overlap check, by branch.
OVERLAP_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "adequate": (
            "{share} of units were capped at {limits}, so the estimate does not lean on "
            "the cap. This check grades the cap only; the tables show the overlap itself."
        ),
        "strain": (
            "{share} of units were capped at {limits}. Report {curve} beside the estimate "
            "so readers see how much the answer depends on the cap."
        ),
        "serious": (
            "{share} of units were capped at {limits}, so the estimate leans on the cap "
            "rather than the fitted model for those units. The cap does not change the "
            "question, but treat the estimate as sensitive to it and check {curve} before "
            "you draw conclusions."
        ),
        "mechanism_capped": (
            "The {name} was capped on {share} of the rows at {limits}. It divides the "
            "weights as the treatment probability does, so those rows carry outsized weight "
            "whatever the treatment overlap looks like. Check {curve}."
        ),
        "mechanism_concentrated": (
            "The {name} falls to {low} and leaves an effective {effective} of the rows it "
            "weights, below the {threshold} share at which this check reports it, so a few "
            "rows carry much of the weight. Check {curve}."
        ),
        "mechanism_treatment": " {share} of units were capped at the treatment limits {limits}.",
    }
)
#: The limits a tier read, when they are one group's rather than the fit's.
GROUP_LIMITS: Final = "{limits}, the limits of {group}"
#: The curves a reading points to.
CURVE_TREATMENT: Final = "result.diagnostics.truncation_curve()"
CURVE_MECHANISM: Final = "result.diagnostics.truncation_curve(mechanism=True)"
CURVE_BOTH: Final = (
    "result.diagnostics.truncation_curve() and "
    "result.diagnostics.truncation_curve(mechanism=True), since either cap moves this row"
)

#: Table titles and columns of the overlap check.
OVERLAP_TITLE: Final = "Overlap check"
QUANTILE_TABLE: Final = "Treatment probabilities by group"
ARM_TABLE: Final = "Weights by arm"
TAIL_TABLE: Final = "Rows near 0 or 1"
EQUATION_TABLE: Final = "Weight concentration in the estimating equation"
MECHANISM_TABLE: Final = "Other probabilities in the weights"
WEIGHT_SHARE_COLUMNS: Final[tuple[str, ...]] = (
    "effective rows",
    "eff. share",
    "top 1%",
    "top 5%",
)
TAIL_COLUMNS: Final[tuple[str, ...]] = ("threshold t", "share below t", "share above 1 - t")
#: The ``Treatment model`` fact when the data declares the treatment probabilities.
KNOWN_TREATMENT: Final = "known (declared)"
#: A group's limits or cap count when the fit does not report them.
NOT_APPLICABLE: Final = "does not apply"

#: Titles and lines of the overlap check's full detail.
OVERLAP_DETAILS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "extreme": "Most extreme uncapped treatment probability: {value}.",
        "largest": "Largest weight in the correction step for {group}: {value}.",
        "equation": (
            "{group}: equation {equation}, {zero} of its rows carry zero weight, limits {limits}."
        ),
        "mechanism_limits": "The {name} is capped at {limits}.",
        "factor_by_factor": "{limits}, factor by factor",
        "composite": (
            "{name}: smallest value {low}; {share} of unit-arm cells fall below the "
            "treatment floor {floor}. The joint probability is adjusted inside [{lower}, "
            "{upper}], the product of the factor floors."
        ),
    }
)
OVERLAP_NOTHING_MORE: Final = "The tables above report everything this check measured."


# ----------------------------------------------------- checks (T3): longitudinal diagnostics

#: Header labels of the longitudinal checks.
REGIMENS: Final = "Regimens"
HEADER_LABELS = HEADER_LABELS | {REGIMENS}

#: The notes of the three longitudinal checks (overlap, equations and models over time).
T3_LONGITUDINAL_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "cumulative_weights": "note",
        "assigned": "note",
        "policy_nodes": "note",
        "tilt_nodes": "note",
        "trimmed": "note",
        "capped_nodes": "warning",
        "not_converged": "warning",
        "relative_error": "note",
        "every_split": "note",
        "working_model_rows": "note",
        "iterated_outcome": "note",
        "model_omitted": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_LONGITUDINAL_NOTE_CODES})

T3_LONGITUDINAL_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "cumulative_weights": (
            "rows counts the units that followed the regimen and stayed observed through the "
            "time point. max weight and eff. rows describe the cumulative weight: one over the "
            "product of the treatment and censoring probabilities up to that time point, times "
            "the observation weight on a weighted fit. A product can be extreme while every "
            "time point looks fine. capped is the share of rows whose cumulative probability "
            "the lower limit replaced."
        ),
        "assigned": "{sentence}",
        "policy_nodes": (
            "At {nodes} the regimen draws the arm from a probability rather than fixing it. "
            "There assigned is the mean probability of each arm over the units at risk, rows "
            "counts the units whose observed arm has a positive probability, and the weight "
            "is the ratio of the regimen's probability to the fitted one. capped counts the "
            "rows whose denominator the limit replaced, which need not carry a large ratio."
        ),
        "tilt_nodes": (
            "Each time point of an incremental regimen tilts the odds of treatment, so "
            "assigned is the mean tilted probability of treatment over the units at risk."
        ),
        "trimmed": (
            "trimmed is the share of rows whose weight ratio at that time point the ratio trim "
            "moved."
        ),
        "capped_nodes": "{sentences}",
        "not_converged": "{sentences}",
        "relative_error": (
            "The remaining error is the largest part of a time point's estimating equation, as "
            "a share of the largest value that part could take. An equation passes when that "
            "share is at most the allowed error and its correction step converged."
        ),
        "every_split": "Rows cover every split; each split fits and corrects its own models.",
        "working_model_rows": (
            "A row with a component solves one equation of the working model, which combines "
            "every regimen, so it names no regimen."
        ),
        "iterated_outcome": (
            "An iterated outcome model regresses the prediction carried back from the next "
            "time point on the history up to its own; the last time point's outcome model "
            "regresses the outcome itself."
        ),
        "model_omitted": "{sentences}",
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_LONGITUDINAL_NOTE_TEXTS})

#: Sentences of the ``assigned`` note, by the kind of treatment.
ASSIGNED_SHARE: Final = (
    "assigned is the share of the units at risk at that time point whom the regimen treats; "
    "a regimen that names one arm assigns exactly {zero} or {one}."
)
ASSIGNED_SHARES: Final = (
    "assigned lists the share of the units at risk that the regimen sends to each arm."
)

#: Sentences of the ``capped_nodes`` and ``not_converged`` warnings.
CAPPED_NODES: Final = (
    "At {nodes} the lower limit replaced the cumulative probability of every row, so the "
    "estimate there rests on the limit, not on the fitted models."
)
CAPPED_OTHER_SPLITS: Final = "The limit replaced every row of some time point in {splits}."
NOT_CONVERGED: Final = (
    "The correction step did not converge at {nodes}. result.diagnostics.score_equations() "
    "shows how far each equation is from solved."
)
NOT_CONVERGED_OTHER_SPLITS: Final = "A correction step also failed to converge in {splits}."
NODE_NOT_SETTLED: Final = "{name}: the correction step did not converge."

#: Sentences of the ``model_omitted`` note.
MODEL_OMITTED_AT: Final = "No {model} model at time {time}{folds}: {reason}."
MODEL_OMITTED_ALL: Final = "No {model} model{folds}: {reason}."
MODEL_OMITTED_FOLDS: Final = " in fold {folds}"

#: How the longitudinal checks name a row: a regimen, its qualifiers and a time point.
NODE_AT: Final = "{name} at time {time}"
NODE_CAUSE: Final = "cause {cause}"
NODE_HORIZON: Final = "horizon {horizon}"
NODE_COMPONENT: Final = "working-model term {component}"
NODE_SPLIT: Final = "split {split}"
ALL_REGIMENS: Final = "all"
EVERY_REGIMEN: Final = "every regimen"

#: Plain names of the longitudinal model roles.
LONGITUDINAL_ROLES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "treatment": "treatment",
        "censoring": "censoring",
        "competing": "prevented event",
        "outcome": "outcome",
        "pseudo_outcome": "iterated outcome",
        "hazard": "event hazard",
    }
)

#: Short names of the losses the model check prints.
LOSS_SHORT: Final[Mapping[str, str]] = MappingProxyType(
    {"log_loss": "log loss", "brier": "Brier score", "mse": "MSE"}
)

#: Titles, columns, results and readings of the longitudinal checks.
STAGE_TITLE: Final = "Overlap over time"
STAGE_COLUMNS: Final[tuple[str, ...]] = ("rows", "max weight", "eff. rows", "capped")
STAGE_TRIMMED: Final = "trimmed"
STAGE_CONVERGED: Final = "converged"
STAGE_ASSIGNED: Final = "assigned"
CONVERGED_WORDS: Final[Mapping[bool, str]] = MappingProxyType({True: "yes", False: "no"})
STAGE_READING: Final = (
    "Overlap is thinnest for {node}: {effective} effective rows of {rows} followed."
)
STAGE_READING_NONE: Final = "This fit reports no time point with weights."
#: Added to the reading when the units at risk at a node mostly cannot follow the plan there.
STAGE_AT_RISK: Final = (
    "For {node}, {share} of the units still following the plan have almost no chance of doing "
    "what it asks there."
)
#: The same where the plan draws its treatment: the share counts draws, or units about to be lost.
STAGE_AT_RISK_DRAWN: Final = (
    "For {node}, {share} of the treatments the plan gives, or of the units still following it, "
    "have almost no counterpart in the data."
)
#: The full-detail lines of an SDR or IPSI fit's overlap over time, one per row.
SDR_LINE: Final = (
    "{node}: {outside} of the regression targets fall outside [{zero}, {one}] (from {low} to "
    "{high}), {predictions} of the predictions fall outside it, and the limits moved "
    "{bound} of the partial paths."
)
IPSI_LINE: Final = (
    "{node}: the tilt reweights a unit by a factor from {low} to {high}, which the limits "
    "never cap; {share} of the estimate's variance comes from this time point's treatment "
    "model; {degenerate} of the units at risk have a fitted treatment probability of "
    "exactly {zero} or {one}, which a tilt tolerates."
)

LONGITUDINAL_EQUATIONS_TITLE: Final = "Equations solved over time"
ALLOWED_SHARE: Final = "{tolerance:g} of max possible"
EQUATION_COLUMNS: Final[tuple[str, ...]] = ("remaining error", "result")
LONGITUDINAL_EQUATION_FAILED: Final = (
    "{count} of {total} equations {verb} not solved ({names}), so the standard error may be wrong."
)
#: The full-detail line of each equation: the steps taken and the equation's raw value.
STEPS_LINE: Final = "{node}: {steps} {word}, equation value {score}."

EQUATION_SCALE: Final = (
    "The allowed error is a share of the largest value each equation could take, the scale "
    "the correction loop itself stops on. The point-treatment check compares an equation "
    "with tolerance x SE / sqrt(n) instead."
)

LONGITUDINAL_MODELS_TITLE: Final = "Models over time"
MODEL_COLUMNS: Final[tuple[str, ...]] = ("model", "rows", "loss", "measure")
#: The full-detail line of each model: the metrics its kind reports.
METRIC_LINE: Final = "{node}, {model} model: {metrics}."
METRIC_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {"auc": "AUC", "calibration_slope": "calibration slope", "r2": "R2"}
)
METRIC_NONE: Final = "no metric reported"

LONGITUDINAL_MODELS_READING: Final = (
    "Each row describes how well one model fits; no pass or fail applies. A loss compares "
    "only with rows of the same model and measure."
)
LONGITUDINAL_SPREAD_LABEL: Final = "standard error"


# --------------------------------------------- checks (T3): combined reports of the checks

#: Header labels of the combined reports (``validate()``, ``run_all()``, ``assess()``).
CHECKS_RUN: Final = "Checks run"
NEED_ATTENTION: Final = "Need attention"
NOT_RUN: Final = "Not run"
REFITS_ALLOWED: Final = "Refits allowed"
RETARGETS_ALLOWED: Final = "Re-estimates allowed"
HEADER_LABELS = HEADER_LABELS | {
    CHECKS_RUN,
    NEED_ATTENTION,
    NOT_RUN,
    REFITS_ALLOWED,
    RETARGETS_ALLOWED,
}

#: The notes of the combined reports.
T3_BATTERY_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "next_steps": "note",
        "report_access": "note",
        "inference_status": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_BATTERY_NOTE_CODES})

T3_BATTERY_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "next_steps": "Suggested next steps: {steps}.",
        "inference_status": "About the interval: {reason}",
        "report_access": (
            "report.to_frame() lists every row with its detail, report.next_steps() the "
            "suggested calls, and report.report(name) the full report of one check."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_BATTERY_NOTE_TEXTS})

#: The battery's label of the nuisance row of a continuous-time survival fit, whose models are
#: the cause hazards, the censoring hazard and the treatment model.
CONTINUOUS_SURVIVAL_NUISANCE_NAME: Final = "hazard, censoring and treatment models"

#: The battery's label of the nuisance row of a continuous-time longitudinal fit.
CONTINUOUS_LONGITUDINAL_NUISANCE_NAME: Final = "hazard, visit, censoring and treatment models"

#: The battery's label of the nuisance row of an adaptive TMLE fit, which adds the
#: trial-membership model (and, with missing outcomes, the missingness model) to the two models
#: the default label names. Short enough to keep the checks table's finding column whole.
ATMLE_NUISANCE_NAME: Final = "the three prediction models"
ATMLE_NUISANCE_NAME_MISSING: Final = "the four prediction models"

#: The battery's label of the corrections row of an adaptive TMLE fit: the effect- and
#: bias-model steps and the trial-membership passes after selection, not DR-TMLE corrections.
ATMLE_CORRECTIONS_NAME: Final = "targeting updates"

#: The name a reader recognises for each operation, the battery's row label (X89 T3 2.3).
CHECK_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "support": "overlap",
        "score_equations": "equations solved",
        "nuisance_models": "outcome and treatment models",
        "corrections": "DR-TMLE corrections",
        "truncation_curve": "cap on extreme weights",
        "refute": "refutation tests",
        "influence": "influential rows",
        "omitted_confounding": "unmeasured confounding",
        "robustness_value": "robustness value",
        "elements": "confounding bound inputs",
        "contour": "confounding grid",
        "benchmark": "covariate benchmark",
        "evalue": "E-value",
        "simulated_confounding": "simulated confounder",
        "marginal_bounds": "worst-case bounds",
        "missingness": "missing not at random",
        "tipping_gamma": "missing-data tipping point",
    }
)

#: The status of a battery row in words.
STATUS_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "passed": "passed",
        "failed": "failed",
        "warning": "needs attention",
        "completed": "done",
        "deferred": "on request",
        "not_applicable": "does not apply",
        "unavailable": "not available",
    }
)

#: Titles, tables, results and readings of the combined reports.
BATTERY_TITLES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "validation": "Quick checks of the fit",
        "diagnostics": "Diagnostics of the fit",
        "sensitivity": "Sensitivity analyses of the fit",
        "assessment": "Assessment of the fit",
    }
)
BATTERY_COLUMNS: Final[tuple[str, ...]] = ("check", "result", "finding")
BATTERY_CHECKS: Final = "Checks"
BATTERY_RESULTS: Final = "Results"
BATTERY_RESULT_COLUMNS: Final[tuple[str, ...]] = ("analysis", "finding")
BATTERY_NOT_RUN: Final = "Not run"
BATTERY_NOT_RUN_COLUMNS: Final[tuple[str, ...]] = ("check", "why")
BATTERY_SURFACE: Final = "{name} ({surface})"
BATTERY_ROWS_IN_FULL: Final = "Rows in full"
BATTERY_ROW_LINE: Final = "{name} ({status}): {text}"
BATTERY_NO_ROWS: Final = "This report holds no rows."
YES_NO: Final[Mapping[bool, str]] = MappingProxyType({True: "yes", False: "no"})

#: The finding of a row whose report has no reading.
FINDING_HELD: Final = "see report.report('{name}')"

#: The ``Result`` of a combined report, by what its rows hold.
BATTERY_RESULTS_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "failed": "failed",
        "attention": "needs attention",
        "incomplete": "incomplete",
        "passed": "passed",
        "clear": "nothing needs attention",
    }
)
BATTERY_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "failed": "{names} failed.",
        "attention": "{names} {verb} attention; each row says why.",
        "incomplete": "{names} did not run, so validation is incomplete.",
        "passed": "Every quick check passed or gave a description.",
        "diagnostics_clear": "Nothing failed or needs attention.",
        "assessment": "{count} {checks} {verb} attention: {names}.",
        "assessment_clear": "No check needs attention.",
    }
)

#: What a check costs to run, by the capability's execution class and cost.
CHECK_COSTS: Final[Mapping[str, str]] = MappingProxyType(
    {"cheap": "cheap", "retarget": "re-estimates", "refit": "refits the models"}
)

#: The facades' list of the checks a fit offers (``result.diagnostics``, ``.sensitivity``).
FACADE_TITLES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "diagnostics": "Diagnostics available for this fit",
        "sensitivity": "Sensitivity analyses available for this fit",
    }
)
FACADE_COLUMNS: Final[tuple[str, ...]] = ("check", "what it answers", "available", "cost")
CHECKS_AVAILABLE: Final = "Available"
CHECKS_LISTED: Final = "Checks"
HEADER_LABELS = HEADER_LABELS | {CHECKS_AVAILABLE, CHECKS_LISTED}
FACADE_READING: Final = (
    "Call result.{surface}.<check>() to run one, or result.{surface}.run_all() to run every "
    "check that needs no argument."
)

#: What a saved result can redo (``Replayability``).
REPLAY_TITLE: Final = "What this saved result can redo"
REPLAY_COLUMNS: Final[tuple[str, ...]] = ("action", "possible")
REPLAY_POSSIBLE: Final = "Possible"
HEADER_LABELS = HEADER_LABELS | {REPLAY_POSSIBLE}
#: Each slot of ``Replayability``: its action in words, its short repr name, and what it needs.
REPLAY_ACTIONS: Final[Mapping[str, tuple[str, str, str]]] = MappingProxyType(
    {
        "summarize_existing_artifacts": (
            "show the stored checks",
            "summarize",
            "the checks stored with the fit.",
        ),
        "retarget_cached_nuisances": (
            "re-estimate from the stored models without refitting them",
            "re-estimate",
            "the stored model predictions and the estimator's settings.",
        ),
        "evaluate_stored_representer": (
            "evaluate other quantities from the stored weighting function",
            "evaluate",
            "a stored weighting function, which no estimator keeps yet.",
        ),
        "refit_nuisances": (
            "refit the models",
            "refit",
            "the estimator's settings, learners that can be copied with their seeds, and every "
            "declaration the fit checked.",
        ),
        "evaluate_new_data": (
            "score new data",
            "score",
            "fitted models kept for prediction on new rows, which no estimator keeps yet.",
        ),
        "rerun_configuration": (
            "rerun the same settings on changed data",
            "rerun",
            "the estimator's settings and the declarations a fit checks; a rerun does not "
            "promise the same numbers.",
        ),
    }
)
REPLAY_NEEDS: Final = "What each action needs"
REPLAY_NEED_LINE: Final = "{action}: {needs}"
#: The parts ``Replayability.unreconstructible`` names, in words.
REPLAY_PARTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "estimator configuration": "the estimator's settings",
        "point_replay_function_declaration": "a declaration that a stored function is known",
        "point_replay_refit_configuration": "settings that a refit accepts",
        "longitudinal_replay_learner_unclonable": "learners that can be copied",
        "longitudinal_replay_random_state_unseeded": "a seed for each learner",
        "longitudinal_replay_random_state_non_integer": "an integer seed for each learner",
        "longitudinal_replay_fitted_bound_mismatch": "probability limits that match the fit",
        "longitudinal_replay_regimen_declaration": "a declaration that a regimen rule is known",
        "longitudinal_replay_msm_declaration": (
            "a declaration that the working-model design and weights are known"
        ),
    }
)
REPLAY_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "all": "This result can redo every action listed.",
        "some": "This result cannot {cannot}.",
        "none": "This result can redo none of the actions listed.",
    }
)
T3_ACCESS_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "missing_parts": "note",
        "why_not": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_ACCESS_NOTE_CODES})
T3_ACCESS_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "missing_parts": "The result lacks {parts}.",
        "why_not": ("Cannot run here: {names}. result.{surface}.capability(name).reason says why."),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_ACCESS_NOTE_TEXTS})

#: The estimate under other caps on extreme weights (``truncation_curve()``).
CURVE_TITLE: Final = "Estimate under other caps on extreme weights"
CURVE_ESTIMATE: Final = "Estimate"
CURVE_ESTIMATES: Final = "Estimates"
CURVE_FITTED_LIMITS: Final = "Fitted limits"
CURVE_FITTED_ESTIMATE: Final = "Fitted estimate"
CURVE_LIMITS_TRIED: Final = "Limits tried"
HEADER_LABELS = HEADER_LABELS | {
    CURVE_ESTIMATE,
    CURVE_ESTIMATES,
    CURVE_FITTED_LIMITS,
    CURVE_FITTED_ESTIMATE,
    CURVE_LIMITS_TRIED,
}
CURVE_COLUMNS: Final[tuple[str, ...]] = (
    "estimand",
    "limits",
    "estimate",
    "change from fitted",
    "capped",
)
CURVE_FITTED_MARK: Final = "*"
CURVE_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "spread": (
            "Across these caps the estimate moves by at most {change} ({ratio} std. errors)."
        ),
        "plain": "Across these caps the estimate moves by at most {change}.",
        "spread_named": (
            "Across these caps {name} moves the most: by {change} ({ratio} std. errors)."
        ),
        "plain_named": "Across these caps {name} moves the most: by {change}.",
    }
)
CURVE_GRID_LINE: Final = "{name}: lower {lower}, upper {upper}{fitted}"
CURVE_FITTED_WORDS: Final = " (the fitted limits)"
T3_CURVE_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "fitted_limits": "note",
        "units_capped": "note",
        "cells_capped": "note",
        "no_spread": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T3_CURVE_NOTE_CODES})
T3_CURVE_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "fitted_limits": "* marks the limits the fit used.",
        "units_capped": (
            "capped is the share of units whose probability the limits replaced at that cap."
        ),
        "cells_capped": (
            "capped counts the probabilities, one per time point and row, that the correction "
            "step read and the lower limit replaced, of all it read."
        ),
        "no_spread": (
            "This curve carries no standard error, so the change is not measured in std. errors."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T3_CURVE_NOTE_TEXTS})

#: Code that a summary may print whole, though it holds a word the house style keeps out of
#: prose: a public call such as ``result.diagnostics.nuisance_models()``, or the attribute
#: path that counts the DR-TMLE reduction's hard steps, which no check prints. The contract
#: test takes each match out before it reads the text for internal terms.
PUBLIC_CALL: Final = re.compile(
    r"result\.(?:diagnostics|sensitivity)\.(?:"
    + "|".join(sorted(CHECK_NAMES, key=len, reverse=True))
    + r")\([^)]*\)"
    r"|report\.(?:to_frame|next_steps|reports|report|draws_frame|summary)\([^)]*\)"
    r"|result\.repeats\[\*\]\.fluctuations\['mean'\]\.reduction\.ill_conditioned"
)


# ----------------------------------------------------------------- study setup (T5)

#: The header labels of the study-setup and simulation summaries.
BASELINE: Final = "Baseline"
FOLLOWED: Final = "Observed to the end"
EFFECTIVE_SAMPLE_SIZE: Final = "Effective sample size"
CENSORED_BEFORE_END: Final = "Censored before the end"
#: The share of units whose eliminated competing event the analysis treats as prevented.
PREVENTED_BEFORE_END: Final = "Treated as prevented"
HELD_FIXED: Final = "Held fixed"
PROTOCOL: Final = "Study protocol"
ANSWERED_BY: Final = "Answered by"
METHODS_FIT: Final = "Methods that fit"
POPULATION: Final = "Population"
#: The protocol's ``time_zero`` field, in plain words.
TIME_ZERO: Final = "Follow-up starts"
INTERFERENCE_UNIT: Final = "Interference unit"
REPLICATIONS: Final = "Replications"
ROWS_PER_REPLICATION: Final = "Rows per replication"
INTERVAL_LEVEL: Final = "Interval level"
TOTAL_TIME: Final = "Total time"
ACCOUNTED: Final = "Accounted for"
HEADER_LABELS = HEADER_LABELS | {
    BASELINE,
    FOLLOWED,
    EFFECTIVE_SAMPLE_SIZE,
    CENSORED_BEFORE_END,
    PREVENTED_BEFORE_END,
    HELD_FIXED,
    PROTOCOL,
    ANSWERED_BY,
    METHODS_FIT,
    POPULATION,
    TIME_ZERO,
    INTERFERENCE_UNIT,
    REPLICATIONS,
    ROWS_PER_REPLICATION,
    INTERVAL_LEVEL,
    TOTAL_TIME,
    ACCOUNTED,
}

#: The study-setup and simulation summaries' note codes and texts.
T5_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "further_conditions": "note",
        "as_treated_complete": "note",
        "as_treated_missing": "note",
        "checkable": "note",
        "model_restriction": "note",
        "several_readings": "note",
        "unbound_effect": "warning",
        "no_method": "warning",
        "other_methods": "note",
        "methods_need": "note",
        "failed_replications": "warning",
        "measures_diagnostic": "warning",
        "mixed_statuses": "note",
        "worker_time": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T5_NOTE_CODES})

T5_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "other_methods": (
            "The methods table lists the methods that fit. {count} other {methods} "
            "cannot estimate this question; the full summary says why."
        ),
        "methods_need": "{methods} {fit} this question only with {setting}.",
        "further_conditions": (
            "The full summary states {count} further {conditions} the answer rests on."
        ),
        "as_treated_complete": (
            "The mean of {Y} as treated, under the treatment each unit actually got, is "
            "{average}, so it needs no model."
        ),
        "as_treated_missing": (
            "Some {Y} values are missing, so the mean of {Y} as treated, under the treatment "
            "each unit actually got, need not equal the average of the recorded values. cleverly "
            "estimates it from a model of {Y} and a model of which outcomes were recorded, so "
            "it rests on the outcome missing at random and chance of a recorded outcome "
            "conditions above."
        ),
        "checkable": (
            "The data cannot confirm these conditions. Overlap (marked partly) can be probed: "
            "after a fit, result.diagnostics.support() shows where the fitted treatment model "
            "gives units little chance of a compared treatment. That check reads a fitted "
            "model, so a clean result does not prove overlap."
        ),
        "model_restriction": (
            "The design restricts the model of the data; the full summary states how. The "
            "question is unchanged, and the interval of a fit is claimed only under the "
            "restriction."
        ),
        "several_readings": (
            "The answer has {count} causal readings, each resting on its own condition; the "
            "full summary states each."
        ),
        "unbound_effect": (
            "This question is not bound to data, so it cannot be estimated, and the methods "
            "table is worked out from the question without the study's design."
        ),
        "no_method": "No method fits this question; the full summary says why each does not.",
        "data_warning": "When cleverly read the data it warned: {messages}",
        "failed_replications": (
            "Replications that raised an error: {count} of {total}. Every column leaves "
            "them out, and the full summary lists the errors."
        ),
        "measures_diagnostic": (
            "One or more estimates supply no interval{some}, so mean SE, SE ratio, coverage "
            "and rejected describe the {noun} and not a confidence interval."
        ),
        "mixed_statuses": (
            "The replicates took more than one inference status, named as in the inference "
            "column of to_frame(): {clauses}."
        ),
        "worker_time": (
            "The parallel workers' times are each worker's own elapsed time, added across "
            "workers, so they can pass the time the fit waited and are not added to the "
            "table above."
        ),
        "spread_scale_simulation": (
            "For {names}, mean SE and SE ratio are on the log scale; truth, bias and MC SD "
            "are on the ratio scale."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T5_NOTE_TEXTS})

#: The Design fact, keyed by the design class's name. ``{T}`` is the number of time points.
DESIGN_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "PointTreatment": "one treatment decision",
        "LongitudinalTreatment": "treatment at {T} times",
        "TimeToEvent": "time to an event, {T} time points",
        "LongPanel": "{T} times, long rows read as one row per unit",
        "TrialWithExternalData": "a randomized trial combined with external data",
    }
)

#: The Answered by fact, keyed by whether the design is longitudinal.
ANSWERED_BY_WORDS: Final[Mapping[bool, str]] = MappingProxyType(
    {
        False: "adjusting for covariates",
        True: "adjusting for history",
    }
)
#: The Outcome fact of a time-to-event design.
EVENT_OUTCOME: Final = "{event} (event code), timed by {time}"
#: The Answered by fact of a randomized design that adjusts for nothing.
ANSWERED_BY_RANDOMIZED: Final = "randomized assignment"
#: The Adjusted for fact of a randomized design that adjusts for nothing.
RANDOMIZED_NO_ADJUSTMENT: Final = "none (randomized, as declared)"
#: The title of each setup summary.
STUDY_TITLE: Final = "Study design"
QUESTION_TITLE: Final = "Causal question ({name})"
METHODS_TITLE: Final = "Estimation methods"
PROTOCOL_TITLE: Final = "Study protocol"
SIMULATION_STUDY_TITLE: Final = "Simulation study: {label}"
PHASES_TITLE: Final = "Time by phase"
#: Table titles.
ROLES_TITLE: Final = "Columns by role"
CONDITIONS_TITLE: Final = "Conditions the answer rests on"
ARMS_TITLE: Final = "Share of rows by treatment level"
#: The share column of that table, marked weighted on weighted data.
SHARE_COLUMN: Final = "share"
HISTORY_TITLE: Final = "What each treatment time adjusts for"
METHODS_TABLE_TITLE: Final = "Methods"
#: The fits cell of a method that fits only with a setting; a note names the setting.
METHOD_FITS_WITH_SETTING: Final = "yes, see note"
STRATEGIES_TITLE: Final = "Treatment strategies"
ELIGIBILITY_TITLE: Final = "Eligibility"
WORKERS_TITLE: Final = "In parallel workers"
#: Full-detail sections of the setup summaries.
SECTION_UNAVAILABLE: Final = "Why a method does not fit"
SECTION_INTERCURRENT: Final = "Intercurrent events"
SECTION_RATIONALE: Final = "Rationale for the assumptions"
SECTION_PER_ESTIMAND: Final = "Per estimand"
SECTION_FAILURES: Final = "Failed replications"
SECTION_COLUMNS: Final = "Reading the columns"
#: The lead of a question's Assumptions section, with the terms of art the short table's
#: plain names stand for.
CONDITIONS_LEAD: Final = (
    "The answer equals {functional} when the statements below hold. The short table calls "
    "consistency well-defined treatment, exchangeability no hidden confounding, and "
    "positivity overlap."
)

#: One condition's plain words: the name the short table prints, its sentence, and
#: whether the data can say anything about it.
Checkable = Literal["no", "partly"]

#: The plain words for the identification statements that recur, matched on the start of
#: the statement in this order, most specific first. Each value is ``(name, sentence,
#: checkable)``; ``{A}``, ``{Y}`` and ``{Z}`` are the treatment, outcome and held variable.
#: A statement no entry matches prints only in the full summary, verbatim, such as the
#: definedness of a ratio, a known policy or a model restriction. ``test_setup_summaries``
#: pins which entry each statement of a broad set of questions reaches.
CONDITION_WORDS: Final[tuple[tuple[str, tuple[str, str, Checkable]], ...]] = (
    (
        "randomization in the trial:",
        (
            "randomized trial",
            "Among trial units with the same adjusted-for values, which arm a unit got is "
            "unrelated to the outcomes it would have had, as randomization ensures. The "
            "design declares this, and the data cannot show it.",
            "no",
        ),
    ),
    (
        "positivity in the trial:",
        (
            "both arms in the trial",
            "Every group of trial units that share the adjusted-for values had some chance "
            "of either arm.",
            "partly",
        ),
    ),
    (
        "trial support:",
        (
            "trial covers the external rows",
            "The adjusted-for values of every row, external rows included, also occur among "
            "trial rows, so the trial's effect is defined for them. The fit reports how well "
            "the trial covers the external rows.",
            "partly",
        ),
    ),
    (
        "consistency: each observed history",
        (
            "well-defined treatment",
            "Each unit's observed outcomes are the ones it would have had under the "
            "treatments it actually received over time. This needs each treatment to be "
            "well defined: every way of getting the same treatment has the same effect.",
            "no",
        ),
    ),
    (
        "consistency:",
        (
            "well-defined treatment",
            "Each unit's observed outcome is the outcome it would have had under the "
            "treatment it actually received{held}. This needs the treatment to be well "
            "defined: every way of getting the same level has the same effect.",
            "no",
        ),
    ),
    (
        "no interference:",
        ("no interference", "One unit's treatment does not change another unit's outcome.", "no"),
    ),
    (
        "no unmeasured intermediate confounding:",
        (
            "no hidden confounding of {Z}",
            "Among units with the same treatment and adjusted-for values, the value of {Z} "
            "is unrelated to the outcomes they would have had.",
            "no",
        ),
    ),
    (
        "no unmeasured treatment confounding:",
        (
            "no hidden confounding",
            "Among units with the same adjusted-for values, which treatment a unit got is "
            "unrelated to the outcomes it would have had. This holds when the adjusted-for "
            "columns account for the common causes of {A} and {Y} and none of them is "
            "affected by {A}.",
            "no",
        ),
    ),
    (
        "no unmeasured confounding:",
        (
            "no hidden confounding",
            "Among units with the same adjusted-for values, which treatment a unit got is "
            "unrelated to the outcomes it would have had. This holds when the adjusted-for "
            "columns account for the common causes of {A} and {Y} and none of them is "
            "affected by {A}.",
            "no",
        ),
    ),
    (
        "sequential exchangeability given the recorded history",
        (
            "no hidden confounding at each time",
            "At each time, among units with the same recorded history, which treatment a "
            "unit got and whether it stays in follow-up are unrelated to the outcomes it "
            "would have had.",
            "no",
        ),
    ),
    (
        "sequential exchangeability in the form the chosen interpretation names",
        (
            "no hidden confounding at each time",
            "At each time, among units with the same recorded history, the dose a unit got "
            "is unrelated to the outcomes it would have had, in the strong or the standard "
            "form that each causal reading names.",
            "no",
        ),
    ),
    (
        "separable components:",
        (
            "treatment splits into two parts",
            "The treatment can be split into a part that acts on the event of interest and a "
            "part that acts on the competing event, and each part could be given on its own.",
            "no",
        ),
    ),
    (
        "dismissible components",
        (
            "each part acts on one event",
            "The part for the competing event changes the event of interest only by changing "
            "the competing event, and the part for the event of interest changes the competing "
            "event only by changing the event of interest. This fails, for example, when an "
            "unrecorded cause affects both events.",
            "no",
        ),
    ),
    (
        "dropout is missing at random given the recorded history",
        (
            "follow-up loss at random",
            "At each time, among units with the same recorded history, whether a unit stays "
            "in follow-up is unrelated to its later outcomes, and each unit still at risk had "
            "some chance of staying.",
            "no",
        ),
    ),
    (
        "sequential positivity for treatment and remaining under observation",
        (
            "overlap at each time",
            "At each time, units with every history that following the compared regimens "
            "can produce had some chance of the treatment a regimen assigns and of staying "
            "in follow-up.",
            "partly",
        ),
    ),
    (
        "positivity: the dose a policy assigns",
        (
            "overlap at each time",
            "At each time, units with every recorded history had some chance of the dose "
            "the policy assigns wherever they had a chance of their observed dose, and of "
            "staying in follow-up.",
            "partly",
        ),
    ),
    (
        "positivity over the dose interval:",
        (
            "overlap",
            "Every group of units that share the adjusted-for values had some chance of "
            "every dose near each declared dose inside the declared range.",
            "partly",
        ),
    ),
    (
        "positivity: ",
        (
            "overlap",
            "Every group of units that share the adjusted-for values had some chance of "
            "each compared level of {A}.",
            "partly",
        ),
    ),
    (
        "positivity for the evaluated arm:",
        (
            "overlap",
            "Every group of units that share the adjusted-for values had some chance of the "
            "evaluated level of {A}.",
            "partly",
        ),
    ),
    (
        "positivity for the reference arm within each comparison population:",
        (
            "overlap",
            "Among units that got a compared level of {A}, every group that shares the "
            "adjusted-for values had some chance of the reference level.",
            "partly",
        ),
    ),
    (
        "positivity for each comparison arm within the reference population:",
        (
            "overlap",
            "Among units that got the reference level of {A}, every group that shares the "
            "adjusted-for values had some chance of each compared level.",
            "partly",
        ),
    ),
    (
        "positivity for the reference intervention:",
        (
            "overlap",
            "Every group of units that share the adjusted-for values had some chance of the "
            "reference level of {A}.",
            "partly",
        ),
    ),
    (
        "positivity for the evaluated doses:",
        (
            "overlap",
            "Every group of units that share the adjusted-for values had some chance of each "
            "dose of {A} the question evaluates.",
            "partly",
        ),
    ),
    (
        "positivity for the evaluated treatment values:",
        (
            "overlap",
            "Every group of units that share the adjusted-for values had some chance of each "
            "treatment value the question evaluates.",
            "partly",
        ),
    ),
    (
        "positivity *for the regime*",
        (
            "overlap",
            "Every group of units that share the adjusted-for values had some chance of the "
            "level of {A} the rule assigns them.",
            "partly",
        ),
    ),
    (
        "positivity *for the assigned dose*",
        (
            "overlap",
            "Every group of units that share the adjusted-for values had some chance of the "
            "dose the policy assigns, wherever it had some chance of its observed dose.",
            "partly",
        ),
    ),
    (
        "positivity for the treated arm wherever the tilt keeps it",
        (
            "overlap",
            "Every group of units the tilt moves towards a level of {A} had some chance of "
            "that level.",
            "partly",
        ),
    ),
    (
        "intermediate positivity at",
        (
            "overlap for {Z}",
            "Every group of units that share the treatment and adjusted-for values had some "
            "chance of the value {Z} is held at.",
            "partly",
        ),
    ),
    (
        "missingness at random for",
        (
            "outcome missing at random",
            "Among units with the same treatment and adjusted-for values, whether {Y} was "
            "recorded is unrelated to its value.",
            "no",
        ),
    ),
    (
        "response positivity for",
        (
            "chance of a recorded outcome",
            "Every group of units that share the treatment and adjusted-for values that the "
            "question reads had some chance of a recorded {Y}.",
            "partly",
        ),
    ),
    (
        "product positivity at the reference arm",
        (
            "recorded outcome at reference",
            "Every group of units that share the adjusted-for values had some chance of "
            "both the reference level of {A} and a recorded {Y}.",
            "partly",
        ),
    ),
)

#: Identification statements that describe how the method reads the data rather than a
#: condition on it. Each prefix maps to its note code for a complete outcome and for a
#: missing one; the identify summary states the note instead of counting the statement as
#: a further condition.
METHOD_STATEMENTS: Final[tuple[tuple[str, tuple[str, str]], ...]] = (
    (
        "the observed outcome is complete; under missingness at random the natural-course",
        ("as_treated_complete", "as_treated_missing"),
    ),
    (
        "the natural-course mean is a functional of the observed law alone",
        ("as_treated_complete", "as_treated_missing"),
    ),
    (
        "the natural-course mean averages m(A, W) over the empirical joint law",
        ("as_treated_complete", "as_treated_missing"),
    ),
)
#: How the complete-outcome as-treated note names the average, and the weights of a
#: weighted design.
AS_TREATED_AVERAGE: Final = "the average of {Y} over the rows"
AS_TREATED_WEIGHTED: Final = ", weighted by {weights}"

#: The plain words that replace an entry of :data:`CONDITION_WORDS` when the design has a
#: feature: ``"held"`` a held intermediate, ``"randomized"`` a randomized assignment with no
#: adjustment, ``"uncensored"`` a longitudinal design without censoring.
CONDITION_VARIANTS: Final[Mapping[str, tuple[tuple[str, tuple[str, str, Checkable]], ...]]] = (
    MappingProxyType(
        {
            "held": (
                (
                    "missingness at random for",
                    (
                        "outcome missing at random",
                        "Among units with the same treatment, {Z} and adjusted-for values, "
                        "whether {Y} was recorded is unrelated to its value.",
                        "no",
                    ),
                ),
            ),
            "randomized": (
                (
                    "no unmeasured confounding:",
                    (
                        "no hidden confounding",
                        "Which treatment a unit got is unrelated to the outcomes it would "
                        "have had, as in a randomized trial. The design declares this, and "
                        "the data cannot show it.",
                        "no",
                    ),
                ),
                (
                    "positivity: ",
                    (
                        "overlap",
                        "Every unit had some chance of each compared level of {A}, as a "
                        "randomized assignment gives.",
                        "partly",
                    ),
                ),
            ),
            "uncensored": (
                (
                    "sequential exchangeability given the recorded history",
                    (
                        "no hidden confounding at each time",
                        "At each time, among units with the same recorded history, which "
                        "treatment a unit got is unrelated to the outcomes it would have had.",
                        "no",
                    ),
                ),
                (
                    "sequential positivity for treatment and remaining under observation",
                    (
                        "overlap at each time",
                        "At each time, units with every history that following the compared "
                        "regimens can produce had some chance of the treatment a regimen "
                        "assigns.",
                        "partly",
                    ),
                ),
                (
                    "positivity: the dose a policy assigns",
                    (
                        "overlap at each time",
                        "At each time, units with every recorded history had some chance of "
                        "the dose the policy assigns wherever they had a chance of their "
                        "observed dose.",
                        "partly",
                    ),
                ),
            ),
        }
    )
)

#: The words a question's held intermediate adds to the well-defined-treatment sentence.
HELD_CLAUSE: Final = " and the value of {Z} it was held at"


#: The reading of a simulation study.
SIMULATION_PASS: Final = (
    "Coverage is not below {level} by more than Monte Carlo error, and the bias is within "
    "Monte Carlo error of zero."
)
SIMULATION_DIAGNOSTIC_PASS: Final = (
    "The bias is within Monte Carlo error of zero. The coverage column measures a {noun}, so "
    "it certifies no confidence interval."
)
SIMULATION_UNDERCOVERAGE: Final = (
    "{name}: coverage {coverage} is below the nominal {level} by more than Monte Carlo error"
)
SIMULATION_SMALL_UNDERCOVERAGE: Final = (
    "{name}: coverage {coverage} is below the nominal {level} by more than Monte Carlo error, "
    "though by no more than {floor} percentage points"
)
#: One estimand's clause of the mixed-statuses note.
MIXED_STATUS_CLAUSE: Final = "{name} took {statuses}, and each of its columns reads {what}"
SIMULATION_SE_SMALL: Final = "; the {spread} is {factor}x too small"
SIMULATION_SE_ZERO: Final = "; every reported standard error is zero"
SIMULATION_SE_RIGHT: Final = (
    "; the standard error is not too small, so the shortfall points to bias or a skewed "
    "sampling distribution"
)
SIMULATION_BIAS: Final = "{name}: bias {bias} is {count} Monte Carlo standard errors from zero"
SIMULATION_CONSTANT_BIAS: Final = (
    "{name}: every replicate returned the same estimate, so its bias {bias} has no Monte Carlo "
    "error"
)
SIMULATION_SMALL_BIAS: Final = (
    "{name}: bias {bias} is {count} Monte Carlo standard errors from zero, though no more "
    "than {floor} of the larger of 1 and the absolute truth"
)
SIMULATION_EXPERIMENTAL: Final = (
    "At least one replicate's estimate of {names} has no validation study behind its kind of "
    "fit, so cleverly marks it experimental."
)
#: How to read the columns of a phase timing profile.
PHASE_COLUMNS: Final[tuple[str, ...]] = (
    "own s: the seconds spent in the phase itself, outside any phase nested in it; this "
    "column adds up to the accounted time.",
    "with nested s: the seconds from entering the phase to leaving it, nested phases "
    "included, so this column overlaps itself and does not add up.",
    "share: own seconds as a share of the total time.",
)

# ----------------------------------------------------------------- longitudinal (T2)

#: The treatment and censoring model fact of a collaborative survival fit.
SELECTED_MODEL: Final = (
    "logistic regression, selected by the collaborative search (at time {horizon})"
)

#: The plain name of each longitudinal estimator, keyed by ``LongitudinalConfig.estimator``.
LONGITUDINAL_METHOD_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tmle": "longitudinal targeted maximum likelihood (LTMLE)",
        "collaborative": "collaborative targeted maximum likelihood of a risk curve (C-TMLE)",
        "drift": (
            "targeted maximum likelihood of a risk curve with the drift correction of "
            "Díaz (2019) (DR-TMLE)"
        ),
        "msm": "longitudinal TMLE of a working model (MSM)",
        "sdr": "sequentially doubly robust estimator (SDR)",
        "ipsi": "incremental propensity score estimator (IPSI)",
        "gcomp": "sequential g-computation",
        "ipw": "inverse probability weighting (IPW)",
        "parametric_gformula": "parametric g-formula (forward simulation)",
        "riesz_tmle": "longitudinal Riesz-representer TMLE",
    }
)

#: Where a longitudinal Riesz fit's weights came from, keyed by its representer strategy.
RIESZ_WEIGHT_SOURCES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "analytic": "weights from the treatment and censoring models",
        "direct": "weights learned directly, with no treatment or censoring model",
    }
)

#: The short name a longitudinal summary title carries.
LONGITUDINAL_SHORT_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tmle": "LTMLE",
        "collaborative": "survival C-TMLE",
        "drift": "survival DR-TMLE",
        "msm": "LTMLE, working model",
        "sdr": "SDR",
        "ipsi": "IPSI",
        "gcomp": "g-computation",
        "ipw": "IPW",
        "parametric_gformula": "parametric g-formula",
        "riesz_tmle": "Riesz LTMLE",
    }
)

#: The IPW normalization in words, keyed by ``LongitudinalConfig.normalization``.
IPW_FORMS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "hajek": "Hajek form, normalized by the weight sum",
        "horvitz_thompson": "Horvitz-Thompson form, normalized by n",
    }
)

#: The title of a longitudinal summary, filled with the short method name.
LONGITUDINAL_TITLE: Final = "Longitudinal estimate ({method})"
STRUCTURAL_TITLE: Final = "Structural blip estimates (SNMM)"
STRUCTURAL_METHOD: Final = "linear structural nested mean model (SNMM)"
CHECK_TITLE: Final = "Structural model check"
SIMULATION_TITLE: Final = "Simulation report (parametric g-formula)"
REGIME_SUPPORT_TITLE: Final = "Overlap of each regime"
POLICY_SUPPORT_TITLE: Final = "Overlap of policy {name}"
TILT_SUPPORT_TITLE: Final = "Overlap of tilt {name}"

#: The structural nested mean summary (X89 T2): the Question, the row meanings and the
#: blip-feature table.
STRUCTURAL_QUESTION: Final = "effect of each treatment time on {Y} under the blip model"
STRUCTURAL_QUESTION_PLANS: Final = (
    "effect of each treatment time on {Y} under the blip model, and the plan means it implies"
)
STRUCTURAL_LEVEL: Final = "{A} = {level} instead of {ref}"
STRUCTURAL_DOSE: Final = "one more unit of {A}"
STRUCTURAL_MEANINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "blip": (
            "coefficient of {feature} in the effect on {Y} of {change} at time {t}, with later "
            "treatments at their reference"
        ),
        "intercept": (
            "effect on {Y} of {change} at time {t}, with later treatments at their reference, "
            "for a unit whose other blip features are zero"
        ),
        "reference": "mean {Y} if every unit had the reference level of every treatment",
        "level": "mean {Y} if every unit followed plan {d}, read from the blip model",
        "contrast": (
            "mean {Y} under plan {d} minus that mean under plan {r}, read from the blip model"
        ),
    }
)
BLIP_TITLE: Final = "Blip features at each time point"
TIME: Final = "time"
BLIP_TREATMENT: Final = "treatment"
BLIP_LEVELS: Final = "levels"
BLIP_FEATURES: Final = "features"
STRUCTURAL_FAMILY: Final = "Outcome regressions: {family}."
FAMILY_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {"binomial": "logistic, for a 0-or-1 outcome", "gaussian": "linear, for a continuous outcome"}
)
STRUCTURAL_EIGENVALUE: Final = (
    "Smallest standardized eigenvalue of the estimating equation's derivative: {value}. Near "
    "zero, the treatment varies little given the history, or the blip features are nearly "
    "collinear given it, so the coefficients are weakly identified."
)
STRUCTURAL_EXTREME: Final = (
    "Largest share of rows with an estimated treatment probability within {margin} of 0 or 1, "
    "over the time points: {share}."
)
STRUCTURAL_THIN_CELL: Final = (
    "Thinnest cell: at time {time}, level {level} against level {reference}{where} rests on "
    "{rows} row(s), about {information} rows' worth of information."
)
STRUCTURAL_RESTRICTION: Final = (
    "the effect of each treatment time, with later treatments at their reference, is linear "
    "in the declared blip features"
)
STRUCTURAL_CONSTRUCTION: Final = (
    "G-estimation: at each time point, from the last to the first, the blip coefficients solve "
    "an estimating equation that pairs the outcome, with later blips removed, against the "
    "treatment minus its predicted value."
)

#: The overlap reports of regimes, policies and tilts.
REGIME_ROW_TITLE: Final = "Overlap of regime {name}"
SUPPORT_REGIMES: Final = "Regimes"
SUPPORT_NO_REGIMES: Final = "The fit declares no regimes, so there is no overlap to report."
SUPPORT_WORST: Final = "Least supported"
SUPPORT_REGIME_TABLE: Final = "How much the data support each regime"
SUPPORT_REGIME_ONE_TABLE: Final = "How much the data support the regime"
SUPPORT_POLICY_TABLE: Final = "How much the data support the policy"
SUPPORT_TILT_TABLE: Final = "How much the data support the tilt"
SUPPORT_SPLIT: Final = " (score load from split {split} of {repeats})"
SUPPORT_REGIME: Final = "regime"
SUPPORT_MIN_G: Final = "min probability"
SUPPORT_MAX_RATIO: Final = "max ratio"
SUPPORT_RATIO_ESS: Final = "effective n"
SUPPORT_LOAD_EFFECTIVE: Final = "score load"
SUPPORT_UNSUPPORTED: Final = "unsupported"
SUPPORT_TWO_MECHANISMS: Final = (
    "min probability is the smallest estimated probability of an arm the regime assigns, max "
    "ratio the largest weight ratio, and effective n the effective sample size of those ratios. "
    "All three read the estimated treatment model before any limit, which is what the data "
    "support. unsupported counts the rows given an arm whose estimated probability is exactly zero."
)
SUPPORT_REGIME_DETAIL: Final = (
    "{name}: weight ratio quantiles {quantiles}; probability of the assigned arm {tails}."
)
SUPPORT_MOVED: Final = "Rows moved"
SUPPORT_UNSUPPORTED_ROWS: Final = "Rows sent to zero density"
SUPPORT_NOT_MEASURED: Final = "not measured"
SUPPORT_OUTSIDE: Final = "Rows sent outside the declared support"
SUPPORT_MECHANISM_NOTE: Final = (
    "The weight is the density ratio divided by the probability of staying under observation "
    "after its bound, and by the intermediate's density when the fit holds one; the smallest "
    "other factor is their smallest product."
)
SUPPORT_CAPPED: Final = "Rows held by the cap"
SUPPORT_MIN_DENSITY: Final = "Smallest density at an observed dose"
SUPPORT_NO_DENSITY: Final = "not measured: the classifier fits no density"
SUPPORT_MIN_MECHANISM: Final = "Smallest other factor dividing the weight"
SUPPORT_RATIO: Final = "density ratio"
SUPPORT_WEIGHT: Final = "weight"
SUPPORT_QUANTILE: Final = "{q} quantile"
SUPPORT_LARGEST: Final = "largest"
SUPPORT_ESS_ROW: Final = "effective size"
SUPPORT_SHARE_OF_ROWS: Final = "effective share"
SUPPORT_MEAN_RATIO: Final = "mean ratio"
SUPPORT_FOLD_MEAN: Final = "mean ratio, fold {fold}"
SUPPORT_MEAN_RATIO_READING: Final = (
    "The mean ratio's expected value under the true density equals the probability that the "
    "policy's dose stays inside the support of the observed doses given the covariates, which is "
    "one when the policy keeps that support; an upper cap alone does not ensure this for a "
    "negative shift or a gap in the support. In a sample the mean also moves with sampling and "
    "with error in the density model, so a mean near one does not prove that the support holds "
    "or that the effect is identified."
)
SUPPORT_ATOMS: Final = "Mean fitted probability of each declared atom: {masses}."
SUPPORT_NO_ZERO_CHECK: Final = (
    "The classifier fits no density, so the report cannot count rows sent to a dose of zero "
    "density."
)
SUPPORT_FACTORS: Final = "Odds factors"
SUPPORT_BOUND: Final = "Tilt weight bound"
SUPPORT_NO_FACTOR: Final = "none (the natural course)"
SUPPORT_TILT_READING: Final = (
    "An odds tilt keeps the tilt part of each weight inside the bound for any treatment "
    "model, so it needs no treatment probability away from 0 or 1. When outcomes are missing, "
    "the probability of staying under observation still divides the weight and needs "
    "positivity; the largest weight and the effective size do not include it. min "
    "probability is shown for comparison with a fit that sets each unit's treatment."
)

#: The parametric g-formula simulation report.
YES: Final = "yes"
NO: Final = "no"
GFORMULA_DRAWS: Final = "Draws per unit (estimate)"
GFORMULA_DERIVATIVE_DRAWS: Final = "Draws per unit (derivatives)"
GFORMULA_MODELS: Final = "Models"
GFORMULA_PARAMETRIC: Final = "All models parametric"
GFORMULA_MODELS_TITLE: Final = "The models the simulation draws from"
GFORMULA_MODEL: Final = "model"
GFORMULA_ROLE: Final = "role"
GFORMULA_RESPONSE: Final = "response"
GFORMULA_LEARNER: Final = "learner"
GFORMULA_READ: Final = "in estimate"
GFORMULA_CONSTANT: Final = "constant"
#: Short learner names for the models table, which has six columns.
GFORMULA_LEARNERS: Final[Mapping[str, str]] = MappingProxyType(
    {"GLM": "GLM", "LogisticRegression": "logistic", "LinearRegression": "linear"}
)
GFORMULA_ROLES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "covariate": "covariate",
        "outcome": "outcome",
        "hazard": "event hazard",
        "treatment": "natural treatment",
    }
)
GFORMULA_RESPONSES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "binary": "0 or 1",
        "multi": "categories",
        "normal": "normal",
        "mean": "mean",
    }
)
GFORMULA_SHARE_TITLE: Final = "Share of each row's variance from the simulation"
GFORMULA_SHARE: Final = "share"
GFORMULA_SUPPORT_TITLE: Final = "Support of each set dose"
GFORMULA_COLUMN: Final = "treatment"
GFORMULA_DOSE: Final = "dose"
GFORMULA_RULE_DOSE: Final = "set by a rule"
GFORMULA_OFF: Final = "histories > {z} SD off"
GFORMULA_WINDOW: Final = "observed within {z} SD"
GFORMULA_READ_MODELS: Final = (
    "The simulation draws each unit's covariates and outcome forward in time from these "
    "models, under each plan. in estimate says whether the estimate draws from the model: a "
    "set dose replaces the treatment model, which is then fitted but not used."
)
GFORMULA_READ_SHARE: Final = (
    "share is the part of each row's variance that comes from simulating a finite number of "
    "draws per unit rather than from the data; a larger n_draws lowers it."
)
GFORMULA_READ_SUPPORT: Final = (
    "For each set dose, the first share counts simulated histories whose fitted mean dose lies "
    "more than {z} fitted standard deviations from the dose, and the second the observed doses "
    "within {z} standard deviations of it. A large first share or a small second one says the "
    "dose lies outside what the data show, so the estimate rests on the models' extrapolation."
)

#: The structural model check summary.
CHECK_QUESTION: Final = "do the model's plan contrasts agree with LTMLE on the same rows?"
CHECK_CONTRASTS: Final = "Contrasts"
CHECK_SPLITS_LABEL: Final = "Fold splits"
CHECK_TEST: Final = "Test"
CHECK_TEST_F: Final = "scaled joint Wald statistic against F({df}, {df2})"
CHECK_TEST_CHI2: Final = "joint Wald statistic against chi-squared({df})"
CHECK_TABLE_TITLE: Final = "The model's contrasts against LTMLE"
CHECK_STRUCTURAL: Final = "structural"
CHECK_LTMLE: Final = "LTMLE"
CHECK_DIFFERENCE: Final = "difference"
CHECK_SPREAD: Final = "std. error"
CHECK_JOINT_TITLE: Final = "Joint test"
CHECK_STATISTIC: Final = "statistic"
CHECK_CONTRASTS_COLUMN: Final = "contrasts"
CHECK_COVARIANCE_DF: Final = "covariance df"
CHECK_PVALUE: Final = "p-value"
CHECK_READING: Final = (
    "A small p-value says the model fails for these contrasts; a large one does not confirm "
    "the model."
)
CHECK_NO_TEST: Final = "No test: {reason}"
CHECK_HOW_TO_READ: Final[tuple[str, ...]] = (
    "The check fits LTMLE on the same rows, weights, clusters and folds and compares each plan "
    "contrast with the one the structural model implies. When the model holds, each "
    "difference has mean zero. The two estimates share most of their error, so the test reads "
    "the standard error of the difference, not that of either estimate.",
    "covariance df is the effective degrees of freedom of the estimated covariance. The test "
    "scales the Wald statistic and reads it against an F reference whose second degrees of "
    "freedom come from it, which allows for a covariance estimated with error. A small value "
    "says a few rows or clusters carry most of the variance, or few fold splits were averaged.",
)

#: The small summaries of an MSM fit's working-model record and an SNMM's positivity record.
MSM_FIT_TITLE: Final = "Working-model coefficients"
MSM_TABLE: Final = "Coefficient of each term"
MSM_TERM: Final = "term"
MSM_COEFFICIENT: Final = "coefficient"
MSM_LINK: Final = "Link"
MSM_LINK_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {"identity": "the mean", "log": "the log of the mean", "logit": "the log odds"}
)
MSM_CELLS: Final = "Plan and time cells"
MSM_CONVERGED: Final = "Converged"
MSM_CAUSE_LABEL: Final = "Cause"
MSM_FIT_READING: Final = "The result's summary() gives each coefficient with its interval."
MSM_HOW_TO_READ: Final = (
    "The coefficients project the plan means at every plan and time onto the working model, "
    "which is linear in {scale}. They summarize those means, so they keep their meaning when "
    "the working model is wrong."
)
DIAGNOSTICS_TITLE: Final = "Positivity of the structural fit"
DIAGNOSTICS_TABLE: Final = "What each time point measured"
DIAGNOSTICS_NODE: Final = "treatment time"
DIAGNOSTICS_TIME: Final = "time {time}"
DIAGNOSTICS_EIGENVALUE: Final = "smallest eigenvalue"
DIAGNOSTICS_EXTREME: Final = "near 0 or 1"
DIAGNOSTICS_RATIO: Final = "identification ratio"
DIAGNOSTICS_CELL_TABLE: Final = "Where the fewest rows decide the coefficients"
DIAGNOSTICS_CELL: Final = "thinnest cell"
DIAGNOSTICS_LEVEL: Final = "{level} vs {reference}"
DIAGNOSTICS_CELL_ROWS: Final = "rows"
DIAGNOSTICS_CELL_WORTH: Final = "rows' worth"
DIAGNOSTICS_UNIT: Final = "largest unit share"
DIAGNOSTICS_CELL_WHERE: Final = " where {cell}"
DIAGNOSTICS_CONSTANT: Final = "Fits with a one-class fold"
DIAGNOSTICS_READING: Final = (
    "smallest eigenvalue is the smallest standardized eigenvalue of the estimating "
    "equation's derivative at that time: near zero, the treatment varies little given the "
    "history, or the blip features are nearly collinear given it, so the coefficients are "
    "weakly identified. identification ratio is the smallest, over that time's "
    "coefficients, of the out-of-fold treatment residual's mean square over the feature's "
    "second moment times the treatment's own variance: near zero, the history nearly "
    "determines the treatment where a blip feature is nonzero. near 0 or 1 is the share of "
    "rows whose estimated treatment probability lies within the positivity margin of 0 or "
    "1; a dose has none. thinnest cell is the pattern of the blip features, and the "
    "comparison of two treatment levels there, that the data say least about. rows counts the "
    "rows that decide it, and rows' worth is the information behind it: a fit "
    "refuses below 5 and warns below 10. largest unit share is the most that one row, or "
    "one cluster, contributes to any direction of that time's coefficients: near 100%, that "
    "one decides a coefficient."
)

#: What one row of a longitudinal table estimates, keyed by the name's prefix and the
#: outcome kind. ``{Y}`` is the outcome (with ``{at}`` its time, empty at the end of study),
#: ``{d}`` the plan, ``{r}`` the reference plan, ``{t}`` the time and ``{cause}`` the cause.
LONGITUDINAL_MEANINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "ey": "mean {Y}{at} if every unit followed plan {d}",
        "ate": "mean {Y}{at} if every unit followed plan {d}, minus that mean under plan {r}",
        "risk": "probability of the event by time {t} if every unit followed plan {d}",
        "risk_ate": (
            "probability of the event by time {t} if every unit followed plan {d}, minus "
            "that probability under plan {r}"
        ),
        "cif": "probability of {cause} by time {t} if every unit followed plan {d}",
        "cif_ate": (
            "probability of {cause} by time {t} if every unit followed plan {d}, minus "
            "that probability under plan {r}"
        ),
        "msm": "coefficient of {term} in the working model of the plan means",
        "rmst": "mean event-free time up to time {t} if every unit followed plan {d}",
        "rmst_ate": (
            "mean event-free time up to time {t} if every unit followed plan {d}, minus that "
            "mean under plan {r}"
        ),
        "rmtl": "mean time lost to {cause} before time {t} if every unit followed plan {d}",
        "rmtl_ate": (
            "mean time lost to {cause} before time {t} if every unit followed plan {d}, minus "
            "that mean under plan {r}"
        ),
    }
)

#: A competing-risks working-model coefficient names its cause.
MSM_CAUSE: Final = "{text}, for {cause}"
#: A row of a fit that eliminates competing causes: the risk had those causes been prevented.
ELIMINATED_MEANING: Final = "{text}, had {causes} been prevented"

#: The Censoring header fact: the indicators, and that every plan keeps each unit observed,
#: so a row is its value had no unit been censored.
CENSORING_FACT: Final = "{names}; each plan keeps every unit observed"
#: The Outcome fact of a competing-risks fit.
COMPETING_FACT: Final = "{causes} (competing causes)"

#: The Question fact of a single-row longitudinal table, keyed as the meanings are.
LONGITUDINAL_QUESTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "ey": "mean {Y}{at} under plan {d}",
        "ate": "average effect on {Y}{at} of plan {d} instead of {r}",
        "risk": "risk of the event by time {t} under plan {d}",
        "risk_ate": "change in the risk of the event by time {t}, plan {d} instead of {r}",
        "cif": "risk of {cause} by time {t} under plan {d}",
        "cif_ate": "change in the risk of {cause} by time {t}, plan {d} instead of {r}",
        "msm": "working-model coefficient of {term}",
        "rmst": "mean event-free time up to time {t} under plan {d}",
        "rmst_ate": "change in the mean event-free time up to time {t}, plan {d} instead of {r}",
        "rmtl": "mean time lost to {cause} before time {t} under plan {d}",
        "rmtl_ate": (
            "change in the mean time lost to {cause} before time {t}, plan {d} instead of {r}"
        ),
    }
)

#: The Question fact when a longitudinal table reports several rows.
LONGITUDINAL_SEVERAL_ROWS: Final = "{Y} under each plan; each row is defined below"
#: The outcome a several-row Question names on a fit with an outcome at every time point.
REPEATED_OUTCOME: Final = "the outcome at each time point"
#: The Question fact of a working-model fit.
LONGITUDINAL_MSM_QUESTION: Final = (
    "working-model projection of the plan means of {Y}; each row is defined below"
)

#: The start of the fit-time warning a longitudinal ``weights_capped`` note restates.
CUMULATIVE_TRUNCATION_WARNING: Final = "Cumulative mechanism truncation exceeded"
#: Where a longitudinal note's largest share came from, on a fit with repeated splits.
IN_ONE_SPLIT: Final = ", in at least one split"

#: The titles and column labels of the longitudinal tables.
PLANS_TITLE: Final = "What each plan assigns and who followed it to the end"
PLANS_SPLIT_TITLE: Final = (
    "What each plan assigns and who followed it to the end (split one of {repeats})"
)
PLAN: Final = "plan"
ASSIGNS: Final = "assigns"
IN_PLAN: Final = "followed"
#: The count column of a tilt plan, which keeps every unit at risk: the units observed.
OBSERVED_TO_END: Final = "observed"
FOLLOWED_IN_DATA: Final = "followed in data"
LARGEST_WEIGHT: Final = "max weight"
EFFECTIVE_N: Final = "effective size"
BOOTSTRAP_BANDS_TITLE: Final = "Bootstrap sup-t {level} bands"

#: Plain words for one node of a plan.
PLAN_RULE: Final = "a declared rule"
PLAN_LEARNED: Final = "a rule learned in each training fold"
PLAN_NAMED_RULE: Final = "rule {name}"
PLAN_POLICY: Final = "a known random draw"
PLAN_NAMED_POLICY: Final = "random draw {name}"
PLAN_TILT: Final = "odds of treatment times {delta}"
PLAN_TILT_LEVELS: Final = "odds of each level times {factors}"
PLAN_NATURAL: Final = "the data's own treatment process"
PLAN_SHIFT: Final = "the observed treatment {delta}{cap}"
PLAN_SCALE: Final = "the observed treatment times {factor}{cap}"
PLAN_NAMED_MTP: Final = "policy {name}"
PLAN_EVERY_TIME: Final = "{words} at every time point"
PLAN_AT_TIME: Final = "{words} at time {t}"
PLAN_HELD: Final = "{words} from baseline, held"

#: The conditions a longitudinal fit with no study rests on, in plain words.
LONGITUDINAL_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "consistency: each observed history equals the potential history under the plan it followed",
    "no interference: one unit's outcome does not depend on other units' plans",
    "sequential exchangeability: at every time point, treatment and remaining under "
    "observation are independent of the potential outcomes given the recorded history",
    "sequential positivity: at every time point, every unit on a plan has a positive "
    "probability of the plan's treatment and of remaining under observation",
)
#: What an odds tilt needs in place of treatment positivity (Kennedy 2019; Kim, Kennedy and
#: Naimi 2021).
TILT_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "an odds tilt needs no treatment positivity at a tilt time point, because it keeps the "
    "support of each arm (Kennedy 2019, Theorem 1); a fixed, rule or random-draw time point "
    "still needs positivity wherever its plan puts mass",
    "dropout is missing at random given the recorded history, and each unit at risk remains "
    "under observation with positive probability (Kim, Kennedy and Naimi 2021, Assumptions "
    "A2-M and A3)",
)
#: The construction of each estimator, with its source, for the Method details section.
LONGITUDINAL_CONSTRUCTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tmle": (
            "A backward sequence of outcome regressions, each updated so that its estimating "
            "equation holds, from the last time point to the first."
        ),
        "sdr": (
            "Sequentially doubly robust estimation: a backward sequence of regressions of a "
            "transformed outcome, with no separate update step (Diaz, Williams, Hoffman and "
            "Schenck 2023, Section 5.3)."
        ),
        "ipsi": (
            "The mean of the influence function at the fitted models (Kennedy 2019, Algorithm "
            "1; Kim, Kennedy and Naimi 2021, Algorithm 1, under censoring). An odds tilt moves "
            "each unit's treatment probability pi to delta pi / (delta pi + 1 - pi)."
        ),
        "gcomp": (
            "The iterated conditional expectation plug-in (Bang and Robins 2005, Section 4), "
            "with no update step."
        ),
        "ipw": "Each unit's outcome weighted by the inverse probability of staying on the plan.",
        "parametric_gformula": (
            "Forward simulation of the fitted covariate, outcome and hazard models under each "
            "plan (Robins 1986; McGrath et al. 2020), with no update step."
        ),
    }
)
#: The caveat on a rule's follower counts, for the Settings section.
POLICY_FOLLOWERS: Final = (
    "A plan that draws each unit's treatment at random counts as followed by the units whose "
    "observed treatment the draw can give."
)
RULE_FOLLOWERS: Final = (
    "A rule's followers depend on their covariates, so the counts in the plan table describe "
    "this sample."
)
#: The ratio-diagnostic column labels of the support tables.
SUPPORT_COLUMNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "regime": "regime",
        "min_propensity": "smallest probability",
        "max_ratio": "largest ratio",
        "effective_n": "effective sample size",
        "score_load": "score load",
        "unsupported": "rows without support",
    }
)

EVERY_ROW: Final = "every row"

#: The sentence a summary adds, after a cluster-count status's reason, for the estimates whose
#: effective number of clusters falls below their clusters (X151-F1). Two decimals, so a count
#: just below 3 never prints as 3.0.
CLUSTERS_CONCENTRATED: Final = (
    "{names} {verb} {count} clusters, but their mass is concentrated: the effective number of "
    "clusters is {effective:.2f}."
)
#: The same sentence for estimates whose effective count equals their clusters.
CLUSTERS_EFFECTIVE: Final = "{names} {verb} {effective:.2f} effective clusters."
SECTION_HOW_TO_READ: Final = "How to read"

#: The notes of the structural, g-formula and overlap summaries (X89 T2).
T2_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "structural_model": "note",
        "check_splits": "note",
        "draw_order": "note",
        "simulation_share": "note",
        "unsupported_rows": "warning",
        "score_load": "note",
        "score_load_rows": "note",
        "natural_course_no_weights": "note",
        "degenerate_mechanism": "warning",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T2_NOTE_CODES})

T2_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "check_experimental": "cleverly marks this check experimental. {reason}",
        "check_splits": (
            "Each number is the mean over {k} fold splits, the first of them the fit's own."
        ),
        "draw_order": (
            "The order in which the covariates of one time point are drawn defines the "
            "models, so at most one order is correctly specified in general."
        ),
        "score_load": (
            "Score load reads the limited treatment model the fit used, while the ratios and "
            "their effective size read the estimated model before any limit. It counts the "
            "rows that effectively carry the estimating equation, of the rows the equation "
            "reads, so it is not the effective size of the ratios."
        ),
        "degenerate_mechanism": (
            "The treatment mechanism puts all but {tolerance} of its probability on one level for "
            "{share} of rows. At those rows a tilt barely moves the mechanism, so the estimate "
            "there is close to the natural course. If the mechanism was estimated, check that "
            "the treatment model is not overfit."
        ),
        "natural_course_no_weights": (
            "{name} has no row because it uses no treatment weights: its value is the mean of "
            "the observed outcome."
        ),
        "score_load_rows": (
            "Score load counts the rows that effectively carry the estimating equation, of the "
            "rows the equation reads, so it is not the effective size of the ratios."
        ),
        "simulation_share": (
            "The simulation contributes up to {share} of the variance ({name}); a larger "
            "n_draws lowers it."
        ),
        "structural_check": "result.check_model() compares the plan contrasts with LTMLE.",
        "structural_covariate_feature": (
            "A blip feature reads a covariate measured after baseline, so the fit reports the "
            "blips and the reference mean but no plan means or contrasts."
        ),
        "structural_model": (
            "The intervals hold under the linear structural nested mean model with the blip "
            "features declared at each time point. A blip that depends on an undeclared "
            "earlier treatment or covariate makes the coefficients, and the plan means read "
            "from them, biased."
        ),
        "unsupported_density": (
            "{name} moves {count} rows to a dose where the estimated density is exactly zero. "
            "This flags the density model; it does not prove that the effect is unidentified."
        ),
        "unsupported_rows": (
            "Rows given an arm whose estimated probability is exactly zero: {counts}. The data "
            "give no support there. If the true probability is zero, the effect is not "
            "identified for those rows."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T2_NOTE_TEXTS})


# ----------------------------------------------------------------- point-estimate objects (T1)

#: Header labels of the summaries of a single estimate, a test, a bootstrap, a cross-fitted
#: report and the method records a point fit keeps.
ESTIMAND: Final = "Estimand"
NULL_VALUE: Final = "Null value"
SCALE: Final = "Scale"
REFERENCE: Final = "Reference"
RESAMPLING: Final = "Resampling"
REPLICATES: Final = "Replicates asked for"
USABLE_REPLICATES: Final = "Usable replicates"
ESTIMANDS_COVERED: Final = "Estimands"
FAILED: Final = "Failed"
INTERVAL: Final = "Interval"
FOLDS: Final = "Folds"
SPLITS: Final = "Splits"
CANDIDATES: Final = "Candidates"
CHOSEN: Final = "Chosen"
CRITERION: Final = "Criterion"
SEARCH: Final = "Search"
SEARCH_WORK: Final = "Search work"
COVARIATES_SEARCHED: Final = "Covariates searched"
ADJUSTMENT: Final = "Multiple testing"
#: What a step-down max-T note adds before its label's reason when the label is experimental.
ADJUSTMENT_EXPERIMENTAL: Final = "This claim is experimental."
LOSS: Final = "Loss"
BEST: Final = "Best candidate"
ENSEMBLE_RISK: Final = "Ensemble CV risk"
GUARD: Final = "Extra equations for"
REDUCTION: Final = "Extra regressions"
FORM: Final = "Form"
ROUNDS: Final = "Rounds"
STOPPED: Final = "Stopped"
SOURCE: Final = "Source"
TRAINING_SETS: Final = "Training sets"
INTERMEDIATE: Final = "Intermediate"
CRITICAL_VALUE: Final = "Critical value"
MULTIPLIER_DRAWS: Final = "Multiplier draws"
MULTIPLIER_KIND: Final = "Multiplier weights"
#: What the Reference header of a band summary prints for each ``band_reference``.
BAND_REFERENCE_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {"normal": "normal", "t": "t, one df per row"}
)
#: The df cell of a ``"t"`` band row whose degrees of freedom the floor raised.
BAND_DF_FLOOR_TEXT: Final = "{floor} (floor)"
STATISTIC: Final = "statistic"

HEADER_LABELS = HEADER_LABELS | {
    ESTIMAND,
    NULL_VALUE,
    SCALE,
    REFERENCE,
    RESAMPLING,
    REPLICATES,
    USABLE_REPLICATES,
    ESTIMANDS_COVERED,
    FAILED,
    INTERVAL,
    FOLDS,
    SPLITS,
    CANDIDATES,
    CHOSEN,
    CRITERION,
    SEARCH,
    COVARIATES_SEARCHED,
    ADJUSTMENT,
    LOSS,
    BEST,
    ENSEMBLE_RISK,
    GUARD,
    REDUCTION,
    FORM,
    ROUNDS,
    STOPPED,
    DESIGN,
    STRATA,
    SOURCE,
    TRAINING_SETS,
    INTERMEDIATE,
    CRITICAL_VALUE,
    MULTIPLIER_DRAWS,
    MULTIPLIER_KIND,
}

#: Titles of the T1 summaries.
ESTIMATE_ONE_TITLE: Final = "Estimate: {name}"
WALD_TITLE: Final = "Wald test: {name}"
BOOTSTRAP_TITLE: Final = "Bootstrap replicates"
BOOTSTRAP_INTERVAL_TITLE: Final = "Bootstrap interval"
BANDS_TITLE: Final = "Simultaneous {level} bands"
SPREAD_TITLE: Final = "Spread across cross-fitting splits"
SEARCH_TITLE: Final = "Collaborative treatment-model search"
ENSEMBLE_TITLE: Final = "Super learner"
EXPOSURE_RANKING_TITLE: Final = "Exposure ranking"
OAT_TITLE: Final = "Outcome-adaptive treatment model"
DERIVATIVE_TITLE: Final = "Collaborative TMLE, derivative form"
REDUCED_TITLE: Final = "DR-TMLE extra regressions"
IPTW_TITLE: Final = "Adaptive IPTW fit"
CV_TITLE: Final = "Cross-validated estimates"
RESULT_SET_TITLE: Final = "Controlled direct effects ({method})"
#: The Question of a result set over several levels of the intermediate variable.
RESULT_SET_QUESTION: Final = "effect of {A} on {Y} with {Z} held at each level below for every unit"

#: The parts of an outcome-adaptive per-arm treatment model, keyed by the start of the
#: factor label ``CTMLEOutcomeAdaptiveFit.factors`` records.
OAT_FACTORS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "P(A=a": "treatment",
        "P(Delta=1": "outcome recorded",
        "P(Delta_A=1": "treatment recorded",
    }
)
#: Where a derivative-form fit took its two treatment models, keyed by ``source``.
DERIVATIVE_SOURCES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "lasso": "lasso path",
        "learners": "two declared learners",
        "arrays": "two declared probability arrays",
    }
)
#: The two forms of an Adaptive IPTW estimate, keyed by ``form``.
IPTW_FORMS: Final[Mapping[str, str]] = MappingProxyType(
    {"targeted": "targeted", "one_step": "one-step"}
)
#: Which treatment probabilities enter the reported estimate.
IPTW_ESTIMATE: Final[Mapping[str, str]] = MappingProxyType(
    {
        "targeted": "The estimate is the weighted mean using the treatment model "
        "after the last round.",
        "one_step": "The one-step estimate corrects the initial weighted mean using "
        "the initial treatment model and the initial reduced outcome regression.",
    }
)
#: Why the Adaptive IPTW weight adjustment stopped, keyed by ``stop``.
IPTW_STOPS: Final[Mapping[str, str]] = MappingProxyType(
    {"tolerance": "converged", "cap": "round limit"}
)
#: The spread columns of a cross-validated report, keyed by its frame column.
CV_SPREAD_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "cv_std_err": "CV std. error",
        "cv_plugin_std_err": "CV SE (diagnostic)",
        "pooled_std_err": "std. error",
        "pooled_plugin_std_err": "plug-in SE (diagnostic)",
    }
)
#: The row label of a one-row bootstrap table.
REPLICATES_ROW: Final = "replicates"
#: The kind of a bootstrap interval, keyed by ``BootstrapSummary.interval``.
BOOTSTRAP_INTERVAL_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {"percentile": "percentile", "bca": "BCa"}
)
#: What a bootstrap resamples, keyed by ``BootstrapResult.resampling``.
RESAMPLING_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {"iid": "rows", "cluster": "clusters"}
)

#: The row label of a result set's estimate at one level of the intermediate variable.
LEVEL_ROW: Final = "{name} at {Z} = {z}"

#: Plain words for the scale an estimate's interval is built on, keyed by ``scale``.
SCALE_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "difference": "difference",
        "level": "level",
        "fraction": "fraction",
        "ratio": "ratio (interval on the log scale)",
    }
)

#: Plain words for each collaborative search, keyed by the ``strategy=`` of ``CTMLE``.
CTMLE_SEARCHES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "greedy": "adding covariates one at a time",
        "ordered": "adding covariates in a fixed order",
        "discrete": "over declared covariate sets",
        "lasso": "along a lasso penalty path",
        "learners": "over declared learners",
        "oat": "outcome-adaptive",
        "derivative": "derivative form",
    }
)

#: The order an ``ordered`` search adds covariates in, keyed by ``preorder``.
CTMLE_PREORDERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "logistic": "ranked by a logistic fit of the treatment",
        "partial_correlation": "ranked by partial correlation with the outcome residual",
        "custom": "as declared",
    }
)

#: The losses a collaborative search and a super learner score candidates by.
LOSS_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "loglik": "negative log-likelihood",
        "squared": "squared error",
        "mse": "squared error",
        "squared_error": "squared error",
        "nll": "negative log-likelihood",
        "neg_log_likelihood": "negative log-likelihood",
        "log_loss": "negative log-likelihood",
        "negative_log_likelihood": "negative log-likelihood",
    }
)

#: What each DR-TMLE guard protects against, keyed by the guard name.
GUARD_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Q": "a wrong outcome model",
        "g": "a wrong treatment model",
    }
)

#: What the extra equations of each DR-TMLE guard are shown to do, keyed by the guard
#: name. ``drtmle.py``'s module docstring states the conditions: the one-wrong interval is
#: valid for a known mechanism, conservative for a correctly specified parametric one, not
#: established for a data-adaptive learner, and not established at all with the mechanism
#: wrong.
GUARD_SENTENCES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "declared": (
            "Equation (10) is left out because the probabilities are declared. A "
            "wrong declaration is not repaired. Leave out the column if the "
            "probabilities are uncertain. The interval is then withheld."
        ),
        "Q": (
            "The fit solved extra equations meant to keep the interval valid when the "
            "outcome model is wrong. With the outcome model wrong, the interval is valid when "
            "the treatment probabilities are known, conservative (wider than needed) when "
            "they come from a correctly specified parametric model, and not established for "
            "a flexible learner."
        ),
        "g": (
            "The fit solved the extra equations meant for a wrong treatment model. When the "
            "treatment model is wrong, no result shows that the interval keeps its coverage."
        ),
    }
)

#: The Method details line of a DR-TMLE fit whose design restricts the treatment model to
#: ``{names}``: when the restriction fails, the treatment model is wrong, and the
#: mechanism-wrong rows of the one-wrong table of the DR-TMLE theorem page decide the interval.
DRTMLE_RESTRICTED: Final = (
    "The treatment model reads only {names}, as the design declares. If treatment depends "
    "on other covariates too, the treatment model is wrong, and no result shows that the "
    "interval keeps its coverage."
)
#: The Method details lines of an Adaptive IPTW fit whose design restricts the treatment
#: model. It fits no outcome model, so it is consistent only when the omitted covariates
#: confound nothing beyond ``{names}``.
IPTW_RESTRICTED: Final = "The treatment model reads only {names}, as the design declares."
IPTW_RESTRICTED_OMITTED: Final = (
    " The estimate is consistent only when {omitted} add no confounding beyond those."
)
#: The Method details line of a collaborative search drawn from a declared pool.
SEARCH_POOL: Final = "The search drew only from {names}, as the design declares."

#: The extra regressions of each DR-TMLE construction, keyed by ``reduction``.
REDUCTION_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "univariate": "three one-dimensional",
        "bivariate": "two, one of them two-dimensional",
        "missing_outcome": "five, for missing outcomes",
    }
)

#: Plain names of the DR-TMLE extra regressions, keyed by ``ReducedFit.diagnostics`` key.
REDUCED_REGRESSIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "qr": "outcome error on treatment probability",
        "gr1": "treatment on outcome prediction",
        "gr1_bivariate": "treatment on outcome and treatment predictions",
        "gr2": "weighted treatment error on outcome prediction",
        "gamma_a": "treatment on outcome prediction",
        "gamma_m": "outcome recorded on outcome prediction",
        "r_a": "weighted treatment error on outcome prediction",
        "r_m": "weighted recording error on outcome prediction",
        "e": "outcome error on P(treated and recorded)",
    }
)

#: The column labels of the T1 tables.
REPLICATE_COLUMNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "usable": "usable",
        "mean": "mean",
        "sd": "SD of replicates",
        "smallest": "smallest",
        "largest": "largest",
    }
)
SPREAD_DIAGNOSTIC: Final = "spread (diagnostic)"
SPREAD_RATIO: Final = "spread / SE"
SPREAD_RATIO_PLUGIN: Final = "spread / plug-in SE"
SPREAD_PLUGIN_SE: Final = "plug-in SE"
FOLD_AVERAGED: Final = "fold-averaged"
WHOLE_SAMPLE: Final = "whole-sample"
FOLD_SD: Final = "fold SD"
FOLD_RANGE: Final = "fold range"
ADJUSTED_P_VALUE: Final = "adjusted p-value"
CV_RISK: Final = "CV risk"
IN_SAMPLE_RISK: Final = "in-sample risk"
WEIGHT: Final = "weight"
TREATMENT_MODEL_COLUMN: Final = "treatment model"
LOWER: Final = "lower"
UPPER: Final = "upper"
#: The marks a search table puts beside the candidate the fit reports.
CHOSEN_MARK: Final = "chosen"
FINAL_MARK: Final = "final step"

#: More note codes, used by the point-estimate objects (thread T1).
T1_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "rounds_capped": "warning",
        "levels_separate": "note",
        "null_scale": "note",
        "bootstrap_failed": "warning",
        "bootstrap_unidentified": "warning",
        "bootstrap_withheld": "warning",
        "bootstrap_describes": "note",
        "split_spread": "note",
        "spread_missing": "note",
        "cv_two_reports": "note",
        "cv_other_report": "note",
        "cv_first_split": "note",
        "left_out": "note",
        "search_stopped": "note",
        "risk_order": "warning",
        "stacked_interval": "note",
        "ordinary_tmle": "note",
        "multiple_testing": "note",
        "multiple_testing_bh": "note",
        "separate_fits": "note",
        "learners_failed": "warning",
        "ensemble_risk": "note",
        "fit_cautions": "warning",
        "fit_cautions_listed": "warning",
        "stacked_refused": "note",
        "rows_shown": "note",
        "guard_scope": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T1_NOTE_CODES})

T1_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "rounds_capped": (
            "The weight adjustment stopped at its round limit ({rounds}) before the "
            "weights converged for every estimate, so an estimate may keep part "
            "of the bias the adjustment is meant to remove."
        ),
        "levels_separate": (
            "Each level of {Z} is a different parameter. The levels do not split the total "
            "effect into direct and indirect parts, and their difference is an interaction "
            "contrast, not a mediated effect."
        ),
        "null_scale": (
            "The test compares the estimate with the null value on the {scale} scale, where "
            "the interval is built."
        ),
        "bootstrap_failed": (
            "{failed} of {requested} replicates gave no usable estimate and are left out. If "
            "those were the resamples where a treatment group was rarest, the remaining "
            "spread, and any interval from it, can be too narrow."
        ),
        "bootstrap_unidentified": (
            "In {count} of the {requested} resamples the rows did not identify the working "
            "model's terms, because a feature was too rare."
        ),
        "bootstrap_withheld": "{reason}",
        "bootstrap_describes": (
            "These numbers describe the replicate estimates. The fitted result's summary "
            "says whether they give a confidence interval for this fit."
        ),
        "bootstrap_describes_one": (
            "These numbers describe the replicate estimates of one row. The fitted result's "
            "summary says whether the interval is a confidence interval for this fit."
        ),
        "split_spread": (
            "Each spread is the standard deviation of the estimate across {repeats} random "
            "splits into folds. It shows how much the split moved the estimate; it is a "
            "diagnostic, not a standard error. {tail}"
        ),
        "spread_missing": (
            "{names} {verb} no spread: a split gave a value that is not finite on the scale "
            "of the interval."
        ),
        "cv_two_reports": (
            "The fold-averaged estimate evaluates the parameter inside each fold and "
            "averages the folds, with {spread}. The whole-sample estimate puts the held-out "
            "predictions together and evaluates them once. They agree for the means and the "
            "average effect when every fold carries the same total weight, and they can "
            "differ for ratios and for effects among the treated or untreated. Neither "
            "column here holds the correction for few effective rows in a treatment group, so "
            "the interval in the result's main table can be wider."
        ),
        "cv_other_report": (
            "The result reports the {headline} estimate. Its evidence label does not cover the "
            "{other} estimate, which is experimental in this report."
        ),
        "cv_first_split": (
            "Both estimates combine {repeats} splits by their median; the fold columns "
            "describe the first split only."
        ),
        "cv_first_split_mean": (
            "Both estimates combine {repeats} splits by their mean; the fold columns "
            "describe the first split only."
        ),
        "left_out": (
            "The chosen treatment model leaves out {names}. The search chose by the "
            "cross-validated criterion of the adjusted outcome predictions; it does not show "
            "why a covariate was left out."
        ),
        "search_stopped": (
            "The search stopped after candidate {stopped}: {patience} since the best one so "
            "far had a higher cross-validated risk, which is the stopping rule. Later "
            "candidates were {later}."
        ),
        "search_never_stopped": (
            "The stopping rule (patience {patience}) never triggered, so every candidate "
            "was scored."
        ),
        "risk_order": (
            "The declared learners are not ordered from least to most adaptive: the "
            "treatment-model risk rises at candidate {names}. The search assumes that order."
        ),
        "ordinary_tmle": (
            "No extra regressions were fitted (an empty guard), so the estimate is the "
            "ordinary TMLE."
        ),
        "multiple_testing": (
            "The adjusted p-values control the family-wise error rate, the chance of any "
            "false finding among the {count} tests. They use the correlation of the "
            "candidates' fits, and they also bound the false discovery rate. The intervals and "
            "the unadjusted p-values are each candidate's own."
        ),
        "multiple_testing_bh": (
            "The adjusted p-values aim at a false discovery rate over the {count} tests "
            "(Benjamini-Hochberg). No theorem guarantees that rate for two-sided tests that "
            "share rows, and correlated two-sided tests can exceed it, so this claim is "
            "experimental. adjustment='max_t' controls the family-wise error rate instead."
        ),
        "separate_fits": (
            "Each row comes from its own fit with that candidate as the treatment; the "
            "full summary lists what each fit adjusts for. Each row needs its own no-unmeasured-"
            "confounding and positivity conditions, and a row is not the candidate's share "
            "of one effect."
        ),
        "learners_failed": "These candidates failed to fit and were left out: {names}.",
        "ensemble_risk": (
            "Each candidate's CV risk is scored on held-out folds. The ensemble's weights "
            "were chosen on those same held-out predictions, so its CV risk is optimistic "
            "beside the candidates' risks."
        ),
        "fit_cautions": (
            "The fits of {names} carry warnings that change how to read their rows; print "
            "each with result.fits[name].summary()."
        ),
        "fit_cautions_listed": (
            "The fits of {names} carry warnings that change how to read their rows. This run "
            "kept no fits (keep_fits=False), so they are listed here: {listing}"
        ),
        "stacked_interval": (
            "Each interval is pointwise and comes from one stacked estimating equation of "
            "the declared parametric outcome and treatment models{weights}. It covers the "
            "arm mean when the outcome model is correct; otherwise it covers the value the "
            "estimate settles at, which can move with the sample size while a limit on the "
            "treatment probabilities binds."
        ),
        "stacked_weights": (
            ", with the data weights in every equation, so the interval treats the weights as fixed"
        ),
        "stacked_weights_estimated": (
            ", with the data weights in every equation, so the interval treats the weights "
            "as fixed although they are declared estimated"
        ),
        "stacked_refused": "No stacked interval: {reason}",
        "rows_shown": (
            "The table shows {shown} of the {total} candidates: the first, the last, the "
            "chosen one and each one whose covariates change. selection.to_frame() lists "
            "them all."
        ),
        "spread_withheld": (
            "No interval for {names}, so the std. error column is empty there; the spread "
            "is still a diagnostic of the split."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T1_NOTE_TEXTS})

#: The end of the ``split_spread`` note, by whether the fit supplies an interval and, if it
#: does, whether it combines the splits by their median or, on a learned-rule fit, their mean.
SPLIT_SPREAD_TAILS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "inference": "The reported std. error already includes it.",
        "inference_mean": (
            "The reported std. error does not add it: each split has its own target, and "
            "each row estimates the mean of those targets."
        ),
        "withheld": ("The fit gives no interval, so the plug-in SE beside it is a diagnostic too."),
    }
)
#: What the fold-averaged estimate of a cross-validated report carries, by the same rule.
CV_SPREAD_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "inference": "the cross-validated standard error",
        "withheld": (
            "a cross-validated spread that is a diagnostic here, as the fit gives no interval"
        ),
    }
)
#: The Adaptive IPTW cap warning ``rounds_capped`` restates.
RESTATED_WARNINGS = MappingProxyType(
    {
        **RESTATED_WARNINGS,
        "rounds_capped": ("before the relative score reached tol=",),
        "risk_order": ("strategy='learners' needs treatment_candidates= ordered",),
    }
)

# ----------------------------------------------------------------- sensitivity analyses (T4)

#: Header labels of the sensitivity summaries. ``POPULATION`` and ``SCALE`` above serve too.
ESTIMATE_ANALYSED: Final = "Estimate"
OUTCOME_STRENGTH: Final = "Outcome-side strength"
TREATMENT_STRENGTH: Final = "Treatment-side strength"
ALIGNMENT: Final = "Alignment"
LARGEST_SHIFT: Final = "Largest shift"
CONCLUSION: Final = "Conclusion"
BENCHMARK_COVARIATES: Final = "Benchmark covariates"
IMPLIED_ALIGNMENT: Final = "Implied alignment"
GRID: Final = "Grid"
MISSING_OUTCOMES: Final = "Missing outcomes"
DIRECTION: Final = "Direction"
MOVEMENT: Final = "Movement"
CELLS: Final = "Cells"
REPEATED_SPLITS: Final = "Repeated splits"

HEADER_LABELS = HEADER_LABELS | {
    ESTIMATE_ANALYSED,
    OUTCOME_STRENGTH,
    TREATMENT_STRENGTH,
    ALIGNMENT,
    LARGEST_SHIFT,
    CONCLUSION,
    BENCHMARK_COVARIATES,
    IMPLIED_ALIGNMENT,
    GRID,
    MISSING_OUTCOMES,
    DIRECTION,
    MOVEMENT,
    CELLS,
    REPEATED_SPLITS,
}

T4_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        # The sensitivity analyses (X89 T4).
        "sensitivity_assumption": "note",
        "no_inference_sensitivity": "warning",
        "limits_withheld": "warning",
        "limits_descriptive": "warning",
        "limits_descriptive_gamma": "warning",
        "limits_descriptive_level": "warning",
        "limits_descriptive_width": "warning",
        "limits_descriptive_crowding": "warning",
        "limits_descriptive_strength": "warning",
        "tilt_descriptive_gamma": "warning",
        "tilt_descriptive_between": "warning",
        "tilt_descriptive_width": "warning",
        "tilt_descriptive_crowding": "warning",
        "rv_limit": "note",
        "alignment_stated": "note",
        "joint_strength": "note",
        "consistent_mechanism": "note",
        "strength_clipped": "note",
        "grid_thinned": "note",
        "approximate_scale": "note",
        "censoring_conditions": "note",
        "per_arm_conditions": "note",
        "bound_truncated": "note",
        "tilt_diagnostic": "note",
        "association_reading": "note",
        "population_moves": "note",
        "incremental_reading": "note",
        "learned_rule_reading": "note",
        "learned_rule_bound": "note",
        "optimal_rule_reading": "note",
        "uniform_benchmark": "note",
        "optimal_rule_bound": "note",
        "observation_reads": "note",
        "bounded_rows": "note",
        "redrawn_folds": "note",
        "cells_failed": "warning",
        "calibration_nan": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T4_NOTE_CODES})

T4_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        # The sensitivity analyses (X89 T4). ``assumption_<analysis>`` texts are the
        # ``sensitivity_assumption`` note of each analysis; ``verdict_*`` texts are its
        # one reading sentence.
        "no_inference_sensitivity": (
            "No confidence statement for {names}. {reason} The {label} is a diagnostic, "
            "and it claims no coverage."
        ),
        "assumption_bounds": (
            "The range is the estimate moved down and up by the largest bias that variables "
            "the adjustment left out could, at worst, cause at the stated strengths. cf_y is "
            "the share of the outcome variation left after adjustment that they would "
            "explain, cf_d the share of the average squared weight that only they would add, "
            "and rho how far their two effects line up (one is the worst case)."
        ),
        "assumption_bounds_limits": (
            "Each one-sided limit is a {level} confidence limit for its own end of the range: "
            "the lower limit for the lower end, the upper limit for the upper end."
        ),
        "verdict_rv_reached": (
            "Left-out variables with both strengths at {rv} could, at worst, move the "
            "estimate to {null}{alignment}; weaker ones, with both strengths below {rv}, "
            "could not."
        ),
        "verdict_rv_at_null": (
            "The estimate already equals {null}, so the robustness value is zero."
        ),
        "verdict_rv_unreached": (
            "No left-out variables with equal strengths below one could move the estimate to "
            "{null}{alignment}."
        ),
        "rv_limit": (
            "The {limit} robustness value (RVa) is the same strength for the {level} "
            "one-sided limit nearest {null}: below it, that limit stays on its side of "
            "{null}."
        ),
        "rv_limit_plugin": (
            "The plug-in limit robustness value is the same strength for the plug-in limit "
            "nearest {null}, a diagnostic that claims no coverage: below it, that limit "
            "stays on its side of {null}."
        ),
        "assumption_robustness": (
            "The robustness value is the strength that left-out variables would need, with "
            "the same value for cf_y (the share of the outcome variation left after "
            "adjustment that they would explain) and cf_d (the share of the average squared "
            "weight that only they would add), to move the estimate to {null}."
        ),
        "alignment_stated": (
            "rho = {rho} assumes the two effects of the left-out variables line up less "
            "than in the worst case, where rho is one."
        ),
        "assumption_elements": (
            "The bias scale is the square root of the product of the first two rows. A bound "
            "multiplies it by a factor that grows with the strengths of the left-out "
            "variables, so these rows give the range at any strengths."
        ),
        "assumption_benchmark": (
            "A common calibration (Chernozhukov et al.) takes these as the strengths that "
            "left-out variables would have if leaving them out hurt the fit as much as "
            "leaving out {covariates} does. Leaving those out moved the estimate by {delta}."
        ),
        "benchmark_pointer": (
            "Pass this record as benchmark= to result.sensitivity.omitted_confounding() for "
            "the range at these strengths."
        ),
        "assumption_contour": (
            "Each cell is the {bound} end of the range for {estimand} when the variables the "
            "adjustment left out have the outcome-side strength of its row (cf_y) and the "
            "treatment-side strength of its column (cf_d), at alignment {rho}."
        ),
        # One sentence each: a battery row prints a reading up to its first full stop, and the
        # equal-strength condition, the conversion and the trade-off all have to reach it.
        "verdict_evalue": (
            "With equal links to the treatment and the outcome, an unmeasured confounder would "
            "need a risk ratio of {point} with each{conversion}, beyond the measured "
            "covariates, to explain away the estimate, {limit}{trade_off}."
        ),
        "verdict_evalue_per_arm": (
            "With four equal links, an unmeasured confounder would need a risk ratio of {point} "
            "in each of four associations{conversion}, with the treatment and with the outcome "
            "in each of the two arms, beyond the measured covariates, to explain away the "
            "estimate, {limit}{trade_off}."
        ),
        "evalue_limit_reached": "and {limit} to move the interval to the null",
        "evalue_limit_covers": "and the interval already includes the null",
        "evalue_approximate": " (approximate, because the effect was converted to a risk ratio)",
        "evalue_trade_off": (
            "; a weaker link to one needs a stronger link to the other, and "
            "sensitivity.evalue(...).plot() draws the pairs"
        ),
        "evalue_trade_off_per_arm": (
            "; a weaker link needs a stronger one elsewhere, and "
            "sensitivity.evalue(...).plot() draws the pairs that both arms can share"
        ),
        "assumption_evalue": (
            "The E-value is the strength at which the confounder's associations with the "
            "treatment and with the outcome, taken as equal, could explain the estimate "
            "away. Unequal strengths can trade off: one association may be below the "
            "E-value if the other is above it."
        ),
        "assumption_evalue_per_arm": (
            "The estimate holds the intermediate fixed, so its bias is a product of one "
            "bounding factor per arm, and the E-value is the equal strength of all four "
            "risk-ratio associations, two per arm. Unequal strengths can trade off."
        ),
        "evalue_conversion_or": (
            "The odds ratio was converted to a risk ratio by its square root, an "
            "approximation for common outcomes that can land above or below the true risk "
            "ratio."
        ),
        "evalue_conversion_rd": (
            "The risk difference was converted to a risk ratio with the estimated risk of "
            "the reference arm, held fixed, so the sampling error of that risk is ignored."
        ),
        "evalue_conversion_smd": (
            "The mean difference was divided by the outcome's standard deviation and "
            "converted to a risk ratio through an odds ratio; each step is an approximation."
        ),
        "evalue_derived": (
            "The risk ratio {name} was derived from the models fitted for the reported "
            "{source}, with no model refit."
        ),
        "censoring_conditions": (
            "The risk is the chance of the event by the horizon. The E-value also assumes "
            "that censoring is random given the treatment and covariates, and that the "
            "unmeasured confounder does not affect censoring."
        ),
        "per_arm_conditions": (
            "It also assumes the confounder is a baseline variable the treatment does not "
            "affect, that every unit could receive each treatment and intermediate level, "
            "and that no common cause of the intermediate and the outcome is affected by "
            "the treatment."
        ),
        "assumption_marginal": (
            "gamma is the largest factor by which an unmeasured confounder may change a "
            "unit's odds of treatment, given the covariates, in either direction, with no "
            "limit on its link to the outcome. The range holds every value of {estimand} "
            "that allows, if this confounder is all the adjustment missed. At a gamma of one, no "
            "unmeasured confounding, the range shrinks to one value, the bound's own doubly "
            "robust estimate, close to the fit's."
        ),
        "marginal_interval": (
            "In large samples the interval contains the true range with probability at "
            "least {level}, if either the treatment model or the outcome-quantile model is "
            "right."
        ),
        "assumption_tilt": (
            "gamma is how far the average outcome of units whose outcome is missing differs "
            "from that of recorded units with the same treatment and covariates, on the "
            "log-odds scale of the outcome rescaled to run from zero to one{arm_clause}. A "
            "gamma of zero is the main analysis, which assumes outcomes are missing at "
            "random. {direction}"
        ),
        "tilt_direction": "A positive gamma means the missing outcomes were higher.",
        "tilt_direction_arms": (
            "Where gamma times an arm's factor is positive, that arm's missing outcomes were "
            "higher; a factor of zero leaves the arm at missing at random."
        ),
        "assumption_surface": (
            "Each cell adds a simulated common cause of {moved} and the outcome, refits the "
            "analysis, and reports how far the estimate moved. The surface is qualitative: "
            "it is not a bound and carries no interval. {laws}"
        ),
        "law_binary": (
            "The treatment strength is the share of units, those highest on the simulated "
            "cause, whose treatment is flipped."
        ),
        "law_categorical": (
            "The treatment strength is the share of units in arms {a} and {b}, those highest "
            "on the simulated cause, whose arms are swapped."
        ),
        "law_continuous": (
            "The treatment strength is how far the dose moves per standard deviation of the "
            "simulated cause."
        ),
        "law_vector": (
            "Each binary component flips for a share of units, those highest on the "
            "simulated cause, set by its strength, and each dose moves by its strength per "
            "standard deviation of the cause."
        ),
        "law_longitudinal": (
            "Each treatment node flips for a share of units, those highest on the simulated "
            "cause, set by its strength; one cause value per unit is shared by every node "
            "and the outcome."
        ),
        "law_intermediate": (
            "Every cell holds the treatment and flips the intermediate {name} for a share of "
            "units, those highest on the simulated cause, so the cause confounds the "
            "intermediate and the outcome."
        ),
        "law_outcome_gaussian": (
            "The outcome moves by its strength, with the sign reversed, per standard "
            "deviation of the simulated cause."
        ),
        "law_outcome_binomial": (
            "The outcome flips for a share of units, those highest on the simulated cause, "
            "set by the outcome strength."
        ),
        "law_outcome_panel_hazard": (
            "Each unit's per-node event log-odds shifts by the outcome strength times its "
            "value of the simulated cause, and censoring is redrawn where the treatment "
            "changed."
        ),
        "law_outcome_continuous_hazard": (
            "Each unit's cause-specific log-hazards ({causes}) shift by the outcome strength "
            "times its value of the simulated cause; event and censoring times are redrawn "
            "from the replay's Cox fits, and censoring is redrawn where the treatment changed."
        ),
        "law_outcome_logit": (
            "The outcome moves on the log-odds scale of its declared bounds, so it stays "
            "inside them, and the outcome strength is not in standard-deviation units: "
            "compare cells across fits by their outcome association."
        ),
        "law_outcome_normal_score": (
            "The outcome moves on a normal-score scale and is mapped back inside its "
            "declared bounds, so the law depends on the sample, and the outcome strength is "
            "not in standard-deviation units: compare cells across fits by their outcome "
            "association."
        ),
        "association_defined": (
            "An association column is the correlation, on these data, between the simulated "
            "cause and the treatment{intermediate} the cell produced{stratum}."
        ),
        "incremental_reading": (
            "Each cell refits the treatment model, and the shift in treatment odds reads "
            "that refitted model, so a cell moves the intervention along with the "
            "confounding."
        ),
        "learned_rule_reading": (
            "Each cell keeps every unit's learned rule fixed, so it reads confounding of "
            "those fixed rules, not of the procedure that learned them."
        ),
        "learned_rule_bound": (
            "The bound keeps the rules the fit learned fixed, so it reads confounding of the "
            "value of those fixed rules, not of the procedure that learned them."
        ),
        "rule_limits": (
            "Each one-sided limit adds the sampling uncertainty of the estimate and of the "
            "bias to its end of the range."
        ),
        "rule_limits_fold": (
            "The bias the limits read for the learned rules scores each fold's rule only on "
            "the rows that rule was not learned from."
        ),
        "optimal_rule_limits_exact": (
            "The limit on the side the best rule's value pushes reads the same largest bias "
            "as the range, read exactly from the known treatment probabilities."
        ),
        "optimal_rule_limits_majorant": (
            "The limit on the side the best rule's value pushes reads a doubly robust upper "
            "bound on the largest bias of the range, because that largest bias has no "
            "standard error when the treatment probabilities are estimated."
        ),
        "optimal_rule_reading": (
            "Each cell learns the rule again from its altered data, so it reads confounding "
            "of the value of the best rule, and the rule itself moves with the confounding."
        ),
        "optimal_rule_bound": (
            "The bound reads the strengths as limits that hold for every rule, random rules "
            "included. One side is the bound of the value of the rules the fit learned, and "
            "the side the best rule's value pushes adds the largest bias any rule can carry, "
            "so the interval is not symmetric."
        ),
        "optimal_rule_bound_natural_course": (
            "The bound reads the strengths as limits that hold for every fixed rule and for "
            "the average of the rules the fit learned, not for every random rule: compared "
            "with current practice, a random rule could copy current practice, and then no limit "
            "short of "
            "the largest strength would hold. One side is the bound of the learned rules' "
            "gap, and the side the best rule's value pushes adds the largest bias any fixed "
            "rule can carry, so the interval is not symmetric."
        ),
        "observation_reads": (
            "The cells that move the treatment are valid only if whether a value is recorded "
            "depends on {reads} alone, as declared."
        ),
        "bounded_rows": (
            "A share {share} of recorded outcomes sits at a bound and never moves in any cell."
        ),
        "redrawn_folds": (
            "Each refit redraws the cross-fitting folds, so every movement includes fold "
            "noise; the anchor is the original fit."
        ),
        "limits_withheld_learner": (
            "No one-sided limits or limit robustness value: the plug-in estimate of the "
            "average squared weight has a standard error only for a "
            "declared known treatment model or a qualifying scikit-learn LogisticRegression, "
            "and this fit's treatment model does not qualify. {alternative}"
        ),
        "limits_withheld_configuration": (
            "No one-sided limits or limit robustness value: this bound's weight also reads "
            "a second model or a stratum share, and the standard error of the plug-in "
            "estimate covers the treatment model alone. "
            "{alternative}"
        ),
        "limits_withheld_correction": (
            "No one-sided limits or limit robustness value: the plug-in estimate of the "
            "average squared weight needs a correction before it "
            "has a standard error, and the correction does not hold on this fit. "
            "{alternative}"
        ),
        "limits_withheld_fit": (
            "No one-sided limits or limit robustness value: the standard error of the "
            "plug-in estimate of the average squared weight cannot be built from this "
            "fit's stored treatment model. {alternative}"
        ),
        "limits_withheld_consistent": (
            "No one-sided limits or limit robustness value: with "
            "assume_consistent_mechanism=True the bound is a point bound, and no cited "
            "source gives its standard error. {alternative}"
        ),
        "limits_withheld_fold_median_stopping": (
            "No one-sided limits or limit robustness value at any strength. Under the "
            "declared stopping rule, the central score widens the median estimate's "
            "interval. A different split can determine the median as confounding strength "
            "changes, so that margin may be too small. {alternative}"
        ),
        "limits_withheld_fold_norm": (
            "No one-sided limits or limit robustness value: in at least one fold too few "
            "held-out rows carry the bias scale the learned-rule limits read (the rows where "
            "the rule differs from the comparator, or for a value the fold's rows in its "
            "population), so that scale has no usable standard error. Both limits are "
            "withheld as a pair. {alternative}"
        ),
        "limits_withheld_fold_precision": (
            "No one-sided limits or limit robustness value: in at least one fold the "
            "estimate of the bias scale the learned-rule limits read is too close to zero, "
            "given its sampling error, for the square root the limits take. Both limits are "
            "withheld as a pair. {alternative}"
        ),
        "limits_withheld_fold_mechanism": (
            "No one-sided limits or limit robustness value: in at least one fold the "
            "estimate of the bias scale the learned-rule limits read lies well below zero, "
            "further than sampling error usually reaches. That points to a treatment model "
            "the limits' derivation does not cover. Both limits are withheld as a pair. "
            "{alternative}"
        ),
        "limits_withheld_jackknife": (
            "No one-sided limits or limit robustness value: the fit reports the "
            "delete-one-cluster jackknife variance, and the limits would read the influence "
            "curves, which do not carry it. {alternative}"
        ),
        "limits_withheld_replicate_refit": (
            "No one-sided limits or limit robustness value: the fit reports the refitted "
            "replicate variance, and the limits would read the influence curves, which do not "
            "carry it. {alternative}"
        ),
        "limits_withheld_zero": (
            "No one-sided limits or limit robustness value: the bias scale is zero on this "
            "fit, and a zero scale has no standard error."
        ),
        "limits_descriptive": (
            "No validation study licenses the {what} for this kind of fit, so read it as "
            "descriptive."
        ),
        "limits_descriptive_gamma": (
            "No validation study licenses the {what} at gamma {gammas}: the study of this "
            "kind of fit measured {measured} only, so read those rows as descriptive."
        ),
        "limits_descriptive_level": (
            "No validation study licenses the {what} at the {level} level: the study of this "
            "kind of fit measured {measured} only, so read it as descriptive."
        ),
        "limits_descriptive_width": (
            "No validation study licenses the {what}: {cause}, so read it as descriptive."
        ),
        "limits_descriptive_crowding": (
            "No validation study licenses the {what}: {cause}. This can make these limits too "
            "short, so read them as descriptive."
        ),
        "limits_descriptive_strength": (
            "No validation study licenses the {what}: the study of this kind of fit measured "
            "no bias multiplier, which combines rho, cf_y and cf_d, above {measured}, so read "
            "it as descriptive."
        ),
        "limits_descriptive_estimate": (
            "No validation study licenses the {what}: the estimate behind it is experimental, "
            "and a limit cannot read better than the estimate it adjusts, so read it as "
            "descriptive."
        ),
        "tilt_descriptive_gamma": (
            "No validation study licenses the interval for {names} at gamma {gammas}: the "
            "study of this kind of fit measured gamma {measured} only, and no gamma outside "
            "that range is covered, so read those rows as descriptive."
        ),
        "tilt_descriptive_between": (
            "No validation study licenses the interval for {names} at gamma {gammas}: the "
            "study of this kind of fit measured gamma {measured} only, and a gamma between "
            "them is covered only when the estimate itself is supported, which it is not here, "
            "so read those rows as descriptive."
        ),
        "tilt_descriptive_width": (
            "No validation study licenses the interval off a gamma of zero for {names}: {cause}, "
            "so read those rows as descriptive."
        ),
        "tilt_descriptive_crowding": (
            "No validation study licenses the interval off a gamma of zero for {names}: {cause}. "
            "This can add a bias that a tilted interval leaves out, so read those rows as "
            "descriptive."
        ),
        "uniform_benchmark": (
            "The value of the best rule has a bound that holds for every rule, so this "
            "treatment-side strength is the largest gain that leaving out {covariates} gives "
            "over every rule of the remaining variables. No single rule defines the alignment, "
            "so rho is one, the worst case. Error in the fitted mechanisms raises this maximum, "
            "so in a finite sample even a covariate unrelated to treatment gets a positive "
            "gain. The estimate without them is the value of the best rule learned without "
            "them, over the default sieve of the remaining modifiers for an EP rule."
        ),
        "joint_strength": (
            "Here the treatment-side strength measures how much the left-out variables add "
            "to the weights of the treatment and of {mechanisms} together."
        ),
        "consistent_mechanism": (
            "This point bound also assumes that the treatment model behind its weights is "
            "correct (assume_consistent_mechanism=True); the package does not check it."
        ),
        "strength_clipped_y": (
            "Leaving out {covariates} raised the outcome variation left by a factor above "
            "two (gain {gain}), so cf_y is one: left-out variables this strong would explain "
            "all of the outcome variation left after adjustment."
        ),
        "strength_clipped_d": (
            "The treatment-side gain is {gain}, at least one, so cf_d is one, where the bound "
            "has no finite value."
        ),
        "grid_thinned": (
            "The table shows {rows} of the {y_size} cf_y values and {columns} of the "
            "{d_size} cf_d values; to_frame() holds every cell."
        ),
        "bound_truncated": (
            "The converted lower limit, {value}, lies below zero, outside the risk-ratio "
            "scale, so the table shows zero."
        ),
        "bound_truncated_upper": (
            "The converted lower limit, {value}, lies below zero, outside the risk-ratio "
            "scale. The limit nearest the null is the upper one, which this does not touch."
        ),
        "tilt_diagnostic": (
            "For {names} the spread off a gamma of zero is the main analysis's spread around the "
            "moved estimate{scale}, a diagnostic and not a confidence interval: the moved "
            "estimate has its own sampling error, which the main analysis's spread does not "
            "measure."
        ),
        "population_moves": (
            "Each cell rebuilds the population of units with {arm_phrase} from its own "
            "treatment, so part of a movement can be a change of population; the population "
            "share column shows the share of units in that group."
        ),
        "cells_failed": (
            "{failed} of {total} cells failed, so their movement is missing. "
            "surface.failures gives each error."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T4_NOTE_TEXTS})

#: Symbols a short sensitivity summary leaves to ``detail="full"`` (X89 plan 8.1 row T4).
SHORT_DETAIL_SYMBOLS: Final[tuple[str, ...]] = ("sigma^2", "nu^2", "Riesz")

# ----------------------------------------------------------------- adaptive TMLE (X90 T2)

#: The title and header labels of an adaptive TMLE fit of a trial with external data.
ATMLE_TITLE: Final = "Trial effect with external data (adaptive TMLE)"
ATMLE_QUESTION: Final = "Effect of {A} on {Y} in the trial, borrowing external rows"
ATMLE_POPULATION: Final = "Averaged over"
ATMLE_POPULATIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "trial": "the trial rows' covariates",
        "pooled": "the covariates of every row, trial and external",
    }
)
ATMLE_FORMS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "cv": "adaptive TMLE, models selected out of fold",
        "pooled": "adaptive TMLE, models selected on all rows",
    }
)
TRIAL_ROWS: Final = "Trial rows"
EXTERNAL_ROWS: Final = "External rows"
EXTERNAL_ARMS: Final = "External arms"
EXTERNAL_CONTROLS_ONLY: Final = "controls only"
EXTERNAL_BOTH_ARMS: Final = "both, {k} treated"
SOURCE_MODEL: Final = "Trial-membership model"
ATMLE_FOLDS_WORD: Final = "{k} folds"
ATMLE_SETTINGS_BOUNDS: Final = (
    "The treatment and trial-membership probabilities are clipped to [{low}, {high}], and "
    "the probability that an outcome is recorded is bounded below by {low}."
)
ATMLE_SETTINGS_PASSES: Final = (
    "The trial-membership update took {passes} pass(es) and {met} the stopping rule."
)
ATMLE_SETTINGS_ARM: Final[Mapping[bool, str]] = MappingProxyType(
    {
        False: (
            "The bias model's arm term is penalized like its other terms, so external arms "
            "with the same bias can add information on the effect."
        ),
        True: (
            "The bias model's arm term is unpenalized (force_arm), so each external arm has "
            "a free mean shift and the external rows add no information on the effect's level."
        ),
    }
)
#: The assumptions of an adaptive TMLE fit that every fit states.
ATMLE_ASSUMPTIONS_TRIAL: Final[tuple[str, ...]] = (
    "randomized trial: in the trial, the arm a unit got is unrelated to its outcomes given "
    "the adjusted-for values",
    "both arms in the trial: every group of trial units with the same adjusted-for values "
    "could get either arm",
)
#: Stated only for the effect averaged over every row.
ATMLE_ASSUMPTION_COVERAGE: Final = (
    "trial covers the external rows: every external row's adjusted-for values also occur in "
    "the trial (needed when averaging over every row)"
)
#: Stated only when the design declares missing outcomes.
ATMLE_ASSUMPTION_MISSING: Final = (
    "outcomes missing at random in the trial: among trial rows, whether the outcome is "
    "recorded is unrelated to it given the adjusted-for values and the arm; nothing is "
    "assumed about why external outcomes are missing"
)

T2_ATMLE_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "atmle_overlap": "note",
        "atmle_overlap_trial": "note",
        "atmle_working_model": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **T2_ATMLE_NOTE_CODES})

T2_ATMLE_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "atmle_overlap": (
            "On the external rows, the estimated chance of being a trial row is at least "
            "{low}, with median {median}; {share} of external rows fall below {floor}. "
            "Rows the trial does not cover add variance and rest on the bias model."
        ),
        "atmle_overlap_trial": (
            "On the external rows, the estimated chance of being a trial row is at least "
            "{low}, with median {median}; {share} of external rows fall below {floor}. The "
            "effect is averaged over the trial rows, which the trial covers by "
            "construction, so this does not limit the estimate; it shows how much the bias "
            "model leans on external rows unlike the trial's."
        ),
        "atmle_working_model": (
            "The fit learned how the external outcomes differ from the trial's with a model "
            "of {bias} term(s), and the effect with a model of {effect} term(s) (largest over "
            "{folds}). result.working_models lists them."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **T2_ATMLE_NOTE_TEXTS})

# ------------------------------------------------------------ effect curves (P1 part (a))

EFFECT_CURVE_TITLE: Final = "Conditional effect curve"
MODIFIERS: Final = "Modifiers"
CURVE_SCALE: Final = "Scale"
BASIS: Final = "Basis"
CURVE_STATUS: Final = "Status"
SIEVE: Final = "Sieve"
SCORE_ASSESSMENT_TITLE: Final = "Check of an external score"
SCORE_ASSESSMENT_METHOD: Final = "TMLE: an ATE fit's outcome model, updated once for all rows"
SCORE_ASSESSMENT_COLUMNS: Final[tuple[str, ...]] = (
    "score",
    "parameter",
    "estimate",
    "std err",
    "lower",
    "upper",
    "status",
)
SCORE_ASSESSMENT_SPAN_TITLE: Final = "Model update"
SCORE_ASSESSMENT_SPAN_LINE: Final = (
    "{rank} directions from {columns} columns; score equations solved to {norm}"
)

#: The notes an effect-curve summary can print.
EFFECT_CURVE_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "projection_target": "note",
        "curve_outside_range": "note",
        "curve_band": "note",
        "curve_experimental": "note",
        "curve_few_units": "note",
        "curve_withheld": "warning",
        "curve_no_band": "note",
        "score_external": "note",
        "score_paired": "note",
        "score_experimental": "note",
        "score_withheld": "note",
        "ep_target": "note",
        "ep_no_interval": "note",
        "ep_experimental": "note",
        "ep_clipped": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **EFFECT_CURVE_NOTE_CODES})

EFFECT_CURVE_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "projection_target": (
            "The curve is {target}. It equals the conditional effect only where that effect "
            "lies in the span of the basis; elsewhere it is the closest curve the basis can "
            "draw."
        ),
        "curve_outside_range": (
            "{share} of the in-sample predictions lie outside [-{width}, {width}], the range "
            "a difference of two means of this outcome can take. A projection is not "
            "clipped."
        ),
        "curve_band": (
            "The band holds jointly at {level} over the {points} declared grid points, with "
            "critical value {critical}. {coverage}"
        ),
        "curve_experimental": (
            "{reason} Its intervals are computed as for a validated fit; read them with more "
            "caution."
        ),
        "curve_few_units": (
            "Fewer than {threshold} {units} decide {names}. "
            "cleverly widens the interval there for the leverage of those {units}, reads it on a "
            "Student t reference and marks it experimental: no validation study supports it "
            "there."
        ),
        "curve_withheld": "No standard error or interval for {names}. {reason}",
        "ep_target": (
            "The curve estimates {target}. Check it out of fold with diagnostics.calibration() "
            "before acting on it."
        ),
        "ep_no_interval": (
            "This curve has no confidence interval: the EP learner's source proves rates, not "
            "a limit law for the curve. For intervals, declare model= and fit method='tmle'."
        ),
        "ep_experimental": "{reason}",
        "ep_clipped": (
            "{share} of the in-sample predictions were clipped to [-{width}, {width}], the range "
            "a difference of two means of this outcome can take."
        ),
        "score_external": (
            "The intervals hold only if {column} was fitted on other data. A negative risk "
            "difference says the score predicts the conditional effect better than the "
            "average effect does; a calibration line with no intercept and unit slope says "
            "it is calibrated."
        ),
        "score_paired": (
            "The risk difference of {column} - {compare} is the risk of {column} minus the "
            "risk of {compare}: negative when {column} predicts the conditional effect "
            "better. Its interval covers this one pair, named before the fit, and not the "
            "best of several pairs tried."
        ),
        "score_experimental": (
            "{reason} The intervals are computed as for a validated fit; read them with more "
            "caution."
        ),
        "score_withheld": (
            "Rows marked {mark} report the estimate with no interval: fewer than three "
            "clusters leave no degrees of freedom for the variance."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **EFFECT_CURVE_NOTE_TEXTS})

#: The ``{coverage}`` sentence of the ``curve_band`` note when the band reads ``supported``: a
#: registered study measured its joint coverage in this configuration.
CURVE_BAND_MEASURED: Final = (
    "A registered study measures its joint coverage in this kind of fit, with {kind} "
    "multipliers and {draws} draws."
)

#: The clause both readings of an unmeasured band open with, naming its configuration.
_CURVE_BAND_UNMEASURED_CLAUSE: Final = (
    "No registered study measures its joint coverage in this kind of fit with {kind} "
    "multipliers and {draws} draws"
)

#: The ``{coverage}`` sentence when it does not, naming the band's configuration.
CURVE_BAND_UNMEASURED: Final = (
    f"{_CURVE_BAND_UNMEASURED_CLAUSE}, so the status above covers the coefficients and not "
    "the band."
)

#: The same sentence in the band note of ``curve.plot()``, which prints no status line.
CURVE_BAND_UNMEASURED_FIGURE: Final = f"{_CURVE_BAND_UNMEASURED_CLAUSE}, so it is experimental."

# ------------------------------------------------------------ targeting curves (X92 PR-5)

TARGETING_TITLE: Final = "Prioritization curve"
TARGETING_ESTIMAND: Final = "the mean effect in the top fraction q minus the average, TOC(q)"
TARGETING_SOURCE: Final = "Score"
TARGETING_COMPARE: Final = "Compared with"
TARGETING_ATE: Final = "Average effect"

#: The notes a targeting-curve summary, or its plot, can print.
TARGETING_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "targeting_external": "note",
        "targeting_split": "note",
        "targeting_band": "note",
        "targeting_withheld": "note",
        "targeting_experimental": "note",
        "targeting_gain_interval": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **TARGETING_NOTE_CODES})

TARGETING_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "targeting_external": (
            "The intervals hold only if {column} was fitted on other rows. A positive TOC at "
            "q says the rows the score puts in its top fraction q gain more from treatment "
            "than the average row. AUTOC and Qini average the TOC over q, and Qini gives "
            "larger fractions more weight."
        ),
        "targeting_split": (
            "The score is the curve refit on {n_train} training rows and evaluated on the "
            "other {n_eval}. The result describes that refit, not the curve fitted on every row."
        ),
        "targeting_band": (
            "The band for {score} is {support}. {reason} "
            "The band targets {level} joint coverage over the {points} grid points below the whole "
            "population, with critical value {critical}. It says nothing between grid points."
        ),
        "targeting_withheld": (
            "Rows marked {mark} report the estimate with no interval. The status_reason column "
            "of to_frame() gives the reason."
        ),
        "targeting_experimental": (
            "{reason} The intervals are computed as for a validated fit; read them with more "
            "caution."
        ),
        "targeting_gain_interval": (
            "The gap of the gain to the line q times the average effect is q times the TOC, so "
            "its interval is the TOC interval scaled by q; the gain view of the plot draws "
            "that one. The gain rows of to_frame() carry the interval of the gain itself, "
            "which also holds the uncertainty of the average effect."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **TARGETING_NOTE_TEXTS})

# ------------------------------------------------------------ covariate balance (X92 V11)

BALANCE_TITLE: Final = "Covariate balance before and after weighting"
BALANCE_TREATMENT: Final = "Treatment"
BALANCE_WEIGHTS_FOR: Final = "Weights for"
BALANCE_COVARIATES: Final = "Covariates"
BALANCE_HELD_AGAINST: Final = "Held against"
BALANCE_LARGEST: Final = "Largest after weighting"
BALANCE_COLUMNS: Final[tuple[str, ...]] = (
    "covariate",
    "before weighting",
    "after weighting",
)
#: The columns of a table with null bands (X132).
BALANCE_BAND_COLUMNS: Final[tuple[str, ...]] = (
    "covariate",
    "before weighting",
    "after weighting",
    "null band",
    "p-value",
)
BALANCE_FINDINGS: Final = "Findings"
HEADER_LABELS = HEADER_LABELS | {
    BALANCE_TREATMENT,
    BALANCE_WEIGHTS_FOR,
    BALANCE_COVARIATES,
    BALANCE_HELD_AGAINST,
    BALANCE_LARGEST,
    BALANCE_FINDINGS,
}
BALANCE_MEANS_TITLE: Final = "Group means and spread"
BALANCE_MEANS_LINE: Final = (
    "{covariate}: mean {group} in the first group and {rest} in the second; {group_weighted} "
    "and {rest_weighted} after weighting; spread {spread}"
)
#: Added to a means line where the row has a null band.
BALANCE_SE_PART: Final = "; null-band scale {se}"
#: Whose weights a balance uses, in words, keyed by its estimand.
BALANCE_ESTIMAND_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "ate": "the average effect (ate)",
        "att": "the effect among the treated (att)",
        "atc": "the effect among the untreated (atc)",
    }
)
#: What each difference is divided by: two arms, more arms, or the arm the effect is among.
BALANCE_SPREAD_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "pooled_two": (
            "a standard deviation common to both groups: the square root of the average of "
            "the two groups' variances, before weighting"
        ),
        "pooled_arms": (
            "one standard deviation per covariate, the same in every comparison: the square "
            "root of the average of all {arms} arms' variances, before weighting"
        ),
        "att": (
            "the standard deviation in the first group, the one the effect is among, before "
            "weighting"
        ),
        "atc": (
            "the standard deviation in the second group, the one the effect is among, "
            "before weighting"
        ),
    }
)
#: How a unit counts after weighting, by estimand and by whether the data carry weights.
#: ``{own}`` and ``{prob}`` name where the probabilities come from (BALANCE_PROBABILITY_WORDS).
BALANCE_WEIGHT_TEXTS: Final[Mapping[tuple[str, bool], str]] = MappingProxyType(
    {
        ("ate", False): (
            "After weighting, each unit counts as the inverse of {own}{limits}. Before "
            "weighting, every unit counts once."
        ),
        ("ate", True): (
            "After weighting, each unit counts as its data weight divided by {own}{limits}. "
            "Before weighting, units count as the data's weights say."
        ),
        ("att", False): (
            "After weighting, units of the first group count once and units of the second "
            "as {prob} of the first group's arm over that of their own"
            "{limits}. Before weighting, every unit counts once."
        ),
        ("att", True): (
            "After weighting, units of the first group count as their data weight and units "
            "of the second as their data weight times {prob} of the first "
            "group's arm over that of their own{limits}. Before weighting, units count as "
            "the data's weights say."
        ),
        ("atc", False): (
            "After weighting, units of the second group count once and units of the first "
            "as {prob} of the second group's arm over that of their own"
            "{limits}. Before weighting, every unit counts once."
        ),
        ("atc", True): (
            "After weighting, units of the second group count as their data weight and units "
            "of the first as their data weight times {prob} of the second "
            "group's arm over that of their own{limits}. Before weighting, units count as "
            "the data's weights say."
        ),
        ("representer", False): (
            "After weighting, each unit counts as {own}. Before weighting, every unit counts once."
        ),
        ("representer", True): (
            "After weighting, each unit counts as its data weight times {own}. Before "
            "weighting, units count as the data's weights say."
        ),
    }
)
#: The words for the probabilities, by whether the fit estimated them or the data declared them.
BALANCE_PROBABILITY_WORDS: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {
        "fitted": MappingProxyType(
            {
                "own": "the probability the fit gave its own arm",
                "prob": "the fit's probability",
                "weights": "the fitted weights",
                "cause": "the treatment model has not made the groups alike on it",
                "score": "fitted score",
            }
        ),
        "declared": MappingProxyType(
            {
                "own": "the declared probability of its own arm",
                "prob": "the declared probability",
                "weights": "the weights from the declared probabilities",
                "cause": "weighting by the declared probabilities has not made the groups "
                "alike on it",
                "score": "declared probability",
            }
        ),
        "representer": MappingProxyType(
            {
                "own": "the learned Riesz representer of its own arm's mean",
                "prob": "the learned representer",
                "weights": "the learned representer's weights",
                "cause": "the learned representer has not made the groups alike on it",
                "score": "learned representer",
            }
        ),
    }
)
#: Where the probabilities come from.
BALANCE_SOURCE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "in_sample": "The probabilities are in-sample predictions; the fit was not cross-fitted.",
        "declared": (
            "The probabilities are the ones the data declare; no treatment model was fitted."
        ),
        "out_of_fold": "The probabilities are out-of-fold predictions.",
        "representer": (
            "The weights are the out-of-fold Riesz representer the direct fit learned, which "
            "fits no treatment model."
        ),
        "repeats": (
            "The probabilities are the first of {repeats} cross-fitting repeats' out-of-fold "
            "predictions."
        ),
    }
)

#: The notes a balance summary can print.
BALANCE_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "balance_descriptive": "note",
        "balance_weights": "note",
        "balance_rest": "note",
        "balance_unlisted": "note",
        "balance_finding": "warning",
        "balance_tested": "note",
        "balance_family": "note",
        "balance_reference": "note",
        "balance_band": "note",
        "balance_cannot_show": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **BALANCE_NOTE_CODES})

BALANCE_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "balance_descriptive": (
            "These differences describe the data and {weights} and carry no "
            "interval or test. Each is the mean in the first group minus the mean in the "
            "second, divided by {spread}."
        ),
        "balance_weights": "{weights} {source}",
        "balance_rest": (
            "Each {part} compares one arm with all the other arms together, so imbalances of "
            "opposite sign in two other arms can cancel."
        ),
        "balance_unlisted": (
            "Balance on covariates that were not adjusted for is not shown, and small "
            "differences on these do not show it."
        ),
        "balance_finding": "{sentences}",
        "balance_tested": (
            "These differences describe the data and {weights}. Each is the mean in the first "
            "group minus the mean in the second, divided by {spread}. Each difference after "
            "weighting is tested against the null that the {score} is the treatment's "
            "probability given the covariates; its null band is the range that null produces "
            "at the family level, not an interval for the difference."
        ),
        "balance_family": (
            "A row is a finding when its p-value is below {alpha}, a Bonferroni level over the "
            "{family} rows with a finite difference and scale, so each band holds {level} of "
            "the null law and a difference outside its band is a finding."
        ),
        "balance_reference": "{sentences}",
        "balance_band": "{text}",
        "balance_cannot_show": "{sentences}",
    }
)

#: Sentences of the ``balance_finding`` warning, one per row outside its band.
BALANCE_FINDING_LINE: Final = (
    "{row}: the difference after weighting, {value}, lies outside its null band [{low}, "
    "{high}] (p-value {p}), so {cause}."
)
#: Sentences of the ``balance_reference`` note, by reference.
BALANCE_REFERENCE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "randomization": (
            "The reference is {draws} redraws of every row's treatment from the unclipped "
            "score, each with the clipped weights and the difference recomputed; the p-values "
            "move in steps of {resolution}. Pass random_state={seed} to replay these bands."
        ),
        "declared": (
            "Because the probabilities are declared, the observed treatments are exchangeable "
            "with the redraws and the p-value is exact."
        ),
        "normal_clustered": (
            "The reference is normal, centred at the plug-in null mean (the difference with "
            "each arm indicator replaced by its score), with the null-form standard error "
            "plus the within-cluster cross-products, because the null does not say how "
            "treatments depend within a cluster; no draws or seed."
        ),
        "normal_large": (
            "The reference is normal, centred at the plug-in null mean (the difference with "
            "each arm indicator replaced by its score), with the null-form standard error; "
            "no draws or seed."
        ),
        "replicate_t": (
            "The reference is t on the replicate design's {df} degrees of freedom, centred at "
            "the plug-in null mean (the difference with each arm indicator replaced by its "
            "score), with the replicate variance of each row's residual from that mean; no "
            "draws or seed."
        ),
        "normal_case_control": (
            "The reference is normal, centred at the plug-in null mean (the difference with "
            "each arm indicator replaced by its score), with the case-control design's "
            "stratified sandwich variance of each row's residual from that mean, over the "
            "design's strata or matched sets; no draws or seed."
        ),
        "normal_two_phase": (
            "The reference is normal, centred at the plug-in null mean (the difference with "
            "each arm indicator replaced by its score) moved by the phase-one augmentation, "
            "with the two-phase variance: the cohort's null spread plus the phase-two sampling "
            "variance; no draws or seed."
        ),
    }
)
#: The family sentence of a table whose design band is descriptive.
BALANCE_FAMILY_DESCRIPTIVE: Final = (
    "Each band holds {level} of the design reference, a Bonferroni level of {alpha} over the "
    "{family} rows with a finite difference and scale. No study has checked the band's size "
    "under this design yet, so the band is descriptive and a difference outside it is not "
    "called a finding."
)
#: The reading's added sentence on a table with descriptive design bands.
BALANCE_DESCRIPTIVE_READING: Final = (
    " {outside} of {family} differences after weighting lie outside their design bands, "
    "which are descriptive."
)
#: The findings header cell of a table with descriptive design bands.
BALANCE_FINDINGS_DESCRIPTIVE: Final = "none called (descriptive bands)"
#: The reading's added sentence on a table with bands.
BALANCE_TESTED_READING: Final = (
    " {findings} of {family} differences after weighting lie outside their null bands."
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **BALANCE_NOTE_TEXTS})

BALANCE_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "balanced": (
            "{before} of {total} covariate differences are larger than {threshold} before "
            "weighting and {after} after."
        ),
        "residual": (
            "{before} of {total} covariate differences are larger than {threshold} before "
            "weighting and {after} after. The largest left is {worst} ({size}), so {cause}."
        ),
    }
)

# --------------------------------------------------------- covariate balance over time (X103)

BALANCE_TIME_TITLE: Final = "Covariate balance over time"
BALANCE_TIME_TREATMENTS: Final = "Treatments"
BALANCE_TIME_DIAGNOSTICS: Final = "Checks"
BALANCE_TIME_COLUMNS: Final[tuple[str, ...]] = (
    "exposure",
    "covariate",
    "before weighting",
    "after weighting",
)
#: The title of each diagnostic's table.
BALANCE_TIME_DIAGNOSTIC_TITLES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "confounding": "Confounding: covariates up to each treatment, across it",
        "feedback": "Feedback (weights do not remove it): later covariates across each treatment",
        "censoring": "Censoring: covariates across leaving the study and staying",
        "joint": "Joint: covariates across the arms among units whose status is known",
    }
)
BALANCE_TIME_DROPPED_TITLE: Final = "Strata with no comparison"
BALANCE_TIME_DROPPED_LINE: Final = "{diagnostic}, {exposure}: {strata} strata, {units} rows"

#: The notes a balance-over-time summary can print.
BALANCE_TIME_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "balance_time_descriptive": "note",
        "balance_time_averaged": "note",
        "balance_time_bounds": "note",
        "balance_time_omitted": "note",
        "balance_time_collaborative": "note",
        "balance_time_finding": "warning",
        "balance_time_tested": "note",
        "balance_time_reference": "note",
        "balance_time_band": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **BALANCE_TIME_NOTE_CODES})

BALANCE_TIME_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "balance_time_descriptive": (
            "These differences describe the data and the fitted weights{test}. Each is the mean "
            "in the first group minus the mean in the second, within "
            "the units that share the same earlier treatments, divided by a spread read there "
            "before weighting: the square root of the mean of the two groups' variances, or, "
            "for units whose status is known against their whole arm, the arm's standard "
            "deviation."
        ),
        "balance_time_averaged": (
            "Each row is averaged over the strata of earlier treatments, each stratum counting "
            "by its size; the averages are of signed differences, so strata that differ in "
            "opposite directions offset each other. to_frame() holds every stratum."
        ),
        "balance_time_bounds": (
            "Each cumulative probability is kept within [{lower:.3g}, {upper:.3g}] before it is "
            "inverted; the limits moved {share} of the weighted rows."
        ),
        "balance_time_omitted": "This fit reports no {diagnostic} balance: {reason}.",
        "balance_time_collaborative": "{text}",
        "balance_time_finding": "{sentences}",
        "balance_time_tested": (
            "Each confounding and censoring difference after weighting, within one stratum of "
            "earlier treatments, is tested against the null that the exposure follows its "
            "fitted law given the history: the exposure is redrawn at its own node, with the "
            "earlier treatments, the strata and the covariates held. A row is a finding when "
            "its p-value is below {alpha}, a Bonferroni level over the {family} per-stratum "
            "rows whose stratum expects at least {e_min} rows in each group, so each band "
            "holds {level} of the null law. The averaged rows in the tables carry no "
            "band; to_frame() holds each stratum's band and p-value."
        ),
        "balance_time_reference": "{sentences}",
        "balance_time_band": "{text}",
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **BALANCE_TIME_NOTE_TEXTS})

#: Sentences of the ``balance_time_finding`` warning, one per per-stratum row outside its band.
BALANCE_TIME_FINDING_LINE: Final = (
    "{covariate} at {exposure}{history}: the difference after weighting, {value}, lies outside "
    "its null band [{low}, {high}] (p-value {p}), so the fitted law of {exposure} does not "
    "balance it there."
)
#: Sentences of the ``balance_time_reference`` note, by reference.
BALANCE_TIME_REFERENCE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "randomization": (
            "The reference is {draws} redraws of each exposure's labels from their fitted law "
            "within each stratum, with the bounded weights and the difference recomputed; the "
            "p-values move in steps of {resolution}. Pass random_state={seed} to replay these "
            "bands."
        ),
        "normal_clustered": (
            "The reference is normal, centred at the plug-in null mean, with the null-form "
            "standard error plus the within-cluster cross-products, because the null does not "
            "say how labels depend within a cluster; no draws or seed."
        ),
        "normal_large": (
            "The reference is normal, centred at the plug-in null mean, with the null-form "
            "standard error; no draws or seed."
        ),
        "randomization_ipcw": (
            "The confounding rows' reference is {draws} redraws of the arm from the fitted "
            "propensity, with the bounded weights and the difference recomputed; the p-values "
            "move in steps of {resolution}. Pass random_state={seed} to replay these bands. "
            "The joint and censoring rows' reference is normal, centred at the plug-in null "
            "mean in inverse-probability-of-censoring form, with a linearized standard error."
        ),
    }
)
#: The reading's added sentence on a table with bands.
BALANCE_TIME_TESTED_READING: Final = (
    " {findings} of {family} per-stratum differences after weighting lie outside their null bands."
)

BALANCE_TIME_READINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "balanced": (
            "{before} of {total} averaged covariate differences are larger than {threshold} "
            "before weighting and {after} after."
        ),
        "residual": (
            "{before} of {total} averaged covariate differences are larger than {threshold} "
            "before weighting and {after} after. The largest left is {worst} at {exposure} "
            "({size}), so the weights have not made the groups alike on it there."
        ),
    }
)

# ------------------------------------------------- continuous-time survival (X91 part G)

#: The ``checkable`` note of a question on a continuous follow-up time, whose fit reports
#: overlap through its record rather than through a diagnostics facade.
CONTINUOUS_CHECKABLE: Final = (
    "The data cannot confirm these conditions. Overlap (marked partly) can be probed: after a "
    "fit, result.record.bounded_share and result.record.last_time_floor_share give the share "
    "of units whose chance of an arm times staying uncensored fell below the floor. They read "
    "fitted models, so small shares do not prove overlap."
)
#: The design word of a time-to-event design whose follow-up time is not binned.
CONTINUOUS_DESIGN: Final = "time to an event, continuous follow-up"
CONTINUOUS_SURVIVAL_TITLE: Final = "Risk by time, continuous follow-up (TMLE)"
CONTINUOUS_QUESTION: Final = "risk of {causes} by each time"
CONTINUOUS_TIMES: Final = "Times"
CONTINUOUS_ARMS: Final = "Arms"
CONTINUOUS_ARMS_TEXT: Final = "{treated} vs {reference}"
CONTINUOUS_METHOD: Final = "one-step TMLE"
CONTINUOUS_FOLDS: Final = ", {k} folds"
EVENT_MODELS: Final = "Event model"
TARGETING_STEPS: Final = "Update steps"
TARGETING_READING: Final[Mapping[bool, str]] = MappingProxyType(
    {True: "{steps}, converged", False: "{steps}, stopped early"}
)
USER_TREATMENT_MODEL: Final = "the learner passed in"
SECTION_TARGETING: Final = "How the update ended"
CONTINUOUS_TARGETING_LINES: Final[tuple[str, ...]] = (
    "Distinct follow-up times in the window: {grid}",
    "Largest |mean influence-curve value| / its standard deviation: {worst} (stopping rule "
    "{cutoff})",
    "Step halvings: {halvings}",
    "Share of followed (unit, time) cells where the chance of the received arm times staying "
    "uncensored was raised to its floor: {bounded}",
    "Share of (unit, arm) pairs, over both arms, whose chance of that arm times staying "
    "uncensored to the last time is below the floor: {last}",
    "Share of (unit, arm) pairs held still for at least one update step because the step "
    "would have taken their chance of no event by the last time below its floor: {frozen}",
    "Share of {draws} random times in the window where the score equation also holds within "
    "the stopping rule: {off_grid}",
)
CONTINUOUS_FIRST_FOLD: Final = (
    "The models named above are the first fold's selections; each fold selects its own."
)
#: The assumptions a continuous-time survival fit states.
CONTINUOUS_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "no unmeasured confounding: given the baseline covariates, the arm a unit got is "
    "unrelated to its event times",
    "censoring at random: given the arm and the baseline covariates, whether a unit is still "
    "followed is unrelated to when its event would happen",
    "both arms possible: every group of units with the same baseline covariates could get "
    "either arm",
    "follow-up reaches the last target time: every group could still be followed then",
)

CONTINUOUS_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "continuous_not_converged": "warning",
        "continuous_switched_variance": "note",
        "continuous_bootstrap": "note",
        "continuous_bootstrap_withheld": "warning",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **CONTINUOUS_NOTE_CODES})

#: The bootstrap note's clause for a fit that also holds a simultaneous bootstrap band.
CONTINUOUS_BOOTSTRAP_BAND: Final = (
    ", and the simultaneous band over the risks (result.bootstrap_band) reads the same refits"
)
#: The interval named in the bootstrap note, by ``BootstrapSummary.interval``.
CONTINUOUS_BOOTSTRAP_INTERVAL: Final[Mapping[str, str]] = MappingProxyType(
    {"percentile": "percentile", "bca": "BCa"}
)
#: The bootstrap note's sentence when its intervals read experimental.
CONTINUOUS_BOOTSTRAP_EXPERIMENTAL: Final = (
    " Every bootstrap interval is experimental, and the full summary gives the reason."
)
#: The full summary's line on why the bootstrap intervals are experimental.
CONTINUOUS_BOOTSTRAP_WHY: Final = "Why the bootstrap intervals are experimental: {reason}"
#: The full summary's line on why the simultaneous bootstrap band is experimental.
CONTINUOUS_BOOTSTRAP_BAND_WHY: Final = "Why the bootstrap band is experimental: {reason}"

CONTINUOUS_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "continuous_not_converged": (
            "The update stopped after {steps} steps before every mean score fell below "
            "its stopping rule; the largest is {worst} times the rule. The intervals may be "
            "too narrow. result.record.standardized_score lists every target."
        ),
        "continuous_switched_variance": (
            "The standard error of {names} comes from the model-based variance of the event "
            "process, because few events carry its usual variance and the model-based one is "
            "larger. estimate.variance_source names the variance of each estimate."
        ),
        "continuous_bootstrap": (
            "The {interval} bootstrap intervals read the {kept} of {requested} refits on "
            "resampled units that fit{band}.{label} result.to_frame() lists them in the "
            "bootstrap_ci_lower and bootstrap_ci_upper columns, and "
            "result.bootstrap_failures says why any refit failed."
        ),
        "continuous_bootstrap_withheld": (
            "{failed} of {requested} bootstrap refits failed, more than {share}, so the fit "
            "dropped every bootstrap interval and kept the usual ones. "
            "result.bootstrap_failures says why the refits failed."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **CONTINUOUS_NOTE_TEXTS})

# ------------------------------------------- continuous-time longitudinal (X6 part (e))

CONTINUOUS_LONGITUDINAL_TITLE: Final = "Risk by time under regimes, irregular visits (TMLE)"
CONTINUOUS_LONGITUDINAL_QUESTION: Final = "risk of {causes} by each time under each regime"
CONTINUOUS_REGIMES: Final = "Regimes"
CONTINUOUS_REGIMES_TEXT: Final = "{others}, each against {reference}"
CONTINUOUS_LONGITUDINAL_METHOD: Final = "one-step TMLE, one walk per visit"
VISIT_MODEL: Final = "Visit model"
VISIT_CAP: Final = "Visits modelled"
#: The header row of a fit on coarsened times.
COARSENED_TIMES: Final = "Coarsened times"
#: Its reading: the grid width, the visits dropped and the units whose treatment changed in a cell.
COARSENED_TIMES_TEXT: Final = (
    "grid of width {h}; {dropped} visits dropped in an event's cell, {changes} units with a "
    "treatment change inside a cell"
)
VISIT_CAP_TEXT: Final = "{regime}: first {cap}"
CONTINUOUS_LONGITUDINAL_TARGETING_LINES: Final[tuple[str, ...]] = (
    "Distinct follow-up times in the window: {grid}",
    "Largest |mean influence-curve value| / its standard deviation: {worst} (stopping rule "
    "{cutoff})",
    "Share of followed (row, time) cells where the chance of following the regime times "
    "staying uncensored was raised to its floor: {bounded}",
    "Share of rows whose fitted chance of an event, or of a visit, at one time reached one "
    "and was lowered: {death} (event), {visit} (visit)",
    "History each model reads: {window}",
)
#: The assumptions a continuous-time longitudinal fit states.
CONTINUOUS_LONGITUDINAL_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "no unmeasured confounding: at each visit, given the history the models read, the "
    "treatment a unit got is unrelated to its later event times",
    "censoring and visits at random: given that history, whether and when a unit is seen or "
    "still followed is unrelated to when its event would happen",
    "each regime possible: units with the same history could follow the regime at every visit",
    "the history window: every model reads the last visit's covariates and treatment, the one "
    "before, the baseline covariates, the visit count and the visit time, and nothing older",
)
CONTINUOUS_LONGITUDINAL_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "continuous_longitudinal_not_converged": "warning",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **CONTINUOUS_LONGITUDINAL_NOTE_CODES})
CONTINUOUS_LONGITUDINAL_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "continuous_longitudinal_not_converged": (
            "Some walk stopped before its mean scores fell below its stopping rule; the "
            "largest total is {worst} times the rule. The intervals may be too narrow. "
            "result.diagnostics.score_equations() lists each node's score."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **CONTINUOUS_LONGITUDINAL_NOTE_TEXTS})

# ----------------------------------------------------------------- planned fits (X106 I)

PLANNED_FITS_TITLE: Final = "Planned model fits"
PLANNED_FITS_TOTAL: Final = "Model fits"
PLANNED_CANDIDATE_TOTAL: Final = "Candidate fits"
PLANNED_BOUND: Final = "Count"
PLANNED_BOUND_TEXT: Final[Mapping[bool, str]] = MappingProxyType(
    {True: "exact", False: "upper bound, at least {low} model fits"}
)
PLANNED_FOLDS: Final = "Folds"
PLANNED_FOLDS_TEXT: Final[Mapping[str, str]] = MappingProxyType(
    {
        "realized": "the ones the fit uses (seeded)",
        "outer realized": "outer folds as the fit uses them; inner folds drawn afresh",
        "one draw": "one draw; the fit draws its own (no random_state)",
    }
)
PLANNED_ROWS_TITLE: Final = "Fits by model"
PLANNED_ROW_COLUMNS: Final = ("model", "fits", "candidate fits", "what and how often")
PLANNED_LEARNERS_TITLE: Final = "Learners"
PLANNED_LEARNER_COLUMNS: Final = ("model", "learner")
PLANNED_CANDIDATES_TITLE: Final = "Fits by candidate"
PLANNED_CANDIDATE_COLUMNS: Final = ("candidate", "fits", "own CV folds")
PLANNED_SEARCH_TITLE: Final = "Search work outside the learners"
PLANNED_SEARCH_COLUMNS: Final = ("work", "count")
PLANNED_SEARCH_PAIRS: Final = "{search}: candidate pairs"
PLANNED_SEARCH_SOLVES: Final = "{search}: targeting solves"
PLANNED_SEARCH_FITS: Final = "{search}: {mechanism} Newton fits"
PLANNED_RANGE: Final = "{low} to {high}"
PLANNED_UPPER_MARK: Final = "at most {fits}"
SECTION_MULTIPLIERS: Final = "Where the counts come from"
SECTION_PLANNED_NOTES: Final = "What the counts include"
SECTION_UNPREVIEWED: Final = "Checks left to the fit"
PLANNED_UNPREVIEWED_LEAD: Final = (
    "These checks read a fitted tuner, so estimate() runs them after the count stops:"
)
PLANNED_NO_NOTES: Final = (
    "The correction step that follows the model fits fits no learner and is not counted."
)
PLANNED_COST: Final = "Default CPU"
PLANNED_COST_NONE: Final = "no learner here is priced; time one fit first"
SECTION_PLANNED_COST: Final = "What the time estimate covers"
PLANNED_SERIAL: Final = "Serial CPU"
# ----------------------------------------------------------------- planned refits (X106 G2)

PLANNED_REFITS_TITLE: Final = "Planned refutation refits"
PLANNED_REFITS_TOTAL: Final = "Refits"
PLANNED_REFITS_ESTIMAND: Final = "Estimand"
PLANNED_REFITS_SEED: Final = "Seed"
PLANNED_REFITS_DRAWN_SEED: Final = "drawn at the call"
PLANNED_REFITS_STORED: Final = "Draws already stored"
PLANNED_REFIT_TESTS_TITLE: Final = "Refits by test"
PLANNED_REFIT_TEST_COLUMNS: Final = ("test", "draws", "refits", "model fits", "candidate fits")
SECTION_PLANNED_REFIT_TESTS: Final = "What each test's counts assume"
HEADER_LABELS = HEADER_LABELS | {
    PLANNED_REFITS_TOTAL,
    PLANNED_REFITS_ESTIMAND,
    PLANNED_REFITS_SEED,
    PLANNED_REFITS_STORED,
}
HEADER_LABELS = HEADER_LABELS | {
    PLANNED_FITS_TOTAL,
    PLANNED_CANDIDATE_TOTAL,
    PLANNED_BOUND,
    PLANNED_FOLDS,
    PLANNED_COST,
    PLANNED_SERIAL,
}

# ----------------------------------------------------------------- dose-response curve (X123)

DOSE_RESPONSE_TITLE: Final = "Smoothed dose-response curve"
DOSE_RESPONSE_QUESTION: Final = "mean outcome averaged over doses near each declared dose"
DOSE_RANGE: Final = "Dose range"
DOSE_KERNEL: Final = "Kernel"
DOSE_COUNT: Final = "Doses"
DOSE_BANDWIDTHS: Final = "Bandwidths"
DOSE_FOLDS_WORD: Final = "{k} folds"
#: What makes a dose pair's influence curve skewed, for the ``skew_widened`` note.
DOSE_SKEW_CAUSE: Final = "a large dose weight or an uncommon or extreme outcome"
DOSE_SETTINGS_DECLARATION: Final = (
    "Declared doses {doses}; bandwidths {bandwidths}; dose range [{low}, {high}]; kernel "
    "{kernel}. Each row is the curve averaged over doses within one bandwidth of its dose."
)
DOSE_SETTINGS_BAND: Final = "The band over every row reads {label}."
DOSE_SETTINGS_BAND_REASON: Final = "Why the band is experimental: {reason}"
DOSE_SETTINGS_ROWS_REASON: Final = "Why the rows are experimental: {reason}"
#: The conditions a direct fit rests on, which a fit through a study reads off its
#: identification record instead.
DOSE_RESPONSE_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "consistency: the observed outcome is the outcome under the dose the unit received",
    "no interference: one unit's dose does not change another unit's outcome",
    "no unmeasured confounding: given the adjusted-for columns, the dose a unit received is "
    "unrelated to the outcomes it would have had at every dose in the declared range",
    "positivity over the dose interval: units at every value of the adjusted-for columns "
    "had some chance of every dose near each declared dose inside the declared range",
)
HEADER_LABELS = HEADER_LABELS | {DOSE_RANGE, DOSE_KERNEL, DOSE_COUNT, DOSE_BANDWIDTHS}

# ----------------------------------------------------------------- blip projection (X99)

BLIP_PROJECTION_TITLE: Final = "Blip projection estimates"
BLIP_PROJECTION_METHOD: Final = "TMLE of the projection of each node's blip (working model)"
BLIP_PROJECTION_QUESTION: Final = (
    "how the effect on {Y} of each declared treatment time varies with the declared features"
)
BLIP_PROJECTION_MEANING: Final = (
    "coefficient of {feature} in the best weighted linear summary of the effect on {Y} of "
    "{change} at time {t}, with earlier treatments as observed and later treatments at their "
    "reference"
)
BLIP_PROJECTION_INTERCEPT: Final = (
    "intercept of the best weighted linear summary of the effect on {Y} of {change} at time "
    "{t}, with earlier treatments as observed and later treatments at their reference"
)
BLIP_RISK_BY: Final = "the risk of {event} by time {h}"
BLIP_REPEATED_AT: Final = "{Y} at time {h}"
BLIP_LEVELS_AT: Final = "{levels}, at times {horizons}"
BLIP_WEIGHT: Final = "weight"
BLIP_WEIGHT_UNIFORM: Final = "uniform"
BLIP_WEIGHT_KNOWN: Final = "declared"
BLIP_PROJECTION_RESTRICTION: Final = (
    "none: the coefficients summarize the blip whatever its true form, so a feature left out "
    "changes what they summarize; the intervals target that summary asymptotically, under "
    "identification, positivity and the rate conditions of the estimator"
)
BLIP_PROJECTION_CONSTRUCTION: Final = (
    "At each declared node, one working-model TMLE over all the cells, on the units still "
    "followed at that node: its history is the baseline, one cell per level of the node's "
    "treatment, and every later treatment at its reference. The coefficients are the "
    "difference between each level's cell and the reference cell. One outer split serves "
    "every node, so the coefficients of all nodes share one covariance."
)
BLIP_NODE_FITS: Final = (
    "result.node_fit(t) gives diagnostics only at two to four folds and the fit otherwise."
)

BLIP_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "blip_projection": "note",
        "blip_at_risk": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **BLIP_NOTE_CODES})

BLIP_NOTE_TEXTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "blip_projection": (
            "Each coefficient summarizes the blip at its node by weighted least squares on the "
            "declared features. The intervals do not assume that the blip is linear in them; "
            "under identification, positivity and the estimator's rate conditions they target "
            "the summary asymptotically. The summary equals the structural blip coefficients "
            "when the blip is linear."
        ),
        "blip_at_risk": (
            "On an event outcome each node's summary is taken over the units still at risk "
            "at that node, so it describes the effect among those who reached it event-free."
        ),
    }
)
NOTE_TEXTS = MappingProxyType({**NOTE_TEXTS, **BLIP_NOTE_TEXTS})
# ------------------------------------------------------------------ learner checks (X130)

LEARNER_TITLE: Final = "Learner checks"
LEARNER_TABLE_TITLE: Final = "Checks"
LEARNER_CHECK_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "calibration": "calibration",
        "overfit_gap": "overfit gap",
        "drift": "training-size drift",
        "swaps": "learner swaps",
        "density": "density coverage",
        "ratio_balance": "ratio balance",
        "history": "history test",
        "subsample": "subsample ladder",
        "reassignment": "reassigned treatment",
    }
)
#: The scope sentence every learner assessment prints.
LEARNER_SCOPE: Final = (
    "You chose the learners behind this estimate and own their validation. These checks are "
    "tools for it: each reports what it measured and what it cannot show, and none of them "
    "shows that a learner is adequate."
)
LEARNER_NOTE_CODES: Final[Mapping[str, NoteKind]] = MappingProxyType(
    {
        "learner_calibration": "note",
        "learner_overfit_gap": "note",
        "learner_drift": "note",
        "learner_swaps": "note",
        "learner_density": "note",
        "learner_ratio_balance": "note",
        "learner_history": "note",
        "learner_subsample": "note",
        "learner_reassignment": "note",
        "learner_scope": "note",
        "learner_route": "note",
        "learner_cost": "note",
    }
)
NOTE_CODES = MappingProxyType({**NOTE_CODES, **LEARNER_NOTE_CODES})
HEADER_LABELS = HEADER_LABELS | {"Estimand", "Estimate", "Standard error", "Refits"}

# ----------------------------------------------------------------- mediation effects (X5)

MEDIATION_TITLE: Final = "Mediation effects"
MEDIATION_QUESTIONS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "interventional": "interventional direct and indirect effects",
        "natural": "natural direct and indirect effects",
        "incremental": "incremental direct and indirect effects",
    }
)
MEDIATION_MEDIATORS: Final = "Mediators"
MEDIATION_CONFOUNDER: Final = "Confounder"
MEDIATION_CONTRAST: Final = "Contrast"
MEDIATION_CONTRAST_WORDS: Final = "{treated} against {control}"
MEDIATION_INTERVENTIONS: Final = "Interventions"
MEDIATION_FOLDS_WORD: Final = "{k} folds"
MEDIATION_SETTINGS_BOUND: Final = (
    "g, h and r are bounded below at {bound:.3g}; the largest relative score of any tilt is "
    "{tol:.2g}."
)
MEDIATION_SETTINGS_BOUND_INCREMENTAL: Final = (
    "h and r are bounded below at {bound:.3g}, and g is not truncated; the largest relative "
    "score of any tilt is {tol:.2g}."
)
MEDIATION_SETTINGS_REASON: Final = "Why the rows are experimental: {reason}"
#: The conditions a direct fit rests on, which a fit through a study reads off its
#: identification record instead.
MEDIATION_ASSUMPTIONS: Final[tuple[str, ...]] = (
    "no unmeasured confounding of the treatment with the confounder, the mediators and the "
    "outcome, given the adjusted-for columns",
    "no unmeasured confounding of the mediators with the outcome, given the treatment, the "
    "confounder and the adjusted-for columns",
    "positivity: every unit had some chance of both compared treatment levels, and of every "
    "mediator value it could have had under the control level",
)
HEADER_LABELS = HEADER_LABELS | {
    MEDIATION_MEDIATORS,
    MEDIATION_CONFOUNDER,
    MEDIATION_CONTRAST,
    MEDIATION_INTERVENTIONS,
}

INTERVAL_TITLE: Final = "Interval check for {name}"
INTERVAL_HEADER: Final = ("Your interval", "Draws per row")
INTERVAL_GROUPS: Final = (
    "The check moves the risk of the people least likely to get each treatment toward "
    "limits computed from those who did."
)
INTERVAL_COUNTS: Final = ("Treatment", "People", "Expected", "Received", "Events")
INTERVAL_COLUMNS: Final = ("True value", "Interval covers (range)", "Shown", "Failed", "Withheld")
INTERVAL_ALL: Final = "Covers, of all draws"
INTERVAL_RISK: Final = "Risk, {arm}"
INTERVAL_NONE: Final = "none shown"
INTERVAL_SCENARIO: Final = "Risk scenario"
