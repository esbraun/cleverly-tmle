"""Which committed checks scored which end-of-study target, by support row.

``tests/unit/test_measured_target_inventory.py`` adds these tables to its own, and its docstrings
say what each one holds. They stand here because the end-of-study rows cite 41 studies.
"""

from __future__ import annotations

from cleverly._support import TargetInterval
from tests.long_horizon_design import GATED_ROWS

__all__ = [
    "CELLS",
    "ELSEWHERE",
    "LONG_HORIZON_GATES",
    "OTHER_TRUTH",
    "POINT_ROWS",
    "PRIMARIES",
    "RED",
    "REPEATED",
]

Cell = tuple[str, str, str, TargetInterval]

_CALIBRATION = "interval_calibration/{}__correctly_specified"
_BOOT = "full-refit-bootstrap-and-derived-contrasts"
_SDR = "longitudinal-sdr"
_TILTS = "longitudinal-incremental"
_DROPOUT = "longitudinal-incremental-dropout"
_FOLDS = "longitudinal-repeated-crossfit"
_VARIANCE = "mtp-policy-variance"
_PRICES = "mtp-pricing"
_NICE = "parametric-gformula"
_STATIC = "ate_regimen[always vs never]"
_CONTINUE = "treat then continue if l2 positive"
_MIX = "ate_regimen[mix vs low]"
_UP = "ey_regimen[price_up]"
_TUNED = "ey_regimen[tuned_cap]"

#: The long-horizon studies by their names in ``tests/long_horizon_design.py``.
LONG_HORIZON = {
    "S1": "long-horizon-ltmle",
    "S2": "long-horizon-categorical-ltmle",
    "S3": "long-horizon-sdr",
}

#: The scenarios of each long-horizon row. Only the estimands of ``GATED_ROWS`` count: the other
#: truth rows of these studies report.
_HORIZON_SCENARIOS = {
    "G46.tmle.binary_k3": ("S1", ("binary_k3",)),
    "G46.tmle.binary_k4": ("S1", ("binary_k4",)),
    "G46.tmle.binary_k5": ("S1", ("binary_k5",)),
    "G46.tmle.categorical_k3": ("S2", ("categorical_k3",)),
    "G46.tmle.categorical_k4": (
        "S2",
        ("categorical_k4", "categorical_k4_high", "categorical_k4_static"),
    ),
    "G46.tmle.categorical_k5": (
        "S2",
        (
            "categorical_k5",
            "categorical_k5_mix",
            "categorical_k5_static",
            "categorical_k5_switch",
            "categorical_k5_high",
        ),
    ),
    "G46.tmle.categorical_k5_crossfit": ("S2", ("categorical_k5_crossfit",)),
    "G46.sdr.sdr_binary_k3": ("S3", ("sdr_binary_k3",)),
    "G46.sdr.sdr_binary_k4": ("S3", ("sdr_binary_k4",)),
    "G46.sdr.sdr_binary_k5": ("S3", ("sdr_binary_k5",)),
    "G46.sdr.sdr_categorical_k5": (
        "S3",
        (
            "sdr_categorical_k5",
            "sdr_categorical_k5_mix",
            "sdr_categorical_k5_static",
            "sdr_categorical_k5_switch",
            "sdr_categorical_k5_high",
            "sdr_policy_k5",
            "sdr_policy_k5_mix",
            "sdr_policy_k5_taper",
        ),
    ),
    "G46.sdr.sdr_categorical_k5_crossfit": ("S3", ("sdr_categorical_k5_crossfit",)),
}

#: The cells of the long-horizon calibration grid, by the plan names of the arm count.
_HORIZON_BINARY = {
    "respond_vs_ref": "ate_regimen[respond vs never]",
    "policy": "ey_regimen[coin]",
    "policy_vs_ref": "ate_regimen[coin vs never]",
    "policy_vs_policylast": "ate_regimen[coin vs coinlast]",
    "static_contrast": "ate_regimen[always vs never]",
}
_HORIZON_CATEGORICAL = {
    "respond_vs_ref": "ate_regimen[respond vs low]",
    "policy": "ey_regimen[mix]",
    "policy_vs_ref": _MIX,
    "policy_vs_policylast": "ate_regimen[mix vs mixlast]",
    "static_contrast": "ate_regimen[high vs low]",
}


def _horizon_cells(
    slug: str, prefix: str, horizon: str, estimands: dict[str, str], *names: str
) -> tuple[Cell, ...]:
    return tuple(
        (
            slug,
            f"interval_calibration/{prefix}{name}__{horizon}__known_mechanism",
            estimands[name],
            "wald",
        )
        for name in names or estimands
    )


PRIMARIES: dict[str, tuple[tuple[str, str], ...]] = {
    "G01": (("canonical-ltmle", "censored_end_of_study"), (_BOOT, "end_of_study_ratio")),
    "G02": (("canonical-ltmle-crossfit", "censored_end_of_study"),),
    "G03": (("weighted-ltmle", "selected_censored_end_of_study"),),
    "G04": (("weighted-ltmle-crossfit", "selected_censored_end_of_study"),),
    "G05.cross_fitted": (("clustered-cross-fitted-ltmle", "clustered_end_of_study"),),
    "G06": (("clustered-few-cluster-tmle", "few_unequal_informative_j20"),),
    "G07": (("few-cluster-cross-fitted-ltmle", "few_equal_j20"),),
    "G08.in_sample": (
        ("canonical-categorical-ltmle", "categorical_end_of_study"),
        ("stochastic-categorical-ltmle", "categorical_policy_end_of_study"),
    ),
    "G08.cross_fitted": (("canonical-categorical-ltmle-crossfit", "categorical_end_of_study"),),
    "G10.continuous": (
        ("longitudinal-mtp", "mtp_continuous"),
        ("mtp-boundaries", "boundaries_ltmle"),
        (_VARIANCE, "p4_ltmle_tail"),
    ),
    "G10.continuous_cross_fitted": (("longitudinal-mtp", "mtp_continuous_crossfit"),),
    "G10.categorical": (("longitudinal-mtp", "mtp_categorical"),),
    "G10.rr_tilt": (("longitudinal-mtp", "rr_tilt"),),
    "G10.continuous_atoms": (("mtp-boundaries", "atom_ltmle"),),
    "G21": (("known-node-mechanisms", "smart_q_correct"),),
    "G23.in_sample": ((_SDR, "sdr_end_of_study"),),
    "G23.cross_fitted": ((_SDR, "sdr_end_of_study_crossfit"),),
    "G24.mtp.in_sample": (
        (_SDR, "sdr_mtp"),
        ("mtp-boundaries", "boundaries_sdr"),
        (_VARIANCE, "p4_sdr_tail"),
    ),
    "G24.mtp.in_sample_atoms": (("mtp-boundaries", "atom_sdr"),),
    "G24.policy.in_sample": ((_SDR, "sdr_policy"),),
    **{
        f"G28.{row}": (("sequential-baselines", scenario),)
        for row, scenario in (
            ("d2.gcomp", "d2_ice"),
            ("d2.ipw.hajek", "d2_hajek"),
            ("d2.ipw.horvitz_thompson", "d2_ht"),
            ("g.gcomp", "g_ice"),
            ("g.ipw.hajek", "g_hajek"),
            ("g.ipw.horvitz_thompson", "g_ht"),
        )
    },
    "G29.g1": ((_NICE, "g1_nice"),),
    "G29.g2_g5": ((_NICE, "g2_nice"), (_NICE, "g5_nice")),
    "G29.g4": ((_NICE, "g4_nice"),),
    "G33.cross_fitted": ((_TILTS, "ipsi_folds_2"), (_TILTS, "ipsi_folds_5")),
    "G34.in_sample": ((_DROPOUT, "dropout_folds_1"),),
    "G34.cross_fitted": ((_DROPOUT, "dropout_folds_5"),),
    "G35.density": (("vector-mtp", "longitudinal_vector_mixed"),),
    "G36.classifier": (("vector-mtp", "longitudinal_vector_ordered_classifier"),),
    **{
        f"G39.{engine}.tau{nodes}": (
            (_PRICES, f"pricing_{engine}_tau{nodes}"),
            *(((_VARIANCE, f"pricing_{engine}_tau{nodes}_tail"),) if nodes == 5 else ()),
        )
        for engine in ("ltmle", "sdr")
        for nodes in (2, 3, 5)
    },
    "G41.ltmle": (("mtp-tuning", "population_quantile_ltmle"),),
    "G41.sdr": (("mtp-tuning", "population_quantile_sdr"),),
    "G41.ltmle_atoms": (("mtp-tuning-extensions", "population_quantile_atoms_ltmle"),),
    "G43.cross_fitted": (("categorical-incremental", "longitudinal_dropout_folds_5"),),
    "G43.complete": (("categorical-incremental", "longitudinal_folds_5"),),
    "G44.law_d.tmle": ((_FOLDS, "law_d_ltmle"),),
    "G44.law_d.sdr": ((_FOLDS, "law_d_sdr"),),
    "G44.law_c": ((_FOLDS, "law_c"),),
    **{
        row: tuple((LONG_HORIZON[study], name) for name in names)
        for row, (study, names) in _HORIZON_SCENARIOS.items()
    },
    "G47": (("learned-regimen-ltmle", "two_node"),),
    "G47.three_node": (
        ("learned-regimen-ltmle-three-node", "three_node"),
        ("learned-regimen-ltmle-three-node-adaptive", "adaptive_three_node"),
    ),
    "G55.scaled_var.end_of_study": (("option-stopping-ltmle", "L3"),),
    "G56.ltmle.in_sample": (("option-ratio-trim", "LE"),),
    "G57": (("option-markov-order", "LF1"),),
    "G67.linearized_in_sample_brr": (("replicate-weight-ltmle", "l31_linearized_brr"),),
    "RZ04": (("riesz-regimen", "rl_n2000"),),
}

CELLS: dict[str, tuple[Cell, ...]] = {
    "G01": (
        (_BOOT, _CALIBRATION.format("boot_ate_end_of_study"), _STATIC, "percentile"),
        (_BOOT, _CALIBRATION.format("boot_ey_end_of_study"), "ey_regimen[always]", "percentile"),
    ),
    "G05.in_sample": (
        (_BOOT, _CALIBRATION.format("boot_ey_clustered"), "ey_regimen[always]", "percentile"),
    ),
    "G08.cross_fitted": (
        (
            "stochastic-categorical-ltmle",
            "crossfit_overfitting/cross_fitted_policy_ltmle",
            _MIX,
            "wald",
        ),
    ),
    **{
        row: tuple(
            (_VARIANCE, f"policy_variance/{stem}__{name}__option", estimand, "policy")
            for name, estimand in (
                ("ey", f"ey_regimen[{plan}]"),
                ("ate", f"ate_regimen[{plan} vs {natural}]"),
            )
        )
        for row, stem, plan, natural in (
            ("G10.continuous", "boundaries_ltmle_p4", "p4", "natural"),
            ("G24.mtp.in_sample", "boundaries_sdr_p4", "p4", "natural"),
            *(
                (
                    f"G39.{engine}.tau{nodes}",
                    f"pricing_{engine}_tau{nodes}",
                    "price_down",
                    "natural_prices",
                )
                for engine in ("ltmle", "sdr")
                for nodes in (2, 5)
            ),
        )
    },
    "G24.mtp.cross_fitted": (
        (_SDR, _CALIBRATION.format("mtp_up"), "ate_regimen[up vs natural]", "wald"),
    ),
    "G24.policy.cross_fitted": ((_SDR, _CALIBRATION.format("policy_mix"), _MIX, "wald"),),
    "G25": tuple(
        (_SDR, f"weighted_calibration/{cell}__correctly_specified", _STATIC, "wald")
        for cell in ("selection_weighted", "selection_weighted_n2400")
    ),
    **{
        f"G26.{cell}": ((_SDR, f"clustered_calibration/{cell}__known_ratio", _STATIC, "wald"),)
        for cell in ("clusters_20", "clusters_200")
    },
    "G29.g2_g5": tuple(
        (_NICE, _CALIBRATION.format(f"nice_{law}_rule"), "ey_regimen[rule]", "wald")
        for law in ("g2", "g5")
    ),
    "G33.cross_fitted": tuple(
        (_TILTS, _CALIBRATION.format(plan), f"ey_regimen[{plan}]", "wald")
        for plan in ("per_node", "tilt_then_static")
    ),
    "G33.in_sample": (
        (
            _TILTS,
            _CALIBRATION.format("contrast_x2_in_sample"),
            "ate_regimen[odds x2 vs natural course]",
            "wald",
        ),
    ),
    "G33.known": ((_TILTS, _CALIBRATION.format("known_x2"), "ey_regimen[odds x2]", "wald"),),
    "G33.two_nodes": (
        (
            _TILTS,
            _CALIBRATION.format("no_positivity"),
            "ate_regimen[odds x2 vs natural course]",
            "wald",
        ),
    ),
    "G34.weighted": (
        (
            _DROPOUT,
            _CALIBRATION.format("weighted_contrast_x0_5"),
            "ate_regimen[odds x0.5 vs natural course]",
            "wald",
        ),
    ),
    "G34.clustered": (
        (_DROPOUT, "clustered_inference/mean_x2__cluster_robust", "ey_regimen[odds x2]", "wald"),
    ),
    "G35.classifier": (
        (
            "vector-mtp",
            _CALIBRATION.format("longitudinal_vector_classifier"),
            "ate_regimen[flag scaled vs natural course]",
            "wald",
        ),
    ),
    "G36.density": (
        (
            "vector-mtp",
            _CALIBRATION.format("longitudinal_vector_ordered_density"),
            "ate_regimen[full vs natural course]",
            "wald",
        ),
    ),
    **{
        row: ((slug, _CALIBRATION.format(cell), _UP, "wald"),)
        for row, slug, cell in (
            *(
                (f"G39.{engine}.{name}", slug, stem.format(engine))
                for engine in ("ltmle", "sdr")
                for name, slug, stem in (
                    ("tau3_cross_fitted", _PRICES, "crossfit_{}_learned_classifier_tau3"),
                    (
                        "tau3_cross_fitted_censored",
                        "mtp-pricing-censored",
                        "censored_crossfit_{}_tau3",
                    ),
                )
            ),
            ("G39.ltmle.tau3_revenue", _PRICES, "revenue_learned_classifier_tau3"),
            *(
                (f"G40.tau{nodes}", _PRICES, f"up_learned_density_tau{nodes}")
                for nodes in (2, 3, 5)
            ),
        )
    },
    **{
        f"G41.{row}": tuple(
            (slug, _CALIBRATION.format(cell), f"ey_regimen[tuned_cap{suffix}]", "wald")
            for cell, suffix in cells
        )
        for row, slug, cells in (
            (
                "ltmle_cross_fitted",
                "mtp-tuning",
                (
                    ("population_dose_quantile_crossfit_tau2", ""),
                    ("fold_average_dose_quantile_tau2", ", fold average"),
                    ("fold_average_quantile_regression_tau2", ", fold average"),
                ),
            ),
            (
                "ltmle_cross_fitted_classifier",
                "mtp-tuning",
                (("population_dose_quantile_crossfit_classifier_tau2", ""),),
            ),
            (
                "ltmle_cross_fitted_atoms",
                "mtp-tuning-extensions",
                (("fold_average_quantile_atoms", ", fold average"),),
            ),
            (
                "ltmle_cross_fitted_fitted",
                "mtp-tuning-extensions",
                (("fold_average_fitted", ", fold average"),),
            ),
            (
                "ltmle_cross_fitted_stopping",
                "mtp-tuning-extensions",
                (("fold_average_stopping", ", fold average"),),
            ),
            (
                "ltmle_repeated_classifier",
                "mtp-tuning-extensions",
                (("population_quantile_repeats", ""),),
            ),
        )
    },
    "G44.law_i": tuple(
        (_FOLDS, f"ipsi_primary/{cell}__repeated", estimand, "wald")
        for cell, estimand in (
            ("mean_x0_5", "ey_regimen[odds x0.5]"),
            ("mean_x1", "ey_regimen[natural course]"),
            ("mean_x2", "ey_regimen[odds x2]"),
            ("contrast_x0_5", "ate_regimen[odds x0.5 vs natural course]"),
            ("contrast_x2", "ate_regimen[odds x2 vs natural course]"),
        )
    ),
    **{
        f"G46.tmle.binary_k{nodes}": _horizon_cells(
            LONG_HORIZON["S1"], "", f"k{nodes}", _HORIZON_BINARY
        )
        for nodes in (3, 4, 5)
    },
    **{
        f"G46.tmle.categorical_k{nodes}": _horizon_cells(
            LONG_HORIZON["S2"], "", f"k{nodes}", _HORIZON_CATEGORICAL
        )
        for nodes in (3, 4, 5)
    },
    **{
        f"G46.sdr.sdr_{arms}_k{nodes}": _horizon_cells(
            LONG_HORIZON["S3"], f"{arms}_", f"k{nodes}", estimands
        )
        for arms, estimands in (
            ("binary", _HORIZON_BINARY),
            ("categorical", _HORIZON_CATEGORICAL),
        )
        for nodes in (3, 4, 5)
    },
    **{
        row: _horizon_cells(
            LONG_HORIZON[study],
            prefix,
            "k5_crossfit",
            _HORIZON_CATEGORICAL,
            "policy_vs_ref",
            "policy_vs_policylast",
        )
        for row, study, prefix in (
            ("G46.tmle.categorical_k5_crossfit", "S2", ""),
            ("G46.sdr.sdr_categorical_k5_crossfit", "S3", "categorical_"),
        )
    },
    "G55.sample_size.end_of_study": (
        ("option-stopping-ltmle", "interval_calibration/l3_ss_newton__widened", _STATIC, "wald"),
    ),
    **{
        f"G56.{engine}.{folds}": (
            ("option-ratio-trim", f"trim_point/{engine}_{stem}", "ey_regimen[always]", "point"),
        )
        for engine in ("ltmle", "sdr")
        for folds, stem in (("in_sample", "in_sample"), ("cross_fitted", "stacked"))
    },
    "G64": (
        (
            "known-mechanism-sample-weights",
            _CALIBRATION.format("lw_n4000"),
            _STATIC,
            "wald",
        ),
    ),
    **{
        f"G67.{variance}_in_sample_{design}": (
            (
                "replicate-weight-ltmle",
                f"replicate_variance/L31__{variance}_{design}",
                _STATIC,
                "wald",
            ),
        )
        for variance in ("linearized", "refit")
        for design in ("brr", "jkn")
    },
    "RZ05": (
        *(
            ("riesz-regimen", f"interval_calibration/D-both_{cell}_n2000__declared", name, "wald")
            for cell, name in (
                ("s11", "ey_regimen[s11]"),
                ("d", "ey_regimen[d]"),
                ("contrast", "ate_regimen[s11 vs s00]"),
            )
        ),
        ("riesz-regimen", "regimen_bias/D-both_s00_n2000", "ey_regimen[s00]", "point"),
    ),
}

REPEATED: tuple[tuple[str, str, str, str], ...] = (
    *(
        (slug, f"interval_calibration/{stem}__.*", row, estimand)
        for slug, row in (
            ("canonical-ltmle", "G01"),
            ("canonical-ltmle-crossfit", "G02"),
            ("weighted-ltmle", "G03"),
            ("weighted-ltmle-crossfit", "G04"),
        )
        for stem, estimand in (
            ("static", _STATIC),
            ("dynamic", f"ate_regimen[{_CONTINUE} vs never]"),
        )
    ),
    (_BOOT, ".*/or_end_of_study__.*", "G01", "or_regimen[always vs never]"),
    (_BOOT, ".*/rr_end_of_study__.*", "G01", "rr_regimen[always vs never]"),
    *(
        ("clustered-cross-fitted-ltmle", f".*/cluster_robust_{stem}", "G05.cross_fitted", estimand)
        for stem, estimand in (
            ("(?:static|unequal)", _STATIC),
            ("dynamic", f"ate_regimen[{_CONTINUE} vs never]"),
        )
    ),
    *(
        (f"canonical-categorical-ltmle{suffix}", f".*/{stem}__.*", row, estimand)
        for suffix, row in (("", "G08.in_sample"), ("-crossfit", "G08.cross_fitted"))
        for stem, estimand in (
            ("static", "ate_regimen[high vs low]"),
            ("dynamic", "ate_regimen[respond vs low]"),
        )
    ),
    ("stochastic-categorical-ltmle", "interval_calibration/mix__.*", "G08.in_sample", _MIX),
    (
        "longitudinal-mtp",
        ".*/categorical_mtp__.*",
        "G10.categorical",
        "ate_regimen[minus one vs natural]",
    ),
    ("longitudinal-mtp", ".*/up__.*", "G10.continuous", "ate_regimen[up vs natural]"),
    ("mtp-boundaries", r".*/(p[1-4])__.*", "G10.continuous", r"ate_regimen[\1 vs natural]"),
    ("mtp-boundaries", ".*/p4_sdr__.*", "G24.mtp.in_sample", "ate_regimen[p4 vs natural]"),
    ("mtp-boundaries", ".*/p5__.*", "G10.continuous_atoms", "ate_regimen[p5 vs natural]"),
    ("mtp-boundaries", ".*/p5_sdr__.*", "G24.mtp.in_sample_atoms", "ate_regimen[p5 vs natural]"),
    (_VARIANCE, ".*/p4_twin__.*", "G10.continuous", "ate_regimen[p4 vs natural]"),
    (_VARIANCE, ".*/p4_sdr_twin__.*", "G24.mtp.in_sample", "ate_regimen[p4 vs natural]"),
    (
        _VARIANCE,
        ".*/up_oracle_tau5_twin__.*",
        "G39.ltmle.tau5",
        "ate_regimen[price_up vs natural_prices]",
    ),
    (_SDR, "interval_calibration/static__.*", "G23.cross_fitted", _STATIC),
    (_SDR, "interval_calibration/dynamic__.*", "G23.cross_fitted", "ey_regimen[treat_if_l2]"),
    *(
        ("sequential-baselines", rf".*/{stem}_{law}_{cell}__.*", f"G28.{law}.{row}", estimand)
        for stem, row in (
            ("ice", "gcomp"),
            ("hajek", "ipw.hajek"),
            ("ht", "ipw.horvitz_thompson"),
        )
        for law, cell, estimand in (
            ("d2", "contrast", "ate_regimen[static_12 vs static_00]"),
            ("d2", "(static_00|static_12|rule|policy)", r"ey_regimen[\1]"),
            ("g", "contrast", "ate_regimen[treat_all vs treat_none]"),
            ("g", "(treat_all|treat_none|rule)", r"ey_regimen[\1]"),
        )
    ),
    *(
        (_NICE, f".*/nice_{law}_{cell}__.*", row, estimand)
        for law, row in (("g1", "G29.g1"), ("g2", "G29.g2_g5"), ("g5", "G29.g2_g5"))
        for cell, estimand in (
            ("contrast", "ate_regimen[treat_all vs treat_none]"),
            ("(treat_all|treat_none|policy_b)", r"ey_regimen[\1]"),
            ("odds_x2", "ey_regimen[odds x2]"),
        )
    ),
    (_NICE, ".*/nice_g1_rule__.*", "G29.g1", "ey_regimen[rule]"),
    *(
        (_NICE, f".*/nice_g4_{cell}__.*", "G29.g4", estimand)
        for cell, estimand in (
            ("contrast", "ate_regimen[shift_half vs natural course]"),
            ("shift", "ey_regimen[shift_half]"),
            ("dose", "ey_regimen[dose_half]"),
            ("rule_dose", "ey_regimen[rule_dose]"),
        )
    ),
    (
        _TILTS,
        ".*/contrast_x2__.*",
        "G33.cross_fitted",
        "ate_regimen[odds x2 vs natural course]",
    ),
    (_TILTS, ".*/mean_x2__.*", "G33.cross_fitted", "ey_regimen[odds x2]"),
    *(
        (
            _DROPOUT,
            f".*/dropout_contrast_x2{suffix}__.*",
            row,
            "ate_regimen[odds x2 vs natural course]",
        )
        for suffix, row in (("", "G34.cross_fitted"), ("_in_sample", "G34.in_sample"))
    ),
    (
        "vector-mtp",
        ".*/longitudinal_vector_density__.*",
        "G35.density",
        "ate_regimen[flag scaled vs natural course]",
    ),
    (
        "vector-mtp",
        ".*/longitudinal_vector_ordered_classifier__.*",
        "G36.classifier",
        "ate_regimen[full vs natural course]",
    ),
    *(
        (
            _PRICES,
            f".*/up_(?:oracle|learned_classifier)_tau{nodes}__.*",
            f"G39.ltmle.tau{nodes}",
            _UP,
        )
        for nodes in (2, 3, 5)
    ),
    (
        "mtp-tuning",
        ".*/population_(?:dose_quantile|quantile_regression)_tau2__.*",
        "G41.ltmle",
        _TUNED,
    ),
    (
        "mtp-tuning-extensions",
        ".*/population_(?:quantile_atoms|quantile_in_jump|regression_atoms)__.*",
        "G41.ltmle_atoms",
        _TUNED,
    ),
    *(
        ("categorical-incremental", f".*/longitudinal_{stem}contrast_t_a__.*", row, estimand)
        for stem, row in (("dropout_", "G43.cross_fitted"), ("", "G43.complete"))
        for estimand in ("ate_regimen[T_a vs natural course]",)
    ),
    (_FOLDS, ".*/c_static__.*", "G44.law_c", _STATIC),
    *(
        (_FOLDS, f".*/d_{stem}_{plan}__.*", f"G44.law_d.{engine}", estimand)
        for stem, engine in (("ltmle", "tmle"), ("sdr", "sdr"))
        for plan, estimand in (
            ("static", _STATIC),
            ("dynamic", "ate_regimen[treat_if_l2 vs never]"),
        )
    ),
    *(
        (
            _FOLDS,
            f".*/i_contrast_x{name}__.*",
            "G44.law_i",
            f"ate_regimen[odds x{odds} vs natural course]",
        )
        for name, odds in (("0_5", "0.5"), ("2", "2"))
    ),
    ("learned-regimen-ltmle", ".*/two_node__declared", "G47", "ey_regimen[learned regimen]"),
    *(
        (
            f"learned-regimen-ltmle-three-node{suffix}",
            f".*/{cell}",
            "G47.three_node",
            "ey_regimen[learned regimen]",
        )
        for suffix, cell in (
            ("", "three_node__declared"),
            ("-adaptive", "adaptive_three_node__adaptive"),
        )
    ),
    ("option-stopping-ltmle", ".*/l3_sv_newton__.*", "G55.scaled_var.end_of_study", _STATIC),
    ("option-markov-order", r".*/order\d_ate__.*", "G57", _STATIC),
    ("option-markov-order", ".*/order1_ey__.*", "G57", "ey_regimen[always]"),
    *(
        ("riesz-regimen", f".*/A-both_{cell}_n2000__declared", "RZ04", estimand)
        for cell, estimand in (
            ("s11", "ey_regimen[s11]"),
            ("d", "ey_regimen[d]"),
            ("contrast", "ate_regimen[s11 vs s00]"),
        )
    ),
)

_POINT = "point-treatment rows"
_COEFFICIENTS = "working-model coefficients"
_UNMATCHED = "fits that match no support row"

ELSEWHERE: tuple[tuple[str, str, str], ...] = (
    (
        _BOOT,
        r".*/(boot_ate_clustered|boot_(ate|ey)_crossfit)__correctly_specified",
        "red percentile cells, whose targets no row declares",
    ),
    (_BOOT, ".*/boot_ate_point_tmle__correctly_specified", _POINT),
    ("clustered-cross-fitted-ltmle", ".*/cluster_robust_survival", _UNMATCHED),
    (
        "known-node-mechanisms",
        "primary/smart_q_wrong",
        "a deliberately wrong outcome regression on the design of smart_q_correct",
    ),
    ("known-mechanism-sample-weights", r"primary/SW|.*/sw_n\d+__correctly_specified", _POINT),
    (_FOLDS, r"primary/law_m|.*/m_duration__correctly_specified", _COEFFICIENTS),
    (_SDR, r".*/msm_(identity|logit)__correctly_specified", _COEFFICIENTS),
    (_DROPOUT, ".*/msm_log_delta__correctly_specified", _COEFFICIENTS),
    ("stochastic-categorical-ltmle", ".*/msm_policy__correctly_specified", _COEFFICIENTS),
    ("stochastic-categorical-ltmle", ".*/policy_risk_h2__correctly_specified", _UNMATCHED),
    (
        "longitudinal-mtp",
        ".*/(classifier_route|msm_mtp|randomized_mtp|survival_mtp_h2|vector_node)"
        "__correctly_specified",
        _UNMATCHED,
    ),
    (
        _VARIANCE,
        r"primary/(atom_(ltmle|sdr)|pricing_(ltmle|sdr)_tau3)_tail_policy",
        "reporting rows of the policy-weighted variance",
    ),
    (
        _VARIANCE,
        r"primary/(atom_(ltmle|sdr)|pricing_(ltmle|sdr)_tau3)_tail|.*/p5_(sdr_)?twin__.*",
        "twins at the exact-law tail size, on rows whose own study scored the same targets",
    ),
    (
        "mtp-pricing-censored",
        "primary/.*",
        "in-sample censored fits, which match no support row",
    ),
    (
        "mtp-tuning-extensions",
        "primary/population_quantile_atoms_sdr",
        "an SDR fit with a tuned cap at a dose with atoms, which matches no support row",
    ),
    ("categorical-incremental", r"primary/point_.*|.*/point_.*__correctly_specified", _POINT),
    ("vector-mtp", r"primary/point_.*|.*/point_.*__correctly_specified", _POINT),
    (
        "sequential-baselines",
        r".*/(hajek|ht|ice)_(d2[csw]|gm)_\w+__correctly_specified",
        "curves, weighted fits and working models, which reach other rows",
    ),
    (
        LONG_HORIZON["S1"],
        "primary/binary_k5_msm|.*/msm_duration__k5__known_mechanism",
        _COEFFICIENTS,
    ),
)

#: The rows whose primaries carry no interval.
POINT_ROWS = frozenset({"G56.ltmle.in_sample"})

RED: dict[tuple[str, str], str] = {
    ("G03", _CALIBRATION.format("static")): "SE ratio",
    ("G04", _CALIBRATION.format("static")): "SE ratio",
    ("G10.categorical", _CALIBRATION.format("categorical_mtp")): "mtp-longitudinal-limits",
    ("G24.mtp.in_sample", _CALIBRATION.format("p4_sdr")): "p4_sdr cell",
    ("G29.g1", _CALIBRATION.format("nice_g1_treat_all")): "X45-finite-sample",
    **{
        (f"G39.{engine}.tau5", "ate_regimen[price_down vs natural_prices]"): "price_down contrast"
        for engine in ("ltmle", "sdr")
    },
    **{
        (f"G40.tau{nodes}", _CALIBRATION.format(f"up_learned_density_tau{nodes}")): (
            "mtp-pricing-learned-density"
        )
        for nodes in (2, 3)
    },
}

#: The cells of :data:`REPEATED` and of the curve rows that no primary shares a true value with,
#: and why: ``(study, family/cell pattern, reason)``.
OTHER_TRUTH: tuple[tuple[str, str, str], ...] = (
    *(
        (slug, ".*", "the cells calibrate on another law than the primary")
        for slug in (
            "canonical-ltmle",
            "canonical-ltmle-crossfit",
            "canonical-ltmle-survival",
            "canonical-ltmle-survival-crossfit",
            "weighted-ltmle",
            "weighted-ltmle-crossfit",
        )
    ),
    (_SDR, ".*/(static|dynamic)__.*", "the cells calibrate on another law than the primary"),
    *(
        (slug, ".*", "the true value follows the rule each draw learned")
        for slug in (
            "learned-regimen-ltmle",
            "learned-regimen-ltmle-three-node",
            "learned-regimen-ltmle-three-node-adaptive",
        )
    ),
    (_FOLDS, ".*/i_contrast_.*", "the row has no primary"),
    (_VARIANCE, ".*/up_oracle_tau5_twin__.*", "the row has its primary in mtp-pricing"),
    ("mtp-tuning", ".*/population_quantile_regression_tau2__.*", "another tuned cap"),
    (
        "mtp-tuning-extensions",
        ".*/population_(quantile_in_jump|regression_atoms)__.*",
        "another tuned cap",
    ),
)

#: The gated estimands of each long-horizon scenario, with their interval.
LONG_HORIZON_GATES: dict[tuple[str, str], frozenset[str]] = {
    (LONG_HORIZON[study], scenario): frozenset(
        name for owner, where, name in GATED_ROWS if (owner, where) == (study, scenario)
    )
    for study, scenario, _ in GATED_ROWS
}
