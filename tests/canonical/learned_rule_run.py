"""The run form of the learned-rule studies (RM30 and X11): rules L6 to L9.

Every X11 study's ``regenerate.py`` driver calls :func:`run`, the fold-evaluated strata study of
X11 PR E1 (``fold-evaluated-strata``, X28) among them, although its target is not a learned
rule.  The regeneration itself is the shared
:func:`tests.canonical.regenerate.main`.  This module adds the run form in front of it.

A **declared run** passes no ``--replicates``.  It is the shared declared run form of
:mod:`tests.canonical.declared_run`: the RM18 rule R6 guard, one thread per library, a scratch
``--output`` outside the repository, a ``run.log`` and the copy into the study directory.  Rule
L7 ties each run to a stack without pinning one.  The manifest's ``generated_with.subject``
records the Python, NumPy, SciPy, pandas, scikit-learn and joblib versions the run used and the
digest of ``uv.lock`` (:func:`tests.studies.evidence.manifest.provenance`).
:data:`DECLARED_STACK` is the stack the committed runs used.  A declared run on another stack is
not refused: it warns, notes each difference in ``run.log``, and records the declared stack and
the differences in ``generated_with.declared_stack``.

A **smoke run** passes a ``--replicates`` other than the declared budget.  It runs on the
throwaway record of rule L9, whose seeds come from the labels ``("rm30", "smoke")`` and
``("rm30", "smoke-resampling")``.  It refuses an ``--output`` inside the repository, and it
refuses a sample seed that equals a declared sample seed of either study.  The shared driver
then skips the property study, and a reading says ``smoke run, not the declared budget``.

``--property-harness-check CAP`` is a smoke-only check of the property path.  It fits at most
``CAP`` draws of each property cell of the throwaway record and prints the rule agreement, the
solver warnings and the wall time.  It prints no bias, coverage or SE ratio.  A study whose fits
learn no rule declares ``LEARNED_RULE = False`` in its property module and gets no rule
agreement; a learned-rule study whose rows lack ``rule_rows_checked`` stops the check.
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from tests.canonical.declared_run import declared, outside
from tests.canonical.regenerate import main as regenerate
from tests.diagnostics.rm18_shared import run_log
from tests.parallel import available_cores
from tests.studies import _learned_rule_law as law
from tests.studies.evidence.manifest import write_csv
from tests.studies.evidence.seeds import replicate_seed, stream_seed

#: The stack of rule L7, keyed as the manifest keys its versions: a record, not a gate.
DECLARED_STACK = {
    "python": "3.13.7",
    "numpy": "2.4.6",
    "scipy": "1.18.0",
    "pandas": "3.0.5",
    "scikit_learn": "1.9.0",
    "joblib": "1.5.3",
}


def declared_sample_seeds() -> set[int]:
    """Every sample seed a declared run of any X11 study under this run form draws.

    That is every learned-rule study, ``learned-rule-strata`` (X11 PR E2),
    ``learned-rule-stacked`` (X11 PR F1), ``learned-rule-in-sample`` (X11 PR F2),
    ``learned-rule-contrast`` (X11 PR G), ``learned-rule-contrast-comparators`` (T58),
    ``learned-rule-arms`` (X11 PR H),
    ``learned-rule-optimal-value`` (X11 PR I), ``learned-rule-optimal-compositions`` (X11
    (f3), PR 2), ``learned-rule-intermediate`` (X11 PR J),
    ``learned-regimen-ltmle`` (X11 PR K), ``learned-regimen-ltmle-three-node`` and its adaptive arm
    ``learned-regimen-ltmle-three-node-adaptive`` (X11 (b2)(1)),
    ``learned-rule-ep`` (P1 PR-c) and
    ``learned-rule-ovb-limits`` (X11 (n2)) among them, and
    ``fold-evaluated-strata``, whose target is not a learned rule: a smoke run of any of them
    must avoid the declared seeds of all of them.
    """
    from tests.studies import fold_evaluated_strata as strata
    from tests.studies import fold_evaluated_strata_properties as strata_properties
    from tests.studies import learned_regimen_ltmle as regimen
    from tests.studies import learned_regimen_ltmle_properties as regimen_properties
    from tests.studies import learned_regimen_ltmle_three_node as regimen_k3
    from tests.studies import learned_regimen_ltmle_three_node_adaptive as regimen_k3a
    from tests.studies import (
        learned_regimen_ltmle_three_node_adaptive_properties as regimen_k3a_properties,
    )
    from tests.studies import learned_regimen_ltmle_three_node_properties as regimen_k3_properties
    from tests.studies import learned_rule_arms as arms
    from tests.studies import learned_rule_arms_properties as arms_properties
    from tests.studies import learned_rule_compositions as compositions
    from tests.studies import learned_rule_compositions_properties as composition_properties
    from tests.studies import learned_rule_contrast as contrast
    from tests.studies import learned_rule_contrast_comparators as comparators
    from tests.studies import learned_rule_contrast_comparators_properties as comparator_properties
    from tests.studies import learned_rule_contrast_properties as contrast_properties
    from tests.studies import learned_rule_cvtmle as gated
    from tests.studies import learned_rule_cvtmle_boundary as boundary
    from tests.studies import learned_rule_cvtmle_properties as properties
    from tests.studies import learned_rule_ep as ep
    from tests.studies import learned_rule_ep_properties as ep_properties
    from tests.studies import learned_rule_in_sample as in_sample
    from tests.studies import learned_rule_in_sample_properties as in_sample_properties
    from tests.studies import learned_rule_intermediate as intermediate
    from tests.studies import learned_rule_intermediate_properties as intermediate_properties
    from tests.studies import learned_rule_learners as learners
    from tests.studies import learned_rule_learners_properties as learner_properties
    from tests.studies import learned_rule_optimal_compositions as compositions_f3
    from tests.studies import learned_rule_optimal_compositions_properties as f3_properties
    from tests.studies import learned_rule_optimal_value as optimal
    from tests.studies import learned_rule_optimal_value_properties as optimal_properties
    from tests.studies import learned_rule_ovb_limits as ovb_limits
    from tests.studies import learned_rule_ovb_limits_properties as ovb_limits_properties
    from tests.studies import learned_rule_split_mean as split_mean
    from tests.studies import learned_rule_split_mean_properties as split_mean_properties
    from tests.studies import learned_rule_stacked as stacked
    from tests.studies import learned_rule_stacked_properties as stacked_properties
    from tests.studies import learned_rule_strata as learned_strata
    from tests.studies import learned_rule_strata_properties as learned_strata_properties

    seeds = law.declared_sample_seeds(
        gated.STUDY,
        gated.PRIMARY_REPLICATES,
        properties.PROPERTY_DRAWS,
        properties.suffixes(gated.STUDY),
    ) | law.declared_sample_seeds(boundary.STUDY, boundary.PRIMARY_REPLICATES, (), {})
    seeds |= law.declared_sample_seeds(
        compositions.STUDY,
        compositions.PRIMARY_REPLICATES,
        composition_properties.PROPERTY_DRAWS,
        composition_properties.suffixes(compositions.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        split_mean.STUDY,
        split_mean.PRIMARY_REPLICATES,
        split_mean_properties.PROPERTY_DRAWS,
        split_mean_properties.suffixes(split_mean.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        learners.STUDY,
        learners.PRIMARY_REPLICATES,
        learner_properties.PROPERTY_DRAWS,
        learner_properties.suffixes(learners.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        strata.STUDY,
        strata.PRIMARY_REPLICATES,
        strata_properties.PROPERTY_DRAWS,
        strata_properties.suffixes(strata.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        learned_strata.STUDY,
        learned_strata.PRIMARY_REPLICATES,
        learned_strata_properties.PROPERTY_DRAWS,
        learned_strata_properties.suffixes(learned_strata.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        stacked.STUDY,
        stacked.PRIMARY_REPLICATES,
        stacked_properties.PROPERTY_DRAWS,
        stacked_properties.suffixes(stacked.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        in_sample.STUDY,
        in_sample.PRIMARY_REPLICATES,
        in_sample_properties.PROPERTY_DRAWS,
        in_sample_properties.suffixes(in_sample.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        contrast.STUDY,
        contrast.PRIMARY_REPLICATES,
        contrast_properties.PROPERTY_DRAWS,
        contrast_properties.suffixes(contrast.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        comparators.STUDY,
        comparators.PRIMARY_REPLICATES,
        comparator_properties.PROPERTY_DRAWS,
        comparator_properties.suffixes(comparators.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        arms.STUDY,
        arms.PRIMARY_REPLICATES,
        arms_properties.PROPERTY_DRAWS,
        arms_properties.suffixes(arms.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        optimal.STUDY,
        optimal.PRIMARY_REPLICATES,
        optimal_properties.PROPERTY_DRAWS,
        optimal_properties.suffixes(optimal.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        compositions_f3.STUDY,
        compositions_f3.PRIMARY_REPLICATES,
        f3_properties.PROPERTY_DRAWS,
        f3_properties.suffixes(compositions_f3.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        intermediate.STUDY,
        intermediate.PRIMARY_REPLICATES,
        intermediate_properties.PROPERTY_DRAWS,
        intermediate_properties.suffixes(intermediate.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        regimen.STUDY,
        regimen.PRIMARY_REPLICATES,
        regimen_properties.PROPERTY_DRAWS,
        regimen_properties.suffixes(regimen.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        regimen_k3.STUDY,
        regimen_k3.PRIMARY_REPLICATES,
        regimen_k3_properties.PROPERTY_DRAWS,
        regimen_k3_properties.suffixes(regimen_k3.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        regimen_k3a.STUDY,
        regimen_k3a.PRIMARY_REPLICATES,
        regimen_k3a_properties.PROPERTY_DRAWS,
        regimen_k3a_properties.suffixes(regimen_k3a.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        ep.STUDY,
        ep.PRIMARY_REPLICATES,
        ep_properties.PROPERTY_DRAWS,
        ep_properties.suffixes(ep.STUDY),
    )
    seeds |= law.declared_sample_seeds(
        ovb_limits.STUDY,
        ovb_limits.PRIMARY_REPLICATES,
        ovb_limits_properties.PROPERTY_DRAWS,
        ovb_limits_properties.suffixes(ovb_limits.STUDY),
    )
    return seeds


def _smoke_study(study: ModuleType, record: Any) -> SimpleNamespace:
    """``study`` with its record and its sampler bound to the throwaway record."""
    names = {name: getattr(study, name) for name in dir(study) if not name.startswith("__")}
    proxy = SimpleNamespace(**names)
    proxy.STUDY = record
    proxy.draw_and_fit = partial(study.draw_and_fit, record=record)
    return proxy


def _property_harness_check(
    properties: ModuleType, record: Any, cap: int, output: Path, jobs: int
) -> None:
    """Fit ``cap`` draws of each property cell of ``record`` and print the harness readings."""
    if not hasattr(properties, "PROPERTY_DRAWS"):
        print("the study declares no property cell, so there is nothing to check", flush=True)
        return
    suffixes = properties.suffixes(record)
    clash = {
        stream_seed(
            record,
            "property_sample",
            draw.family,
            draw.label,
            r,
            *suffixes[draw.family, draw.label],
        )
        for draw in properties.PROPERTY_DRAWS
        for r in range(min(cap, draw.replicates))
    } & declared_sample_seeds()
    if clash:
        raise SystemExit(f"refused: the property check draws declared sample seeds {sorted(clash)}")
    start = time.perf_counter()
    rows = properties.generate_property_rows(n_jobs=jobs, record=record, cap=cap)
    wall = time.perf_counter() - start
    write_csv(
        rows, output / "property-harness-check.csv.gz", compression={"method": "gzip", "mtime": 0}
    )
    warnings = rows.groupby("cell")["solver_warnings"].sum()
    print(f"property harness check, {len(rows)} rows, wall {wall:.1f} s", flush=True)
    if getattr(properties, "LEARNED_RULE", True):
        if "rule_rows_checked" not in rows:
            raise RuntimeError(
                f"{properties.__name__} learns a rule, but its rows carry no rule_rows_checked"
            )
        fitted = rows.loc[rows["rule_rows_checked"] > 0]
        # A fit of R splits checks every row once per split (``learned-rule-split-mean``).
        checks = getattr(properties, "RULE_CHECKS_PER_ROW", 1)
        # A clustered draw publishes the nominal n and its realized row count as ``rows``
        # (``learned-rule-stacked``).
        size = fitted["rows"] if "rows" in fitted else fitted["n"]
        agreement = (fitted["rule_rows_checked"] == checks * size).groupby(fitted["cell"]).all()
        print(
            f"rule agreement 1 on every fitted row, by cell:\n{agreement.to_string()}", flush=True
        )
    print(f"solver warnings, by cell:\n{warnings.to_string()}", flush=True)


def run(study: ModuleType, properties: ModuleType, *, here: Path) -> None:
    """Regenerate one learned-rule study under the RM30 run form."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--replicates", type=int, default=None)
    parser.add_argument("--property-harness-check", type=int, default=None)
    known, rest = parser.parse_known_args(sys.argv[1:])
    if known.replicates is None:
        if known.property_harness_check is not None:
            raise SystemExit("refused: --property-harness-check is a smoke-only check")
        declared(
            study,
            properties,
            here=here,
            arguments=rest,
            flag_rule="rule L11",
            stack=DECLARED_STACK,
        )
        return
    if known.replicates == study.PRIMARY_REPLICATES:
        raise SystemExit(
            "refused: a declared run passes no --replicates, and a smoke run passes a count "
            f"other than the declared {study.PRIMARY_REPLICATES}"
        )

    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--output", type=Path, default=here)
    options.add_argument("--jobs", type=int, default=available_cores())
    smoke, _ = options.parse_known_args(list(rest))
    output = outside(smoke.output, "smoke")
    record = law.smoke_record(study.STUDY)
    seeds = {
        replicate_seed(record, scenario, r)
        for scenario in record.scenarios
        for r in range(known.replicates)
    }
    clash = seeds & declared_sample_seeds()
    if clash:
        raise SystemExit(f"refused: the smoke draws declared sample seeds {sorted(clash)}")
    output.mkdir(parents=True, exist_ok=True)
    sys.argv = ["regenerate", "--replicates", str(known.replicates), *rest]
    with run_log(output, f"{study.STUDY.slug} smoke, {known.replicates} draws"):
        regenerate(_smoke_study(study, record), properties, here=here)
        if known.property_harness_check is not None:
            _property_harness_check(
                properties, record, known.property_harness_check, output, smoke.jobs
            )
