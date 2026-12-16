"""The replay witness of X143 part 4: the study's fits on the streamed and the frozen plug-in path.

``omitted-variable-bound-plugin-se`` reads the plug-in path, which X143 part 4 rewrote as row
blocks (``cleverly.sensitivity._second_order``).  The study is not regenerated: its fits are
inside the domain where the rewrite moves values by rounding only, and this witness checks that
claim on the study's own draws.

Declared before the run (testing strategy, "Declare any numerical replay tolerance before
fitting"):

* **scope:** replicates 0 to 49 of each of the study's 8 scenarios, every parameter of each;
* **what runs:** each replicate is drawn from the study's own seed stream and refit at the head
  (``tests.studies.omitted_variable_bound_plugin.fit``).  Each parameter is evaluated twice: with
  the shipped ``plugin_mechanism_term``, and with the frozen one of
  ``tests/unit/_plugin_stack_frozen`` in its place, which resolves the frozen ``_stacks``,
  ``LogisticStack``, ``truncation_refusal`` and engine.  So any flip of a rank, ``singular``,
  ``score_not_zero``, mismatch, truncation or correction decision shows;
* **threads:** one, as the study runs;
* **asserts:** equal refusal keys and texts; ``nu2``, ``nu2_correction``, every entry of
  ``psi_nu2`` and ``psi_max_bias``, and the bound's ends and limits within :data:`TOLERANCE`,
  relative to the value's magnitude.  ``nu2_correction`` is taken relative to the larger of
  itself and ``nu2``, which it corrects: under a known mechanism and a balanced estimand it is
  a rounding zero near 1e-19, whose own magnitude is no scale;
  each fitted fold's condition number ``kappa`` at most :data:`KAPPA_DOMAIN`.

Run from a cleverly-tmle checkout, one BLAS thread::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python -m tests.diagnostics.x143_plugin_replay.run [--workers 4]

It prints one line per scenario and a verdict, and writes ``rows.csv`` beside this file.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: Replicates 0 to 49 of each scenario.
REPLICATES = 50

#: Every value of the two paths, relative to its magnitude (a curve: to its largest entry).
TOLERANCE = 1e-10

#: The contract's domain: the largest fold condition number of every fit.
KAPPA_DOMAIN = 1e4

#: The bound's floats the witness compares.
BOUND_FIELDS = ("lower", "upper", "ci_lower", "ci_upper")

#: The elements' floats the witness compares.
ELEMENT_FIELDS = ("nu2", "nu2_correction", "psi_nu2", "psi_max_bias")

HERE = Path(__file__).resolve().parent


def _deviation(new: Any, old: Any, scale: float = 0.0) -> float:
    if new is None or old is None:
        return 0.0 if new is None and old is None else float("inf")
    new, old = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    reference = max(float(np.max(np.abs(old))), abs(scale), 1e-300)
    return float(np.max(np.abs(new - old))) / reference


def _frozen_term(*arguments: Any) -> Any:
    import cleverly.sensitivity._mechanism_stack as ms
    import tests.unit._plugin_stack_frozen._mechanism_stack as frozen

    out = frozen.plugin_mechanism_term(*arguments)
    if isinstance(out, frozen.MechanismRefusal):
        return ms.MechanismRefusal(**dataclasses.asdict(out))
    refusal = (
        None if out.refusal is None else ms.MechanismRefusal(**dataclasses.asdict(out.refusal))
    )
    return ms.MechanismTerm(out.values, correction=out.correction, refusal=refusal)


def _kappa(result: Any) -> float:
    """The largest fold condition number, as the shipped ``_stacks`` forms the information."""
    import cleverly.sensitivity._mechanism_stack as ms

    nuisance = result.repeats[0].nuisance
    if nuisance.treatment_mechanism == "known":
        return 0.0
    folds = ms._stacks(nuisance.treatment_fits, nuisance, result.data)
    if isinstance(folds, ms.MechanismRefusal):
        return float("nan")
    values = [np.linalg.eigvalsh(fold.information) for fold in folds]
    return max(float(v[-1] / v[0]) for v in values)


def _evaluate(result: Any, name: str) -> tuple[Any, Any]:
    import cleverly.sensitivity.omitted_variable as ov
    from tests.studies import omitted_variable_bound_plugin as study

    elements = ov.sensitivity_elements(result, name, nu2_estimator="plugin")
    bounds = None
    if elements.limit_refusal is None:
        bounds = ov.omitted_variable_bounds(
            result, name, cf_y=study.CF_Y, cf_d=study.CF_D, rho=study.RHO, nu2_estimator="plugin"
        )
    return elements, bounds


def scenario_rows(scenario: str) -> list[dict[str, Any]]:
    """Every replicate and parameter of one scenario, on both paths."""
    import pytest

    import cleverly.sensitivity.omitted_variable as ov
    from tests.studies import omitted_variable_bound_plugin as study

    warnings.simplefilter("ignore")
    parameters = study.PARAMETERS[scenario]
    owner = study.primary_name(scenario, next(iter(parameters)))
    rows = []
    for replicate in range(REPLICATES):
        frame, _ = study.draw_scenario(owner, study.PRIMARY_N, replicate)
        result = study.fit(frame, scenario)
        kappa = _kappa(result)
        for token, (name, *_) in parameters.items():
            head = _evaluate(result, name)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(ov, "plugin_mechanism_term", _frozen_term)
                main = _evaluate(result, name)
            head_key = getattr(head[0].limit_refusal, "key", None)
            main_key = getattr(main[0].limit_refusal, "key", None)
            same_text = getattr(head[0].limit_refusal, "text", None) == getattr(
                main[0].limit_refusal, "text", None
            )
            worst = max(
                [
                    _deviation(
                        getattr(head[0], f),
                        getattr(main[0], f),
                        main[0].nu2 if f == "nu2_correction" and main[0].nu2 is not None else 0.0,
                    )
                    for f in ELEMENT_FIELDS
                ]
                + [
                    _deviation(getattr(head[1], f), getattr(main[1], f))
                    for f in BOUND_FIELDS
                    if head[1] is not None or main[1] is not None
                ]
            )
            rows.append(
                {
                    "scenario": scenario,
                    "replicate": replicate,
                    "parameter": token,
                    "kappa": kappa,
                    "head_key": head_key,
                    "main_key": main_key,
                    "same_text": same_text,
                    "worst": worst,
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args(argv)
    from tests.studies import omitted_variable_bound_plugin as study

    scenarios = list(study.TRAITS)
    with ProcessPoolExecutor(arguments.workers) as pool:
        frames = [pd.DataFrame(rows) for rows in pool.map(scenario_rows, scenarios)]
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(HERE / "rows.csv", index=False)
    failures = 0
    for scenario, group in table.groupby("scenario", sort=False):
        keys = (group["head_key"].fillna("") == group["main_key"].fillna("")).all()
        texts = bool(group["same_text"].all())
        kappa = float(group["kappa"].max())
        worst = float(group["worst"].max())
        refused = int(group["head_key"].notna().sum())
        ok = keys and texts and worst <= TOLERANCE and kappa <= KAPPA_DOMAIN
        failures += not ok
        print(
            f"{scenario:32s} rows {len(group):4d}  refused {refused:3d}  keys "
            f"{'equal' if keys else 'DIFFERENT'}  texts {'equal' if texts else 'DIFFERENT'}  "
            f"worst {worst:.1e}  largest kappa {kappa:.3g}  {'pass' if ok else 'FAIL'}"
        )
    print("verdict:", "pass" if failures == 0 else f"FAIL ({failures} scenarios)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
