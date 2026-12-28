"""How far the allowance for regret moves the committed coverages of the optimal value (X331).

The interval of the value of the optimal rule gained an allowance for the regret of the learned
rules (:mod:`cleverly.inference.regret`). Four registered studies measured the interval without it.
This diagnostic refits the laws and estimators of their cells on seeds of its own and reads each
interval twice, as reported and without the allowance, on the same draws.

One row of ``reading.csv`` is one cell. ``allowance`` is the mean of the allowance over the
standard error. ``coverage_without`` and ``coverage`` are the two-sided 95% coverages of the fixed
truth without and with it. An allowance only lengthens an interval, so no covered draw is lost.
The in-sample fit reports no allowance, and its row reads 0.

``reading.csv`` was taken before the standard error gained the covariance between folds (X332). That
term moves neither an estimate nor an allowance, and it lengthens the standard error, so on the
present version an allowance is a little smaller in standard errors and moves a coverage less.

``ovb_limit`` cells of the value (S7 of ``learned-rule-ovb-limits`` and of
``ovb-limit-default-level``) use the fit of the ``non_exceptional`` cell, and their upper limits
move out by the allowance of that row.

    python -m tests.diagnostics.x331_regret_allowance.run --jobs 4 OUT.csv
"""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tests.studies import _learned_rule_ep_law as ep
from tests.studies import _learned_rule_law as base
from tests.studies import _learned_rule_optimal_compositions_law as compositions
from tests.studies import _learned_rule_optimal_law as optimal
from tests.studies import learned_rule_ep_declared as declared

HERE = Path(__file__).parent

#: The seed of draw ``i`` of cell ``c`` is ``SEED + 100_000 * c + i``, for the sample and folds.
SEED = 331_000_000

Reading = tuple[str, float, Any]


def _value(law: str, n: int, *, known_g: bool = True) -> Callable[[int], Iterator[Reading]]:
    def read(seed: int) -> Iterator[Reading]:
        frame = optimal.draw(law, n, seed)
        result = optimal.fit(frame, optimal.LEARNERS[law](), seed, known_g=known_g)
        label = law if known_g else f"{law}_estimated_g"
        yield label, optimal.law_limit(law)["truth"], result[optimal.ESTIMAND]

    return read


def _composition(setting: str) -> Callable[[int], Iterator[Reading]]:
    def read(seed: int) -> Iterator[Reading]:
        results = compositions.fit(compositions.draw(setting, 2_000, seed), setting, seed)
        for label, name in compositions.PARAMETERS[setting].items():
            if setting == "intermediate":
                estimate = results[float(label[-1])][compositions.ESTIMAND]
            else:
                estimate = results[name]
            yield label, compositions.truth(label), estimate

    return read


def _ep(name: str, n: int, estimator: Callable[[int], Any]) -> Callable[[int], Iterator[Reading]]:
    def read(seed: int) -> Iterator[Reading]:
        frame = optimal.draw("non_exceptional", n, seed)
        result = (
            estimator(seed)
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=list(base.COVARIATES),
                treatment_probabilities=optimal.known_probabilities(frame),
            )
            .single()
        )
        yield name, optimal.law_limit("non_exceptional")["truth"], result[ep.OPTIMAL_ESTIMAND]

    return read


#: ``(study, n, draws, reader)`` of each fit.
CELLS: tuple[tuple[str, int, int, Callable[[int], Iterator[Reading]]], ...] = (
    ("learned_rule_optimal_value", 2_000, 1_000, _value("non_exceptional", 2_000)),
    ("learned_rule_optimal_value", 2_500, 1_000, _value("wrong_limit", 2_500)),
    ("learned_rule_optimal_value", 2_000, 1_000, _value("partially_exceptional", 2_000)),
    ("learned_rule_optimal_value", 2_000, 1_000, _value("non_exceptional", 2_000, known_g=False)),
    *(
        ("learned_rule_optimal_compositions", 2_000, 1_000, _composition(setting))
        for setting in compositions.SETTINGS
    ),
    ("learned_rule_ep", 2_000, 100, _ep("optimal_known_g", 2_000, ep.optimal_estimator)),
    *(
        (
            "learned_rule_ep_declared",
            2_000,
            100,
            _ep(
                f"optimal__{curve}",
                2_000,
                lambda seed, c=curve: declared.optimal_estimator(c, seed),
            ),
        )
        for curve in declared.CURVES
    ),
)


def _draw(cell: int, replicate: int) -> list[dict[str, Any]]:
    study, n, _, read = CELLS[cell]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, truth, estimate in read(SEED + 100_000 * cell + replicate):
            without = replace(estimate, regret=None)
            allowance = 0.0 if estimate.regret is None else estimate.regret.total
            rows.append(
                {
                    "study": study,
                    "cell": label,
                    "n": n,
                    "allowance": allowance / estimate.std_error,
                    "coverage_without": without.ci[0] <= truth <= without.ci[1],
                    "coverage": estimate.ci[0] <= truth <= estimate.ci[1],
                }
            )
    return rows


def main() -> None:
    """Refit every cell and write one row each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    options = parser.parse_args()
    found = Parallel(n_jobs=options.jobs, verbose=1)(
        delayed(_draw)(cell, replicate)
        for cell, (_, _, draws, _) in enumerate(CELLS)
        for replicate in range(draws)
    )
    rows = pd.DataFrame([row for part in found for row in part])
    rows = rows.astype({"coverage_without": float, "coverage": float})
    groups = rows.groupby(["study", "cell", "n"], sort=False)
    table = groups.mean().round(4)
    table.insert(0, "draws", groups.size())
    assert np.all(table["coverage"] >= table["coverage_without"])
    table.reset_index().to_csv(options.out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
