"""The limits of an omitted-variable bound with learners that have no column count (X341).

The rows of ``ovb-limit-plain`` cap the bias of a cross-fitted bound through the columns of its
models, and a tree has none. These probes measured what the limits then do. They ran on commit
``467d1647``, before the rows asked for a count, so ``licensed`` in ``summary.csv`` is the share of
draws that the registry licensed at that time. They are a measurement, not a registered study, and
they license nothing.

``tree_probe.py``
    A bound with no feature on the laws of the study, with a learner and with the true nuisance
    functions in the same folds. The sampling noise cancels in the difference of the two.
``lr_probe.py``, ``rule_probe.py``
    A bound of a learned rule: on the study's own law against its own learners, and on a second law
    against the exact influence curve. The file holds the draws that report limits. On the second
    law those are 874 of 1,160. In 284 more the package withheld the limits, and in 2 it refused
    the bound.
``tilt_probe.py``
    A tilted interval with a flexible outcome, treatment and response model.
``rescale.py``
    Whether a multiple of the fitted representer, or a member of a small span, repairs ``nu**2``.
    It does not.
``summarize.py``
    Writes ``summary.csv``, one row per end, from the raw files, which are not kept.

In ``summary.csv``, ``shift`` is the bias of an end in standard errors, ``beyond`` is that shift
less the shift of its own estimate, ``coverage`` is one-sided at 95% (two-sided for a tilt), and
``refused`` counts the draws with no bound.
``tests/unit/test_x341_uncounted_learners_reading.py`` holds the reference page to the file.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent

#: The rows of the page's table: the law, learner and n of the file, and what the page calls them.
LINES: tuple[tuple[str, str, int, str, str], ...] = (
    ("C5", "glm", 2000, "continuous", "linear and logistic"),
    ("C5", "boost", 2000, "continuous", "boosting, both models"),
    ("C5", "boost_g", 2000, "continuous", "boosting, treatment model only"),
    ("C5", "forest_g", 2000, "continuous", "forest, treatment model only"),
    ("C5", "boost_q", 2000, "continuous", "boosting, outcome model only"),
    ("C5", "forest", 2000, "continuous", "forest, both models"),
    ("C5", "library", 2000, "continuous", "default library"),
    ("C5", "boost", 8000, "continuous", "boosting, both models"),
    ("C5", "forest", 8000, "continuous", "forest, both models"),
    ("C5", "boost", 32000, "continuous", "boosting, both models"),
    ("B5", "boost", 2000, "binary", "boosting, both models"),
    ("AC10", "boost", 2000, "nonlinear", "boosting, both models"),
    ("AC10", "forest", 2000, "nonlinear", "forest, both models"),
)


def summary() -> pd.DataFrame:
    """The committed summary, one row per end of a probe."""
    return pd.read_csv(HERE / "summary.csv")


def table() -> list[str]:
    """The rows of the page's table, at the stronger confounder of the study."""
    rows = summary()
    plain = rows[rows["group"] == "plain"].set_index(
        ["law", "learner", "n", "target", "strength", "end"]
    )
    out = []
    for law, learner, n, outcome, name in LINES:
        cells = [outcome, name, f"{n:,}"]
        cells.append(f"{plain.loc[(law, learner, n, 'ate', 'measured', 'lower'), 'draws']:,}")
        # Adding 0.0 to a rounded shift drops the sign of a negative zero.
        shift = round(plain.loc[(law, learner, n, "atc", "none", "lower"), "shift"], 2) + 0.0
        cells.append(f"{shift:+.2f}")
        for target in ("atc", "ate"):
            for end in ("lower", "upper"):
                row = plain.loc[(law, learner, n, target, "measured", end)]
                cells.append(f"{row['beyond']:+.2f}, {row['coverage']:.3f}")
        out.append(f"| {' | '.join(cells)} |")
    return out
