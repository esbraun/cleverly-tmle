"""Regenerate the ``in-sample-design-width-clusters`` evidence (X342) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The study has no comparator.  The laws, designs, cells and sizes are fixed before the run, and
``tests/unit/test_in_sample_design_width_clusters_design.py`` recomputes them from the committed
pilot (``tests/studies/in_sample_design_width_clusters_pilot.csv``).

Red-cell reading (declared before any run).  No red is predicted.  The code form is
``canonical_in_sample_design_width_clusters.studied_clusters`` on
``in_sample_design_width_clusters_properties.design_verdicts``.

* A design passes when all of its gated cells pass: its five targets and its shrunken-SE control.
* Green: ``T12`` keeps its pair, 3 columns on 40 clusters, and cites this study.
* A red design moves the pair to the fewest clusters at which that design and every larger one
  passed: 50 when ``j40`` is red, 68 when ``j50`` is red, 80 when ``j68`` is red and 110 when
  ``j80`` is red.
* When ``j110`` is red the pair goes, and ``T12`` keeps the limit of .02 column per cluster alone.
* When ``narrow_past_limit/j68_wide`` is red the pair goes too, because the study cannot see a
  width that is too large.
* The ATE-only cell ``whole_80`` of ``in-sample-design-width`` is no fallback.
* ``label_supported`` is reported and turns no cell red.
* A red primary row (coverage floor, bias or SE ratio) is a defect suspect, and nothing is
  registered before its diagnosis.
* A cell that lost replicates within the failure bound is judged by the worst case of each clause.
  A cell past the bound is red.
* No replicate count, law, learner, margin or seed moves after a verdict is seen.  No re-run buys
  a pass.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import (
    canonical_in_sample_design_width_clusters,
    in_sample_design_width_clusters_properties,
)

if __name__ == "__main__":
    run(
        canonical_in_sample_design_width_clusters,
        in_sample_design_width_clusters_properties,
        here=Path(__file__).resolve().parent,
    )
