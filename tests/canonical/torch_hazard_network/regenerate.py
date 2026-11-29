"""Regenerate the ``torch-hazard-network`` evidence (X94 part (b), S-b) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard, the run log, the checkpoints and the copy into this directory. A crashed
run resumes from its checkpoints: run it again with a new empty ``--output``, and ``run.log``
records what it reused. The study has no comparator, so the run starts no container. It needs the
``torch`` extra. The law, the arms, the counts and the reading declared before the run are those
of :mod:`tests.studies.torch_hazard_network` and :mod:`tests.studies.torch_hazard_network_properties`;
read ``oracle_precondition``, then ``red_cell_readings`` and ``primary_reading`` there.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import torch_hazard_network, torch_hazard_network_properties

if __name__ == "__main__":
    run(
        torch_hazard_network,
        torch_hazard_network_properties,
        here=Path(__file__).resolve().parent,
    )
