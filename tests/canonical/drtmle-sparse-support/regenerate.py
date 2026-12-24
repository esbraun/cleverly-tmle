"""X314 provisional sharded runner. Pilot interpretation and design review pending.

The shared --replicates smoke skips the property summary. Use the separate
--property-smoke --output DIR to exercise the property phase on the smoke stream.
"""

import argparse
import sys
from functools import partial
from pathlib import Path
from types import ModuleType

from tests.canonical import property_smoke
from tests.canonical.declared_run import outside
from tests.canonical.sharded_run import ShardedRun
from tests.studies import drtmle_sparse_support as study
from tests.studies import drtmle_sparse_support_properties as properties

RUN = ShardedRun(study, properties, Path(__file__).resolve().parent)

REVIEWED = False


def smoke_properties(output: Path) -> None:
    """Exercise generation, the paired readings artifact and the driver's summary."""
    output = outside(output, "property smoke")
    output.mkdir(parents=True, exist_ok=False)
    # property_smoke.run binds only the rows hook. With an extra artifact the
    # shared driver calls the combined hook instead, so bind both to two draws.
    proxy = ModuleType(properties.__name__)
    vars(proxy).update(vars(properties))
    proxy.generate_property_artifacts = partial(properties.generate_property_artifacts, budget=2)
    summary, failures = property_smoke.run(
        proxy,
        study.STUDY,
        generate=partial(properties.generate_property_rows, budget=2),
        output=output,
    )
    expected = study.PROPERTY_CELLS[study.FAMILY]
    if (
        failures
        or sorted(summary["cell"]) != sorted(expected)
        or not summary["passed"].eq(True).all()
    ):
        raise RuntimeError("incomplete or failed X314 property smoke")


if __name__ == "__main__":
    if not REVIEWED:
        raise SystemExit("X314 is awaiting pilot interpretation and design review")
    if "--property-smoke" in sys.argv[1:]:
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("--property-smoke", action="store_true", required=True)
        parser.add_argument("--output", type=Path, required=True)
        smoke_properties(parser.parse_args().output)
    else:
        RUN.main(sys.argv[1:])
