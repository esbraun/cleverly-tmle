"""Write the resume key the driver would write into a rebuilt input cache (X135, item 68).

Run from the cleverly-tmle checkout with the run's exact arguments and mutation variable:
    CLEVERLY_X77_MUTATION=<m> python <ckpt>/x135-mtp-inputs/write_key.py --reference-only ... --cache <dir>
A rebuilt cache holds the cloud's inputs but no resume key, and the driver refuses a cache that
holds inputs under no key.  This computes the key with the driver's own functions
(tests/canonical/regenerate.py: _arguments, compared_record, run_key, canonical), exactly as
main() does before it claims the scratch, and writes it as _claim_scratch writes it.  The key
names this machine's git state and versions; the inputs it vouches for are the cloud's, which
reproduce the committed fits (the reason they were built there).
"""

import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.argv = ["regenerate.py", *sys.argv[1:]]

from tests.canonical import regenerate as driver  # noqa: E402
from tests.studies import canonical_mtp_pricing_censored as study  # noqa: E402

here = (Path.cwd() / "tests" / "canonical" / "mtp_pricing_censored").resolve()
arguments = driver._arguments(study, here, None)
base = driver.compared_record(study, arguments, here)
declared = dataclasses.replace(
    base,
    replicates=arguments.replicates,
    n=arguments.n,
    scenario_n=driver._declared_sizes(base, arguments.n),
)
key = driver.run_key(declared, driver.reference_environment(study))
text = json.dumps(driver.canonical(key), sort_keys=True, indent=1) + "\n"
target = Path(arguments.cache) / "_key.json"
target.write_text(text, encoding="utf-8", newline="\n")
print(f"wrote {target}")
