"""Rebuild a cloud-built reference-input cache: python assemble.py SOURCE TARGET.

SOURCE holds the cache's files, the large ones split into NAME.partNN pieces, and SHA256SUMS
(sha256 and name of every whole file).  TARGET must be a new empty directory; it receives the
whole files, each checked against SHA256SUMS.  Exit 1 on any mismatch.
"""

import hashlib
import sys
from pathlib import Path

source, target = Path(sys.argv[1]), Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
if any(target.iterdir()):
    sys.exit(f"{target} is not empty")
sums = {}
for line in (source / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    sums[name.strip()] = digest
for name, digest in sums.items():
    whole = source / name
    parts = sorted(source.glob(name + ".part*"))
    data = whole.read_bytes() if whole.exists() else b"".join(p.read_bytes() for p in parts)
    if hashlib.sha256(data).hexdigest() != digest:
        sys.exit(f"sha256 mismatch: {name}")
    (target / name).write_bytes(data)
    print(f"ok {name} ({len(data)} bytes)")
print(f"rebuilt {len(sums)} files in {target}")
