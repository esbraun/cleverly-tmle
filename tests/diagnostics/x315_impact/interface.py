"""Contract for one registration's reviewed impact adapter.

The module exports build(registration: str) -> Adapter. Keep construction free of
fits, data generation and candidate-only imports. The same adapter is loaded
against the archived library and archived study code for first-key checks.

Use plain JSON values throughout (string dictionary keys, lists, built-in
numbers, booleans, None and strings). Nonfinite floats are encoded explicitly.
One route names a distinct evaluation path, including its fit protocol and
controls. Include original stream, seed and fit identifiers in the payload.
Do not mutate keys, use mutable RNG state or depend on a preceding evaluation.
Both sides may be resumed independently. A statistical failure is data with
the original failure stamp. An exception is a computational stop.

Optional hooks:
* preflight() -> dict runs before rounds on the candidate once. Record all
  count exclusions, exact key coverage and forced zeros here.
* configure(preflight: dict) -> None receives that record on both checkouts.
  Omit provably unchanged draws from rounds only if summarize restores their
  contributions, including their denominators. Empty rounds() then means no
  fits are needed. Never claim whole-stream exclusion from a prefix.
* baseline_view(result) returns the exact comparable fields when removing
  incidental timing. Retain support, counts, controls, CIs and failure fields.
* check(pair: Pair) -> None raises immediately on promotion or deterministic
  defect. Without this hook the adapter must enforce these in summarize.
* reserve_seconds is the fixed CPU allowance for summaries (default 600).

Keep all summary and historical reader logic in the adapter. Only full paired
rounds reach summarize. Interrupted or blocked work remains in the journal.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Key:
    route: str
    replicate: int
    payload: object


@dataclass(frozen=True)
class Pair:
    key: Key
    before: object
    head: object


class Adapter(Protocol):
    def anchors(self) -> dict:
        """Map registered endpoints and provenance, raising on decision mismatch."""
        ...

    def rounds(self) -> Iterable[tuple[Key, ...]]:
        """Declare all keys in original stream order before inspecting fits."""
        ...

    def evaluate(self, key: Key) -> object:
        """Read one complete draw, including all rows sharing it, on one side."""
        ...

    def summarize(self, pairs: tuple[Pair, ...]) -> dict:
        """Translate paired endpoints, including losses and uncertainty."""
        ...
