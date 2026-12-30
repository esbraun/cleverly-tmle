"""The ``few_cluster_reference`` family of ``few-cluster-longitudinal-designs`` (X54 (l), S-l2).

The study reads its cells by the sequential looks of plan 5.8, so its verdicts come from the
record's moments and not from a summary of per-draw rows:
:mod:`~tests.studies.few_cluster_longitudinal_record` computes them, and
:data:`PROPERTY_RULES` declares their clause tree.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from tests.studies import few_cluster_longitudinal_designs as study
from tests.studies import few_cluster_longitudinal_record as record
from tests.studies.evidence.property_failures import FamilyRule

STUDY = study.STUDY
FAMILY: Final[str] = record.FAMILY
#: The property cells' failure bound (plan 5.0).
FAILURE_BOUND: Final[float] = record.FAILURE_BOUND
#: The sequential rule of plan 5.8, clauses 1 and 2 by the delta method.
PROPERTY_RULES: Final[tuple[FamilyRule, ...]] = (record.SEQUENTIAL_RULE,)
#: The two published rows of one estimate cell, which pair each control with its positive.
PROPERTY_GROUPS = record.Groups(study.S_L2)

__all__: Sequence[str] = (
    "FAILURE_BOUND",
    "FAMILY",
    "PROPERTY_GROUPS",
    "PROPERTY_RULES",
    "STUDY",
)
