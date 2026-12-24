"""The one table of labelled statuses agrees with the type, the docs and the roadmap.

:data:`cleverly._inference_status.STATUS_RECORDS` holds every text the package prints
for a labelled status, and every consumer reads it there. A record shows or withholds its
interval. A new status is therefore one Literal member and one record. These tests pin the
four places that must move with it: the Literal, the status table in
``docs/technical-reference/inference.md``, the roadmap item each reason names, and the
two-tier precedence a fit with several statuses resolves by.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import get_args

import pytest

from cleverly import _inference_status
from cleverly._inference_status import (
    STATUS_RECORDS,
    InferenceStatus,
    StatusRecord,
    precedent_status,
    status_record,
)
from cleverly._summary.vocabulary import SPREAD_LABELS
from cleverly.inference import influence
from cleverly.inference.influence import spread_name
from cleverly.inference.policy import VarianceSource

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_PAGE = ROOT / "docs" / "technical-reference" / "inference.md"
ROADMAP = ROOT / "docs" / "roadmap.md"

#: The precedence order, written out. A fit that meets more than one status takes the first one
#: here. The order is the row order of the status table in ``inference.md``: the two collaborative
#: statuses, the estimated weight of a guarded DR-TMLE fit, and then the cluster status.
PRECEDENCE = (
    "working_mechanism_plugin",
    "generated_design_plugin",
    "estimated_mechanism_plugin",
    "reduced_regression_plugin",
    "estimated_weight_plugin",
    "trimmed_ratio_plugin",
    "truncated_cumulative_plugin",
    "adaptive_baseline_plugin",
    "no_cluster_variance_plugin",
    "few_deciding_clusters_plugin",
    "few_cluster_plugin",
    "unmeasured_estimand_plugin",
    "few_cluster_estimand_plugin",
    "low_dose_support_plugin",
    "sparse_arm_plugin",
    "constant_node_plugin",
    "stack_failure_plugin",
    "jackknife_refit_plugin",
    "drtmle_targeting_unsafe",
    "targeting_unsafe",
    "replicate_refit_plugin",
    "replicate_refit_floor_plugin",
    "concentrated_psu_plugin",
    "constant_arm_cell_plugin",
    "out_of_range_plugin",
    "riesz_fixed_dictionary_plugin",
    "riesz_score_unsolved",
    "working_model_projection",
)

#: The statuses whose interval is shown under the experimental label. Eric's answer of
#: 2026-10-15 keeps the other labelled statuses point-only. The adaptive TMLE of a trial
#: with external data (X90) shows its working-model projection interval. An estimate of a
#: measured few-cluster family other than its measured contrast shows its interval as the
#: few-cluster status does (X54 post-run ruling 2, R1), and so does an estimate no study
#: measured below 40 clusters (X54 (l)). A replicate estimate on concentrated PSU mass keeps
#: its replicate interval (X151-F1, plan section 6). An inverse-propensity arm below the
#: support floor shows its leverage-corrected interval (X151-F5).
SHOWN = (
    "estimated_weight_plugin",
    "few_cluster_plugin",
    "unmeasured_estimand_plugin",
    "few_cluster_estimand_plugin",
    "low_dose_support_plugin",
    "sparse_arm_plugin",
    "concentrated_psu_plugin",
    "working_model_projection",
)
WITHHELD = tuple(status for status in PRECEDENCE if status not in SHOWN)
#: Statuses whose interval no roadmap item plans to reopen: the owner removed the
#: non-TMLE baseline items on 2026-11-14, so the record's alternative is the route.
#: A rejected targeting update is a sample failure, with no roadmap item to reopen it.
NO_REOPEN_ROUTE = frozenset(
    {"adaptive_baseline_plugin", "drtmle_targeting_unsafe", "targeting_unsafe"}
)


def _status_table() -> list[list[str]]:
    """The rows of the status table under ``## Inference status``, cells stripped."""
    text = INFERENCE_PAGE.read_text(encoding="utf-8")
    section = text.split("## Inference status", 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith('| `"')]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def _documented_statuses() -> list[str]:
    return [re.fullmatch(r'`"([a-z_]+)"`', row[0]).group(1) for row in _status_table()]  # type: ignore[union-attr]


class TestTheTableMatchesTheType:
    def test_every_non_inferential_member_has_one_record(self) -> None:
        assert set(STATUS_RECORDS) == set(get_args(InferenceStatus)) - {"influence_curve"}

    def test_influence_curve_has_no_record(self) -> None:
        with pytest.raises(KeyError):
            status_record("influence_curve")

    def test_the_documented_names_are_the_leaf_objects(self) -> None:
        """``cleverly.inference.influence`` re-exports the type and the predicate."""
        assert influence.InferenceStatus is InferenceStatus
        assert influence.supplies_inference is _inference_status.supplies_inference

    def test_the_table_is_read_only(self) -> None:
        assert isinstance(STATUS_RECORDS, MappingProxyType)
        with pytest.raises(TypeError):
            STATUS_RECORDS["new_status"] = STATUS_RECORDS[PRECEDENCE[0]]  # type: ignore[index]


class TestEachRecordIsComplete:
    @pytest.mark.parametrize("status", list(STATUS_RECORDS))
    def test_every_text_is_present(self, status: str) -> None:
        record = STATUS_RECORDS[status]
        assert isinstance(record, StatusRecord)
        for text in (
            record.reason,
            record.assessment_note,
            record.bootstrap_note,
            record.diagnostic_noun,
        ):
            assert text.strip() == text and text
        if status in NO_REOPEN_ROUTE:
            assert record.reopened_by is None
        else:
            assert record.reopened_by is not None
            assert record.reopened_by.strip() == record.reopened_by and record.reopened_by

    @pytest.mark.parametrize("status", list(STATUS_RECORDS))
    def test_the_reason_is_whole_sentences(self, status: str) -> None:
        """Every refusal prints the reason after a full stop, so it opens a sentence."""
        reason = STATUS_RECORDS[status].reason
        assert reason[0].isupper() and reason.endswith(".")

    @pytest.mark.parametrize("status", WITHHELD)
    def test_the_reason_withholds_all_three_accessors(self, status: str) -> None:
        reason = STATUS_RECORDS[status].reason
        assert "no confidence interval, no p-value and no standard error" in reason
        if status in _inference_status.UNREPORTED_INTERVAL_STATUSES:
            # The plug-in interval is withheld too, so only the standard error remains.
            assert "under plugin_std_error." in reason
            assert "plugin_interval" not in reason
        else:
            assert "plugin_std_error and plugin_interval" in reason

    @pytest.mark.parametrize("status", SHOWN)
    def test_a_shown_reason_states_the_shortfall_and_withholds_nothing(self, status: str) -> None:
        record = STATUS_RECORDS[status]
        assert record.interval == "shown"
        assert record.shown_reason
        assert record.shown_reason[0].isupper() and record.shown_reason.endswith(".")
        assert "no confidence interval" not in record.shown_reason
        assert f"{record.reopened_by} in docs/roadmap.md" in record.shown_reason
        assert "no confidence interval" not in record.reason

    @pytest.mark.parametrize("status", WITHHELD)
    def test_a_withheld_record_states_no_shown_reason(self, status: str) -> None:
        record = STATUS_RECORDS[status]
        assert record.interval == "withheld" and record.shown_reason is None

    def test_a_record_that_disagrees_with_its_interval_is_refused(self) -> None:
        template = STATUS_RECORDS[WITHHELD[0]]
        with pytest.raises(ValueError, match="shown_reason"):
            replace(template, interval="shown")
        with pytest.raises(ValueError, match="shown_reason"):
            replace(template, shown_reason="Some words.")

    @pytest.mark.parametrize("status", list(STATUS_RECORDS))
    def test_the_reason_names_its_roadmap_item_and_the_anchor_exists(self, status: str) -> None:
        record = STATUS_RECORDS[status]
        if record.reopened_by is None:
            assert status in NO_REOPEN_ROUTE
            assert "docs/roadmap.md" not in record.reason
            assert "roadmap" not in record.assessment_note
            return
        assert f"{record.reopened_by} in docs/roadmap.md" in record.reason
        assert f"{record.reopened_by} in the roadmap" in record.assessment_note
        heading = re.compile(rf"^#{{2,4}} {re.escape(record.reopened_by)}\. ", re.MULTILINE)
        assert heading.search(ROADMAP.read_text(encoding="utf-8")), record.reopened_by

    def test_the_diagnostic_nouns_are_distinct(self) -> None:
        nouns = [record.diagnostic_noun for record in STATUS_RECORDS.values()]
        assert len(set(nouns)) == len(nouns)


class TestTheDocumentedTable:
    """``docs/technical-reference/inference.md#inference-status`` has one row per status."""

    def test_the_page_lists_every_member_once(self) -> None:
        documented = _documented_statuses()
        assert sorted(documented) == sorted(get_args(InferenceStatus))

    def test_the_page_lists_the_statuses_in_precedence_order(self) -> None:
        documented = _documented_statuses()
        assert documented[0] == "influence_curve"
        assert tuple(documented[1:]) == tuple(STATUS_RECORDS)

    def test_each_row_shows_the_label_and_the_reopen_item_of_its_record(self) -> None:
        rows = dict(zip(_documented_statuses(), _status_table(), strict=True))
        for status, record in STATUS_RECORDS.items():
            cells = " | ".join(rows[status])
            # A shown status keeps the ordinary column. A withheld one prints the plug-in SE.
            label = SPREAD_LABELS[spread_name("std_err", status)]
            assert f"`{label}`" in cells
            if record.reopened_by is None:
                assert "roadmap.md" not in cells
            else:
                assert f"[{record.reopened_by}](" in cells


class TestThePrecedence:
    def test_the_order_is_pinned(self) -> None:
        assert tuple(STATUS_RECORDS) == PRECEDENCE

    def test_the_shown_statuses_are_the_ones_the_owner_chose(self) -> None:
        shown = tuple(s for s, r in STATUS_RECORDS.items() if r.interval == "shown")
        assert shown == SHOWN

    def test_two_statuses_of_one_tier_resolve_to_the_earlier_in_the_table(self) -> None:
        for tier in (WITHHELD, SHOWN):
            for first, second in combinations(tier, 2):
                assert precedent_status([second, first]) == first
                assert precedent_status([first, "influence_curve", second]) == first

    def test_a_withheld_status_wins_over_a_shown_one_wherever_it_sits(self) -> None:
        """The two tiers, with a nonzero witness for each order of the table.

        ``no_cluster_variance_plugin`` sits before ``few_cluster_plugin``, and
        ``constant_node_plugin`` sits after it. Both beat the shown status, so a single
        tier in table order would fail the second pair.
        """
        for withheld in WITHHELD:
            for shown in SHOWN:
                assert precedent_status([shown, withheld]) == withheld
                assert precedent_status([withheld, shown]) == withheld

    def test_a_single_tier_in_table_order_fails_the_witness(self) -> None:
        """Deliberate mutation: the pre-tier rule returns the shown status for a late withheld one."""

        def one_tier(statuses: list[str]) -> str:
            applied = {s for s in statuses if s != "influence_curve"}
            return next((s for s in STATUS_RECORDS if s in applied), "influence_curve")

        assert one_tier(["few_cluster_plugin", "constant_node_plugin"]) == "few_cluster_plugin"
        assert precedent_status(["few_cluster_plugin", "constant_node_plugin"]) == (
            "constant_node_plugin"
        )

    def test_supplies_inference_reads_the_interval_of_the_record(self) -> None:
        assert _inference_status.supplies_inference("influence_curve")
        for status in SHOWN:
            assert _inference_status.supplies_inference(status)
        for status in WITHHELD:
            assert not _inference_status.supplies_inference(status)
        assert not _inference_status.is_labelled("influence_curve")
        assert all(_inference_status.is_labelled(s) for s in PRECEDENCE)

    def test_no_non_inferential_status_resolves_to_influence_curve(self) -> None:
        assert precedent_status([]) == "influence_curve"
        assert precedent_status(["influence_curve", "influence_curve"]) == "influence_curve"
        for status in STATUS_RECORDS:
            assert precedent_status([status]) == status

    def test_an_unknown_status_is_refused(self) -> None:
        with pytest.raises(KeyError):
            precedent_status(["influence_curve", "no_such_status"])

    def test_the_resolution_reads_the_table_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The nonzero witness: with one real status, the pair loop above has no pair.

        A two-entry table in the reverse of alphabetical order shows the resolution
        follows insertion order rather than the order of the arguments or of the names.
        """
        record = STATUS_RECORDS[PRECEDENCE[0]]
        table: Mapping[str, StatusRecord] = MappingProxyType(
            {"second_by_name": record, "first_by_name": record}
        )
        monkeypatch.setattr(_inference_status, "STATUS_RECORDS", table)
        assert precedent_status(["first_by_name", "second_by_name"]) == "second_by_name"
        assert precedent_status(["first_by_name"]) == "first_by_name"


class TestTheFewClusterThreshold:
    """The two constants hold the threshold and the floor, and the text is formatted from them."""

    def test_the_threshold_is_the_sourced_count(self) -> None:
        # Nugent et al. (2024), Section 2.2: "fewer than 40 clusters randomized (N < 40)".
        assert _inference_status.FEW_CLUSTER_THRESHOLD == 40

    def test_the_t_reference_floor_leaves_one_degree_of_freedom(self) -> None:
        # J - 2 >= 1 needs J >= 3. Below it, no_cluster_variance_plugin withholds the interval.
        assert _inference_status.MINIMUM_T_REFERENCE_CLUSTERS == 3

    def test_the_floor_is_the_smallest_measured_count(self) -> None:
        # clustered-few-cluster-tmle measures 10, 20 and 30 clusters.
        from tests.studies.clustered_few_cluster_tmle import CLUSTER_COUNTS

        assert _inference_status.DEFAULT_POINT_INTERVAL_CLUSTERS == min(CLUSTER_COUNTS) == 10

    def test_the_longitudinal_floor_is_the_smallest_measured_ltmle_count(self) -> None:
        from tests.studies.clustered_few_cluster_tmle import fits_at

        measured = [
            count for count in (10, 20, 30) if "ltmle_in_sample" in fits_at(count, "equal10")
        ]
        assert _inference_status.DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS == min(measured) == 20

    def test_no_family_floor_is_below_the_t_floor_or_above_the_default(self) -> None:
        """A family floor lies in [4, default]: R1 keeps 3 clusters labelled at every family."""
        floors = _inference_status.CLUSTER_INTERVAL_FLOORS
        assert set(floors) == set(_inference_status.FLOOR_FAMILY_NAMES)
        for family, floor in floors.items():
            default = (
                _inference_status.DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS
                if family.startswith("ltmle")
                else _inference_status.DEFAULT_POINT_INTERVAL_CLUSTERS
            )
            assert _inference_status.MINIMUM_T_REFERENCE_CLUSTERS < floor <= default, family

    def test_the_reason_states_the_floor_and_the_threshold_it_applies(self) -> None:
        threshold = _inference_status.FEW_CLUSTER_THRESHOLD
        reason = STATUS_RECORDS["few_cluster_plugin"].reason
        t_floor = _inference_status.MINIMUM_T_REFERENCE_CLUSTERS
        assert (
            f"rounds, as floor(K + 0.5), to {t_floor} up to one below its interval floor" in reason
        )
        table = _inference_status.floor_table()
        assert f"The floors by fit are: {table}." in reason
        for family, floor in _inference_status.CLUSTER_INTERVAL_FLOORS.items():
            assert f"{_inference_status.FLOOR_FAMILY_NAMES[family]} {floor}" in table
        point = _inference_status.DEFAULT_POINT_INTERVAL_CLUSTERS
        longitudinal = _inference_status.DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS
        assert table.endswith(
            f"every other point-treatment fit, {point}, every other longitudinal fit, "
            f"{longitudinal}"
        )
        for family, contrast in _inference_status.MEASURED_CONTRASTS.items():
            floor = _inference_status.CLUSTER_INTERVAL_FLOORS[family]
            default = longitudinal if family.startswith("ltmle") else point
            if floor != default:
                assert f"{floor} for {contrast}" in table
        assert "the floor holds for that contrast alone" in reason
        assert "below it a measured count fails or no study measures it" in reason
        assert (
            f"fewer than {t_floor} effective clusters"
            in STATUS_RECORDS["no_cluster_variance_plugin"].reason
        )
        assert f"fewer than {threshold}" in _inference_status.T_REFERENCE_NOTE
        assert f"fewer than {threshold}" in _inference_status.NO_T_REFERENCE_BANDS

    def test_every_estimand_floor_is_a_measured_count_of_a_measured_family(self) -> None:
        """X54 (l) test 6: an estimate-kind floor belongs to a floor family, lies in [its
        contrast floor, 40], names a kind of its fit kind, and an ``LTMLE`` key names a measured
        design. A follow-share bound belongs to a key with an entry."""
        status = _inference_status
        families = status.CLUSTER_INTERVAL_FLOORS
        for (family, kind), floor in status.POINT_ESTIMAND_FLOORS.items():
            assert not family.startswith("ltmle") and family in families
            assert kind in status.POINT_ESTIMAND_KINDS
            assert families[family] <= floor <= status.FEW_CLUSTER_THRESHOLD
        for (family, design, kind), floor in status.LONGITUDINAL_ESTIMAND_FLOORS.items():
            assert family.startswith("ltmle") and family in families
            assert design in status.MEASURED_DESIGNS
            assert kind in status.LONGITUDINAL_ESTIMAND_KINDS
            assert families[family] <= floor <= status.FEW_CLUSTER_THRESHOLD
        entries = {*status.POINT_ESTIMAND_FLOORS, *status.LONGITUDINAL_ESTIMAND_FLOORS}
        assert set(status.MEASURED_FOLLOW_SHARES) <= entries
        assert set(status.MEASURED_SHIFT_BOUNDS) <= {
            key for key in status.POINT_ESTIMAND_FLOORS if key[1].startswith("shift")
        }

    def test_an_unmeasured_configuration_reads_the_default_floor(self) -> None:
        """A fit outside the floor families keeps the default floor of its kind and the
        measured-estimate status, so its fit status alone applies."""
        status = _inference_status
        for longitudinal, default in (
            (False, status.DEFAULT_POINT_INTERVAL_CLUSTERS),
            (True, status.DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS),
        ):
            assert status.estimand_interval_floor(None, None, longitudinal=longitudinal) == (
                default,
                status.FEW_CLUSTER_ESTIMAND_STATUS,
                None,
            )

    def test_the_floor_table_names_the_estimate_tables(self) -> None:
        """X54 (l): the table prints each family's contrast floor, then names the per-estimate
        tables and the floor of an estimate without an entry. The shipped reason holds it."""
        shipped = _inference_status.floor_table()
        names = _inference_status.FLOOR_FAMILY_NAMES
        for family, floor in _inference_status.CLUSTER_INTERVAL_FLOORS.items():
            assert f"{names[family]} {floor}" in shipped
        assert "POINT_ESTIMAND_FLOORS and LONGITUDINAL_ESTIMAND_FLOORS" in shipped
        assert f"without an entry, {_inference_status.FEW_CLUSTER_THRESHOLD}" in shipped
        assert f"The floors by fit are: {shipped}." in STATUS_RECORDS["few_cluster_plugin"].reason

    @pytest.mark.parametrize(
        ("literal", "constant"),
        [
            ("40", "FEW_CLUSTER_THRESHOLD: Final[int] = 40"),
            ("10", "DEFAULT_POINT_INTERVAL_CLUSTERS: Final[int] = 10"),
        ],
    )
    def test_no_count_is_written_by_hand_in_the_module(self, literal: str, constant: str) -> None:
        """Each literal appears once, on its constant, so the text cannot drift from it."""
        source = Path(_inference_status.__file__).read_text(encoding="utf-8")
        code = [line for line in source.splitlines() if not line.lstrip().startswith("#")]
        written = [line for line in code if re.search(rf"\b{literal}\b", line)]
        assert written == [constant]


class TestVarianceSourcesAreDocumented:
    def test_every_variance_source_is_named_where_the_page_routes_them(self) -> None:
        """``inference.md`` names each ``VarianceSource`` value where it routes the variance rules."""
        text = INFERENCE_PAGE.read_text(encoding="utf-8")
        section = text.split("## What is not on this page", 1)[1].split("\n## ", 1)[0]
        named = set(re.findall(r'`"([a-z_]+)"`', section))
        assert set(get_args(VarianceSource)) <= named
