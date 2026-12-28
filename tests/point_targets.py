"""Point calibration placements from study declarations and committed verdicts."""

import csv
from collections import Counter, defaultdict
from functools import cache
from unittest import mock

from cleverly._support import _ARM_FAMILIES, _AXIS_FAMILIES, classify_key, registered_rows
from tests.studies.evidence import properties
from tests.studies.evidence.registry import registered
from tests.studies.support_cases import CASES, capture

PREFIX = "interval_calibration/"
STOP = "T52.scaled_var.one_step.binary"

# The _estimator functions use cross-fitting, unlike the in-sample C01 and C04 rows.
UNLICENSED = {
    (
        "canonical-ctmle-selector",
        "correctly_specified",
    ): "Bounded stacked selector, C01 is in sample.",
    (
        "canonical-multi-arm-ctmle-oat",
        "correctly_specified",
    ): "Stacked three-arm OAT, C04 is in sample.",
    # The study's calibration cells draw a bounded outcome (cvtmle_properties).
    ("fold-targeted-cvtmle", "correctly_specified"): "Bounded outcome, T04 is binary.",
    # policy_point_mtp_properties, law point_classifier
    ("policy-point-mtp", "classifier_route__correctly_specified"): "T22 requires a known density.",
    # known_score_att_properties.LABEL_SETTINGS
    **{
        (
            "known-score-att",
            f"{t}_arm_mean_in_sample__correctly_specified",
        ): "Arm-mean comparator, T55 requires the known-score form."
        for t in ("att", "atc")
    },
}


def _point(slug, cell):
    if slug in ("vector-mtp", "categorical-incremental"):
        return cell.startswith("point_")
    if slug == "known-mechanism-sample-weights":
        return cell.startswith("sw_")
    return not slug.startswith("full-refit") or "point_tmle" in cell


# Part 2 (X348): these studies' passing cells declare no estimand. A new study declares one.
UNDECLARED = {
    "canonical-drtmle",
    "canonical-tmle",
    "case-control-known-prevalence",
    "cde-tmle",
    "composite-missing-drtmle",
    "conditional-projection",
    "ctmle-oat-per-arm-parametric",
    "ctmle-oat-per-arm-parametric-crossfit",
    "ctmle-oat-per-arm-parametric-extensions",
    "deterministic-regimes",
    "fold-evaluated-strata",
    "full-refit-bootstrap-and-derived-contrasts",
    "incremental-interventions",
    "known-treatment-mechanism",
    "learned-rule-compositions",
    "learned-rule-contrast",
    "learned-rule-contrast-comparators",
    "learned-rule-cvtmle",
    "learned-rule-ep",
    "learned-rule-ep-declared",
    "learned-rule-in-sample",
    "learned-rule-intermediate",
    "learned-rule-learners",
    "learned-rule-optimal-compositions",
    "learned-rule-optimal-value",
    "learned-rule-split-mean",
    "learned-rule-stacked",
    "learned-rule-strata",
    "learned-weighted-tmle",
    "mar-drtmle",
    "mar-natural-course-tmle",
    "mar-tmle",
    "point-msm",
    "point-shift-learned-density",
    "projection-compositions",
    "projection-evidence",
    "projection-methods",
    "riesz-direct",
    "riesz-point",
    "shift-policies",
    "stacked-mar-arm-indexed-cvtmle",
    "stacked-mar-natural-course-cvtmle",
    "stochastic-regimes",
    "two-phase-tmle",
    "weighted-tmle",
}


@cache
def inventory():
    """Return exact (study, cell) keys on both sides of the declaration boundary."""
    studies = {s for r in registered_rows() if r.key.kind == "point" for s in r.evidence}
    declared, outside = {}, set()
    for record in registered():
        slug = record.slug
        path = record.artifacts / "properties.csv"
        if slug not in studies or not path.exists():
            continue
        with path.open(encoding="utf8") as stream:
            passes = [
                r["cell"]
                for r in csv.DictReader(stream)
                if r["property"] == "interval_calibration"
                and r["role"] == "positive"
                and r["passed"] == "True"
                and _point(slug, r["cell"])
            ]
        if not passes:
            continue
        cells = getattr(record.properties(), "declared_cells", tuple)()
        targets = {c.cell: c.estimand for c in cells if c.property == "interval_calibration"}
        for cell in passes:
            key = slug, cell
            assert key not in declared and key not in outside
            if targets.get(cell):
                declared[key] = targets[cell]
            else:
                outside.add(key)
    assert {slug for slug, _ in outside} == UNDECLARED, "a passing cell declares no estimand"
    return declared, outside


# Property fits sharing a primary scenario. Routes follow the studies' estimator
# settings (bounded CV laws use the continuous rows).
PRIMARY = {
    "canonical-ctmle-oat": "C03.stacked",
    "canonical-cvtmle": "T02.continuous",
    "canonical-multi-arm-tmle": "T08",
    "canonical-stratified-drtmle": "D03",
    "canonical-stratified-msm-identity": "T17",
    "fold-evaluated-cvtmle": "T03.continuous",
    "mar-attributable-tmle": "T25",
    "multi-arm-mar-drtmle": "D09",
    "policy-point-mtp": "T22",
    "repeated-crossfit-tmle": "T05.continuous",
}


def route(slug, cell, target, mapped):
    """Expected row and whether it cites this calibration directly."""
    label = cell.split("__")[0]
    if (slug, cell) in mapped:
        row, expected = mapped[slug, cell]
        assert target == expected, (slug, cell, target, expected)
        return row, label in {"guarded", "stacked", "stacked_binary", "stacked_bounded"}
    if slug.startswith("option-") or slug == "known-mechanism-sample-weights":
        assert target == "ate", (slug, cell, target)
    if slug == "mar-attributable-tmle":
        assert target == label, (cell, target)
    if slug in PRIMARY:
        return PRIMARY[slug], False
    if slug == "canonical-stratified-tmle":
        v, stat = label.removesuffix("_crossfit").split("_")
        name = {"ey0": "ey[0]", "ey1": "ey[1]"}.get(stat, stat)
        assert target == f"{name}[V={v[1:]}]", (cell, target)
        return ("T14" if label.endswith("_crossfit") else "T13"), False
    if slug == "canonical-stratified-incremental-msm":
        if label.startswith("v"):
            return "T15", False
        return "T16." + {
            "natural": "natural_course",
            "logit": "logit_binary",
            "dose": "_".join(label.split("_")[:2]),
        }[label.split("_")[0]], True
    if slug.startswith("adaptive-iptw"):
        setting = cell.split("__")[1]
        arm = setting.removeprefix("one_step_").removesuffix("_repeated")
        row = "AI." + arm
        if arm in ("known_arms", "known_regimes"):
            row += ".one_step" if setting.startswith("one_step") else ".targeted"
        if setting.endswith("_repeated"):
            row += ".repeated"
        return row, cell != "ate__known_stratified__correctly_specified"
    if slug == "known-score-att":
        from tests.studies.known_score_att_properties import LABEL_SETTINGS

        expected, setting = LABEL_SETTINGS[label]
        assert target == expected
        (row,) = {c.row for c in CASES if c.slug == slug and c.cell == setting}
        return row, True
    if slug == "categorical-incremental":
        tilt = "T_b" if label.endswith("_b") else "T_a"
        stratum = "[V=1.0]" if label.endswith("_v1") else ""
        assert target == f"ate_ipsi[{tilt} vs natural course]{stratum}", (cell, target)
        return "T35." + {"contrast": "cross_fitted", "known": "known", "stratified": "strata"}[
            label.split("_")[1]
        ], True
    if slug == "ctmle-derivative":
        return "C10." + label.replace("cross_fitted", "stacked"), True
    if slug == "option-outcome-by-arm":
        return "T53." + label.replace("sample_", "sample."), True
    if slug == "option-treatment-adjustment":
        return "T54." + label, True
    if slug == "known-mechanism-sample-weights":
        return "T56", True
    if slug == "vector-mtp":
        return "T33." + label.split("_")[-1], True
    if slug == "point-mtp-tuning":
        # One support case per fit, shared by the two levels or all stratum caps.
        if "_strat" in label:
            return "T-point-mtp-tuning.strata", True
        if "_level" in label:
            return "T-point-mtp-tuning.intermediate", True
    # Stopping and tuning cases name their calibration configuration.
    (row,) = {c.row for c in CASES if c.slug == slug and c.cell == PREFIX + cell}
    return row, True


def _family(target):
    base = target.split("[")[0]
    if base.endswith("_regime"):
        return "P6" if "[s" in target else "P5"
    base = base.removeprefix("log_")
    return _ARM_FAMILIES[base] if base in _ARM_FAMILIES else _AXIS_FAMILIES[base.split("_")[-1]]


def _cites(row, slug, cell):
    for citation in row.cells:
        name = citation.removeprefix(slug + ":")
        if any(n == name or n.startswith((name + "_", name + "/")) for n in (cell, PREFIX + cell)):
            return True
    return False


@cache
def supported():
    from tests.studies import _option_stopping_laws as stopping
    from tests.studies import canonical_stratified_tmle as stratified
    from tests.studies import categorical_incremental_properties as incremental

    # At n=2000 the effective sample guard withholds two V=2 labels on this draw.
    frame = stratified.law.sample(4000, 712)
    sample = incremental._draw_fit_set(("interval_calibration", "law_p", "calibration", 0, 4000, 1))
    fits = {
        STOP: stopping.fit_point(
            "binary",
            stopping.draw_l1("binary", 2000, 712)[0],
            stopping="scaled_var",
            targeting="one_step",
        ),
        "T13": stratified.fit_cleverly(
            frame, estimands=("ey", "ate", "att", "atc", "par", "paf", "ey_obs")
        ),
        "T14": stratified.fit_cleverly(frame, cross_fit=True),
        "T35.strata": incremental.common.fit_point(sample, cross_fit=True, strata=True),
    }

    return {
        row: {
            name
            for name, est in fit.estimates.items()
            if est.support.label == "supported" and est.support.row == row
        }
        for row, fit in fits.items()
    }


# X364 owns these supported labels, which the registered cells do not measure.
STRATA = ("", "[V=0]", "[V=1]", "[V=2]")
IPSI = (
    "ey_ipsi[natural course]",
    "ey_ipsi[T_a]",
    "ey_ipsi[T_b]",
    "ate_ipsi[T_a vs natural course]",
    "ate_ipsi[T_b vs natural course]",
)
EXCEPTIONS = {
    STOP: ("X364", {"ey0"}),
    "T13": (
        "X364",
        {"ate", "att", "atc", "par", "ey[0]", "ey[1]"}
        | {t + v for t in ("ey_obs", "paf") for v in STRATA},
    ),
    "T14": ("X364", {"ate"} | {f"ey[{a}]{v}" for a in (0, 1) for v in STRATA}),
    "T35.strata": (
        "X364",
        {t + v for t in IPSI for v in ("", "[V=0.0]", "[V=1.0]")}
        - {"ate_ipsi[T_a vs natural course][V=1.0]"},
    ),
}


class _Loop(Exception):
    """Carries a study's property loop out of its generator, before any fit."""


@cache
def reached():
    """The row that the study's own code reaches for each declared cell.

    Each key of the property loop runs until its first fit reads the classifier. Returns, by
    cell, that row and every declared cell the key writes. A key can fit several settings, and
    only its first one is read.
    """
    declared, _ = inventory()

    def stop(keys, fit_one, *, cells_of, draw=None, **_):
        raise _Loop(keys, fit_one, cells_of, draw)

    found = {}
    for record in registered():
        slug = record.slug
        todo = {cell for study, cell in declared if study == slug}
        if not todo:
            continue
        module = record.properties()
        with (
            mock.patch.object(properties, "fit_properties", stop),
            mock.patch.object(module, "fit_properties", stop, create=True),
        ):
            try:
                module.generate_property_rows(n_jobs=1)
            except _Loop as loop:
                keys, fit_one, cells_of, draw = loop.args
            else:
                raise AssertionError(f"{slug} ran no property loop")
        for key in keys:
            cells = {c.removeprefix(PREFIX) for c in cells_of(key) if c.startswith(PREFIX)} & todo
            if not cells:
                continue
            seen = capture(
                lambda key=key, draw=draw, fit=fit_one: fit(key, *([draw(key)] if draw else []))
            )
            row = classify_key(seen.key, seen.learners).row
            for cell in cells:
                found[slug, cell] = (row and row.id, frozenset((slug, c) for c in cells))
            todo -= cells
            if not todo:
                break
        assert not todo, (slug, todo)
    return found


def placements(scored):
    declared, _ = inventory()
    mapped = {
        (s, c.removeprefix(PREFIX)): (row, t)
        for row, entries in scored.items()
        for s, c, t in entries
        if c.startswith(PREFIX)
    }
    return [
        (key, *route(*key, declared[key], mapped))
        for key in sorted(declared.keys() - UNLICENSED.keys())
    ]


def verify(rows, placed, exceptions=EXCEPTIONS):
    declared, _ = inventory()
    counts = Counter(key for key, _, _ in placed) + Counter(UNLICENSED.keys())
    assert not counts.keys() - declared.keys(), "stale listing"
    for key in sorted(declared):
        assert counts[key], f"dropped pass {key}"
        assert counts[key] == 1, f"duplicate pass {key}"
    by_study = defaultdict(list)
    for row in rows.values():
        for slug in row.evidence:
            by_study[slug].append(row)
    for slug, cell in UNLICENSED:
        candidates = by_study[slug]
        assert candidates and UNLICENSED[slug, cell]
        if slug == "known-score-att":
            assert all(
                dict(r.key.options).get("conditional_form") == "known_score" for r in candidates
            )
        elif slug == "policy-point-mtp":
            assert all(dict(r.key.options).get("ratio") == "density" for r in candidates)
        elif slug == "fold-targeted-cvtmle":
            assert all(r.key.outcome == ("binomial",) for r in candidates)
        else:
            assert all("stacked" not in r.key.splitting for r in candidates)
    measured = defaultdict(set)
    licensed = {key: (row, direct) for key, row, direct in placed}
    for key in sorted(declared):
        slug, cell = key
        hits = [r.id for r in by_study[slug] if _cites(r, slug, cell)]
        row, direct = licensed.get(key, (None, False))
        # A row that cites its primary scenario may also cite its calibration cell.
        want = [[row]] if direct else [[], [row]]
        assert hits in want, f"wrong citation {key}: {hits} expected {row}"
    for key, row, _ in placed:
        assert key[0] in rows[row].evidence, (key, row)
        measured[row].add(declared[key])
    for key, (row, written) in reached().items():
        wanted = {licensed.get(k, (None,))[0] for k in written}
        assert row in wanted, f"wrong row {key}: its fit reaches {row}, expected {wanted}"
    # Pin broader keys separately. These passes give no evidence for the extra families.
    extra = {
        "T02.continuous": {"P2", "P3", "P4"},
        "T05.continuous": {"P2", "P3", "P4"},
        "T03.continuous": {"P3"},
        "T08": {"P2"},
        "D09": {"P2"},
        "C10.multi_arm": {"P2"},
        "T25": {"P1"},
    }
    for name, targets in measured.items():
        families = {_family(t) for t in targets}
        assert families <= rows[name].key.family, (name, targets)
        assert rows[name].key.family - families == extra.get(name, set()), (
            f"{name} unmeasured family"
        )
    # The binary primary of canonical_option_stopping_point also scores EY1.
    study = next(s for s in registered() if s.slug == "option-stopping-point")
    with (study.artifacts / "performance-tests.csv").open(encoding="utf8") as stream:
        measured[STOP].update(
            r["estimand"]
            for r in csv.DictReader(stream)
            if r["scenario"] == "binary"
            and r["implementation"].startswith("cleverly")
            and r["passed"] == "True"
        )
    actual = {}
    for row, labels in supported().items():
        assert measured[row] <= labels, (row, measured[row] - labels)
        if labels - measured[row]:
            actual[row] = ("X364", labels - measured[row])
    for row in actual.keys() | exceptions.keys():
        assert actual.get(row) == exceptions.get(row), f"stale or missing exception {row}"
