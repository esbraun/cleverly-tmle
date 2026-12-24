"""Advisory replays of the registered option, design-width and OVB studies."""

from collections import defaultdict
from dataclasses import replace
from importlib import import_module
from math import isfinite
from unittest.mock import patch

import pandas as pd

from cleverly.estimators import TMLE
from cleverly.sensitivity import omitted_variable as ov
from tests.studies.evidence import replication as rep
from tests.studies.evidence.seeds import stream_seed

from .interface import Key
from .ordinary import LIMIT, Ordinary, _check, _estimate, _fingerprint
from .primary import Primary
from .property_reader import D, K, PropertyReader

WIDTH = "in_sample_design_width"
ARM = "option_outcome_by_arm"
ADJUST = "option_treatment_adjustment"
STOP = "option_stopping_point"
BOUND = "omitted_variable_bound"
STUDIES = {
    WIDTH: 20267752,
    ARM: 20267531,
    ADJUST: 20267641,
    STOP: 20267621,
    BOUND: 20262201,
}
DESIGNS = ("confounded_4k", "confounded_8k", "skedastic_4k", "mechanism_4k")


class _PriorPrimary:
    """The width study's logistic_1k uses one tied block on every sample."""

    def rounds(self):
        return ()

    def anchors(self):
        return {"logistic_1k": "unchanged prior treatment learner"}

    def summarize(self, pairs):
        if pairs:
            raise ValueError("unexpected width primary")
        return self.anchors()


def _key(stream, index, seed, n, fits):
    return Key(
        f"property/{stream}",
        index,
        {"sample_seed": seed, "fit_seed": 0, "n": n, "fits": fits},
    )


def _streams(name, module):
    # Keep R as declared, including for indexed noise, and take the prefix
    # *after* the driver constructs its keys.
    groups = defaultdict(list)
    if name == WIDTH:
        for design, i, requested in module.payloads():
            if design in DESIGNS and i < LIMIT:
                groups[design].append(
                    _key(
                        design,
                        i,
                        module.sample_seed(design, i),
                        module.law.DESIGNS[design].rows,
                        [[design, i, requested]],
                    )
                )
    elif name == BOUND:
        for i in range(min(module.PROPERTY_REPLICATES, LIMIT)):
            seed = stream_seed(module.STUDY, "property_sample", K, "linear", i)
            groups["linear"].append(_key("linear", i, seed, module.PRIMARY_N, [[i]]))
    elif name == STOP:
        for (payload,) in module._payloads(None):
            stream, i, n, _ = payload
            if stream in ("binary", "continuous", "LN") and i < LIMIT:
                groups[stream].append(_key(stream, i, module._seed(stream, i), n, [list(payload)]))
    else:
        # The pooled diagnostic has its own failure record on the same draw.
        # both_wrong uses a single tied block and stays in the joint verdict
        # through PropertyReader's full registered family.
        selected = {(D, "treatment_correct")}
        if name == ARM:
            for label in ("in_sample_binary", "in_sample_continuous"):
                selected.update(((K, label + "__correctly_specified"), ("pooled_outcome", label)))
        else:
            selected.update(
                ((K, "in_sample__correctly_specified"), ("instrument_slow_outcome", "n16000"))
            )
        owners = {(s.property, s.cell): s.seed_key for s in module._specs()}
        draws = defaultdict(lambda: defaultdict(list))
        for (payload,) in module.payloads():
            cell, i = payload[:2], payload[2]
            if cell in selected and i < LIMIT:
                draws[owners[cell]][i].append(list(payload))
        for stream, keys in draws.items():
            for i, fits in keys.items():
                if len({tuple(p[2:6]) for p in fits}) != 1:
                    raise ValueError("split option draw")
                groups[stream].append(_key(stream, i, fits[0][5], fits[0][3], fits))
    return list(groups.values())


def _units(name, module, key):
    for payload in key.payload["fits"]:
        raw = tuple(payload)
        if name == STOP:
            item = (raw,)
            yield item, module.cell_of(item), module.cells_of, module._fit_key
        elif name in (ARM, ADJUST):
            item = (raw,)
            yield item, module.payload_cell(item), module._cells_of, module._fit_replication
        else:
            fit = rep.splat_drawn(module._replicate) if name == BOUND else module._fit_replication
            yield raw, module._cell_of(raw), module._cells_of, fit


def _controls(name, module, rows):
    labels = tuple(r["cell"].split("__")[0] for r in rows if r["property"] == K)
    if not labels or name in (WIDTH, BOUND):
        return rows
    # with_controls rejects missing labels. Supply just the labels of this
    # successful unit, retaining its full R and original replicate number.
    owner = module.study if name == STOP else module
    with patch.object(owner, "CALIBRATION_LABELS", labels):
        return module.with_controls(pd.DataFrame(rows)).to_dict("records")


def _evaluate(name, module, key, unit, drawn, sample):
    item, cell, cells, fit = unit
    derived = getattr(module, "DERIVED_CELLS", {})
    controls = frozenset(c for names in derived.values() for c in names)
    implementation = module.STUDY.implementation
    plan = rep._Plan(
        rep._PropertyFit(fit, None, cells, controls),
        lambda _: drawn,
        None,
        rep._PropertyRowCheck(None, None),
        "properties",
        implementation,
        None,
        rep._Scenarios(cells, derived),
    )
    seed = key.payload["sample_seed"] if name == STOP else None
    task = rep._Task(
        item,
        0,
        key.replicate,
        cell,
        seed,
        rep._ident(implementation, "properties", cell, key.replicate),
    )
    results = []
    original = TMLE.fit

    def capture(*args, **kwargs):
        fitted = original(*args, **kwargs)
        results.append(fitted.single())
        return fitted

    with patch.object(TMLE, "fit", capture):
        rows, failure = rep._fit(plan, task)
    fits = []
    for result in results:
        for estimand, estimate in result.estimates.items():
            record = dict(_estimate(estimate), estimand=str(estimand))
            if name == STOP:
                record["plain"] = _estimate(replace(estimate, rule_widened=False))
                record["score"] = float(estimate.score)
            fits.append(record)
    if failure is None:
        rows = _controls(name, module, rows)
        if not fits or sorted(f"{r['property']}/{r['cell']}" for r in rows) != sorted(cells(item)):
            raise ValueError("incomplete option draw")
        rows = [dict(r, failure=False) for r in rows]
    else:
        rows = [
            {"property": family, "cell": label, "replicate": key.replicate, "failure": True}
            for family, label in (c.split("/") for c in cells(item))
        ]
    return {"cell": cell, "sample": sample, "failure": failure, "rows": rows, "fits": fits}


class Options(Ordinary):
    """Reuse the paired primary, support-transition and property ledgers."""

    def __init__(self, name, module):
        self.name, self.module = name, module
        self.primary = _PriorPrimary() if name == WIDTH else Primary(module.STUDY)
        self.streams = _streams(name, module)
        self.keys = {(k.route, k.replicate): k for stream in self.streams for k in stream}
        cells = [
            tuple(c.split("/"))
            for stream in self.streams
            for item, _, names, _ in _units(name, module, stream[0])
            for c in names(item)
        ]
        self.reader = PropertyReader(module, cells)

    def evaluate(self, key):
        if self.name != BOUND:
            return self._run(key)

        # Both registered workers use bound_standard_errors, which independently
        # rebuilds each curve and checks the package's one-sided limit. Retain
        # those limits for parity separately from the two-sided study rows.
        bounds = {}
        original = ov.omitted_variable_bounds

        def capture(result, name, **kwargs):
            value = original(result, name, **kwargs)
            limits = [float(value.ci_lower), float(value.ci_upper)]
            if not all(map(isfinite, limits)) or name in bounds:
                raise ValueError("invalid one-sided OVB limits")
            bounds[name] = limits
            return value

        with patch.object(ov, "omitted_variable_bounds", capture):
            output = self._run(key)
        unit = output if key.route.startswith("primary/") else output[0]
        if not unit.get("failure") and set(bounds) != set(self.module.FITTED):
            raise ValueError("missing OVB limit check")
        unit["one_sided_limits"] = bounds
        return output

    def check(self, pair):
        if pair.key.route.startswith("primary/") or self.name != BOUND:
            return super().check(pair)
        # Pair the underlying TMLE points. The derived ends, like their SEs,
        # are numeric endpoints of the comparison in their own right.
        for a, b in zip(pair.before, pair.head, strict=True):
            _check(_base_points(a), _base_points(b))

    def _run(self, key):
        if key.route.startswith("primary/"):
            return self.primary.evaluate(key)
        if key != self.keys.get((key.route, key.replicate)):
            raise ValueError("wrong option key")
        units = list(_units(self.name, self.module, key))
        item = units[0][0]
        drawn = self.module._draw(item[0] if self.name == BOUND else item)
        sample = _fingerprint(drawn[0] if isinstance(drawn, tuple) else drawn)
        return [
            _evaluate(
                self.name,
                self.module,
                key,
                unit,
                drawn.copy(deep=True) if len(units) > 1 else drawn,
                sample,
            )
            for unit in units
        ]


def _base_points(unit):
    return dict(unit, rows=[dict(r, estimate=None) for r in unit["rows"]])


def build(registration):
    seed = STUDIES[registration]
    module = import_module(f"tests.studies.{registration}_properties")
    if module.STUDY.seed != seed or module.STUDY.artifacts.name != registration:
        raise ValueError("wrong option registration")
    return Options(registration, module)
