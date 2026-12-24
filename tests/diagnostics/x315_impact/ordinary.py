"""Ordinary point TMLE comparisons, including complete paired property draws."""

import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib import import_module
from itertools import zip_longest
from unittest.mock import patch

import pandas as pd

from cleverly._inference_status import supplies_inference
from tests.studies.evidence import properties as prop
from tests.studies.evidence import replication as rep
from tests.studies.evidence.schema import reported_inference, reported_pvalue

from .interface import Key

STUDIES = {
    "tmle3": ("canonical", 20240819),
    "tmle_weighted": ("weighted_tmle", 20261001),
    "tmle_learned_weighted": ("learned_weighted_tmle", 20261201),
}
LIMIT = 240


def build(registration):
    from .primary import Primary
    from .property_reader import PropertyReader

    name, seed = STUDIES[registration]
    module = import_module(f"tests.studies.{name}_properties")
    study = module.STUDY
    if study.seed != seed or study.artifacts.name != registration:
        raise ValueError("wrong ordinary registration")
    cells = [
        (family, cell)
        for family, names in study.property_cells.items()
        if family != "root_n_rate" and not family.endswith("_necessity")
        for cell in names
    ]
    return Ordinary(module, Primary(study), PropertyReader(module, cells))


def _streams(module, batch):
    """Retain the full declared seed allocation before taking any prefixes."""
    if batch is not None:
        budgets = {cell.seed: cell.replicates for cell in batch.cells}
        if len(budgets) != len(batch.cells) or batch.derived:
            raise ValueError("canonical seed or derived cell design changed")
        seeds = prop.sample_seed_streams(budgets)
        for i, cell in enumerate(batch.cells):
            stream = prop.validate_sample_seeds(seeds[cell.seed], cell.replicates)
            yield [
                Key(
                    f"property/{cell.property}/{cell.cell}",
                    j,
                    {
                        "index": i,
                        "root": cell.seed,
                        "n": cell.n,
                        "requested": cell.replicates,
                        "sample_seed": int(seed),
                        "fit_seed": 0,
                    },
                )
                for j, seed in enumerate(stream[:LIMIT])
            ]
        return

    # D's four nuisance configurations in the finite weighted study are
    # separate failure units on the same draw. All other streams are distinct.
    groups = defaultdict(lambda: defaultdict(list))
    for (payload,) in module._payloads():
        family, cell, replicate = payload[:3]
        stream = "paired" if family == "double_robustness" else cell
        groups[f"{family}/{stream}"][replicate].append(list(payload))
    for name, draws in groups.items():
        keys = []
        for j, fits in list(draws.items())[:LIMIT]:
            if len({tuple(f[2:6]) for f in fits}) != 1:
                raise ValueError("paired property stream split")
            keys.append(Key(f"property/{name}", j, {"fits": fits, "fit_seed": 0}))
        yield keys


def _fingerprint(frame):
    values = pd.util.hash_pandas_object(frame, index=True).to_numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def _fit(module, key, drawn, fit, cells, *, batch=None):
    """Run the registered one-key classifier without a one-key all-lost veto."""
    canonical = batch is not None
    derived = batch.derived if canonical else module.DERIVED_CELLS
    label = f"properties/{batch.name}" if canonical else "properties"
    cell = prop._cell_of(key) if canonical else module.payload_cell(key)
    replicate = key[1] if canonical else module.payload_replicate(key)
    seed = key[2] if canonical else None
    at = 0 if canonical else None
    implementation = module.STUDY.implementation
    controls = frozenset(name for names in derived.values() for name in names)
    plan = rep._Plan(
        rep._PropertyFit(fit, at, cells, controls),
        lambda _: drawn,
        None,
        rep._PropertyRowCheck(at, None),
        label,
        implementation,
        None,
        rep._Scenarios(cells, derived),
    )
    task = rep._Task(
        key, 0, replicate, cell, seed, rep._ident(implementation, label, cell, replicate)
    )
    value, failure = rep._fit(plan, task)
    if failure is not None:
        rows = [
            {
                "property": name.split("/")[0],
                "cell": name.split("/")[1],
                "replicate": replicate,
                "failure": True,
            }
            for name in cells(key)
        ]
    else:
        rows = [value[0]] if canonical else value
        if not canonical and key[0][0] == "interval_calibration":
            rows = [*rows, *_controls(module, rows)]
        if sorted(f"{r['property']}/{r['cell']}" for r in rows) != sorted(cells(key)):
            raise ValueError("incomplete property draw")
        rows = [dict(row, failure=False) for row in rows]
    return {"cell": cell, "rows": rows, "failure": failure}


def _controls(module, rows):
    # Use the original requested R and original ID for indexed_noise, even
    # for a surviving row immediately after a failed calibration fit.
    learned = hasattr(module, "CALIBRATION_NOISE_SD")
    sd = module.CALIBRATION_NOISE_SD if learned else module.EFFICIENCY_SD
    controls = module.calibration_controls(
        pd.DataFrame(rows),
        module.STUDY,
        labels=(module.TARGET,),
        efficiency_bounds={module.TARGET: sd},
        calibration_n=module.CALIBRATION_N,
        shrunken_se_factor=module.SHRUNKEN_SE_FACTOR,
        critical=module.CRITICAL,
        positive_suffix="treatment_correct" if learned else "correctly_specified",
    )
    return controls.to_dict("records")


def _canonical(module, batch, key):
    cell = batch.cells[key.payload["index"]]
    item = (cell, key.replicate, key.payload["sample_seed"])
    drawn = prop._CellDraw(batch.estimator)(item)
    records = []
    run = prop.CoverageStudy.run_replication

    def capture(*args, **kwargs):
        result = run(*args, **kwargs)
        if not isinstance(result, prop.ReplicationFailure):
            records.extend(result)
        return result

    with patch.object(prop.CoverageStudy, "run_replication", capture):
        outcome = _fit(
            module,
            item,
            drawn,
            prop._CellFit(batch.estimator),
            prop._CellsOf(batch.derived),
            batch=batch,
        )
    outcome["fits"] = [
        dict(asdict(r), shown=bool(supplies_inference(r.inference))) for r in records
    ]
    outcome["sample"] = _fingerprint(drawn[0])
    return [outcome]


def _weighted(module, key):
    fits = key.payload["fits"]
    frame = module._draw(tuple(fits[0]))
    outcomes = []
    original = module.fit_cleverly
    estimates = []
    sample = _fingerprint(frame)

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        estimates.append(result[module.TARGET])
        return result

    for payload in fits:
        estimates.clear()
        with patch.object(module, "fit_cleverly", capture):
            outcome = _fit(
                module,
                (tuple(payload),),
                frame.copy(deep=True),
                module.splat_drawn(module._fit_drawn),
                module._cells_of,
            )
        outcome["fits"] = [_estimate(e) for e in estimates]
        outcome["sample"] = sample
        expected = 2 if payload[0] in ("learner_weight_necessity", "weight_necessity") else 1
        if not outcome["failure"] and len(estimates) != expected:
            raise ValueError("missing property fit")
        outcomes.append(outcome)
    return outcomes


def _estimate(e):
    se, lower, upper = reported_inference(e)
    return {
        "estimate": float(e.psi),
        "std_error": se,
        "lower": lower,
        "upper": upper,
        "pvalue": reported_pvalue(e),
        "alpha": float(e.alpha),
        "inference": e.inference,
        "shown": bool(supplies_inference(e.inference)),
        "support": e.support.label,
        "support_reason": str(e.support.reason),
    }


def _check(a, b):
    if a["cell"] != b["cell"] or a["sample"] != b["sample"]:
        raise ValueError("unpaired property fits")
    for left, right in zip_longest(a["fits"], b["fits"], fillvalue={}):
        if (right.get("support") == "supported" and left.get("support") != "supported") or (
            right.get("shown") and not left.get("shown")
        ):
            raise ValueError("property support promotion")
        if left and right and left["estimate"] != right["estimate"]:
            raise ValueError("paired estimate changed")
    if a["failure"] or b["failure"]:
        if a["cell"].split("/")[0].endswith("_necessity") and bool(a["failure"]) != bool(
            b["failure"]
        ):
            raise ValueError("point-control success set changed")
        return
    for left, right in zip(a["rows"], b["rows"], strict=True):
        if any(
            left[k] != right[k]
            for k in prop.REPLICATE_COLUMNS
            if k not in ("std_error", "covered", "rejected")
        ):
            raise ValueError("point, control or design changed")


def _state(fit):
    if not fit:
        return "absent"
    return fit["support"] + ("/shown" if fit["shown"] else "/withheld")


def _limits(counts):
    return {
        key: asdict(prop.clopper_pearson(counts[key], counts["attempted"], confidence_level=0.99))
        for key in counts
        if key.endswith(("_gain", "_drop"))
    }


class Ordinary:
    def __init__(self, module, primary, reader):
        self.module, self.primary, self.reader = module, primary, reader
        self.batch = module.sampling_batches()[0] if hasattr(module, "sampling_batches") else None
        self.streams = list(_streams(module, self.batch))
        self.keys = {(k.route, k.replicate): k for stream in self.streams for k in stream}

    def preflight(self):
        """Run the registered deterministic witness inside the VM CPU budget."""
        if self.batch is None:
            return {}
        self.module.run_double_robustness_preflight(
            self.batch.cells, self.module._estimator, g_bounds=self.module.G_BOUNDS
        )
        return {"treatment_correct_preflight": "passed"}

    def anchors(self):
        return {
            "primary": self.primary.anchors(),
            "properties": self.reader.anchors(),
            "streams": [asdict(stream[0]) for stream in self.streams],
        }

    def rounds(self):
        properties = zip_longest(*self.streams)
        for primary, group in zip_longest(self.primary.rounds(), properties, fillvalue=()):
            yield (*primary, *(key for key in group if key is not None))

    def evaluate(self, key):
        if key.route.startswith("primary/"):
            return self.primary.evaluate(key)
        if key != self.keys.get((key.route, key.replicate)):
            raise ValueError("wrong property key")
        if self.batch is not None:
            return _canonical(self.module, self.batch, key)
        return _weighted(self.module, key)

    def check(self, pair):
        if pair.key.route.startswith("primary/"):
            return self.primary.check(pair)
        for a, b in zip(pair.before, pair.head, strict=True):
            _check(a, b)

    def summarize(self, pairs):
        primary = tuple(p for p in pairs if p.key.route.startswith("primary/"))
        transitions = defaultdict(Counter)
        frames = ([], [])
        for pair in pairs:
            if pair.key.route.startswith("primary/"):
                continue
            for a, b in zip(pair.before, pair.head, strict=True):
                cell = a["cell"]
                counts = transitions[cell]
                counts["attempted"] += 1
                for side, item, rows in zip(("before", "head"), (a, b), frames, strict=True):
                    counts[side + "_lost"] += int(bool(item["failure"]))
                    if counts["attempted"] == rep.SYSTEMATIC_PREFIX == counts[side + "_lost"]:
                        raise rep.SystematicFailure(f"{side} systematic losses in {cell}")
                    if not cell.split("/")[0].endswith("_necessity"):
                        rows.extend(item["rows"])
                counts["lost_gain"] += int(bool(b["failure"]) and not a["failure"])
                counts["lost_drop"] += int(bool(a["failure"]) and not b["failure"])
                counts["overlap"] += int(not a["failure"] and not b["failure"])
                for index, (left, right) in enumerate(
                    zip_longest(a["fits"], b["fits"], fillvalue={})
                ):
                    prefix = f"fit/{index}/"
                    counts[f"{prefix}{_state(left)}->{_state(right)}"] += 1
                    for name, attr, value in (
                        ("supported", "support", "supported"),
                        ("shown", "shown", True),
                    ):
                        a_has = left.get(attr) == value
                        b_has = right.get(attr) == value
                        counts[prefix + name + "_gain"] += int(b_has and not a_has)
                        counts[prefix + name + "_drop"] += int(a_has and not b_has)
        return {
            "primary": self.primary.summarize(primary),
            "properties": self.reader.summarize(*(pd.DataFrame(rows) for rows in frames)),
            "transitions": dict(transitions),
            "exact_99": {cell: _limits(counts) for cell, counts in transitions.items()},
        }
