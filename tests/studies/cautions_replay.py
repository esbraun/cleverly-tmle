"""Compare public results across worktrees without loading another tree's artifacts.

Run the same file in each checkout with its own src and root on PYTHONPATH.
Each JSON line is one completed case. A shard resumes at the first missing case.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import runpy
import struct
import warnings
from collections.abc import Callable, Mapping
from functools import cache, partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import cleverly
from tests.unit._capability_sweep_support import KINDS, sweep_arguments

BASE = "ed1d27b3030825a8d7ecffc60b52ed516fdbde81"
PRIVATE = {"_readings", "cautions", "assumptions", "adjusted_cautions", "adjusted_assumptions"}


def freeze(obj: Any) -> Any:
    """Preserve IEEE bits, field order and frame schemas including object columns."""
    if type(obj).__qualname__ == "UnitVariances":
        return ["UnitVariances", freeze(vars(obj))]
    if isinstance(obj, np.ndarray):
        body = (
            freeze(obj.tolist())
            if obj.dtype.hasobject
            else hashlib.sha256(obj.tobytes()).hexdigest()
        )
        return ["array", obj.dtype.str, obj.shape, body]
    if isinstance(obj, np.generic):
        return freeze(np.asarray(obj))
    if isinstance(obj, float):
        return ["float", struct.pack("!d", obj).hex()]
    if isinstance(obj, pd.DataFrame):
        return [
            "frame",
            freeze(obj.index.tolist()),
            freeze(obj.columns.tolist()),
            [str(x) for x in obj.dtypes],
            [freeze(obj.iloc[:, j].to_numpy()) for j in range(obj.shape[1])],
        ]
    if hasattr(obj, "to_dicts"):
        return [str(obj.schema), freeze(obj.to_dicts())]
    if isinstance(obj, Mapping):
        return [[freeze(k), freeze(v)] for k, v in obj.items()]
    if isinstance(obj, (tuple, list)):
        return [freeze(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((freeze(v) for v in obj), key=str)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return [
            type(obj).__name__,
            [
                [f.name, freeze(getattr(obj, f.name))]
                for f in dataclasses.fields(obj)
                if f.name not in PRIVATE and not f.name.startswith("_")
            ],
        ]
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    return repr(obj)


def digest(value: Any) -> str:
    """Fingerprint one comparable section."""
    return hashlib.sha256(json.dumps(freeze(value), ensure_ascii=False).encode()).hexdigest()


def difference(left: Mapping[str, str], right: Mapping[str, str]) -> list[str]:
    """Include missing and additional keys in the same comparison."""
    return sorted(key for key in left.keys() | right.keys() if left.get(key) != right.get(key))


def controls() -> None:
    """Require the comparator to locate each of five independent planted changes."""
    example = {
        "variance": 0.0625,
        "refusal": ("Refusal", "missing"),
        "warning": ("Warning", 1),
        "licence": ("tilt", 0.2),
        "verdict": "passed",
    }
    before = {key: digest(v) for key, v in example.items()}
    for key, value in zip(
        example,
        [
            float(np.nextafter(0.0625, 1.0)),
            ("Refusal", "other"),
            ("Warning", 2),
            ("tilt", 0.3),
            "failed",
        ],
        strict=True,
    ):
        if difference(before, {**before, key: digest(value)}) != [key]:
            raise RuntimeError(key)
        print("caught", key)


def capture(call: Callable[[], Any]) -> Any:
    """Keep the exception type, message and structured refusal of a public call."""
    try:
        return call()
    except Exception as error:
        return [
            type(error).__module__,
            type(error).__name__,
            str(error),
            getattr(error, "refusal", None),
        ]


def plot_text(result: Any) -> Any:
    """Read visible text from the default plot, releasing its figure."""
    import matplotlib.pyplot as plt
    from matplotlib.text import Text

    try:
        plot = result.plot()
        figure = getattr(plot, "figure", plot)
        return [label.get_text() for label in figure.findobj(Text)]
    finally:
        plt.close("all")


def snapshot(
    fit: Callable[[], Any], arguments: Any, full: bool, audit: list[Any] | None = None
) -> dict[str, str]:
    """Read estimates and renderers once in the same order in each checkout."""
    sections = {}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = capture(fit)
        if isinstance(result, list):
            sections["refusal"] = digest(result)
        else:
            sections["result"] = digest(type(result).__name__)
            for name in (
                "estimates",
                "bands",
                "simultaneous",
                "bootstrap",
                "bootstrap_band",
                "adjustment_support",
            ):
                value = getattr(result, name, None)
                if value is not None and not callable(value):
                    sections[name] = digest(value)
            estimates = getattr(result, "estimates", {})
            if isinstance(estimates, Mapping):
                for name, item in estimates.items():
                    if hasattr(item, "to_dict"):
                        sections[f"export/{name}"] = digest(capture(item.to_dict))
                    if hasattr(item, "support"):
                        sections[f"support/{name}"] = digest(item.support)
                        if audit is not None:
                            audit.append(
                                [
                                    name,
                                    getattr(item, "inference", None),
                                    item.support.row,
                                    item.support.reason,
                                    [
                                        (v.code, v.where, v.count, v.line)
                                        for v in getattr(item, "cautions", ())
                                    ],
                                    list(getattr(item, "assumptions", ())),
                                ]
                            )
            sections["repr"] = digest(capture(lambda: repr(result)))
            for name in ("summary", "to_frame", "_repr_html_"):
                if callable(getattr(result, name, None)):
                    value = capture(getattr(result, name))
                    sections[name] = digest(str(value) if name == "summary" else value)
            if full:
                if hasattr(result, "plot"):
                    sections["plot"] = digest(capture(lambda: plot_text(result)))
                if hasattr(result, "assess"):

                    def assess() -> Any:
                        args = sweep_arguments(result, arguments)
                        report = result.assess(
                            include_refits=True,
                            include_retargets=True,
                            arguments=args,
                            random_state=0,
                        )
                        return [
                            (
                                item.name,
                                item.status,
                                item.detail,
                                item.refusal,
                                item.next_steps,
                                capture(item.report.to_frame)
                                if hasattr(item.report, "to_frame")
                                else item.report,
                            )
                            for group in (report.validation, report.diagnostics, report.sensitivity)
                            for item in group.items
                        ]

                    sections["assessment"] = digest(capture(assess))
        sections["warnings"] = digest(
            [(w.category.__module__, w.category.__name__, str(w.message)) for w in seen]
        )
    return sections


def planted_snapshots() -> None:
    """Require capture as well as comparison to see each changed public value."""

    @dataclasses.dataclass
    class Estimate:
        variance: float = 0.0625
        support: str = "tilt"
        verdict: str = "passed"

        def to_dict(self) -> dict[str, Any]:
            return dataclasses.asdict(self)

    @dataclasses.dataclass
    class Example:
        estimates: dict[str, Estimate]

    def example(estimate: Estimate, warning: int = 1) -> Example:
        warnings.warn(f"count {warning}", UserWarning, stacklevel=2)
        return Example({"one": estimate})

    def refused(message: str) -> None:
        raise ValueError(message)

    item = Estimate()
    baseline = snapshot(partial(example, item), {}, False)
    for key, changed in (
        (
            "estimates",
            partial(
                example, dataclasses.replace(item, variance=float(np.nextafter(item.variance, 1.0)))
            ),
        ),
        ("warnings", partial(example, item, 2)),
        ("support/one", partial(example, dataclasses.replace(item, support="refused"))),
        ("export/one", partial(example, dataclasses.replace(item, verdict="failed"))),
    ):
        if key not in difference(baseline, snapshot(changed, {}, False)):
            raise RuntimeError(f"missed {key}")
    if difference(
        snapshot(partial(refused, "first"), {}, False),
        snapshot(partial(refused, "second"), {}, False),
    ) != ["refusal"]:
        raise RuntimeError("missed refusal")
    print("caught five changes through capture")


@cache
def screen_module() -> dict[str, Any]:
    """Load the same sampling code beside the script on either import path."""
    return runpy.run_path(str(Path(__file__).with_name("caution_counts.py")))


def random_fit(index: int) -> Any:
    """Start with the local prefix, then rotate across the declared screen laws."""
    if index >= 12:
        study = screen_module()
        laws = list(study["LAWS"])
        law = laws[(index - 12) % len(laws)]
        seed = study["named_seed"](71304987, "replay", law, index)
        return study["fit"](law, seed)

    from sklearn.linear_model import LogisticRegression

    from cleverly.estimators import TMLE

    rng = np.random.default_rng([71304987, index])
    x = rng.binomial(1, 0.32, 3000)
    g = np.where(x == 1, 0.03, 0.5)
    frame = pd.DataFrame({"X": x, "A": rng.binomial(1, g), "Y": rng.binomial(1, 0.04, len(x))})
    return (
        TMLE(
            cross_fit=False,
            simultaneous=False,
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            estimands=("ey0", "ey1", "ate"),
            random_state=71304987,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["X"])
        .single()
    )


def read(path: Path) -> dict[str, dict[str, str]]:
    """Load finished cases and reject duplicate identifiers."""
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            case, value = json.loads(line)
            if case in records:
                raise ValueError(case)
            records[case] = value
    return records


def main() -> None:
    """Write or compare a pair of replay shards."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--random", type=int, default=400)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--audit", type=Path)
    opts = parser.parse_args()
    print(Path(cleverly.__file__).resolve().relative_to(Path.cwd()).as_posix(), flush=True)
    controls()
    planted_snapshots()
    if not 0 <= opts.shard < opts.shards or opts.random < 0:
        parser.error("invalid shard or random sample count")
    cases = list(KINDS) + [f"sample-{i}" for i in range(opts.random)]
    expected = set(cases[opts.shard :: opts.shards])
    done = read(opts.output)
    if not done.keys() <= expected:
        raise ValueError("wrong shard or random sample count")
    if opts.against:
        before = read(opts.against)
        if not done or done.keys() != expected or before.keys() != expected:
            raise ValueError("empty or incomplete replay")
        changed = 0
        for name in sorted(before.keys() | done.keys()):
            diff = difference(before.get(name, {}), done.get(name, {}))
            if diff:
                changed += 1
                print(name, diff[:8])
        print(
            "cases",
            len(done),
            "refusals",
            sum("refusal" in v for v in done.values()),
            "changed",
            changed,
        )
        raise SystemExit(int(changed > 0))
    with opts.output.open("a", encoding="utf-8", newline="\n") as out:
        for i, name in enumerate(cases):
            if i % opts.shards != opts.shard or name in done:
                continue
            audit: list[Any] | None = [] if opts.audit else None
            if name in KINDS:
                kind = KINDS[name]
                result = snapshot(kind.fit, kind.arguments, not opts.compact, audit)
            else:
                result = snapshot(partial(random_fit, i - len(KINDS)), {}, not opts.compact, audit)
            if opts.audit:
                from tests.caution_homes import check_home

                for _, status, row, reason, _, _ in audit or ():
                    check_home(status, row, reason)
                with opts.audit.open("a", encoding="utf-8", newline="\n") as log:
                    print(json.dumps([name, audit], default=float), file=log)
            print(json.dumps([name, result]), file=out, flush=True)
    print("completed", len(read(opts.output)))


if __name__ == "__main__":
    main()
