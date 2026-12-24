"""Closed set of routes, target components and paired result invariants."""

from __future__ import annotations

import math
from typing import Any

Record = dict[str, Any]
PRIMARY = "design_i_j1"
OVB = "binary_unbalanced"
MULTI = "multi_arm_binary"
ROUTES = {
    1: (PRIMARY,),
    2: ("design_i_j3",),
    3: ("augmented_declared", "augmented_parametric", "augmented_booster"),
    4: (MULTI,),
    5: (OVB,),
}
OWNERS = {
    PRIMARY: ("ey0", "rr"),
    "design_i_j3": ("ey0",),
    **dict.fromkeys(ROUTES[3], ("ate",)),
    MULTI: ("ate[medium vs high]", "or[medium vs high]", "rr[medium vs high]", "rr[low vs high]"),
    OVB: ("atc_lower", "atc_upper"),
}
VERSIONS = ("raw", "20", "80", "160", "guarded")
BRIDGES = ("q20", "q160", "p20", "p160")


def versions(route: str, smoke: bool) -> tuple[str, ...]:
    return VERSIONS + (BRIDGES if route == PRIMARY else ()) + (("override20",) if smoke else ())


def components(route: str) -> dict[str, tuple[str, ...]]:
    both = ("mean:1", "mean:0")
    if route == MULTI:
        # Fitted column order is sorted, distinct from the population logits.
        labels = ("high", "low", "medium")
        return {
            **{f"ey[{label}]": (f"mean:{i}",) for i, label in enumerate(labels)},
            **{
                f"{kind}[{label} vs high]": (f"mean:{i}", "mean:0")
                for i, label in enumerate(labels[1:], 1)
                for kind in ("ate", "rr", "or")
            },
        }
    if route == OVB:
        return {
            f"{target}_{end}": names
            for target, names in (("ate", both), ("att", ("pair:0:1",)), ("atc", ("pair:1:0",)))
            for end in ("lower", "upper")
        }
    if route in ROUTES[3]:
        return {"ate": both}
    return {"ey1": ("mean:1",), "ey0": ("mean:0",), "ate": both, "rr": both}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def parity(a: Any, b: Any, where: str) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        require(a.keys() == b.keys(), where)
        for key in a:
            parity(a[key], b[key], f"{where}/{key}")
    elif isinstance(a, list) and isinstance(b, list):
        require(len(a) == len(b), where)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            parity(x, y, f"{where}/{i}")
    elif isinstance(a, float) and isinstance(b, float):
        require(abs(a - b) <= 1e-10 + 1e-9 * abs(b), where)
    else:
        require(type(a) is type(b) and a == b, where)


def _reading(row: Record, route: str, target: str, where: str) -> None:
    require(type(row["supported"]) is bool, where)
    if row["refusal"] is not None:
        require(
            route == OVB and isinstance(row["refusal"], str) and bool(row["refusal"].strip()), where
        )
        require(
            not row["supported"]
            and all(
                row[k] is None
                for k in ("estimate", "coverage", "se", "pre_se", "multiplier", "critical")
            ),
            where,
        )
        return
    require(type(row["coverage"]) is bool and finite(row["estimate"]), where)
    require(isinstance(row["status"], str) and bool(row["status"]), where)
    ratio = target.split("[")[0] in ("rr", "or")
    require(row["inference_scale"] == ("log" if ratio else "identity"), f"{where}/scale")
    truth = row["truth"]
    if ratio:
        parity(row["estimate"], math.log(row["natural_estimate"]), f"{where}/log center")
        truth = row["natural_truth"]
        parity(row["truth"], math.log(truth), f"{where}/log truth")
    require(
        all(map(finite, (truth, row["lower"], row["upper"])))
        and row["lower"] <= row["upper"]
        and row["coverage"] == (row["lower"] <= truth <= row["upper"]),
        f"{where}/interval",
    )
    if row["critical"] is None:
        criticals = row["component_criticals"]
        require(
            set(criticals) == {"minuend", "subtrahend"}
            and all(finite(c) and c > 0 for c in criticals.values()),
            where,
        )
    else:
        require(finite(row["critical"]) and row["critical"] > 0, where)
    for field in ("se", "pre_se", "multiplier"):
        require(finite(row[field]) and row[field] > 0, f"{where}/{field}")
    parity(
        math.log(row["se"]),
        math.log(row["pre_se"]) + math.log(row["multiplier"]),
        f"{where}/factorization",
    )


def validate(law: int, draw: Record, smoke: bool) -> None:
    require(set(draw) == set(ROUTES[law]), "wrong routes")
    for route, fits in draw.items():
        require(set(fits) == set(versions(route, smoke)), f"{route}/variants")
        expected = components(route)
        n = 3 if route == MULTI else 2
        all_components = {f"mean:{i}" for i in range(n)} | {
            f"pair:{i}:{j}" for i in range(n) for j in range(n) if i != j
        }
        centers: Record = {}
        for version, fit in fits.items():
            where = f"{route}/{version}"
            if version != "raw":
                require(
                    set(fit["diagnostics"]["components"]) == all_components, f"{where}/components"
                )
            if version != "guarded":
                expected_branch = "20" if version == "override20" else version.lstrip("pq")
                require(fit["branch"] == expected_branch, f"{where}/branch")
            require(set(fit["targets"]) == set(expected), f"{where}/targets")
            for target, row in fit["targets"].items():
                _reading(row, route, target, f"{where}/{target}")
                if row["refusal"] is None:
                    parity(
                        row["estimate"],
                        centers.setdefault(target, row["estimate"]),
                        f"{where}/{target}/center",
                    )
            if route == PRIMARY and version in ("20", "160"):
                h = fit["selection"]
                require(
                    set(h) == {"own", "transfer"} and all(map(finite, h.values())),
                    f"{where}/selection",
                )
        baseline = fits["20"]["targets"]
        guarded = fits["guarded"]
        branch = guarded["branch"]
        require(
            branch in ("20", "160")
            and isinstance(guarded["reason"], str)
            and bool(guarded["reason"]),
            f"{route}/branch",
        )
        changed = guarded["changed"]
        require(
            isinstance(changed, list)
            and set(changed) <= all_components
            and len(changed) == len(set(changed))
            and (branch == "160" or not changed),
            f"{route}/changed",
        )
        require(set(guarded["diagnostics"]["difference"]) == all_components, f"{route}/differences")
        require(set(guarded["diagnostics"]["support"]) == {"20", "160"}, f"{route}/support")
        parity(
            guarded["diagnostics"]["components"],
            fits[branch]["diagnostics"]["components"],
            f"{route}/mechanism parity",
        )
        parity(guarded["targets"], fits[branch]["targets"], f"{route}/branch parity")
        for target, row in guarded["targets"].items():
            for field in ("refusal", "supported", "status"):
                parity(row.get(field), baseline[target].get(field), f"{route}/{target}/{field}")
        if smoke:
            parity(
                fits["override20"]["diagnostics"],
                fits["20"]["diagnostics"],
                f"{route}/smoke mechanism parity",
            )
            parity(fits["override20"]["targets"], baseline, f"{route}/smoke parity")
