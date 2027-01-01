"""One checkpoint per data set. Run as a module with a fresh output directory."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import interval_reference as ref
from .interval_laws import fit_law
from .interval_reading import compare, controls, decision, flags, rates

A = ("grid", "empty", "ten")
B = ("tiny", "one", "empty", "high", "low", "two", "cancel")
C = ("small", "ten", "mean", "ate", "att", "rr", "three")
REPORT_B = {"outside30": 10, "outside40": 10, "weak": 60, "opposite": 20}
REPORT_C = {"dr": 10, "poor": 60, "poor_ate": 60, "sound": 60}
LAWS = {"A": A, "B": (*B, *REPORT_B), "C": (*C, *REPORT_C)}
SCREEN_SEED = 41263017
SMOKE_SEED = 41263018


def run(part, law, slot, *, smoke=False):
    root = SMOKE_SEED if smoke else SCREEN_SEED
    index = LAWS[part].index(law)
    replaced = 0
    while True:
        key = [root, ord(part), index, slot, replaced]
        data, fit_key, command, independent = np.random.SeedSequence(key).spawn(4)
        rng = np.random.default_rng(412 if law == "grid" and not smoke else data)
        fit, name = fit_law(law, rng, int(fit_key.generate_state(1)[0]))
        if fit[name].supplies_inference:
            break
        if part == "A":
            raise ValueError("Fixed fit has no interval")
        replaced += 1
    draws = 2 if smoke else 4000 if part == "A" else 400
    if part == "A":
        positions, p, worlds = ref.populations(fit, name)
        reference = {}
        for (label, (risks, truth)), child in zip(
            worlds.items(), independent.spawn(len(worlds)), strict=True
        ):
            if law == "grid":
                counts = {"exact": ref.exact(p, risks, truth)}
            else:
                counts = ref.simulate(
                    fit, name, p, risks, truth, draws, np.random.default_rng(child)
                )
            reference[label] = dict(counts, truth=truth)
        expected = {"groups": positions, "rows": reference}
    check = fit.check_interval(
        name,
        random_state=int(command.generate_state(1)[0]),
        **({"n_draws": draws} if smoke or part == "A" else {}),
    )
    groups = [sorted(group.positions) for group in check.groups]
    rows = {}
    for row in check.rows:
        if row.requested != draws or row.population in rows:
            raise ValueError("Wrong draw count or duplicate scenario")
        rows[row.population] = {
            field: getattr(row, field)
            for field in (
                "truth",
                "requested",
                "failed",
                "withheld",
                "shown",
                "covered",
                "too_low",
                "too_high",
                "group_risks",
            )
        }
    if "as fitted" not in rows:
        raise ValueError("Missing fitted population")
    result = {
        "part": part,
        "law": law,
        "slot": slot,
        "replaced": replaced,
        "estimand": name,
        "root": root,
        "rows": rows,
    }
    if part == "A":
        actual = {"groups": groups, "rows": rows}
        problems = compare(actual, expected, draws)
        if law == "grid" and not problems:
            controls(actual, expected, draws, fit.data.n)
        result.update(groups=groups, reference=expected, problems=problems)
    return result


def count(part, law):
    if part == "A":
        return 1
    return (REPORT_B if part == "B" else REPORT_C).get(law, 60)


def load(path, part, law, slot):
    data = json.loads(path.read_text(encoding="utf8"))
    if (data["part"], data["law"], data["slot"], data["root"]) != (part, law, slot, SCREEN_SEED):
        raise ValueError("Foreign checkpoint")
    return data


def checkpoint(directory, part, law, slot):
    return directory / f"{part}-{law}-{slot:03}.json"


def read(directory, part, law):
    def batch(start, end):
        return [load(checkpoint(directory, part, law, i), part, law, i) for i in range(start, end)]

    data = batch(0, count(part, law))
    status = "reported"
    if part == "A":
        status = "miss" if data[0]["problems"] else "met"
    elif law in (B if part == "B" else C):

        def judge():
            hits = sum(flags(d["rows"].values())[part == "C"] for d in data)
            return decision(part, hits, len(data))

        status = judge()
        if status == "extend" and checkpoint(directory, part, law, 60).exists():
            data.extend(batch(60, 120))
            status = judge()
    print(
        part,
        law,
        status,
        len(data),
        "replaced",
        sum(d["replaced"] for d in data),
        "low, alarms",
        np.sum([flags(d["rows"].values()) for d in data], axis=0),
    )
    return status, data


def table(directory):
    lines = []
    for part, laws in LAWS.items():
        for law in laws:
            status, data = read(directory, part, law)
            if status == "extend" or (part == "A" and status == "miss"):
                raise ValueError(f"Unresolved {part} {law}")
            for d in data:
                low, alarm = flags(d["rows"].values())
                for label, row in d["rows"].items():
                    line = {
                        k: d[k] for k in ("part", "law", "slot", "replaced", "estimand", "root")
                    }
                    line.update(status=status, low=low, alarm=alarm, population=label, **row)
                    if part == "A":
                        other = d["reference"]["rows"][label]
                        line.update({"reference_" + k: v for k, v in other.items()})
                        line.update({"p_" + k: v for k, v in rates(row, other, 4000).items()})
                    lines.append(line)
    with (directory / "interval-screen.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for line in lines for k in line)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(lines)


# Independent of the screen, including its smoke stream.
COVERAGE_SEED = 765348921


def _truth(law):
    from scipy.special import expit

    from .interval_laws import BLIND, THIN

    if law in THIN:
        _, share, _, baseline, risk, _ = THIN[law]
        return share * risk + (1 - share) * baseline
    if law in BLIND:
        _, share, _, left, right = BLIND[law]
        return share * left + (1 - share) * right
    if law == "cancel":
        return (50 * 0.5 + 12000 * 0.8 + 8000 * 0.095) / 20050
    if law == "sound":
        return 0.5
    if law in ("small", "mean", "poor"):
        # Integrate the treated risk over a standard normal covariate.
        x, weights = np.polynomial.hermite_e.hermegauss(80)
        return np.average(expit(0.5 * x - 1), weights=weights)
    if law == "rr":
        return 1.0
    if law in ("opposite", "ten", "three", "ate", "att", "poor_ate", "dr"):
        # Both arms have the same risk at each covariate value.
        return 0.0
    raise ValueError(f"No population truth for {law}")


def _coverage_counts(law, index, fits):
    truth = _truth(law)
    shown = covered = 0
    for slot in range(fits):
        data, fit_key = np.random.SeedSequence([COVERAGE_SEED, index, slot]).spawn(2)
        fit, name = fit_law(law, np.random.default_rng(data), int(fit_key.generate_state(1)[0]))
        estimate = fit[name]
        if estimate.supplies_inference:
            shown += 1
            low, high = estimate.ci
            covered += int(low <= truth <= high)
    return shown, covered


def coverage(directory):
    """Measure the original intervals on fresh samples, without replacing withheld fits."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "interval-coverage.csv"
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("law", "fits", "shown", "covered"))
        for index, law in enumerate((*LAWS["B"], *LAWS["C"])):
            fits = 200 if law == "dr" else 2000
            counts = _coverage_counts(law, index, fits)
            writer.writerow((law, fits, *counts))
            f.flush()
            print(law, fits, *counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "read", "table", "smoke", "coverage"])
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("part", choices=LAWS, nargs="?")
    parser.add_argument("law", nargs="?")
    parser.add_argument("slots", nargs="*", type=int)
    args = parser.parse_args()
    directory, part, law = args.directory, args.part, args.law
    if args.action == "coverage":
        if directory is None or part is not None:
            parser.error("Give only the coverage output directory")
        coverage(directory)
        return
    if args.action == "smoke":
        for p, laws in LAWS.items():
            for key in laws:
                wall, cpu = perf_counter(), process_time()
                d = run(p, key, 0, smoke=True)
                json.dumps(d, allow_nan=False)
                if d.get("problems"):
                    raise ValueError(d["problems"])
                print(
                    p,
                    key,
                    len(d["rows"]),
                    round(process_time() - cpu, 3),
                    round(perf_counter() - wall, 3),
                    flush=True,
                )
        return
    if args.action == "table":
        table(directory)
        return
    if law not in LAWS[part]:
        parser.error("Unknown law")
    if args.action == "read":
        read(directory, part, law)
        return
    if not args.slots:
        parser.error("Give explicit zero-based slots")
    directory.mkdir(parents=True, exist_ok=True)
    for slot in args.slots:
        if not 0 <= slot < (120 if part == "B" and law in B else count(part, law)):
            parser.error("Slot out of range")
        if slot >= 60:
            first = [load(checkpoint(directory, part, law, i), part, law, i) for i in range(60)]
            if decision("B", sum(flags(d["rows"].values())[0] for d in first), 60) != "extend":
                parser.error("Extension not indicated")
        path = checkpoint(directory, part, law, slot)
        if path.exists():
            result = load(path, part, law, slot)
        else:
            result = run(part, law, slot)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(result, allow_nan=False) + "\n", encoding="utf8", newline="\n"
            )
            tmp.replace(path)
        if result.get("problems"):
            raise ValueError(result["problems"])
        print(part, law, slot, "complete", flush=True)


if __name__ == "__main__":
    main()
