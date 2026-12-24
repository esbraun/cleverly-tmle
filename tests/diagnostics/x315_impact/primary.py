"""Primary streams for the three ordinary, three option and linear OVB probes."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
from unittest.mock import patch

import numpy as np
import pandas as pd

from cleverly._inference_status import supplies_inference
from cleverly.estimators import TMLE
from tests.studies.evidence import failures, replication, schema
from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.seeds import replicate_seed

from . import primary_gates as gates
from .checkpoint import digest
from .interface import Key, Pair


def _table(record, manifest, filename):
    path = record.artifact(filename)
    if path.exists():
        data = path.read_bytes()
    else:
        try:
            data = subprocess.check_output(
                ["git", "show", "HEAD:" + path.relative_to(ROOT).as_posix()], cwd=ROOT
            )
        except subprocess.CalledProcessError as exc:
            raise FileNotFoundError(filename) from exc
    if hashlib.sha256(data).hexdigest() != manifest["sha256"][filename]:
        raise ValueError(f"primary digest mismatch for {filename}")
    if filename.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data), float_precision="round_trip")


def _reference(record, manifest):
    rows = _table(record, manifest, "replicates.parquet")
    schema.validate_replicates(rows, record=record)
    failures.reconcile(rows, None, record=record)
    if not rows.n.eq(record.n).all() or len(rows) != 2 * record.cells * record.replicates:
        raise ValueError("incomplete historical comparator inputs")
    return rows.set_index(
        ["implementation", "scenario", "replicate", "estimand"], verify_integrity=True
    ).sort_index()


def _fingerprint(frame):
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    ).hexdigest()


def _observe(result):
    return {
        str(name): {
            "point": float(est.psi),
            "label": est.support.label,
            "inference": est.inference,
            "shown": bool(supplies_inference(est.inference)),
        }
        for name, est in result.estimates.items()
    }


class Primary:
    """Compose with the registration's property streams, keeping primary keys distinct."""

    def __init__(self, study: StudyRecord, scenarios: tuple[str, ...] | None = None):
        self.study = study
        self.scenarios = tuple(study.scenarios) if scenarios is None else scenarios
        self.reference = None
        self.cells = {}

    def anchors(self):
        study = self.study
        data = study.artifact("manifest.json").read_bytes()
        manifest = json.loads(data)
        config = manifest["configuration"]
        if (
            manifest["slug"] != study.slug
            or config["replicates"] != study.replicates
            or config["n"] != study.n
            or config["seed"] != study.seed
            or config.get("resampling_seed") != study.resampling_seed
            or config["failure_bound"] != study.failure_bound
            or config["margins"] != study.margins.as_json()
            or config["scenarios"] != {s: list(names) for s, names in study.scenarios.items()}
            or list(config["scenarios"]) != list(study.scenarios)
            or failures.FAILURES in manifest["sha256"]
        ):
            raise ValueError("unexpected primary declaration or historical loss")
        perf = _table(study, manifest, "performance-tests.csv").set_index(
            ["implementation", "scenario", "estimand"], verify_integrity=True
        )
        equiv = None
        if study.reference:
            equiv = _table(study, manifest, "equivalence.csv").set_index(
                ["scenario", "estimand"], verify_integrity=True
            )
        self.cells = gates.read_anchors(study, self.scenarios, perf, equiv)
        status = "no comparator"
        if study.reference:
            try:
                self.reference = _reference(study, manifest)
                status = "paired inputs pinned, sample check at summary"
            except (FileNotFoundError, ImportError) as exc:
                status = f"pending: {exc}"
        return {
            "manifest_sha256": hashlib.sha256(data).hexdigest(),
            "sha256": manifest["sha256"],
            "study": study.slug,
            "configuration": config,
            "runner": study.runner_module,
            "reference": status,
            "cells": self.cells,
        }

    def key(self, scenario, index):
        study = self.study
        return Key(
            f"primary/{scenario}",
            index,
            {
                "scenario": scenario,
                "owner": study.scenario_seed_owners.get(scenario, scenario),
                "root": study.seed,
                "sample_seed": replicate_seed(study, scenario, index),
                "fit_seed": 0,
                "runner": study.runner_module,
                "n": study.n_of(scenario),
            },
        )

    def rounds(self):
        for i in range(min(240, self.study.replicates)):
            yield tuple(self.key(s, i) for s in self.scenarios)

    def evaluate(self, key: Key):
        study = self.study
        scenario = key.payload["scenario"]
        if key != self.key(scenario, key.replicate):
            raise ValueError("invalid primary key")
        module = study.runner()
        original = (scenario, key.replicate, key.payload["n"])
        frame, truth = module._draw(original)
        sample = _fingerprint(frame)
        expected_truth = dict(truth)
        support = {}
        fit = TMLE.fit

        def observe(*args, **kwargs):
            fitted = fit(*args, **kwargs)
            if support:
                raise AssertionError("multiple primary fits")
            support.update(_observe(fitted.single()))
            return fitted

        def retain_reference(original, _drawn):
            # Match fit_primary's fresh reference input on a lost subject fit.
            # Independently replay the published seed without relying on the
            # potentially mutated frame passed to the failed fit.
            fresh = module.draw_from_seed(scenario, key.payload["n"], key.payload["sample_seed"])
            if _fingerprint(fresh[0]) != sample or digest(fresh[1]) != digest(expected_truth):
                return None
            payload, _, _ = module._reference_input(original, fresh)
            return _fingerprint(payload)

        # fit_primary raises on every-fit-failed even for a singleton. Use its
        # inner unit with the same validation, stamps and no ambient checkpoint.
        plan = replication._Plan(
            module._replicate,
            lambda _: (frame, truth),
            retain_reference if study.reference else None,
            replication._RowCheck(2 if study.reference else None),
            "primary",
            study.implementation,
            None,
        )
        task = replication._Task(
            original, 0, key.replicate, scenario, key.payload["sample_seed"], ""
        )
        with patch.object(TMLE, "fit", observe):
            value, failure = replication._fit(plan, task)
        result = {"sample": sample, "truth": expected_truth, "support": support}
        if failure is not None:
            return result | {"failure": failure, "reference_input": value}
        rows = value[2] if study.reference else value
        if (
            not support
            or len(rows) != len(study.scenarios[scenario])
            or {r["estimand"] for r in rows} != set(study.scenarios[scenario])
        ):
            raise ValueError("missing primary estimates")
        for row in rows:
            if (
                row["scenario"] != scenario
                or row["replicate"] != key.replicate
                or row["implementation"] != study.implementation
                or row["n"] != study.n_of(scenario)
                or row["truth"] != truth[row["estimand"]]
            ):
                raise ValueError("misaligned primary row")
        if error := replication.invalid_rows(rows):
            raise ValueError(error)
        return result | {"rows": rows}

    def check(self, pair: Pair):
        a, b = pair.before, pair.head
        if a["sample"] != b["sample"] or digest(a["truth"]) != digest(b["truth"]):
            raise ValueError("primary sample changed")
        for name, new in b["support"].items():
            old = a["support"].get(name, {})
            if (new["label"] == "supported" and old.get("label") != "supported") or (
                new["shown"] and not old.get("shown")
            ):
                raise ValueError("primary support promotion")
            if not old or old["point"] != new["point"]:
                raise ValueError("primary point changed")
        if set(a["support"]) != set(b["support"]):
            raise ValueError("primary fit set changed")
        if "failure" in a or "failure" in b:
            if a.get("failure") != b.get("failure"):
                raise ValueError("primary statistical failure changed")
            return
        for old, new in zip(a["rows"], b["rows"], strict=True):
            if any(old[k] != new[k] for k in ("estimand", "inference_scale")):
                raise ValueError("primary inference target changed")
            if self.study.artifacts.name != "omitted_variable_bound" and any(
                old[k] != new[k] for k in ("estimate", "inference_estimate")
            ):
                raise ValueError("primary reported point changed")

    def _failed_input_matches(self, pair):
        scenario = pair.key.payload["scenario"]
        index = pair.key.replicate
        stamp = pair.before["failure"]
        if (
            not pair.before.get("reference_input")
            or pair.before["reference_input"] != pair.head.get("reference_input")
            or stamp.get("seed") != str(pair.key.payload["sample_seed"])
            or stamp.get("implementation") != self.study.implementation
            or stamp.get("scenarios") != scenario
            or stamp.get("replicates") != str(index)
        ):
            return False
        for name in self.study.scenarios[scenario]:
            for impl in self.study.implementations:
                key = (impl, scenario, index, name)
                if key not in self.reference.index or not np.isclose(
                    self.reference.loc[key, "truth"],
                    pair.before["truth"][name],
                    rtol=schema.TRUTH_TOLERANCE,
                    atol=schema.TRUTH_TOLERANCE,
                ):
                    return False
            if name in pair.before["support"] and not np.isclose(
                pair.before["support"][name]["point"],
                self.reference.loc[(self.study.implementation, scenario, index, name), "estimate"],
                rtol=1e-7,
                atol=1e-9,
            ):
                return False
        return True

    def _compatible(self, pairs):
        """Match regenerated sample fingerprints to the Python arm of the paired parquet."""
        if self.reference is None:
            return False
        for pair in pairs:
            if "failure" in pair.before:
                if not self._failed_input_matches(pair):
                    return False
                continue
            for row in pair.before["rows"]:
                key = tuple(row[k] for k in ("implementation", "scenario", "replicate", "estimand"))
                old = self.reference.loc[key]
                if row["inference_scale"] != old["inference_scale"] or not np.allclose(
                    [row[k] for k in ("truth", "estimate", "initial_estimate")],
                    [old[k] for k in ("truth", "estimate", "initial_estimate")],
                    rtol=1e-7,
                    atol=1e-9,
                    equal_nan=True,
                ):
                    return False
        return True

    def summarize(self, pairs: tuple[Pair, ...]):
        from .primary_summary import summarize

        return summarize(self, pairs)
