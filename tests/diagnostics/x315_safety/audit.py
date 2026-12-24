"""Read-only X315 pilot audit and qualification, exclusively on the reviewed worker.

--archive points to ckpt/x315/pilot-a. --output is a separate JSON file.
Repeat the identical command to resume. --verify-only requires the published file.
"""

import argparse
from functools import partial
from pathlib import Path

from tests.diagnostics.x315_block_noise.records import require

from . import audit_archive as archive_io
from .audit_fits import inspect
from .audit_tables import reconcile
from .qualify import calculate
from .records import canonical
from .run import digest, save_or_verify


def review_flags(report, path=""):
    for key, value in report.items():
        if key == "review":
            for flag, keys in value.items():
                yield [path, flag, len(keys)]
        elif isinstance(value, dict):
            yield from review_flags(value, f"{path}/{key}")


def reconstruct(archive):
    manifest, summary, projection = archive_io.verify_layout(archive)
    source = archive_io.source_check(manifest["source"])
    fits = {}
    tables = {}
    for law, draws in archive_io.verified_draws(archive, manifest, summary, partial(inspect, fits)):
        tables[str(law)] = reconcile(law, draws, summary, projection)
        print(f"Audited law {law}", flush=True)
    for version in fits["16"].values():
        counts = version["ordering"]["counts"]
        require(
            counts["separated_low"] == 335 and counts["vetoes"] == 400, "separated-low inventory"
        )
    audit = canonical(
        {
            "fits": fits,
            "tables": tables,
            "schedule": manifest["settings"]["fit_schedule"],
            "limitations": [
                "Only recorded warnings and convergence flags. Individual score residuals unavailable.",
                "Fitted margins and cut conditions cannot be verified from region extrema.",
                "Shift and before variance retained. No second measurement of after variance.",
                "Control resamples unavailable. Bootstrap summaries authenticated by the pilot digest.",
                "Derived uncal reuses shipped diagnostics and is not an additional nuisance fit.",
            ],
            "review": {
                "flag_counts": list(review_flags(fits)),
                "required": [
                    "minimum positive variances and SEs",
                    "score overlap and screen margins",
                    "control extremes, skew and bootstrap versus influence SE",
                    "all original and amended triggers",
                ],
            },
        }
    )
    qualification = calculate(summary, projection)
    require(
        qualification["acceptance_authorized"] is False
        and qualification["extension_authorized"] is False,
        "sizing only",
    )
    return {
        "archive_commit": archive_io.ARCHIVE,
        "manifest_sha256": archive_io.MANIFEST,
        "pilot_sha256": archive_io.SUMMARY,
        "forecast_sha256": archive_io.FORECAST,
        "source": source,
        "audit": audit,
        "audit_sha256": digest(audit),
        "qualification": qualification,
        "acceptance_authorized": False,
        "extension_authorized": False,
        "review_required": True,
    }


def execute(archive: Path, output: Path, verify_only: bool):
    require(
        not output.is_symlink() and not output.resolve().is_relative_to(archive.resolve()),
        "output inside archive or symlink",
    )
    require(
        output.parent.is_dir() and (not verify_only or output.is_file()),
        "missing output or directory",
    )
    payload = reconstruct(archive)
    save_or_verify(output, payload, verify_only)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    payload = execute(args.archive, args.output, args.verify_only)
    print(
        f"Verified {digest(payload)}. {payload['qualification']['status']}. Review required, sizing only."
    )


if __name__ == "__main__":
    main()
