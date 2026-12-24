"""GCP-only deterministic X315 pre-extension check on a verified pilot-a audit.

Use --archive <pilot-a> --audit <audit.json> --output <certificate.json>.
Repeat with --verify-only for exact replay. Never authorizes draws.
"""

import argparse
from pathlib import Path

from ..x315_safety import audit, qualify
from ..x315_safety.forecast_search import LAWS
from ..x315_safety.records import canonical
from ..x315_safety.run import digest, git, save_or_verify
from .certify_joint import joint
from .certify_math import check
from .certify_power import one_way, tails

PATH = "tests/diagnostics/x315_precision"


def calculate(verified):
    q = verified["qualification"]
    check(
        q["status"] == "frozen_for_review"
        and q["frozen_vector"]
        and q["selected"]["passes_design"]
        and q["selected"]["sizes"] == q["frozen_vector"]
        and tuple(q["original"]["sizes"]) == qualify.V0,
        "no locked comparison",
    )
    check(
        verified["pilot_sha256"] == q["pilot_sha256"] == qualify.PILOT
        and verified["forecast_sha256"] == q["forecast_sha256"] == qualify.FORECAST
        and digest(verified["audit"]) == verified["audit_sha256"]
        and digest({k: v for k, v in q.items() if k != "comparison_sha256"})
        == q["comparison_sha256"],
        "input digest",
    )
    sizes = {"V0": q["original"]["sizes"], "Vstar": q["frozen_vector"]}
    vectors = {k: dict(zip(LAWS, v, strict=True)) for k, v in sizes.items()}
    report = joint(q, vectors)
    return canonical(
        {
            "schema": "X315-precision-v2",
            "audit_payload_sha256": digest(verified),
            "comparison_sha256": q["comparison_sha256"],
            "pilot_sha256": qualify.PILOT,
            "forecast_sha256": qualify.FORECAST,
            "source": verified["source"],
            "precision_source_sha256": digest(git("ls-tree", "-r", "HEAD", "--", PATH)),
            "law_order": LAWS,
            "vectors": sizes,
            "vector_sha256": {k: digest(v) for k, v in sizes.items()},
            "precision": tails(),
            "one_way": one_way(vectors),
            "joint": report,
            "status": "conditional_for_review" if report["conditional_clearance"] else "hold",
            "review_required": True,
            "acceptance_authorized": False,
            "extension_authorized": False,
            "limitations": [
                "Nominal marginal laws given each reading's count and independent laws only.",
                "Rates are conditional assumptions. Zero stops cannot establish them.",
                "Solver, targeting, degeneracy, fitted ordering, refusal, control and numerical risks remain.",
                "All archive, calibration, execution and discrepancy reviews remain binding.",
            ],
        }
    )


def execute(archive: Path, audit_path: Path, output: Path, verify_only: bool):
    check(
        not output.is_symlink()
        and output.resolve() != audit_path.resolve()
        and not output.resolve().is_relative_to(archive.resolve())
        and output.parent.is_dir()
        and (not verify_only or output.is_file()),
        "certificate path",
    )
    check(
        not git("status", "--porcelain", "--untracked-files=all", "--", PATH),
        "dirty precision sources",
    )
    verified = audit.execute(archive, audit_path, True)
    result = calculate(verified)
    save_or_verify(output, result, verify_only)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("archive", "audit", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    report = execute(args.archive, args.audit, args.output, args.verify_only)
    print(f"Verified {digest(report)}. {report['status']}. No draws authorized.")


if __name__ == "__main__":
    main()
