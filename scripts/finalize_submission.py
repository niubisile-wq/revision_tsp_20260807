from __future__ import annotations

import argparse
from datetime import datetime
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_submission import has_verbatim_decision  # noqa: E402
from experiment_status import has_experiments_complete_marker  # noqa: E402

SUPPORTING_PLACEHOLDER_MARKERS = (
    "[Insert",
    "[final title]",
    "[Corresponding author]",
    "[insert exact date]",
    "[insert identifier]",
)


def run(command: list[str], cwd: Path, dry_run: bool) -> None:
    print(" ".join(command))
    if dry_run:
        return
    subprocess.run(command, cwd=cwd, check=True)


def require_file(path: Path, message: str) -> None:
    if not path.exists() or (path.is_file() and path.stat().st_size == 0):
        raise SystemExit(f"{message}: {path}")


def require_no_placeholders(paths: list[Path]) -> None:
    offenders: dict[str, list[str]] = {}
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        markers = [marker for marker in SUPPORTING_PLACEHOLDER_MARKERS if marker in text]
        if markers:
            offenders[str(path)] = markers
    if offenders:
        raise SystemExit(f"supporting submission documents still contain placeholders: {offenders}")


def write_pipeline_complete(project: Path, locata_root: Path, external_baselines_root: Path) -> None:
    formal = project / "results" / "formal"
    formal.mkdir(parents=True, exist_ok=True)
    marker = formal / "pipeline_complete.json"
    values = {
        "completed": True,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "completed_by": "finalize_submission.py",
        "target_journal": "Digital Signal Processing",
        "ready_for_dsp_submission": True,
        "ready_for_tsp_submission": False,
        "experiments_marker": str(formal / "experiments_complete.json"),
        "decision_text": str(project / "manuscript" / "applied_sciences_decision_verbatim.txt"),
        "locata_root": str(locata_root),
        "external_baselines_root": str(external_baselines_root),
    }
    with marker.open("w", encoding="utf-8") as stream:
        json.dump(values, stream, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Finalize manuscript tables, PDF, and fail-closed final submission audit."
    )
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument(
        "--external-baselines-root",
        type=Path,
        default=Path(r"D:\research_dependencies\gcpr_baselines"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    locata_root = args.locata_root.resolve()
    external_baselines_root = args.external_baselines_root.resolve()
    python = sys.executable
    if not has_experiments_complete_marker(project):
        raise SystemExit(
            "formal experiments are not complete or are missing audited outputs: "
            f"{project / 'results' / 'formal' / 'experiments_complete.json'}"
        )
    require_file(
        project / "manuscript" / "applied_sciences_decision_verbatim.txt",
        "Applied Sciences decision text is missing",
    )
    if not has_verbatim_decision(project):
        raise SystemExit("Applied Sciences decision text or metadata is not audit-ready")
    require_no_placeholders(
        [
            project / "manuscript" / "COVER_LETTER_TSP_TEMPLATE.md",
            project / "manuscript" / "REJECTION_DISCLOSURE_TEMPLATE.md",
        ]
    )
    run(
        [
            python,
            "scripts/populate_manuscript_results.py",
            "--project",
            str(project),
        ],
        project,
        args.dry_run,
    )
    run(
        [
            python,
            "scripts/render_manuscript.py",
            "--project",
            str(project),
        ],
        project,
        args.dry_run,
    )
    run(
        [
            python,
            "scripts/audit_submission.py",
            "--project",
            str(project),
            "--locata-root",
            str(locata_root),
            "--external-baselines-root",
            str(external_baselines_root),
        ],
        project,
        args.dry_run,
    )
    if not args.dry_run:
        write_pipeline_complete(project, locata_root, external_baselines_root)


if __name__ == "__main__":
    main()
