from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_submission import has_verbatim_decision  # noqa: E402
from experiment_status import has_experiments_complete_marker, has_frozen_results_manifest  # noqa: E402
from finalize_submission import require_no_placeholders  # noqa: E402
from run_formal_when_ready import append_log, import_decision_if_available  # noqa: E402


def experiments_complete(project: Path) -> bool:
    return has_experiments_complete_marker(project)


def frozen_results_ready(project: Path) -> bool:
    return has_frozen_results_manifest(project)


def pipeline_complete(project: Path) -> bool:
    marker = project / "results" / "formal" / "pipeline_complete.json"
    if not marker.exists():
        return False
    try:
        with marker.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception:
        return False
    return (
        values.get("completed") is True
        and values.get("ready_for_dsp_submission") is True
        and values.get("target_journal") == "Digital Signal Processing"
    )


def supporting_documents_ready(project: Path, log: Path) -> bool:
    try:
        require_no_placeholders(
            [
                project / "manuscript" / "COVER_LETTER_TSP_TEMPLATE.md",
                project / "manuscript" / "REJECTION_DISCLOSURE_TEMPLATE.md",
            ]
        )
    except SystemExit as error:
        append_log(log, f"supporting documents not ready; waiting: {error}")
        return False
    return True


def launch_finalize(
    project: Path,
    locata_root: Path,
    external_baselines_root: Path,
    log: Path,
    dry_run: bool,
) -> None:
    command = [
        sys.executable,
        "scripts/finalize_submission.py",
        "--project",
        str(project),
        "--locata-root",
        str(locata_root),
        "--external-baselines-root",
        str(external_baselines_root),
    ]
    if dry_run:
        command.append("--dry-run")
    append_log(log, "launching final submission package")
    with (project / "results" / "finalize_submission.stdout.log").open(
        "a", encoding="utf-8"
    ) as stdout, (project / "results" / "finalize_submission.stderr.log").open(
        "a", encoding="utf-8"
    ) as stderr:
        subprocess.run(command, cwd=project, check=True, stdout=stdout, stderr=stderr)
    append_log(log, "final submission package finished")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Finalize the submission once experiments and decision text are ready."
    )
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument(
        "--external-baselines-root",
        type=Path,
        default=Path(r"D:\research_dependencies\gcpr_baselines"),
    )
    parser.add_argument(
        "--decision-inbox",
        type=Path,
        default=Path.home() / "Desktop" / "AppliedSciences_decision_paste_here.txt",
    )
    parser.add_argument("--poll-seconds", type=int, default=600)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    log = project / "results" / "finalize_watcher.log"
    while True:
        if pipeline_complete(project):
            append_log(log, "pipeline already complete; watcher exiting")
            return
        experiments = experiments_complete(project)
        if not experiments:
            append_log(log, "waiting experiments_complete=False")
            if args.once:
                return
            time.sleep(args.poll_seconds)
            continue
        frozen = frozen_results_ready(project)
        if not frozen:
            append_log(log, "waiting frozen_results_manifest=False")
            if args.once:
                return
            time.sleep(args.poll_seconds)
            continue
        decision = import_decision_if_available(project, args.decision_inbox, log)
        supporting = supporting_documents_ready(project, log)
        if experiments and frozen and decision and has_verbatim_decision(project) and supporting:
            launch_finalize(
                project,
                args.locata_root.resolve(),
                args.external_baselines_root.resolve(),
                log,
                args.dry_run,
            )
            return
        append_log(
            log,
            "waiting "
            f"experiments_complete={experiments} "
            f"frozen_results_manifest={frozen} "
            f"decision_ready={decision} "
            f"supporting_ready={supporting}",
        )
        if args.once:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
