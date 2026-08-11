from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_status import has_experiments_complete_marker, has_frozen_results_manifest  # noqa: E402


def timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{timestamp()} {message}\n")


def frozen(project: Path) -> bool:
    return has_frozen_results_manifest(project)


def experiments_complete(project: Path) -> bool:
    return has_experiments_complete_marker(project)


def refresh_experiment_status(project: Path, locata_root: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "scripts/experiment_status.py",
            "--project",
            str(project),
            "--locata-root",
            str(locata_root),
        ],
        cwd=project,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def launch_freeze(project: Path, locata_root: Path, log: Path) -> bool:
    command = [
        sys.executable,
        "scripts/freeze_experiment_results.py",
        "--project",
        str(project),
        "--locata-root",
        str(locata_root),
    ]
    append_log(log, "launching experiment result freeze")
    with (project / "results" / "freeze_experiment_results.stdout.log").open(
        "a", encoding="utf-8"
    ) as stdout, (project / "results" / "freeze_experiment_results.stderr.log").open(
        "a", encoding="utf-8"
    ) as stderr:
        result = subprocess.run(command, cwd=project, check=False, stdout=stdout, stderr=stderr)
    if result.returncode != 0:
        append_log(log, f"experiment result freeze failed with exit code {result.returncode}; will retry")
        return False
    append_log(log, "experiment result freeze finished")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze formal experiment results once the experiment-delivery gate is satisfied."
    )
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument("--poll-seconds", type=int, default=600)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    locata_root = args.locata_root.resolve()
    log = project / "results" / "freeze_watcher.log"
    while True:
        if frozen(project):
            append_log(log, "frozen result manifest already exists; watcher exiting")
            return
        refresh_experiment_status(project, locata_root)
        if experiments_complete(project):
            if launch_freeze(project, locata_root, log):
                return
        else:
            append_log(log, "waiting experiments_complete=False")
        if args.once:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
