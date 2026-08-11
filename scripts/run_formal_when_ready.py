from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_submission import has_locata_manifest, has_verbatim_decision  # noqa: E402
from experiment_status import has_experiments_complete_marker  # noqa: E402


THREAD_LIMIT_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def child_environment() -> dict[str, str]:
    env = os.environ.copy()
    for name, value in THREAD_LIMIT_ENV.items():
        env[name] = value
    return env


def timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{timestamp()} {message}\n")


def locata_ready(root: Path) -> bool:
    manifest = root / "dataset_manifest.json"
    if not manifest.exists():
        return False
    try:
        with manifest.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception:
        return False
    specifications = has_locata_manifest.__globals__.get("LOCATA_SPECS", {})
    required_tasks = has_locata_manifest.__globals__.get("LOCATA_TASKS", {1, 3, 4, 5, 6})
    required_eval_arrays = has_locata_manifest.__globals__.get(
        "LOCATA_EVAL_ARRAYS",
        {"benchmark2", "dicit", "eigenmike", "dummy"},
    )
    for part, expected in specifications.items():
        name = str(part).removesuffix(".zip")
        archive = root / str(part)
        entry = values.get(name, {})
        if entry.get("verified") is not True:
            return False
        if entry.get("md5") != expected["md5"]:
            return False
        if not archive.exists() or archive.stat().st_size != expected["size"]:
            return False
        if not (root / name).is_dir():
            return False
        extraction = entry.get("extraction")
        if not isinstance(extraction, dict):
            return False
        positive_fields = (
            "file_count",
            "recording_count",
            "wav_files",
            "required_time_files",
            "position_files",
        )
        if any(int(extraction.get(field, 0) or 0) <= 0 for field in positive_fields):
            return False
        if not extraction.get("tasks") or not extraction.get("arrays") or not extraction.get("channel_counts"):
            return False
        observed_tasks = {int(task) for task in extraction.get("tasks", [])}
        if set(required_tasks) - observed_tasks:
            return False
        if str(part) == "eval.zip":
            observed_arrays = {str(array).lower() for array in extraction.get("arrays", [])}
            if set(required_eval_arrays) - observed_arrays:
                return False
        if extraction.get("missing_files"):
            return False
    return True


def decision_ready(project: Path) -> bool:
    return has_verbatim_decision(project)


def import_decision_if_available(project: Path, inbox: Path | None, log: Path) -> bool:
    if decision_ready(project):
        return True
    if not inbox or not inbox.exists():
        return False
    text = inbox.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
    if "DECISION_TEXT_PLACEHOLDER" in text or text.startswith("Paste the complete"):
        append_log(log, f"decision inbox still contains placeholder text: {inbox}")
        return False
    if len(text) < 200:
        append_log(log, f"decision inbox exists but is too short: {inbox}")
        return False
    lowered = text.lower()
    if "applied sciences" not in lowered or "decision" not in lowered:
        append_log(log, f"decision inbox lacks required terms: {inbox}")
        return False
    manuscript = project / "manuscript"
    manuscript.mkdir(parents=True, exist_ok=True)
    destination = manuscript / "applied_sciences_decision_verbatim.txt"
    destination.write_text(text + "\n", encoding="utf-8")
    metadata = {
        "source": str(inbox),
        "destination": str(destination),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "characters": len(text),
        "imported_by": "run_formal_when_ready.py",
    }
    with (manuscript / "applied_sciences_decision_metadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(metadata, stream, indent=2)
    append_log(log, f"imported Applied Sciences decision from inbox: {inbox}")
    return True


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


def experiments_complete(project: Path) -> bool:
    return has_experiments_complete_marker(project)


def write_experiment_status(project: Path, locata_root: Path) -> None:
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


def torch_runtime_ready(project: Path, device: str, log: Path) -> bool:
    probe = "import torch\n"
    if device == "cuda":
        probe += "raise SystemExit(0 if torch.cuda.is_available() else 2)\n"
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=project,
        check=False,
        env=child_environment(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode == 0:
        return True
    reason = (result.stderr or result.stdout).strip().replace("\r\n", " ")
    if not reason:
        reason = f"probe exited with code {result.returncode}"
    append_log(log, f"torch runtime not ready for device={device}; waiting: {reason[:500]}")
    return False


def storage_ready(project: Path, locata_root: Path, minimum_free_gb: float, log: Path) -> bool:
    minimum = int(minimum_free_gb * 1_000_000_000)
    checked_roots = {project.anchor: project, locata_root.anchor: locata_root}
    for path in checked_roots.values():
        free = shutil.disk_usage(path).free
        if free < minimum:
            append_log(
                log,
                "storage not ready; waiting: "
                f"{path.anchor} has {free / 1e9:.1f} GB free, "
                f"requires at least {minimum_free_gb:.1f} GB",
            )
            return False
    return True


def launch_formal_pipeline(
    project: Path,
    locata_root: Path,
    external_baselines_root: Path,
    device: str,
    experiments_only: bool,
    log: Path,
) -> bool:
    command = [
        sys.executable,
        "scripts/run_formal_pipeline.py",
        "--project",
        str(project),
        "--locata-root",
        str(locata_root),
        "--external-baselines-root",
        str(external_baselines_root),
        "--device",
        device,
    ]
    if experiments_only:
        command.append("--experiments-only")
    launched_at = timestamp()
    with (project / "results" / "formal_pipeline.stdout.log").open(
        "a", encoding="utf-8"
    ) as stdout, (project / "results" / "formal_pipeline.stderr.log").open(
        "a", encoding="utf-8"
    ) as stderr:
        stdout.write(f"\n===== formal pipeline attempt {launched_at} =====\n")
        stdout.write(" ".join(command) + "\n")
        stdout.flush()
        stderr.write(f"\n===== formal pipeline attempt {launched_at} =====\n")
        stderr.flush()
        result = subprocess.run(
            command,
            cwd=project,
            check=False,
            stdout=stdout,
            stderr=stderr,
            env=child_environment(),
        )
    attempts = project / "results" / "formal_pipeline_attempts.jsonl"
    with attempts.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "launched_at": launched_at,
                    "finished_at": timestamp(),
                    "returncode": result.returncode,
                    "experiments_only": experiments_only,
                    "device": device,
                    "command": command,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    if result.returncode != 0:
        append_log(log, f"formal pipeline failed with exit code {result.returncode}; will retry")
        return False
    append_log(log, "formal pipeline finished")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the formal pipeline once prerequisites are ready.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument(
        "--external-baselines-root",
        type=Path,
        default=Path(r"D:\research_dependencies\gcpr_baselines"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--poll-seconds", type=int, default=600)
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=8.0,
        help="Minimum free space required on project and LOCATA drives before launching the formal pipeline.",
    )
    parser.add_argument(
        "--decision-inbox",
        type=Path,
        default=Path.home() / "Desktop" / "AppliedSciences_decision_paste_here.txt",
    )
    parser.add_argument(
        "--experiments-only",
        action="store_true",
        help="Launch experiments as soon as LOCATA is ready; do not wait for rejection-letter material.",
    )
    parser.add_argument("--once", action="store_true", help="Check once, then exit if prerequisites are missing.")
    args = parser.parse_args()
    project = args.project.resolve()
    log = project / "results" / "formal_watcher.log"
    while True:
        if args.experiments_only and experiments_complete(project):
            append_log(log, "experiments already complete; watcher exiting")
            return
        if pipeline_complete(project):
            append_log(log, "pipeline already complete; watcher exiting")
            return
        locata = locata_ready(args.locata_root)
        if args.experiments_only and not locata:
            write_experiment_status(project, args.locata_root)
        decision = True if args.experiments_only else import_decision_if_available(project, args.decision_inbox, log)
        if locata and decision:
            if not storage_ready(project, args.locata_root, args.min_free_gb, log):
                if args.once:
                    return
                time.sleep(args.poll_seconds)
                continue
            if not torch_runtime_ready(project, args.device, log):
                if args.once:
                    return
                time.sleep(args.poll_seconds)
                continue
            mode = "experiments-only" if args.experiments_only else "full submission"
            append_log(log, f"prerequisites ready; launching {mode} pipeline")
            if launch_formal_pipeline(
                project,
                args.locata_root,
                args.external_baselines_root,
                args.device,
                args.experiments_only,
                log,
            ):
                return
            if args.once:
                return
            time.sleep(args.poll_seconds)
            continue
        if args.experiments_only:
            append_log(
                log,
                f"waiting locata_ready={locata} decision_required=False mode=experiments-only",
            )
        else:
            append_log(log, f"waiting locata_ready={locata} decision_ready={decision}")
        if args.once:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
