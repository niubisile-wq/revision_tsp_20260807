from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import io
import json
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import formal_status  # noqa: E402
import write_status_report  # noqa: E402


BACKGROUND_TASKS = {
    "locata_dev_downloader": ["curl_locata_resume.py", "--part dev"],
    "locata_eval_downloader": ["curl_locata_resume.py", "--part eval"],
    "locata_dev_parallel_downloader": ["download_locata.py", "--part dev"],
    "locata_eval_parallel_downloader": ["download_locata.py", "--part eval"],
    "locata_watchdog": ["watch_locata_download.py"],
    "formal_experiment_watcher": ["run_formal_when_ready.py"],
    "freeze_watcher": ["freeze_when_ready.py"],
    "finalize_watcher": ["finalize_when_ready.py"],
}

LEGACY_REQUIRED_TASKS = {
    "locata_dev_downloader",
    "locata_eval_downloader",
    "locata_watchdog",
    "formal_experiment_watcher",
    "finalize_watcher",
}

TASK_ALIASES = {
    "locata_dev_downloader": ("locata_dev_downloader", "locata_dev_parallel_downloader"),
    "locata_eval_downloader": ("locata_eval_downloader", "locata_eval_parallel_downloader"),
}


def collect_status(project: Path, locata_root: Path, decision_inbox: Path) -> dict[str, object]:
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
    original = sys.argv
    output = io.StringIO()
    try:
        sys.argv = [
            "formal_status.py",
            "--project",
            str(project),
            "--locata-root",
            str(locata_root),
            "--decision-inbox",
            str(decision_inbox),
        ]
        with contextlib.redirect_stdout(output):
            formal_status.main()
    finally:
        sys.argv = original
    return json.loads(output.getvalue())


def process_command(process: object) -> str:
    if isinstance(process, str):
        return process
    if isinstance(process, dict):
        command = process.get("CommandLine", "")
        return command if isinstance(command, str) else ""
    return ""


def matching_task_names(command: str) -> set[str]:
    return {
        name
        for name, needles in BACKGROUND_TASKS.items()
        if all(needle in command for needle in needles)
    }


def collapse_python_launcher_children(processes: list[object]) -> list[object]:
    """Count a venv launcher and its child base-python process as one logical task."""
    process_by_id = {
        process.get("ProcessId"): process
        for process in processes
        if isinstance(process, dict) and process.get("ProcessId") is not None
    }
    collapsed: list[object] = []
    for process in processes:
        if not isinstance(process, dict):
            collapsed.append(process)
            continue
        parent = process_by_id.get(process.get("ParentProcessId"))
        if parent and matching_task_names(process_command(parent)) & matching_task_names(
            process_command(process)
        ):
            continue
        collapsed.append(process)
    return collapsed


def summarize_background_processes(processes: list[object]) -> dict[str, object]:
    logical_processes = collapse_python_launcher_children(processes)
    command_lines = [process_command(process) for process in logical_processes]
    tasks: dict[str, dict[str, object]] = {}
    for name, needles in BACKGROUND_TASKS.items():
        matches = [
            command
            for command in command_lines
            if all(needle in command for needle in needles)
        ]
        tasks[name] = {
            "running": bool(matches),
            "count": len(matches),
        }
    return {
        "checked": True,
        "raw_matching_python_processes": len(processes),
        "total_matching_python_processes": len(logical_processes),
        "tasks": tasks,
        "all_required_running": all(
            tasks[name]["running"] for name in LEGACY_REQUIRED_TASKS if name in tasks
        ),
    }


def collect_background_processes() -> dict[str, object]:
    if platform.system() != "Windows":
        return {
            "checked": False,
            "reason": "background process collection is implemented for Windows PowerShell",
        }
    command = (
        "Get-CimInstance Win32_Process -Filter \"name = 'python.exe'\" | "
        "Where-Object { "
        "$_.CommandLine -like '*curl_locata_resume.py*' -or "
        "$_.CommandLine -like '*download_locata.py*' -or "
        "$_.CommandLine -like '*watch_locata_download.py*' -or "
        "$_.CommandLine -like '*run_formal_when_ready.py*' -or "
        "$_.CommandLine -like '*freeze_when_ready.py*' -or "
        "$_.CommandLine -like '*finalize_when_ready.py*' "
        "} | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Depth 3"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        return {
            "checked": False,
            "reason": (result.stderr or result.stdout).strip(),
        }
    text = result.stdout.strip()
    if not text:
        return summarize_background_processes([])
    try:
        processes = json.loads(text)
    except json.JSONDecodeError:
        processes = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if isinstance(processes, dict):
        processes = [processes]
    if not isinstance(processes, list):
        processes = []
    return summarize_background_processes(processes)


def required_background_tasks(status: dict[str, object], *, include_finalize: bool = True) -> list[str]:
    stage = status.get("locata_stage", {})
    parts = stage.get("parts", {}) if isinstance(stage, dict) else {}
    dev = parts.get("dev", {}) if isinstance(parts, dict) else {}
    eval_part = parts.get("eval", {}) if isinstance(parts, dict) else {}
    required: list[str] = []
    if not isinstance(dev, dict) or dev.get("stage") not in {
        "extracted",
        "downloaded_waiting_extract",
    }:
        required.append("locata_dev_downloader")
    if not isinstance(eval_part, dict) or eval_part.get("stage") not in {
        "extracted",
        "downloaded_waiting_extract",
    }:
        required.append("locata_eval_downloader")
    if stage.get("overall") != "ready" if isinstance(stage, dict) else True:
        required.append("locata_watchdog")
    if status.get("ready_for_experiment_delivery") is not True:
        required.append("formal_experiment_watcher")
    if (
        status.get("ready_for_experiment_delivery") is True
        and status.get("ready_for_writing") is not True
    ):
        required.append("freeze_watcher")
    if include_finalize and status.get(
        "ready_for_dsp_submission",
        status.get("ready_for_tsp_submission"),
    ) is not True:
        required.append("finalize_watcher")
    return required


def apply_required_background_tasks(
    background: dict[str, object], status: dict[str, object], *, include_finalize: bool = True
) -> dict[str, object]:
    required = required_background_tasks(status, include_finalize=include_finalize)
    tasks = background.get("tasks", {})
    if not isinstance(tasks, dict):
        tasks = {}
    missing: list[str] = []
    for name in required:
        alternatives = TASK_ALIASES.get(name, (name,))
        if name == "locata_watchdog":
            parallel_running = any(
                isinstance(tasks.get(candidate), dict) and tasks[candidate].get("running") is True
                for candidate in (
                    "locata_dev_parallel_downloader",
                    "locata_eval_parallel_downloader",
                )
            )
            if parallel_running:
                continue
        if not any(
            isinstance(tasks.get(candidate), dict) and tasks[candidate].get("running") is True
            for candidate in alternatives
        ):
            missing.append(name)
    background["required_tasks"] = required
    background["missing_required_tasks"] = missing
    background["all_required_running"] = not missing
    return background


def compact_history_entry(status: dict[str, object]) -> dict[str, object]:
    locata_total = status.get("locata_total_progress", {})
    locata_progress = status.get("locata_progress", {})
    storage = status.get("storage", {})
    storage_projection = status.get("storage_projection", {})
    background = status.get("background_processes", {})
    download_rate = status.get("download_rate", {})
    locata_stage = status.get("locata_stage", {})
    if not isinstance(locata_total, dict):
        locata_total = {}
    if not isinstance(locata_progress, dict):
        locata_progress = {}
    if not isinstance(storage, dict):
        storage = {}
    if not isinstance(storage_projection, dict):
        storage_projection = {}
    if not isinstance(background, dict):
        background = {}
    if not isinstance(download_rate, dict):
        download_rate = {}
    if not isinstance(locata_stage, dict):
        locata_stage = {}
    locata_storage = storage.get("locata", {})
    if not isinstance(locata_storage, dict):
        locata_storage = {}
    dev_progress = locata_progress.get("dev")
    if not isinstance(dev_progress, dict):
        dev_progress = {}
    eval_progress = locata_progress.get("eval")
    if not isinstance(eval_progress, dict):
        eval_progress = {}
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ready_for_experiment_delivery": status.get("ready_for_experiment_delivery", False),
        "ready_for_tsp_submission": status.get("ready_for_tsp_submission", False),
        "ready_for_dsp_submission": status.get(
            "ready_for_dsp_submission",
            status.get("ready_for_tsp_submission", False),
        ),
        "locata_stage": locata_stage.get("overall"),
        "dev_stage": ((locata_stage.get("parts") or {}).get("dev") or {}).get("stage"),
        "eval_stage": ((locata_stage.get("parts") or {}).get("eval") or {}).get("stage"),
        "locata_bytes": locata_total.get("bytes"),
        "locata_percent": locata_total.get("percent"),
        "locata_remaining_bytes": locata_total.get("remaining_bytes"),
        "locata_remaining": locata_total.get("remaining"),
        "eta_hours": download_rate.get("eta_hours"),
        "dev_bytes": dev_progress.get("bytes"),
        "dev_percent": dev_progress.get("percent"),
        "eval_bytes": eval_progress.get("bytes"),
        "eval_percent": eval_progress.get("percent"),
        "locata_free_bytes": locata_storage.get("free_bytes"),
        "locata_free": locata_storage.get("free"),
        "projected_free_after_download_bytes": storage_projection.get(
            "projected_free_after_download_bytes"
        ),
        "projected_free_after_download": storage_projection.get(
            "projected_free_after_download"
        ),
        "background_all_required_running": background.get("all_required_running"),
    }


def append_history(path: Path, status: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = compact_history_entry(status)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_history(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            entries.append(value)
    return entries


def history_trend(entries: list[dict[str, object]]) -> dict[str, object]:
    usable = [
        entry
        for entry in entries
        if isinstance(entry.get("locata_bytes"), int)
        and isinstance(entry.get("timestamp"), str)
    ]
    if len(usable) < 2:
        return {
            "available": False,
            "reason": "need at least two byte-level history entries",
        }
    first = usable[-2]
    last = usable[-1]
    use_eval_bytes = (
        first.get("dev_stage") == "extracted"
        and last.get("dev_stage") == "extracted"
        and isinstance(first.get("eval_bytes"), int)
        and isinstance(last.get("eval_bytes"), int)
    )
    try:
        start = datetime.fromisoformat(str(first["timestamp"]))
        end = datetime.fromisoformat(str(last["timestamp"]))
    except ValueError:
        return {"available": False, "reason": "history timestamps are invalid"}
    seconds = (end - start).total_seconds()
    byte_delta = (
        int(last["eval_bytes"]) - int(first["eval_bytes"])
        if use_eval_bytes
        else int(last["locata_bytes"]) - int(first["locata_bytes"])
    )
    if seconds <= 0 or byte_delta < 0:
        return {"available": False, "reason": "history window is not increasing"}
    percent_delta = None
    if use_eval_bytes and isinstance(first.get("eval_percent"), (int, float)) and isinstance(
        last.get("eval_percent"), (int, float)
    ):
        percent_delta = round(float(last["eval_percent"]) - float(first["eval_percent"]), 3)
    elif isinstance(first.get("locata_percent"), (int, float)) and isinstance(
        last.get("locata_percent"), (int, float)
    ):
        percent_delta = round(float(last["locata_percent"]) - float(first["locata_percent"]), 3)
    bytes_per_second = byte_delta / seconds
    return {
        "available": True,
        "window_seconds": int(seconds),
        "byte_delta": byte_delta,
        "downloaded_delta": formal_status.byte_size(byte_delta),
        "bytes_per_second": int(bytes_per_second),
        "mb_per_second": round(bytes_per_second / 1_000_000, 3),
        "percent_delta": percent_delta,
        "from": first["timestamp"],
        "to": last["timestamp"],
    }


def history_download_rate(status: dict[str, object], trend: dict[str, object]) -> dict[str, object]:
    if trend.get("available") is not True:
        return {}
    bytes_per_second = trend.get("bytes_per_second")
    if not isinstance(bytes_per_second, int) or bytes_per_second <= 0:
        return {}
    remaining = ((status.get("locata_total_progress") or {}).get("remaining_bytes"))
    if not isinstance(remaining, int) or remaining < 0:
        return {}
    eta_seconds = int(remaining / bytes_per_second) if bytes_per_second else 0
    return {
        "available": True,
        "source": "status_history",
        "bytes_per_second": bytes_per_second,
        "mb_per_second": round(bytes_per_second / 1_000_000, 3),
        "eta_seconds": eta_seconds,
        "eta_hours": round(eta_seconds / 3600, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refresh both machine-readable and readable submission status files."
    )
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument(
        "--decision-inbox",
        type=Path,
        default=Path.home() / "Desktop" / "AppliedSciences_decision_paste_here.txt",
    )
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--history-output", type=Path, default=None)
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument(
        "--experiments-only",
        action="store_true",
        help="Require only experiment-delivery background tasks, not final submission packaging.",
    )
    args = parser.parse_args()
    project = args.project.resolve()
    json_output = args.json_output or project / "results" / "current_status.json"
    markdown_output = args.markdown_output or project / "results" / "current_status.md"
    history_output = args.history_output or project / "results" / "status_history.jsonl"
    status = collect_status(project, args.locata_root.resolve(), args.decision_inbox)
    status["ready_for_dsp_submission"] = status.get(
        "ready_for_dsp_submission",
        status.get("ready_for_tsp_submission", False),
    )
    status["background_processes"] = apply_required_background_tasks(
        collect_background_processes(), status, include_finalize=not args.experiments_only
    )
    history_entries = read_history(history_output)
    current_history_entry = compact_history_entry(status)
    status["history_trend"] = history_trend([*history_entries, current_history_entry])
    current_rate = status.get("download_rate", {})
    if (
        not isinstance(current_rate, dict)
        or current_rate.get("available") is False
        or "eta_seconds" not in current_rate
    ):
        history_rate = history_download_rate(status, status["history_trend"])
        if history_rate:
            status["download_rate"] = history_rate
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(status, indent=2, ensure_ascii=True), encoding="utf-8")
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.write_text(write_status_report.render_report(status), encoding="utf-8")
    if not args.no_history:
        history_output.parent.mkdir(parents=True, exist_ok=True)
        with history_output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(current_history_entry, ensure_ascii=True) + "\n")
    print(f"wrote {json_output}")
    print(f"wrote {markdown_output}")
    if not args.no_history:
        print(f"appended {history_output}")


if __name__ == "__main__":
    main()
