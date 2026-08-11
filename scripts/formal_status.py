from __future__ import annotations

import argparse
from datetime import datetime
import json
import re
import shutil
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
LOCATA_SIZES = {"dev.zip": 6_207_354_195, "eval.zip": 13_045_105_034}
LOCATA_MD5 = {
    "dev": "d5a5417c3f6b2ed0e43581dd06f504e6",
    "eval": "46709713350bc16c106e788920d30a8b",
}
LOCATA_EXTRACT_FREE_BYTES = 52_000_000_000
LOCATA_PART_EXTRACT_FREE_BYTES = {"dev": 18_000_000_000, "eval": 35_000_000_000}
PIPELINE_MIN_FREE_BYTES = 8_000_000_000
SUPPORTING_DOCUMENTS = {
    "cover_letter": "manuscript/COVER_LETTER_TSP_TEMPLATE.md",
    "rejection_disclosure": "manuscript/REJECTION_DISCLOSURE_TEMPLATE.md",
}
SUPPORTING_PLACEHOLDER_MARKERS = (
    "[Insert",
    "[final title]",
    "[Corresponding author]",
    "[insert exact date]",
    "[insert identifier]",
)
REQUIRED_LOCATA_TASKS = {1, 3, 4, 5, 6}
REQUIRED_EVAL_ARRAYS = {"benchmark2", "dicit", "eigenmike", "dummy"}


def effective_protocol_status(project: Path) -> dict[str, object]:
    path = project / "results" / "formal" / "tsp_protocol.effective.yaml"
    status: dict[str, object] = {
        "path": str(path),
        "exists": path.exists(),
        "ready": False,
        "issues": [],
    }
    if not path.exists():
        status["issues"] = ["effective protocol file is missing"]
        return status
    try:
        with path.open("r", encoding="utf-8") as stream:
            values = yaml.safe_load(stream) or {}
    except Exception as error:
        status["issues"] = [f"effective protocol is unreadable: {error}"]
        return status
    data = values.get("data", {}) if isinstance(values, dict) else {}
    submission = values.get("submission_gate", {}) if isinstance(values, dict) else {}
    tasks = data.get("tasks", []) if isinstance(data, dict) else []
    eval_arrays = data.get("eval_arrays", []) if isinstance(data, dict) else []
    task_set = set(tasks if isinstance(tasks, list) else [])
    eval_array_set = set(eval_arrays if isinstance(eval_arrays, list) else [])
    issues: list[str] = []
    if 2 in task_set:
        issues.append("effective protocol still includes LOCATA task 2, which is excluded from the locked formal scope")
    if REQUIRED_LOCATA_TASKS - task_set:
        issues.append("effective protocol is missing required LOCATA tasks")
    if eval_array_set != REQUIRED_EVAL_ARRAYS:
        issues.append("effective protocol does not require benchmark2/dicit/eigenmike/dummy eval arrays")
    if submission.get("fallback_journal") != "Digital Signal Processing":
        issues.append("effective protocol fallback journal is not Digital Signal Processing")
    status.update(
        {
            "tasks": tasks,
            "eval_arrays": eval_arrays,
            "fallback_journal": submission.get("fallback_journal"),
            "ready": not issues,
            "issues": issues,
        }
    )
    return status


def file_size(path: Path) -> str:
    if not path.exists():
        return "missing"
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{path.stat().st_size} B"


def byte_size(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def storage_status(path: Path) -> dict[str, int | str]:
    checked = path
    while not checked.exists() and checked.parent != checked:
        checked = checked.parent
    usage = shutil.disk_usage(checked)
    return {
        "root": checked.anchor,
        "checked_path": str(checked),
        "free_bytes": usage.free,
        "free": byte_size(usage.free),
    }


def download_rate_status(
    log_path: Path,
    remaining_bytes: int,
    now: datetime | None = None,
    max_age_seconds: int = 900,
) -> dict[str, float | int | str]:
    if not log_path.exists():
        return {}
    pattern = re.compile(
        r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}) "
        r"(?P<part>dev|eval) (?:progress|complete) size=(?P<size>\d+)"
    )
    samples: list[tuple[datetime, str, int]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        samples.append(
            (
                datetime.fromisoformat(match.group("timestamp")),
                match.group("part"),
                int(match.group("size")),
            )
        )
    if len(samples) < 4:
        return {}
    latest_sample_at = max(timestamp for timestamp, _, _ in samples)
    now = now or datetime.now()
    age_seconds = (now - latest_sample_at).total_seconds()
    if age_seconds > max_age_seconds:
        return {
            "available": False,
            "reason": (
                "latest watchdog rate sample is stale "
                f"({int(age_seconds)} seconds old)"
            ),
            "latest_sample_at": latest_sample_at.isoformat(timespec="seconds"),
            "age_seconds": int(age_seconds),
        }
    recent = samples[-8:]
    rates = []
    for part in ("dev", "eval"):
        part_samples = [(timestamp, size) for timestamp, name, size in recent if name == part]
        if len(part_samples) < 2:
            continue
        first_time, first_size = part_samples[0]
        last_time, last_size = part_samples[-1]
        seconds = (last_time - first_time).total_seconds()
        if seconds > 0 and last_size > first_size:
            rates.append((last_size - first_size) / seconds)
    if not rates:
        return {}
    bytes_per_second = sum(rates)
    eta_seconds = int(remaining_bytes / bytes_per_second) if bytes_per_second > 0 else 0
    return {
        "bytes_per_second": int(bytes_per_second),
        "mb_per_second": round(bytes_per_second / 1_000_000, 3),
        "eta_seconds": eta_seconds,
        "eta_hours": round(eta_seconds / 3600, 2),
    }


def download_health_status(
    log_path: Path,
    locata_root: Path | None = None,
    now: datetime | None = None,
    stall_seconds: int = 1800,
) -> dict[str, dict[str, int | str | bool | None]]:
    now = now or datetime.now()
    pattern = re.compile(
        r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}) "
        r"(?P<part>dev|eval) (?P<event>progress|waiting|stalled|complete) "
        r"size=(?P<size>\d+)"
    )
    status: dict[str, dict[str, int | str | bool | None]] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = pattern.match(line.strip())
            if not match:
                continue
            timestamp = datetime.fromisoformat(match.group("timestamp"))
            part = match.group("part")
            event = match.group("event")
            entry = status.setdefault(
                part,
                {
                    "last_event": None,
                    "last_event_at": None,
                    "last_progress_at": None,
                    "seconds_since_progress": None,
                    "seconds_until_stall": None,
                    "stalled": False,
                    "size": 0,
                },
            )
            entry["last_event"] = event
            entry["last_event_at"] = timestamp.isoformat(timespec="seconds")
            entry["size"] = int(match.group("size"))
            if event in {"progress", "complete"}:
                entry["last_progress_at"] = timestamp.isoformat(timespec="seconds")
                entry["stalled"] = False
            if event == "stalled":
                entry["stalled"] = True
    if locata_root:
        for part in ("dev", "eval"):
            archive = locata_root / f"{part}.zip"
            partial = locata_root / f"{part}.zip.part"
            segments = locata_root / f"{part}.zip.segments"
            event = "progress"
            latest: float | None = None
            size = 0
            if archive.exists():
                size = archive.stat().st_size
                latest = archive.stat().st_mtime
                event = "complete" if size == LOCATA_SIZES[f"{part}.zip"] else "progress"
            elif partial.exists():
                size = partial.stat().st_size
                latest = partial.stat().st_mtime
            elif segments.exists():
                segment_files = list(segments.glob("*.part"))
                size = sum(segment.stat().st_size for segment in segment_files)
                if segment_files:
                    latest = max(segment.stat().st_mtime for segment in segment_files)
            if latest is None:
                continue
            timestamp = datetime.fromtimestamp(latest)
            entry = status.setdefault(
                part,
                {
                    "last_event": None,
                    "last_event_at": None,
                    "last_progress_at": None,
                    "seconds_since_progress": None,
                    "seconds_until_stall": None,
                    "stalled": False,
                    "size": 0,
                },
            )
            if int(entry.get("size") or 0) <= size:
                entry["last_event"] = event
                entry["last_event_at"] = timestamp.isoformat(timespec="seconds")
                entry["last_progress_at"] = timestamp.isoformat(timespec="seconds")
                entry["stalled"] = False
                entry["size"] = size
    for entry in status.values():
        progress_at = entry.get("last_progress_at")
        if progress_at:
            seconds = int((now - datetime.fromisoformat(str(progress_at))).total_seconds())
            entry["seconds_since_progress"] = max(seconds, 0)
            if seconds >= stall_seconds and entry.get("last_event") != "complete":
                entry["stalled"] = True
                entry["seconds_until_stall"] = 0
            else:
                entry["seconds_until_stall"] = max(stall_seconds - seconds, 0)
    return status


def watchdog_trend_status(
    log_path: Path,
    now: datetime | None = None,
    max_age_seconds: int = 900,
) -> dict[str, object]:
    if not log_path.exists():
        return {"available": False, "reason": "watchdog log is missing"}
    pattern = re.compile(
        r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}) "
        r"(?P<part>dev|eval) (?:progress|complete) size=(?P<size>\d+)"
    )
    samples: dict[datetime, dict[str, int]] = {}
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        timestamp = datetime.fromisoformat(match.group("timestamp"))
        samples.setdefault(timestamp, {})[match.group("part")] = int(match.group("size"))
    complete = [
        (timestamp, parts)
        for timestamp, parts in sorted(samples.items())
        if {"dev", "eval"}.issubset(parts)
    ]
    if len(complete) < 2:
        return {
            "available": False,
            "reason": "need at least two complete watchdog progress samples",
        }
    start_time, start_parts = complete[-2]
    end_time, end_parts = complete[-1]
    now = now or datetime.now()
    age_seconds = (now - end_time).total_seconds()
    if age_seconds > max_age_seconds:
        return {
            "available": False,
            "reason": (
                "latest watchdog sample is stale "
                f"({int(age_seconds)} seconds old)"
            ),
            "latest_sample_at": end_time.isoformat(timespec="seconds"),
            "age_seconds": int(age_seconds),
        }
    seconds = (end_time - start_time).total_seconds()
    start_total = start_parts["dev"] + start_parts["eval"]
    end_total = end_parts["dev"] + end_parts["eval"]
    byte_delta = end_total - start_total
    if seconds <= 0 or byte_delta < 0:
        return {"available": False, "reason": "watchdog sample window is not increasing"}
    bytes_per_second = byte_delta / seconds
    return {
        "available": True,
        "from": start_time.isoformat(timespec="seconds"),
        "to": end_time.isoformat(timespec="seconds"),
        "window_seconds": int(seconds),
        "byte_delta": byte_delta,
        "downloaded_delta": byte_size(byte_delta),
        "bytes_per_second": int(bytes_per_second),
        "mb_per_second": round(bytes_per_second / 1_000_000, 3),
        "dev_delta": byte_size(end_parts["dev"] - start_parts["dev"]),
        "eval_delta": byte_size(end_parts["eval"] - start_parts["eval"]),
    }


def storage_warnings(
    storage: dict[str, dict[str, int | str]],
    remaining_bytes: int,
    locata_progress: dict[str, dict[str, float | int | str]] | None = None,
) -> list[str]:
    warnings = []
    locata_free = int(storage["locata"]["free_bytes"])
    if locata_free < LOCATA_EXTRACT_FREE_BYTES:
        warnings.append(
            "LOCATA drive free space is below the downloader's 52 GB all-parts extract threshold"
        )
    if locata_progress:
        for part, required_free in LOCATA_PART_EXTRACT_FREE_BYTES.items():
            part_status = locata_progress.get(part, {})
            remaining_for_part = max(
                int(part_status.get("target_bytes", 0)) - int(part_status.get("bytes", 0)),
                0,
            )
            if locata_free - remaining_for_part < required_free:
                warnings.append(
                    f"LOCATA {part} download may finish with less than "
                    f"{required_free / 1e9:.0f} GB available for extraction"
                )
    if locata_free < remaining_bytes + PIPELINE_MIN_FREE_BYTES:
        warnings.append(
            "LOCATA drive may fall below the formal pipeline minimum free-space gate after download"
        )
    return warnings


def storage_projection(
    storage: dict[str, dict[str, int | str]],
    remaining_bytes: int,
    locata_progress: dict[str, dict[str, float | int | str]],
) -> dict[str, object]:
    locata_free = int(storage["locata"]["free_bytes"])
    projected_after_download = max(locata_free - remaining_bytes, 0)
    parts: dict[str, dict[str, object]] = {}
    for part, required_free in LOCATA_PART_EXTRACT_FREE_BYTES.items():
        part_status = locata_progress.get(part, {})
        remaining_for_part = max(
            int(part_status.get("target_bytes", 0)) - int(part_status.get("bytes", 0)),
            0,
        )
        projected_after_part_download = max(locata_free - remaining_for_part, 0)
        parts[part] = {
            "remaining_download_bytes": remaining_for_part,
            "remaining_download": byte_size(remaining_for_part),
            "required_extract_free_bytes": required_free,
            "required_extract_free": byte_size(required_free),
            "projected_free_after_part_download_bytes": projected_after_part_download,
            "projected_free_after_part_download": byte_size(projected_after_part_download),
            "extract_gate_expected_to_pass": projected_after_part_download >= required_free,
        }
    return {
        "current_free_bytes": locata_free,
        "current_free": byte_size(locata_free),
        "remaining_download_bytes": remaining_bytes,
        "remaining_download": byte_size(remaining_bytes),
        "projected_free_after_download_bytes": projected_after_download,
        "projected_free_after_download": byte_size(projected_after_download),
        "pipeline_min_free_bytes": PIPELINE_MIN_FREE_BYTES,
        "pipeline_min_free": byte_size(PIPELINE_MIN_FREE_BYTES),
        "pipeline_gate_expected_to_pass_after_download": projected_after_download
        >= PIPELINE_MIN_FREE_BYTES,
        "all_parts_extract_free_bytes": LOCATA_EXTRACT_FREE_BYTES,
        "all_parts_extract_free": byte_size(LOCATA_EXTRACT_FREE_BYTES),
        "all_parts_extract_threshold_currently_met": locata_free
        >= LOCATA_EXTRACT_FREE_BYTES,
        "parts": parts,
    }


def progress(path: Path, total: int) -> dict[str, float | int | str]:
    size = path.stat().st_size if path.exists() else 0
    return {
        "path": str(path),
        "bytes": size,
        "target_bytes": total,
        "percent": round(size / total * 100, 2) if total else 0.0,
    }


def segments_progress(path: Path, total: int) -> dict[str, float | int | str]:
    size = sum(segment.stat().st_size for segment in path.glob("*.part"))
    return {
        "path": str(path),
        "bytes": size,
        "target_bytes": total,
        "percent": round(size / total * 100, 2) if total else 0.0,
    }


def locata_part_progress(root: Path, part: str, total: int) -> dict[str, float | int | str]:
    archive = root / f"{part}.zip"
    partial = root / f"{part}.zip.part"
    segments = root / f"{part}.zip.segments"
    extracted = root / part
    if archive.exists():
        return progress(archive, total)
    if partial.exists():
        return progress(partial, total)
    if segments.exists():
        return segments_progress(segments, total)
    if extracted.exists():
        return {
            "path": str(extracted),
            "bytes": total,
            "target_bytes": total,
            "percent": 100.0,
        }
    return progress(archive, total)


def locata_stage_status(root: Path) -> dict[str, object]:
    manifest = root / "dataset_manifest.json"
    manifest_values: dict[str, object] = {}
    if manifest.exists():
        try:
            with manifest.open("r", encoding="utf-8") as stream:
                loaded = json.load(stream)
            manifest_values = loaded if isinstance(loaded, dict) else {}
        except Exception:
            manifest_values = {}
    parts: dict[str, dict[str, object]] = {}
    for part in ("dev", "eval"):
        archive = root / f"{part}.zip"
        partial = root / f"{part}.zip.part"
        segments = root / f"{part}.zip.segments"
        extracted = root / part
        extracting = root / f"{part}.extracting"
        expected_size = LOCATA_SIZES[f"{part}.zip"]
        archive_size_ok = archive.exists() and archive.stat().st_size == expected_size
        manifest_entry = manifest_values.get(part, {})
        manifest_md5_ok = (
            isinstance(manifest_entry, dict)
            and manifest_entry.get("verified") is True
            and manifest_entry.get("md5") == LOCATA_MD5[part]
        )
        extraction = manifest_entry.get("extraction") if isinstance(manifest_entry, dict) else None
        extraction_ready = False
        if isinstance(extraction, dict):
            positive_fields = (
                "file_count",
                "recording_count",
                "wav_files",
                "required_time_files",
                "position_files",
            )
            extraction_ready = (
                all(int(extraction.get(field, 0) or 0) > 0 for field in positive_fields)
                and bool(extraction.get("tasks"))
                and bool(extraction.get("arrays"))
                and bool(extraction.get("channel_counts"))
                and not extraction.get("missing_files")
            )
            observed_tasks = {int(task) for task in extraction.get("tasks", [])}
            if REQUIRED_LOCATA_TASKS - observed_tasks:
                extraction_ready = False
            if part == "eval":
                observed_arrays = {str(array).lower() for array in extraction.get("arrays", [])}
                if REQUIRED_EVAL_ARRAYS - observed_arrays:
                    extraction_ready = False
        segments_active = segments.exists() and any(segments.glob("*.part")) and not archive_size_ok
        if segments_active:
            stage = "downloading_replacement_archive"
        elif extracting.exists():
            stage = "extracting"
        elif extracted.exists() and archive_size_ok and manifest_md5_ok and extraction_ready:
            stage = "extracted"
        elif extracted.exists() and archive_size_ok and manifest_md5_ok:
            stage = "extracted_waiting_extraction_audit"
        elif extracted.exists() and archive_size_ok:
            stage = "extracted_waiting_verified_manifest"
        elif extracted.exists():
            stage = "extracted_unverified_archive"
        elif archive.exists():
            stage = "downloaded_waiting_extract" if archive_size_ok else "archive_size_invalid"
        elif partial.exists():
            stage = "downloading"
        else:
            stage = "missing"
        parts[part] = {
            "stage": stage,
            "archive_exists": archive.exists(),
            "archive_size_ok": archive_size_ok,
            "manifest_md5_ok": manifest_md5_ok,
            "extraction_ready": extraction_ready,
            "partial_exists": partial.exists(),
            "segments_exists": segments.exists(),
            "segments_active": segments_active,
            "extract_dir_exists": extracted.exists(),
            "extracting_dir_exists": extracting.exists(),
        }
    ready = manifest.exists() and all(
        part["extract_dir_exists"]
        and part["archive_size_ok"]
        and part["manifest_md5_ok"]
        and part["extraction_ready"]
        for part in parts.values()
    )
    if ready:
        overall = "ready"
    elif any(part["stage"] in {"downloading", "downloading_replacement_archive"} for part in parts.values()):
        overall = "downloading"
    elif all(part["extract_dir_exists"] for part in parts.values()):
        overall = "extracted_waiting_verified_archives"
    elif all(part["stage"] == "extracted" for part in parts.values()):
        overall = "extracted_waiting_manifest"
    elif any(part["stage"] == "downloaded_waiting_extract" for part in parts.values()):
        overall = "downloaded_waiting_extract"
    else:
        overall = "missing"
    return {
        "overall": overall,
        "manifest_exists": manifest.exists(),
        "parts": parts,
    }


def exists(project: Path, relative: str) -> bool:
    return (project / relative).exists()


def supporting_document_status(project: Path) -> dict[str, object]:
    documents: dict[str, dict[str, object]] = {}
    for name, relative in SUPPORTING_DOCUMENTS.items():
        path = project / relative
        markers: list[str] = []
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace")
            markers = [marker for marker in SUPPORTING_PLACEHOLDER_MARKERS if marker in text]
        documents[name] = {
            "path": str(path),
            "exists": path.exists(),
            "placeholders": markers,
            "ready": path.exists() and not markers,
        }
    return {
        "ready": all(document["ready"] for document in documents.values()),
        "documents": documents,
    }


def marker_status(path: Path) -> dict[str, object]:
    status: dict[str, object] = {
        "path": str(path),
        "exists": path.exists(),
        "completed": False,
    }
    if not path.exists():
        return status
    try:
        with path.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception as error:
        status["error"] = str(error)
        return status
    status.update(values)
    status["completed"] = values.get("completed") is True
    return status


def decision_inbox_status(path: Path) -> dict[str, object]:
    status: dict[str, object] = {
        "path": str(path),
        "exists": path.exists(),
        "ready_to_import": False,
    }
    if not path.exists():
        return status
    text = path.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n").strip()
    lowered = text.lower()
    missing_terms = [term for term in ("applied sciences", "decision") if term not in lowered]
    placeholder = "DECISION_TEXT_PLACEHOLDER" in text or text.startswith("Paste the complete")
    status.update(
        {
            "characters": len(text),
            "placeholder": placeholder,
            "too_short": len(text) < 200,
            "missing_terms": missing_terms,
            "ready_to_import": (not placeholder and len(text) >= 200 and not missing_terms),
        }
    )
    return status


def latest_training_progress(project: Path) -> dict[str, object]:
    progress_dir = project / "results" / "checkpoints" / "training_progress"
    if not progress_dir.is_dir():
        return {"available": False, "reason": "no training progress files"}
    candidates = sorted(
        progress_dir.glob("gcpr_seed_*_current.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return {"available": False, "reason": "no current training progress files"}
    current = candidates[0]
    try:
        with current.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception as error:
        return {
            "available": False,
            "reason": f"cannot read training progress: {error}",
            "path": str(current),
        }
    return {
        "available": True,
        "path": str(current),
        **values,
    }


def remaining_actions(status: dict[str, object]) -> list[dict[str, str]]:
    actions: list[dict[str, str]] = []
    checks = status.get("checks", {})
    if not isinstance(checks, dict):
        checks = {}
    decision_inbox = status.get("decision_inbox", {})
    if not isinstance(decision_inbox, dict):
        decision_inbox = {}
    supporting = status.get("supporting_documents", {})
    if not isinstance(supporting, dict):
        supporting = {}

    if not checks.get("locata_dataset_manifest"):
        actions.append(
            {
                "id": "locata_dataset",
                "owner": "automation",
                "action": "Finish LOCATA dev/eval downloads, extract both parts, and write the verified dataset manifest.",
            }
        )
    effective_protocol = status.get("effective_protocol", {})
    if isinstance(effective_protocol, dict) and effective_protocol.get("ready") is not True:
        actions.append(
            {
                "id": "effective_protocol",
                "owner": "automation",
                "action": "Refresh results/formal/tsp_protocol.effective.yaml so the audit uses the locked DSP protocol.",
            }
        )
    if not status.get("ready_for_experiment_delivery", False):
        missing_checks = status.get("experiment_missing_checks", [])
        if not missing_checks:
            missing_checks = status.get("missing_checks", [])
        if not isinstance(missing_checks, list):
            missing_checks = []
        if "locata_dataset_manifest" in missing_checks:
            action = "Wait for verified LOCATA extraction and dataset manifest before launching formal experiments."
        elif "five_formal_checkpoint_files" in missing_checks:
            action = "Train or verify the five formal seed checkpoints before aggregating formal experiment outputs."
        elif "synthetic_stress_summary" in missing_checks:
            action = "Run or aggregate formal synthetic stress-test metrics into results/formal/synthetic.csv."
        elif "locata_evaluation_summary" in missing_checks:
            action = "Run the formal LOCATA evaluation and aggregate results/formal/full.csv."
        elif "classical_baseline_summary" in missing_checks:
            action = "Run and audit classical baselines in oracle and estimated source-count modes."
        elif "paired_ablation_summary" in missing_checks:
            action = "Run paired ablations and aggregate the paired ablation summary."
        else:
            action = "Run the formal LOCATA evaluation, synthetic stress tests, classical baselines, and paired ablations until experiments_complete.json is true."
        actions.append(
            {
                "id": "formal_experiments",
                "owner": "automation",
                "action": action,
            }
        )
    if not checks.get("applied_sciences_decision_verbatim"):
        if decision_inbox.get("placeholder"):
            action = "Replace the placeholder desktop inbox with the complete Applied Sciences decision email text."
        elif not decision_inbox.get("ready_to_import"):
            action = "Provide an Applied Sciences decision text that passes the verbatim decision import checks."
        else:
            action = "Import the Applied Sciences decision inbox into the manuscript audit files."
        actions.append(
            {
                "id": "applied_sciences_decision",
                "owner": "user",
                "action": action,
            }
        )
    if not supporting.get("ready", False):
        actions.append(
            {
                "id": "supporting_documents",
                "owner": "user",
                "action": "Fill the cover letter and rejection disclosure with final title, corresponding author, decision date, manuscript id, funding, and conflict statements.",
            }
        )
    render_check_ready = checks.get("dsp_manuscript_render", checks.get("tsp_13_page_render"))
    if not render_check_ready:
        actions.append(
            {
                "id": "manuscript_render",
                "owner": "automation",
                "action": "Populate final result tables and render the final manuscript PDF after the audited experiment outputs exist.",
            }
        )
    if status.get("storage_warnings"):
        actions.append(
            {
                "id": "storage",
                "owner": "user",
                "action": "Monitor or free D: drive space before extraction and formal pipeline launch if the free-space warnings persist.",
            }
        )
    if not status.get("ready_for_dsp_submission", status.get("ready_for_tsp_submission", False)):
        actions.append(
            {
                "id": "final_submission_gate",
                "owner": "automation",
                "action": "Run the final audit and package step after experiments, decision text, supporting documents, and manuscript render are all ready.",
            }
        )
    return actions


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the current formal-submission status.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument(
        "--decision-inbox",
        type=Path,
        default=Path.home() / "Desktop" / "AppliedSciences_decision_paste_here.txt",
    )
    args = parser.parse_args()
    project = args.project.resolve()
    locata = args.locata_root.resolve()
    readiness_path = project / "results" / "submission_readiness.json"
    readiness = {}
    if readiness_path.exists():
        with readiness_path.open("r", encoding="utf-8") as stream:
            readiness = json.load(stream)
    experiment_path = project / "results" / "experiment_status.json"
    experiment = {}
    if experiment_path.exists():
        with experiment_path.open("r", encoding="utf-8") as stream:
            experiment = json.load(stream)
    downloads = {
        "dev_zip": file_size(locata / "dev.zip"),
        "dev_partial": file_size(locata / "dev.zip.part"),
        "eval_zip": file_size(locata / "eval.zip"),
        "eval_partial": file_size(locata / "eval.zip.part"),
        "dataset_manifest": (locata / "dataset_manifest.json").exists(),
    }
    download_progress = {
        "dev": locata_part_progress(locata, "dev", LOCATA_SIZES["dev.zip"]),
        "eval": locata_part_progress(locata, "eval", LOCATA_SIZES["eval.zip"]),
    }
    downloaded = int(download_progress["dev"]["bytes"]) + int(
        download_progress["eval"]["bytes"]
    )
    target = sum(LOCATA_SIZES.values())
    remaining = max(target - downloaded, 0)
    checkpoints = sorted((project / "results" / "checkpoints").glob("gcpr_seed_*.pt"))
    supporting_documents = supporting_document_status(project)
    formal_outputs = {
        "full_csv": exists(project, "results/formal/full.csv"),
        "synthetic_csv": exists(project, "results/formal/synthetic.csv"),
        "paired_ablation_summary": exists(
            project, "results/formal/paired_ablation_summary.csv"
        ),
        "frozen_results_manifest": exists(
            project, "results/formal/frozen_results_manifest.json"
        ),
        "baseline_summary": exists(project, "results/baselines/baseline_summary.json"),
        "generated_result_tables": exists(
            project, "manuscript/generated_results_tables.tex"
        ),
        "generated_result_text": exists(
            project, "manuscript/generated_results_text.tex"
        ),
        "tsp_pdf": exists(project, "manuscript/tsp_manuscript.pdf"),
        "decision_text": exists(
            project, "manuscript/applied_sciences_decision_verbatim.txt"
        ),
        "supporting_documents": bool(supporting_documents["ready"]),
    }
    readiness_checks = readiness.get("checks", {})
    if not isinstance(readiness_checks, dict):
        readiness_checks = {}
    experiment_checks = experiment.get("checks", {})
    if not isinstance(experiment_checks, dict):
        experiment_checks = {}
    checks = {**readiness_checks, **experiment_checks}
    storage = {
        "project": storage_status(project),
        "locata": storage_status(locata),
    }
    status = {
        "ready_for_tsp_submission": readiness.get("ready_for_tsp_submission", False),
        "ready_for_dsp_submission": readiness.get(
            "ready_for_dsp_submission",
            readiness.get("ready_for_tsp_submission", False),
        ),
        "ready_for_experiment_delivery": experiment.get("ready_for_experiment_delivery", False),
        "ready_for_writing": experiment.get("ready_for_writing", False),
        "pipeline_complete": marker_status(
            project / "results" / "formal" / "pipeline_complete.json"
        ),
        "experiments_complete": marker_status(
            project / "results" / "formal" / "experiments_complete.json"
        ),
        "checks": checks,
        "missing_checks": [name for name, passed in checks.items() if not passed],
        "experiment_missing_checks": experiment.get("missing_checks", []),
        "post_experiment_checks": experiment.get("post_experiment_checks", {}),
        "post_experiment_missing_checks": experiment.get(
            "post_experiment_missing_checks", []
        ),
        "locata": downloads,
        "locata_stage": locata_stage_status(locata),
        "effective_protocol": effective_protocol_status(project),
        "locata_progress": download_progress,
        "locata_total_progress": {
            "bytes": downloaded,
            "target_bytes": target,
            "remaining_bytes": remaining,
            "percent": round(downloaded / target * 100, 2),
            "downloaded": byte_size(downloaded),
            "remaining": byte_size(remaining),
        },
        "download_rate": download_rate_status(
            project / "results" / "locata_download_watchdog.log",
            remaining,
        ),
        "watchdog_trend": watchdog_trend_status(
            project / "results" / "locata_download_watchdog.log"
        ),
        "download_health": download_health_status(
            project / "results" / "locata_download_watchdog.log",
            locata,
        ),
        "storage": storage,
        "storage_projection": storage_projection(storage, remaining, download_progress),
        "storage_warnings": storage_warnings(storage, remaining, download_progress),
        "formal_outputs": formal_outputs,
        "training_progress": latest_training_progress(project),
        "supporting_documents": supporting_documents,
        "decision_inbox": decision_inbox_status(args.decision_inbox),
        "checkpoint_files": [path.name for path in checkpoints],
    }
    status["remaining_actions"] = remaining_actions(status)
    print(json.dumps(status, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
