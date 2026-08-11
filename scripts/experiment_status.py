from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import torch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEEDS = {20260807, 20260808, 20260809, 20260810, 20260811}
ABLATIONS = ("no_geometry", "no_reconstruction", "fixed_k2")
ABLATION_COMPARATORS = {"no_geometry", "no_reconstruction", "fixed_k2"}
CLASSICAL_BASELINES = {"srp_phat", "music", "norm_music", "sbl"}
SOURCE_COUNT_MODES = {"oracle", "estimated"}
LOCATA_TASKS = {1, 3, 4, 5, 6}
LOCATA_EVAL_ARRAYS = {"benchmark2", "dicit", "eigenmike", "dummy"}
SYNTHETIC_STRESS_SCENARIOS = {
    "nominal",
    "low_snapshots",
    "sensor_position_5mm",
    "sensor_dropout_25pct",
    "coherent_sources",
}
LOCATA_SPECS = {
    "dev.zip": {
        "size": 6_207_354_195,
        "md5": "d5a5417c3f6b2ed0e43581dd06f504e6",
    },
    "eval.zip": {
        "size": 13_045_105_034,
        "md5": "46709713350bc16c106e788920d30a8b",
    },
}
LOCATA_SIZES = {name: int(values["size"]) for name, values in LOCATA_SPECS.items()}
LOCATA_EXTRACT_FREE_BYTES = 52_000_000_000
LOCATA_PART_EXTRACT_FREE_BYTES = {"dev": 18_000_000_000, "eval": 35_000_000_000}
PIPELINE_MIN_FREE_BYTES = 8_000_000_000
GENERATED_PLACEHOLDER_MARKERS = (
    "[Insert",
    "[value",
    "Populate only after",
    "must be completed",
    "must be written only after",
)


def file_size(path: Path) -> str:
    if not path.exists():
        return "missing"
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{path.stat().st_size} B"


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def generated_result_tex_ready(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return False
    return bool(text.strip()) and not any(marker in text for marker in GENERATED_PLACEHOLDER_MARKERS)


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


def byte_size(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def md5(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - LOCATA publishes MD5 checksums.
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def storage_status(path: Path) -> dict[str, float | int | str]:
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
        r"(?P<part>dev|eval) progress size=(?P<size>\d+)"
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


def storage_warnings(
    storage: dict[str, dict[str, float | int | str]],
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


def has_locata_manifest(root: Path) -> bool:
    manifest = root / "dataset_manifest.json"
    if not manifest.exists():
        return False
    with manifest.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
    archives: list[tuple[Path, str]] = []
    for part, expected in LOCATA_SPECS.items():
        name = part.removesuffix(".zip")
        archive = root / part
        if name not in values or values[name].get("verified") is not True:
            return False
        if values[name].get("md5") != expected["md5"]:
            return False
        if not archive.exists() or archive.stat().st_size != expected["size"]:
            return False
        archives.append((archive, str(expected["md5"])))
        if not (root / name).is_dir():
            return False
        extraction = values[name].get("extraction")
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
        if LOCATA_TASKS - observed_tasks:
            return False
        if part == "eval.zip":
            observed_arrays = {str(array).lower() for array in extraction.get("arrays", [])}
            if LOCATA_EVAL_ARRAYS - observed_arrays:
                return False
        if extraction.get("missing_files"):
            return False
    for archive, expected_md5 in archives:
        if md5(archive) != expected_md5:
            return False
    return True


def formal_checkpoints(project: Path) -> list[str]:
    checkpoint_root = project / "results" / "checkpoints"
    checkpoints = sorted(
        path
        for path in checkpoint_root.glob("gcpr_seed_*.pt")
        if re.fullmatch(r"gcpr_seed_\d+\.pt", path.name)
    )
    accepted = []
    for checkpoint in checkpoints:
        try:
            metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if metadata.get("formal_candidate") and metadata.get("evidence_state") == "formal_candidate":
            accepted.append(checkpoint.name)
    return accepted


def ablation_checkpoints(project: Path) -> list[str]:
    accepted = []
    for ablation in ABLATIONS:
        for seed in sorted(SEEDS):
            checkpoint = project / "results" / "ablations" / ablation / f"gcpr_seed_{seed}.pt"
            if not checkpoint.exists():
                continue
            try:
                metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
            except Exception:
                continue
            if metadata.get("formal_candidate") and metadata.get("evidence_state") == "formal_candidate":
                accepted.append(str(checkpoint.relative_to(project)))
    return accepted


def has_full_results(project: Path) -> bool:
    summary = project / "results" / "evaluation" / "summary.json"
    full_csv = project / "results" / "formal" / "full.csv"
    if not summary.exists() or not full_csv.exists():
        return False
    try:
        frame = pd.read_csv(full_csv)
    except Exception:
        return False
    required = {
        "method",
        "training_seed",
        "recording_id",
        "frame_id",
        "array",
        "refinement_steps",
        "ospa_deg",
        "predicted_count",
        "target_count",
        "angular_error_deg",
        "acc5",
        "acc10",
        "existence_brier",
        "existence_ece",
        "latency_ms",
    }
    if required - set(frame.columns):
        return False
    if LOCATA_EVAL_ARRAYS - {str(value).lower() for value in frame["array"].dropna().unique()}:
        return False
    if set(frame["training_seed"].astype(int).unique()) != SEEDS or not {"0", "3"}.issubset(
        {str(value) for value in frame["refinement_steps"].unique()}
    ):
        return False
    if frame.duplicated(["method", "training_seed", "recording_id", "frame_id", "refinement_steps"]).any():
        return False
    numeric_columns = [
        "ospa_deg",
        "predicted_count",
        "target_count",
        "acc5",
        "acc10",
        "existence_brier",
        "existence_ece",
        "latency_ms",
    ]
    for column in numeric_columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            return False
    angular = pd.to_numeric(frame["angular_error_deg"], errors="coerce")
    matched = frame["predicted_count"].astype(int).clip(upper=frame["target_count"].astype(int)) > 0
    if angular[matched].isna().any() or not np.isfinite(angular[matched].to_numpy(dtype=float)).all():
        return False
    return all(
        {"0", "3"}.issubset({str(value) for value in part["refinement_steps"].unique()})
        for _, part in frame.groupby("training_seed")
    )


def has_synthetic_stress_results(project: Path) -> bool:
    path = project / "results" / "formal" / "synthetic.csv"
    if not path.exists():
        return False
    try:
        frame = pd.read_csv(path)
    except Exception:
        return False
    required = {
        "method",
        "training_seed",
        "recording_id",
        "frame_id",
        "synthetic_scenario",
        "refinement_steps",
        "ospa_deg",
        "predicted_count",
        "target_count",
        "angular_error_deg",
        "acc5",
        "acc10",
        "existence_brier",
        "existence_ece",
        "latency_ms",
    }
    if required - set(frame.columns):
        return False
    if set(frame["training_seed"].astype(int).unique()) != SEEDS:
        return False
    if SYNTHETIC_STRESS_SCENARIOS - set(frame["synthetic_scenario"].astype(str)):
        return False
    if frame.duplicated(["method", "training_seed", "recording_id", "frame_id", "refinement_steps"]).any():
        return False
    for column in ["ospa_deg", "predicted_count", "target_count", "acc5", "acc10", "existence_brier", "existence_ece", "latency_ms"]:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            return False
    return True


def has_ablation_result_files(project: Path) -> bool:
    for ablation in ABLATIONS:
        name = f"{ablation}.csv"
        path = project / "results" / "formal" / name
        if not path.exists():
            return False
        try:
            frame = pd.read_csv(path)
        except Exception:
            return False
        required = {
            "method",
            "training_seed",
            "recording_id",
            "frame_id",
            "array",
            "refinement_steps",
            "ospa_deg",
            "predicted_count",
            "target_count",
            "angular_error_deg",
            "acc5",
            "acc10",
            "existence_brier",
            "existence_ece",
            "latency_ms",
        }
        if required - set(frame.columns):
            return False
        if LOCATA_EVAL_ARRAYS - {str(value).lower() for value in frame["array"].dropna().unique()}:
            return False
        if frame.duplicated(["method", "training_seed", "recording_id", "frame_id", "refinement_steps"]).any():
            return False
        if set(frame["training_seed"].astype(int).unique()) != SEEDS:
            return False
        numeric_columns = [
            "ospa_deg",
            "predicted_count",
            "target_count",
            "acc5",
            "acc10",
            "existence_brier",
            "existence_ece",
            "latency_ms",
        ]
        for column in numeric_columns:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                return False
        angular = pd.to_numeric(frame["angular_error_deg"], errors="coerce")
        matched = frame["predicted_count"].astype(int).clip(upper=frame["target_count"].astype(int)) > 0
        if angular[matched].isna().any() or not np.isfinite(angular[matched].to_numpy(dtype=float)).all():
            return False
    return True


def has_baselines(project: Path) -> bool:
    summary = project / "results" / "baselines" / "baseline_summary.json"
    frame_path = project / "results" / "baselines" / "baseline_frame_metrics.csv"
    if not summary.exists() or not frame_path.exists():
        return False
    try:
        with summary.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception:
        return False
    required_summary = {
        f"{method}_{mode}"
        for method in CLASSICAL_BASELINES
        for mode in SOURCE_COUNT_MODES
    }
    if not required_summary.issubset(values):
        return False
    required_metrics = {
        "ospa_deg",
        "mean_angular_error_deg",
        "median_angular_error_deg",
        "p95_angular_error_deg",
        "acc5",
        "acc10",
        "latency_ms",
        "source_count",
    }
    if any(not isinstance(values[name], dict) or required_metrics - set(values[name]) for name in required_summary):
        return False
    try:
        frame = pd.read_csv(frame_path)
    except Exception:
        return False
    required_columns = {
        "method",
        "array",
        "recording_id",
        "frame_id",
        "source_count_mode",
        "oracle_source_count",
        "predicted_count",
        "target_count",
        "ospa_deg",
        "angular_error_deg",
        "acc5",
        "acc10",
        "latency_ms",
    }
    if not required_columns.issubset(frame.columns):
        return False
    if LOCATA_EVAL_ARRAYS - {str(value).lower() for value in frame["array"].dropna().unique()}:
        return False
    observed = {
        (str(row.method), str(row.source_count_mode))
        for row in frame[["method", "source_count_mode"]].drop_duplicates().itertuples(index=False)
    }
    required_pairs = {
        (method, mode) for method in CLASSICAL_BASELINES for mode in SOURCE_COUNT_MODES
    }
    if observed != required_pairs:
        return False
    observed_triples = {
        (str(row.method), str(row.source_count_mode), str(row.array).lower())
        for row in frame[["method", "source_count_mode", "array"]].drop_duplicates().itertuples(index=False)
    }
    required_triples = {
        (method, mode, array)
        for method in CLASSICAL_BASELINES
        for mode in SOURCE_COUNT_MODES
        for array in LOCATA_EVAL_ARRAYS
    }
    if required_triples - observed_triples:
        return False
    if frame.duplicated(["method", "source_count_mode", "recording_id", "frame_id"]).any():
        return False
    mode_flags = {
        str(mode): {str(value).lower() for value in part["oracle_source_count"].unique()}
        for mode, part in frame.groupby("source_count_mode")
    }
    if mode_flags.get("oracle") != {"true"} or mode_flags.get("estimated") != {"false"}:
        return False
    for column in ["predicted_count", "target_count", "ospa_deg", "acc5", "acc10", "latency_ms"]:
        numeric = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            return False
    angular = pd.to_numeric(frame["angular_error_deg"], errors="coerce")
    matched = frame["predicted_count"].astype(int).clip(upper=frame["target_count"].astype(int)) > 0
    return not (
        angular[matched].isna().any()
        or not np.isfinite(angular[matched].to_numpy(dtype=float)).all()
    )


def has_ablations(project: Path) -> bool:
    summary = project / "results" / "formal" / "paired_ablation_summary.csv"
    generated = project / "manuscript" / "generated_results_tables.tex"
    generated_text = project / "manuscript" / "generated_results_text.tex"
    if (
        not summary.exists()
        or not generated_result_tex_ready(generated)
        or not generated_result_tex_ready(generated_text)
    ):
        return False
    try:
        frame = pd.read_csv(summary)
    except Exception:
        return False
    required = {
        "reference",
        "comparator",
        "difference_reference_minus_comparator_deg",
        "ci95_low_deg",
        "ci95_high_deg",
        "bootstrap_p_value",
        "holm_adjusted_p_value",
        "holm_family_size",
        "training_seeds",
        "paired_frames",
    }
    if required - set(frame.columns):
        return False
    return ABLATION_COMPARATORS.issubset(set(frame["comparator"]))


def has_efficiency_summary(project: Path) -> bool:
    path = project / "results" / "formal" / "efficiency_summary.json"
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception:
        return False
    required = {
        "checkpoint_bytes",
        "parameter_count",
        "trainable_parameter_count",
        "estimated_forward_flops",
        "flop_estimate_scope",
        "profiles",
    }
    if required - set(values):
        return False
    profiles = values.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        return False
    profile_required = {
        "device",
        "scope",
        "warmups",
        "runs",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "peak_memory_bytes",
    }
    return all(
        isinstance(profile, dict) and not (profile_required - set(profile))
        for profile in profiles
    )


def has_failure_analysis(project: Path) -> bool:
    path = project / "results" / "formal" / "failure_analysis.json"
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception:
        return False
    required = {
        "schema_version",
        "scope",
        "frames",
        "recordings",
        "tail_threshold_angular_error_deg",
        "source_count_error_rate",
        "worst_recordings",
        "arrays",
        "tasks",
        "source_count_confusion",
        "tail_frames",
        "synthetic_stress",
    }
    synthetic = values.get("synthetic_stress")
    synthetic_scenarios = set()
    if isinstance(synthetic, dict):
        synthetic_scenarios = {
            str(row.get("synthetic_scenario"))
            for row in synthetic.get("scenarios", [])
            if isinstance(row, dict)
        }
    return (
        not (required - set(values))
        and bool(values.get("worst_recordings"))
        and bool(values.get("arrays"))
        and bool(values.get("tasks"))
        and isinstance(synthetic, dict)
        and bool(synthetic.get("scenarios"))
        and not (SYNTHETIC_STRESS_SCENARIOS - synthetic_scenarios)
    )


def has_environment_snapshot(project: Path) -> bool:
    path = project / "results" / "formal" / "environment_snapshot.json"
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception:
        return False
    required = {
        "schema_version",
        "generated_at",
        "project",
        "locata_root",
        "python",
        "platform",
        "torch",
        "thread_environment",
        "git",
        "pip_freeze",
    }
    return not (required - set(values))


def has_frozen_results_manifest(project: Path) -> bool:
    manifest = project / "results" / "formal" / "frozen_results_manifest.json"
    if not manifest.exists():
        return False
    try:
        with manifest.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception:
        return False
    if values.get("frozen") is not True:
        return False
    if values.get("target_journal") != "Digital Signal Processing":
        return False
    if values.get("ready_for_dsp_writing") is not True:
        return False
    locata_manifest = values.get("locata_dataset_manifest")
    if not isinstance(locata_manifest, dict):
        return False
    locata_manifest_path = locata_manifest.get("path")
    locata_manifest_digest = locata_manifest.get("sha256")
    locata_manifest_size = locata_manifest.get("bytes")
    if (
        not isinstance(locata_manifest_path, str)
        or not isinstance(locata_manifest_digest, str)
        or len(locata_manifest_digest) != 64
        or not isinstance(locata_manifest_size, int)
    ):
        return False
    locata_manifest_file = Path(locata_manifest_path)
    if not locata_manifest_file.is_file() or locata_manifest_file.stat().st_size != locata_manifest_size:
        return False
    if sha256(locata_manifest_file) != locata_manifest_digest:
        return False
    files = values.get("files", [])
    if not isinstance(files, list) or not files:
        return False
    paths = {entry.get("path") for entry in files if isinstance(entry, dict)}
    required = {
        "results/formal/full.csv",
        "results/formal/synthetic.csv",
        "results/formal/no_geometry.csv",
        "results/formal/no_reconstruction.csv",
        "results/formal/fixed_k2.csv",
        "results/formal/paired_ablation_summary.csv",
        "results/formal/efficiency_summary.json",
        "results/formal/failure_analysis.json",
        "results/formal/environment_snapshot.json",
        "results/evaluation/summary.json",
        "results/baselines/baseline_frame_metrics.csv",
        "results/baselines/baseline_summary.json",
        "results/experiment_status.json",
        "manuscript/generated_results_tables.tex",
        "manuscript/generated_results_text.tex",
    }
    if not required.issubset(paths):
        return False
    for entry in files:
        if not isinstance(entry, dict):
            return False
        relative = entry.get("path")
        digest = entry.get("sha256")
        size = entry.get("bytes")
        if (
            not isinstance(relative, str)
            or not isinstance(digest, str)
            or len(digest) != 64
            or not isinstance(size, int)
        ):
            return False
        if relative == "results/experiment_status.json":
            if not (project / relative).is_file():
                return False
            continue
        path = project / relative
        if not path.is_file() or path.stat().st_size != size:
            return False
        if sha256(path) != digest:
            return False
    return True


def has_experiments_complete_marker(project: Path) -> bool:
    marker = project / "results" / "formal" / "experiments_complete.json"
    if not marker.exists():
        return False
    try:
        with marker.open("r", encoding="utf-8") as stream:
            values = json.load(stream)
    except Exception:
        return False
    if values.get("completed") is not True:
        return False
    if values.get("target_journal") != "Digital Signal Processing":
        return False
    if values.get("ready_for_experiment_delivery") is not True:
        return False
    seeds = values.get("seeds")
    if not isinstance(seeds, list) or set(seeds) != SEEDS:
        return False
    ablations = values.get("ablations")
    if not isinstance(ablations, list) or set(ablations) != set(ABLATIONS):
        return False
    return (
        len(formal_checkpoints(project)) == len(SEEDS)
        and len(ablation_checkpoints(project)) == len(SEEDS) * len(ABLATIONS)
        and has_full_results(project)
        and has_synthetic_stress_results(project)
        and has_baselines(project)
        and has_ablation_result_files(project)
        and has_ablations(project)
        and has_environment_snapshot(project)
        and has_efficiency_summary(project)
        and has_failure_analysis(project)
    )


def sanitize_json(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_json(item) for item in value]
    if isinstance(value, str):
        cleaned = "".join(char for char in value if char >= " " or char in "\n\t")
        return cleaned.replace("\\", "/")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Print experiment-only progress for the locked evidence run.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    args = parser.parse_args()
    project = args.project.resolve()
    locata = args.locata_root.resolve()
    checkpoints = formal_checkpoints(project)
    ablation_checkpoint_files = ablation_checkpoints(project)
    checks = {
        "locata_dataset_manifest": has_locata_manifest(locata),
        "five_formal_checkpoint_files": len(checkpoints) == len(SEEDS),
        "locata_evaluation_summary": has_full_results(project),
        "synthetic_stress_summary": has_synthetic_stress_results(project),
        "classical_baseline_summary": has_baselines(project),
        "fifteen_ablation_checkpoint_files": len(ablation_checkpoint_files) == len(SEEDS) * len(ABLATIONS),
        "ablation_result_files": has_ablation_result_files(project),
        "paired_ablation_summary": has_ablations(project),
        "environment_snapshot": has_environment_snapshot(project),
        "efficiency_summary": has_efficiency_summary(project),
        "failure_analysis": has_failure_analysis(project),
        "experiments_complete_marker": has_experiments_complete_marker(project),
    }
    post_experiment_checks = {
        "frozen_results_manifest": has_frozen_results_manifest(project),
    }
    dev_progress = locata_part_progress(locata, "dev", LOCATA_SIZES["dev.zip"])
    eval_progress = locata_part_progress(locata, "eval", LOCATA_SIZES["eval.zip"])
    downloaded = int(dev_progress["bytes"]) + int(eval_progress["bytes"])
    target = sum(LOCATA_SIZES.values())
    remaining = max(target - downloaded, 0)
    storage = {
        "project": storage_status(project),
        "locata": storage_status(locata),
    }
    status = {
        "ready_for_experiment_delivery": all(checks.values()),
        "ready_for_writing": all(checks.values()) and all(post_experiment_checks.values()),
        "checks": checks,
        "post_experiment_checks": post_experiment_checks,
        "missing_checks": [name for name, passed in checks.items() if not passed],
        "post_experiment_missing_checks": [
            name for name, passed in post_experiment_checks.items() if not passed
        ],
        "locata": {
            "dev_zip": file_size(locata / "dev.zip"),
            "dev_partial": file_size(locata / "dev.zip.part"),
            "eval_zip": file_size(locata / "eval.zip"),
            "eval_partial": file_size(locata / "eval.zip.part"),
            "dataset_manifest": (locata / "dataset_manifest.json").exists(),
        },
        "locata_progress": {
            "dev": dev_progress,
            "eval": eval_progress,
        },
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
        "download_health": download_health_status(
            project / "results" / "locata_download_watchdog.log",
            locata,
        ),
        "storage": storage,
        "storage_warnings": storage_warnings(
            storage,
            remaining,
            {
                "dev": dev_progress,
                "eval": eval_progress,
            },
        ),
        "formal_checkpoint_files": checkpoints,
        "ablation_checkpoint_files": ablation_checkpoint_files,
    }
    status = sanitize_json(status)
    destination = project / "results" / "experiment_status.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(status, stream, indent=2, ensure_ascii=False)
    print(json.dumps(status, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
