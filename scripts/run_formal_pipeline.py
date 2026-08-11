from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_submission import has_external_baselines_manifest  # noqa: E402

SEEDS = (20260807, 20260808, 20260809, 20260810, 20260811)
ABLATIONS = ("no_geometry", "no_reconstruction", "fixed_k2")
COMPARATORS = ("no_geometry", "no_reconstruction", "fixed_k2")
CLASSICAL_BASELINES = {"srp_phat", "music", "norm_music", "sbl"}
SOURCE_COUNT_MODES = {"oracle", "estimated"}
LOCATA_TASKS = {1, 3, 4, 5, 6}
LOCATA_EVAL_ARRAYS = {"benchmark2", "dicit", "eigenmike", "dummy"}
LOCATA_EVAL_RECORDINGS = {
    "benchmark2": 14,
    "dicit": 14,
    "eigenmike": 14,
    "dummy": 11,
}
LOCATA_EVAL_METRIC_ROWS = 33_318
SYNTHETIC_STRESS_SCENARIOS = {
    "nominal",
    "low_snapshots",
    "sensor_position_5mm",
    "sensor_dropout_25pct",
    "coherent_sources",
}
GENERATED_PLACEHOLDER_MARKERS = (
    "[Insert",
    "[value",
    "Populate only after",
    "must be completed",
    "must be written only after",
)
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


def run(command: list[str], cwd: Path, dry_run: bool) -> None:
    print(" ".join(command))
    if dry_run:
        return
    subprocess.run(command, cwd=cwd, check=True, env=child_environment())


def run_if_missing(
    command: list[str],
    cwd: Path,
    dry_run: bool,
    outputs: list[Path],
    force: bool,
    ready=None,
) -> None:
    ready = ready or output_ready
    if not force and outputs and all(ready(path) for path in outputs):
        print(f"skip existing: {', '.join(str(path) for path in outputs)}")
        return
    run(command, cwd, dry_run)


def output_ready(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        return True
    return path.stat().st_size > 0


def locata_metric_output_ready(path: Path) -> bool:
    if not output_ready(path):
        return False
    try:
        frame = pd.read_csv(
            path,
            usecols=[
                "array",
                "recording_id",
                "frame_id",
                "refinement_steps",
                "source_acc5",
                "source_acc10",
                "loc_f1_5",
                "loc_f1_10",
                "existence_brier",
                "existence_ece",
            ],
        )
    except Exception:
        return False
    required = {
        "array",
        "recording_id",
        "frame_id",
        "refinement_steps",
        "source_acc5",
        "source_acc10",
        "loc_f1_5",
        "loc_f1_10",
        "existence_brier",
        "existence_ece",
    }
    if required - set(frame.columns):
        return False
    if len(frame) < LOCATA_EVAL_METRIC_ROWS:
        return False
    key_columns = ["recording_id", "frame_id", "refinement_steps"]
    if frame.duplicated(key_columns).any():
        return False
    normalized = frame.assign(array=frame["array"].astype(str).str.lower())
    observed_arrays = set(normalized["array"].dropna().unique())
    if LOCATA_EVAL_ARRAYS - observed_arrays:
        return False
    recording_counts = normalized.groupby("array")["recording_id"].nunique().to_dict()
    return all(
        recording_counts.get(array, 0) >= expected
        for array, expected in LOCATA_EVAL_RECORDINGS.items()
    )


def baseline_metric_output_ready(path: Path) -> bool:
    if not output_ready(path):
        return False
    try:
        frame = pd.read_csv(path, nrows=10_000)
    except Exception:
        return False
    if "array" not in frame.columns:
        return False
    observed_arrays = {str(value).lower() for value in frame["array"].dropna().unique()}
    return not (LOCATA_EVAL_ARRAYS - observed_arrays)


def generated_result_output_ready(project: Path, path: Path) -> bool:
    if not output_ready(path):
        return False
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return False
    if not text.strip() or any(marker in text for marker in GENERATED_PLACEHOLDER_MARKERS):
        return False
    inputs = [
        project / "results" / "formal" / "full.csv",
        project / "results" / "formal" / "synthetic.csv",
        project / "results" / "formal" / "paired_ablation_summary.csv",
        project / "results" / "baselines" / "baseline_summary.json",
    ]
    if not all(input_path.exists() for input_path in inputs):
        return False
    newest_input = max(input_path.stat().st_mtime for input_path in inputs)
    return path.stat().st_mtime >= newest_input


def require_file(path: Path, message: str) -> None:
    if not path.exists():
        raise SystemExit(f"{message}: {path}")


def md5(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - LOCATA publishes MD5 checksums.
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def require_locata(root: Path) -> None:
    require_file(root / "dataset_manifest.json", "LOCATA manifest is missing")
    with (root / "dataset_manifest.json").open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    for part, expected in LOCATA_SPECS.items():
        archive = root / part
        extract_dir = root / part.removesuffix(".zip")
        values = manifest.get(part.removesuffix(".zip"), {})
        if values.get("verified") is not True:
            raise SystemExit(f"LOCATA {part} is not verified in dataset_manifest.json")
        if values.get("md5") != expected["md5"]:
            raise SystemExit(f"LOCATA {part} manifest md5 is not the locked checksum")
        if not archive.exists() or archive.stat().st_size != expected["size"]:
            raise SystemExit(
                f"LOCATA {part} archive is not size-verified: {archive}"
            )
        actual_md5 = md5(archive)
        if actual_md5 != expected["md5"]:
            raise SystemExit(f"LOCATA {part} checksum mismatch: {actual_md5}")
        if not extract_dir.is_dir():
            raise SystemExit(f"LOCATA {part} extraction is missing: {extract_dir}")
        extraction = values.get("extraction")
        if not isinstance(extraction, dict):
            raise SystemExit(f"LOCATA {part} manifest extraction summary is missing")
        positive_fields = (
            "file_count",
            "recording_count",
            "wav_files",
            "required_time_files",
            "position_files",
        )
        for field in positive_fields:
            if int(extraction.get(field, 0) or 0) <= 0:
                raise SystemExit(f"LOCATA {part} manifest extraction field is empty: {field}")
        if not extraction.get("tasks") or not extraction.get("arrays") or not extraction.get("channel_counts"):
            raise SystemExit(f"LOCATA {part} manifest extraction task/array/channel summary is empty")
        observed_tasks = {int(task) for task in extraction.get("tasks", [])}
        missing_tasks = LOCATA_TASKS - observed_tasks
        if missing_tasks:
            raise SystemExit(f"LOCATA {part} manifest is missing required tasks: {sorted(missing_tasks)}")
        if part == "eval.zip":
            observed_arrays = {str(array).lower() for array in extraction.get("arrays", [])}
            missing_arrays = LOCATA_EVAL_ARRAYS - observed_arrays
            if missing_arrays:
                raise SystemExit(
                    f"LOCATA eval manifest is missing required arrays: {sorted(missing_arrays)}"
                )
        if extraction.get("missing_files"):
            raise SystemExit(f"LOCATA {part} manifest reports missing files")


def write_effective_config(source: Path, destination: Path, locata_root: Path) -> None:
    with source.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config.setdefault("data", {})["locata_root"] = str(locata_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)


def collect_metrics(inputs: list[Path], output: Path) -> None:
    frames = []
    for path in inputs:
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise SystemExit(f"no metric files available for {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)


def input_arguments(paths: list[Path]) -> list[str]:
    arguments = []
    for path in paths:
        arguments.extend(["--input", str(path)])
    return arguments


def require_metric_columns(path: Path, required: set[str]) -> pd.DataFrame:
    require_file(path, "formal metric output is missing")
    frame = pd.read_csv(path)
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"formal metric columns missing in {path}: {sorted(missing)}")
    if frame.empty:
        raise SystemExit(f"formal metric output is empty: {path}")
    return frame


def require_learned_metric_file(
    path: Path,
    method: str | None = None,
    require_array_coverage: bool = False,
) -> pd.DataFrame:
    required = {
        "method",
        "training_seed",
        "recording_id",
        "frame_id",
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
    frame = require_metric_columns(path, required)
    if require_array_coverage:
        if "array" not in frame.columns:
            raise SystemExit(f"formal LOCATA metrics are missing array labels: {path}")
        observed_arrays = {str(value).lower() for value in frame["array"].dropna().unique()}
        missing_arrays = LOCATA_EVAL_ARRAYS - observed_arrays
        if missing_arrays:
            raise SystemExit(
                f"formal LOCATA metrics are missing eval arrays in {path}: {sorted(missing_arrays)}"
            )
    if method is not None and set(frame["method"].astype(str)) != {method}:
        raise SystemExit(f"unexpected method labels in {path}; expected only {method}")
    if set(frame["training_seed"].astype(int).unique()) != set(SEEDS):
        raise SystemExit(f"formal metric file does not contain all locked seeds: {path}")
    if {"0", "3"} - {str(value) for value in frame["refinement_steps"].unique()}:
        raise SystemExit(f"formal metric file is missing refinement 0/3 outputs: {path}")
    duplicate_keys = ["method", "training_seed", "recording_id", "frame_id", "refinement_steps"]
    if frame.duplicated(duplicate_keys).any():
        raise SystemExit(f"formal metric file has duplicate frame/refinement rows: {path}")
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
            raise SystemExit(f"formal metric file has non-finite values in {column}: {path}")
    angular = pd.to_numeric(frame["angular_error_deg"], errors="coerce")
    matched = frame["predicted_count"].astype(int).clip(upper=frame["target_count"].astype(int)) > 0
    if angular[matched].isna().any() or not np.isfinite(angular[matched].to_numpy(dtype=float)).all():
        raise SystemExit(f"formal metric file has non-finite matched angular errors: {path}")
    for seed, seed_part in frame.groupby("training_seed"):
        if {"0", "3"} - {str(value) for value in seed_part["refinement_steps"].unique()}:
            raise SystemExit(f"formal metric file is missing refinement 0/3 for seed {seed}: {path}")
    return frame


def require_baseline_outputs(project: Path) -> None:
    summary = project / "results" / "baselines" / "baseline_summary.json"
    frame_path = project / "results" / "baselines" / "baseline_frame_metrics.csv"
    require_file(summary, "baseline summary is missing")
    with summary.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
    required_summary = {
        f"{method}_{mode}"
        for method in CLASSICAL_BASELINES
        for mode in SOURCE_COUNT_MODES
    }
    missing_summary = required_summary - set(values)
    if missing_summary:
        raise SystemExit(f"baseline summary entries missing: {sorted(missing_summary)}")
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
    incomplete = [
        name
        for name, summary in values.items()
        if isinstance(summary, dict) and required_metrics - set(summary)
    ]
    if incomplete:
        raise SystemExit(f"baseline summary metrics missing: {sorted(incomplete)}")
    frame = require_metric_columns(
        frame_path,
        {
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
        },
    )
    observed_arrays = {str(value).lower() for value in frame["array"].dropna().unique()}
    missing_arrays = LOCATA_EVAL_ARRAYS - observed_arrays
    if missing_arrays:
        raise SystemExit(f"baseline frame metrics are missing eval arrays: {sorted(missing_arrays)}")
    observed = {
        (str(row.method), str(row.source_count_mode))
        for row in frame[["method", "source_count_mode"]].drop_duplicates().itertuples(index=False)
    }
    required_pairs = {
        (method, mode) for method in CLASSICAL_BASELINES for mode in SOURCE_COUNT_MODES
    }
    missing_pairs = required_pairs - observed
    if missing_pairs:
        raise SystemExit(f"baseline frame metrics missing method/mode pairs: {sorted(missing_pairs)}")
    unexpected_pairs = observed - required_pairs
    if unexpected_pairs:
        raise SystemExit(f"baseline frame metrics contain unexpected method/mode pairs: {sorted(unexpected_pairs)}")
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
    missing_triples = required_triples - observed_triples
    if missing_triples:
        raise SystemExit(f"baseline frame metrics missing method/mode/array coverage: {sorted(missing_triples)}")
    duplicate_keys = ["method", "source_count_mode", "recording_id", "frame_id"]
    if frame.duplicated(duplicate_keys).any():
        raise SystemExit(f"baseline frame metrics have duplicate frame rows: {frame_path}")
    mode_flags = {
        str(mode): {str(value).lower() for value in part["oracle_source_count"].unique()}
        for mode, part in frame.groupby("source_count_mode")
    }
    if mode_flags.get("oracle") != {"true"} or mode_flags.get("estimated") != {"false"}:
        raise SystemExit(f"baseline frame metrics have inconsistent source-count mode flags: {frame_path}")
    numeric_columns = [
        "predicted_count",
        "target_count",
        "ospa_deg",
        "acc5",
        "acc10",
        "latency_ms",
    ]
    for column in numeric_columns:
        column_values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(column_values).all():
            raise SystemExit(f"baseline frame metrics have non-finite values in {column}: {frame_path}")
    angular = pd.to_numeric(frame["angular_error_deg"], errors="coerce")
    matched = frame["predicted_count"].astype(int).clip(upper=frame["target_count"].astype(int)) > 0
    if angular[matched].isna().any() or not np.isfinite(angular[matched].to_numpy(dtype=float)).all():
        raise SystemExit(f"baseline frame metrics have non-finite matched angular errors: {frame_path}")


def require_paired_ablation_summary(project: Path) -> None:
    path = project / "results" / "formal" / "paired_ablation_summary.csv"
    frame = require_metric_columns(
        path,
        {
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
        },
    )
    missing = set(COMPARATORS) - set(frame["comparator"].astype(str))
    if missing:
        raise SystemExit(f"paired ablation summary missing comparators: {sorted(missing)}")


def require_efficiency_summary(project: Path) -> None:
    path = project / "results" / "formal" / "efficiency_summary.json"
    require_file(path, "efficiency summary is missing")
    with path.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
    required = {
        "checkpoint_bytes",
        "parameter_count",
        "trainable_parameter_count",
        "estimated_forward_flops",
        "flop_estimate_scope",
        "profiles",
    }
    missing = required - set(values)
    if missing:
        raise SystemExit(f"efficiency summary fields missing: {sorted(missing)}")
    profiles = values.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        raise SystemExit("efficiency summary has no device profiles")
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
    incomplete = [
        profile.get("device", "unknown")
        for profile in profiles
        if not isinstance(profile, dict) or profile_required - set(profile)
    ]
    if incomplete:
        raise SystemExit(f"efficiency device profiles are incomplete: {incomplete}")


def require_failure_analysis(project: Path) -> None:
    path = project / "results" / "formal" / "failure_analysis.json"
    require_file(path, "failure analysis is missing")
    with path.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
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
    missing = required - set(values)
    if missing:
        raise SystemExit(f"failure analysis fields missing: {sorted(missing)}")
    if not values.get("worst_recordings") or not values.get("source_count_confusion"):
        raise SystemExit("failure analysis has no worst recordings or source-count confusion")
    if not values.get("arrays"):
        raise SystemExit("failure analysis has no LOCATA array breakdown")
    if not values.get("tasks"):
        raise SystemExit("failure analysis has no LOCATA task breakdown")
    synthetic = values.get("synthetic_stress")
    if not isinstance(synthetic, dict) or not synthetic.get("scenarios"):
        raise SystemExit("failure analysis has no synthetic stress breakdown")
    observed_scenarios = {
        str(row.get("synthetic_scenario"))
        for row in synthetic.get("scenarios", [])
        if isinstance(row, dict)
    }
    missing_scenarios = SYNTHETIC_STRESS_SCENARIOS - observed_scenarios
    if missing_scenarios:
        raise SystemExit(
            "failure analysis missing synthetic stress scenarios: "
            f"{sorted(missing_scenarios)}"
        )


def require_environment_snapshot(project: Path) -> None:
    path = project / "results" / "formal" / "environment_snapshot.json"
    require_file(path, "environment snapshot is missing")
    with path.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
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
    missing = required - set(values)
    if missing:
        raise SystemExit(f"environment snapshot fields missing: {sorted(missing)}")


def _formal_checkpoint_ready(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        metadata = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return (
        metadata.get("formal_candidate") is True
        and metadata.get("evidence_state") == "formal_candidate"
    )


def require_checkpoint_outputs(project: Path, *, require_ablations: bool) -> None:
    missing = [
        str((project / "results" / "checkpoints" / f"gcpr_seed_{seed}.pt").relative_to(project))
        for seed in SEEDS
        if not _formal_checkpoint_ready(project / "results" / "checkpoints" / f"gcpr_seed_{seed}.pt")
    ]
    if missing:
        raise SystemExit(f"formal checkpoints missing or not formal_candidate: {missing}")
    if not require_ablations:
        return
    missing_ablations = []
    for ablation in ABLATIONS:
        for seed in SEEDS:
            checkpoint = project / "results" / "ablations" / ablation / f"gcpr_seed_{seed}.pt"
            if not _formal_checkpoint_ready(checkpoint):
                missing_ablations.append(str(checkpoint.relative_to(project)))
    if missing_ablations:
        raise SystemExit(
            f"formal ablation checkpoints missing or not formal_candidate: {missing_ablations}"
        )


def require_experiment_outputs(project: Path, *, require_baselines: bool, require_ablations: bool) -> None:
    require_file(project / "results" / "evaluation" / "summary.json", "evaluation summary is missing")
    require_learned_metric_file(
        project / "results" / "formal" / "full.csv",
        method="full",
        require_array_coverage=True,
    )
    synthetic = require_learned_metric_file(project / "results" / "formal" / "synthetic.csv", method="full")
    if "synthetic_scenario" not in synthetic.columns:
        raise SystemExit("formal synthetic metrics are missing synthetic_scenario")
    observed_scenarios = set(synthetic["synthetic_scenario"].astype(str))
    missing_scenarios = SYNTHETIC_STRESS_SCENARIOS - observed_scenarios
    if missing_scenarios:
        raise SystemExit(f"formal synthetic metrics are missing locked stress scenarios: {sorted(missing_scenarios)}")
    require_environment_snapshot(project)
    require_efficiency_summary(project)
    require_failure_analysis(project)
    if require_baselines:
        require_baseline_outputs(project)
    if require_ablations:
        for ablation in ABLATIONS:
            require_learned_metric_file(
                project / "results" / "formal" / f"{ablation}.csv",
                method=ablation,
                require_array_coverage=True,
            )
        require_paired_ablation_summary(project)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the locked formal evidence pipeline.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tsp_protocol.yaml")
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument(
        "--external-baselines-root",
        type=Path,
        default=Path(r"D:\research_dependencies\gcpr_baselines"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even when resumable files exist.")
    parser.add_argument(
        "--experiments-only",
        action="store_true",
        help="Run the evidence experiments without rejection-letter, manuscript-render, or submission-audit gates.",
    )
    args = parser.parse_args()
    project = args.project.resolve()
    config = args.config.resolve()
    locata_root = args.locata_root.resolve()
    external_root = args.external_baselines_root.resolve()
    python = sys.executable
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the locked formal protocol")
    effective_config = project / "results" / "formal" / "tsp_protocol.effective.yaml"
    if not args.dry_run:
        write_effective_config(config, effective_config, locata_root)
    else:
        print(f"would write effective config: {effective_config}")
    if not args.dry_run:
        require_locata(locata_root)
        if not args.experiments_only:
            require_file(
                project / "manuscript" / "applied_sciences_decision_verbatim.txt",
                "Applied Sciences decision text is missing",
            )
    run_if_missing(
        [
            python,
            "scripts/write_environment_snapshot.py",
            "--project",
            str(project),
            "--locata-root",
            str(locata_root),
            "--output",
            "results/formal/environment_snapshot.json",
        ],
        project,
        args.dry_run,
        [project / "results" / "formal" / "environment_snapshot.json"],
        args.force,
    )
    if not has_external_baselines_manifest(external_root):
        run(
            [
                python,
                "scripts/fetch_external_baselines.py",
                "--output",
                str(external_root),
            ],
            project,
            args.dry_run,
        )
    if not args.skip_training:
        run_if_missing(
            [
                python,
                "scripts/train.py",
                "--config",
                str(effective_config),
                "--output",
                "results/checkpoints",
                "--device",
                args.device,
                "--locata-root",
                str(locata_root),
                "--resume",
            ],
            project,
            args.dry_run,
            [project / "results" / "checkpoints" / f"gcpr_seed_{seed}.pt" for seed in SEEDS],
            args.force,
            ready=_formal_checkpoint_ready,
        )
    full_metric_files = []
    synthetic_metric_files = []
    for seed in SEEDS:
        output = project / "results" / "formal" / "full" / str(seed)
        full_metric_files.append(output / "locata_frame_metrics.csv")
        synthetic_metric_files.append(output / "synthetic_frame_metrics.csv")
        run_if_missing(
            [
                python,
                "scripts/evaluate.py",
                "--checkpoint",
                f"results/checkpoints/gcpr_seed_{seed}.pt",
                "--config",
                str(effective_config),
                "--locata-root",
                str(locata_root),
                "--output",
                str(output),
                "--device",
                args.device,
                "--method-label",
                "full",
            ],
            project,
            args.dry_run,
            [output / "locata_frame_metrics.csv", output / "summary.json"],
            args.force,
            ready=lambda path: output_ready(path)
            if path.name == "summary.json"
            else locata_metric_output_ready(path),
        )
    if not args.dry_run:
        collect_metrics(full_metric_files, project / "results" / "formal" / "full.csv")
        collect_metrics(synthetic_metric_files, project / "results" / "formal" / "synthetic.csv")
        summary_source = project / "results" / "formal" / "full" / str(SEEDS[0]) / "summary.json"
        if summary_source.exists():
            (project / "results" / "evaluation").mkdir(parents=True, exist_ok=True)
            shutil.copy2(summary_source, project / "results" / "evaluation" / "summary.json")
    if not args.skip_baselines:
        run_if_missing(
            [
                python,
                "scripts/evaluate_baselines.py",
                "--config",
                str(effective_config),
                "--locata-root",
                str(locata_root),
                "--output",
                "results/baselines",
                "--device",
                args.device,
            ],
            project,
            args.dry_run,
            [
                project / "results" / "baselines" / "baseline_frame_metrics.csv",
                project / "results" / "baselines" / "baseline_summary.json",
            ],
            args.force,
            ready=lambda path: output_ready(path)
            if path.name == "baseline_summary.json"
            else baseline_metric_output_ready(path),
        )
    run_if_missing(
        [
            python,
            "scripts/analyze_failures.py",
            "--full",
            "results/formal/full.csv",
            "--synthetic",
            "results/formal/synthetic.csv",
            "--baselines",
            "results/baselines/baseline_frame_metrics.csv",
            "--output",
            "results/formal/failure_analysis.json",
        ],
        project,
        args.dry_run,
        [project / "results" / "formal" / "failure_analysis.json"],
        args.force,
    )
    run_if_missing(
        [
            python,
            "scripts/profile_efficiency.py",
            "--checkpoint",
            f"results/checkpoints/gcpr_seed_{SEEDS[0]}.pt",
            "--config",
            str(effective_config),
            "--output",
            "results/formal/efficiency_summary.json",
            "--device",
            args.device,
        ],
        project,
        args.dry_run,
        [project / "results" / "formal" / "efficiency_summary.json"],
        args.force,
    )
    ablation_inputs = [project / "results" / "formal" / "full.csv"]
    if not args.skip_ablations:
        run_if_missing(
            [
                python,
                "scripts/train_ablations.py",
                "--config",
                str(effective_config),
                "--output",
                "results/ablations",
                "--device",
                args.device,
                "--locata-root",
                str(locata_root),
                "--resume",
            ],
            project,
            args.dry_run,
            [
                project / "results" / "ablations" / ablation / f"gcpr_seed_{seed}.pt"
                for ablation in ABLATIONS
                for seed in SEEDS
            ],
            args.force,
            ready=_formal_checkpoint_ready,
        )
        for ablation in ABLATIONS:
            metric_files = []
            output_name = ablation
            for seed in SEEDS:
                output = project / "results" / "formal" / output_name / str(seed)
                metric_files.append(output / "locata_frame_metrics.csv")
                run_if_missing(
                    [
                        python,
                        "scripts/evaluate.py",
                        "--checkpoint",
                        f"results/ablations/{ablation}/gcpr_seed_{seed}.pt",
                        "--config",
                        str(effective_config),
                        "--locata-root",
                        str(locata_root),
                        "--output",
                        str(output),
                        "--device",
                        args.device,
                        "--method-label",
                        ablation,
                    ],
                    project,
                    args.dry_run,
                    [output / "locata_frame_metrics.csv", output / "summary.json"],
                    args.force,
                    ready=lambda path: output_ready(path)
                    if path.name == "summary.json"
                    else locata_metric_output_ready(path),
                )
            filename = f"{ablation}.csv"
            target = project / "results" / "formal" / filename
            if not args.dry_run:
                collect_metrics(metric_files, target)
            ablation_inputs.append(target)
    if not args.skip_ablations:
        run_if_missing(
            [
                python,
                "scripts/aggregate_formal.py",
                *input_arguments(ablation_inputs),
                "--reference",
                "full",
                "--comparators",
                *COMPARATORS,
            ],
            project,
            args.dry_run,
            [project / "results" / "formal" / "paired_ablation_summary.csv"],
            args.force,
        )
    if not args.skip_ablations and not args.skip_baselines:
        run_if_missing(
            [
                python,
                "scripts/populate_manuscript_results.py",
                "--project",
                str(project),
            ],
            project,
            args.dry_run,
            [
                project / "manuscript" / "generated_results_tables.tex",
                project / "manuscript" / "generated_results_text.tex",
            ],
            args.force,
            ready=lambda path: generated_result_output_ready(project, path),
        )
    if not args.experiments_only and not args.skip_ablations and not args.skip_baselines:
        run_if_missing(
            [
                python,
                "scripts/render_manuscript.py",
                "--project",
                str(project),
            ],
            project,
            args.dry_run,
            [project / "manuscript" / "tsp_manuscript.pdf"],
            args.force,
        )
    if not args.experiments_only:
        run(
            [
                python,
                "scripts/audit_submission.py",
                "--project",
                str(project),
                "--locata-root",
                str(locata_root),
                "--external-baselines-root",
                str(external_root),
            ],
            project,
            args.dry_run,
        )
    if not args.dry_run:
        require_checkpoint_outputs(project, require_ablations=True)
        require_experiment_outputs(project, require_baselines=True, require_ablations=True)
        marker_name = "experiments_complete.json" if args.experiments_only else "pipeline_complete.json"
        marker_values = {
            "completed": True,
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "target_journal": "Digital Signal Processing",
            "ready_for_experiment_delivery": True,
            "seeds": SEEDS,
            "ablations": ABLATIONS,
            "experiments_only": args.experiments_only,
        }
        if not args.experiments_only:
            marker_values["ready_for_dsp_submission"] = True
            marker_values["ready_for_tsp_submission"] = False
        with (project / "results" / "formal" / marker_name).open(
            "w", encoding="utf-8"
        ) as stream:
            json.dump(marker_values, stream, indent=2)
        run(
            [
                python,
                "scripts/experiment_status.py",
                "--project",
                str(project),
                "--locata-root",
                str(locata_root),
            ],
            project,
            args.dry_run,
        )
    if args.experiments_only:
        run_if_missing(
            [
                python,
                "scripts/freeze_experiment_results.py",
                "--project",
                str(project),
                "--locata-root",
                str(locata_root),
            ],
            project,
            args.dry_run,
            [project / "results" / "formal" / "frozen_results_manifest.json"],
            args.force,
        )


if __name__ == "__main__":
    main()
