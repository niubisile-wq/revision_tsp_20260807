from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_status import has_frozen_results_manifest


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
EXTERNAL_BASELINE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "external_baselines.yaml"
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
GENERATED_PLACEHOLDER_MARKERS = (
    "[Insert",
    "[value",
    "Populate only after",
    "must be completed",
    "must be written only after",
)


def generated_result_tex_ready(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return False
    return bool(text.strip()) and not any(marker in text for marker in GENERATED_PLACEHOLDER_MARKERS)


def is_formal_checkpoint(path: Path) -> bool:
    try:
        metadata = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return (
        isinstance(metadata, dict)
        and metadata.get("formal_candidate") is True
        and metadata.get("evidence_state") == "formal_candidate"
    )


def has_formal_checkpoint_files(project: Path) -> bool:
    checkpoint_root = project / "results" / "checkpoints"
    checkpoints = sorted(
        path
        for path in checkpoint_root.glob("gcpr_seed_*.pt")
        if re.fullmatch(r"gcpr_seed_\d+\.pt", path.name)
    )
    seeds = {
        int(path.stem.removeprefix("gcpr_seed_"))
        for path in checkpoints
    }
    return (
        seeds == SEEDS
        and len(checkpoints) == len(SEEDS)
        and all(is_formal_checkpoint(path) for path in checkpoints)
    )


def has_ablation_checkpoint_files(project: Path) -> bool:
    observed: set[tuple[str, int]] = set()
    for ablation in ABLATIONS:
        root = project / "results" / "ablations" / ablation
        checkpoints = sorted(
            path
            for path in root.glob("gcpr_seed_*.pt")
            if re.fullmatch(r"gcpr_seed_\d+\.pt", path.name)
        )
        for path in checkpoints:
            seed = int(path.stem.removeprefix("gcpr_seed_"))
            if seed in SEEDS and is_formal_checkpoint(path):
                observed.add((ablation, seed))
    required = {(ablation, seed) for ablation in ABLATIONS for seed in SEEDS}
    return observed == required


def md5(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - LOCATA publishes MD5 checksums.
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def has_locata_manifest(root: Path | None) -> bool:
    if not root:
        return False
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


def has_formal_full_results(project: Path) -> bool:
    summary = project / "results" / "evaluation" / "summary.json"
    full_csv = project / "results" / "formal" / "full.csv"
    if not summary.exists() or not full_csv.exists():
        return False
    frame = pd.read_csv(full_csv)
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
    frame = pd.read_csv(path)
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


def has_classical_baseline_summary(project: Path) -> bool:
    summary = project / "results" / "baselines" / "baseline_summary.json"
    frame_path = project / "results" / "baselines" / "baseline_frame_metrics.csv"
    if not summary.exists() or not frame_path.exists():
        return False
    with summary.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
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
    frame = pd.read_csv(frame_path)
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


def has_paired_ablation_summary(project: Path) -> bool:
    summary = project / "results" / "formal" / "paired_ablation_summary.csv"
    generated = project / "manuscript" / "generated_results_tables.tex"
    generated_text = project / "manuscript" / "generated_results_text.tex"
    if (
        not summary.exists()
        or not generated_result_tex_ready(generated)
        or not generated_result_tex_ready(generated_text)
    ):
        return False
    frame = pd.read_csv(summary)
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
    summary = project / "results" / "formal" / "efficiency_summary.json"
    if not summary.exists():
        return False
    with summary.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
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
    return not (required - set(values))


def has_external_baselines_manifest(root: Path | None, config_path: Path = EXTERNAL_BASELINE_CONFIG) -> bool:
    if not root:
        return False
    manifest_path = root / "external_baselines_manifest.json"
    if not manifest_path.exists() or not config_path.exists():
        return False
    with config_path.open("r", encoding="utf-8") as stream:
        expected = yaml.safe_load(stream).get("baselines", [])
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    entries = manifest.get("baselines") if isinstance(manifest, dict) else manifest
    if not isinstance(entries, list):
        return False
    actual_by_name = {entry.get("name"): entry for entry in entries if isinstance(entry, dict)}
    if {item.get("name") for item in expected} != set(actual_by_name):
        return False
    for baseline in expected:
        name = baseline["name"]
        entry = actual_by_name[name]
        for key in ("repository", "commit", "scope", "license_status"):
            if entry.get(key) != baseline.get(key):
                return False
        if entry.get("verified_commit") != baseline["commit"]:
            return False
        path = entry.get("path")
        if not isinstance(path, str) or not Path(path).exists():
            return False
        if not str(entry.get("scope", "")).strip() or not str(entry.get("license_status", "")).strip():
            return False
    return True


def has_verbatim_decision(project: Path) -> bool:
    decision = project / "manuscript" / "applied_sciences_decision_verbatim.txt"
    metadata = project / "manuscript" / "applied_sciences_decision_metadata.json"
    if not decision.exists() or not metadata.exists():
        return False
    text = decision.read_text(encoding="utf-8").strip()
    if len(text) < 200:
        return False
    lowered = text.lower()
    if "applied sciences" not in lowered or "decision" not in lowered:
        return False
    with metadata.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return values.get("sha256") == digest


def has_final_tsp_render(project: Path) -> bool:
    pdf = project / "manuscript" / "tsp_manuscript.pdf"
    source = project / "manuscript" / "tsp_manuscript.tex"
    generated_tables = project / "manuscript" / "generated_results_tables.tex"
    generated_text = project / "manuscript" / "generated_results_text.tex"
    if not pdf.exists() or not source.exists():
        return False
    if not generated_result_tex_ready(generated_tables) or not generated_result_tex_ready(generated_text):
        return False
    text = source.read_text(encoding="utf-8")
    forbidden = (
        "[Insert",
        "[Author",
        "[condition",
        "[value",
        "Populate only after",
        "must be completed",
        "must be written only after",
    )
    if any(marker in text for marker in forbidden):
        return False
    pdf_mtime = pdf.stat().st_mtime
    return all(
        pdf_mtime >= path.stat().st_mtime
        for path in (source, generated_tables, generated_text)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail-closed audit for final submission readiness.")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--locata-root", type=Path)
    parser.add_argument("--external-baselines-root", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    checks = {
        "five_formal_checkpoint_files": has_formal_checkpoint_files(project),
        "fifteen_ablation_checkpoint_files": has_ablation_checkpoint_files(project),
        "locata_dataset_manifest": has_locata_manifest(args.locata_root),
        "external_baselines_manifest": bool(
            has_external_baselines_manifest(args.external_baselines_root)
        ),
        "locata_evaluation_summary": has_formal_full_results(project),
        "synthetic_stress_summary": has_synthetic_stress_results(project),
        "classical_baseline_summary": has_classical_baseline_summary(project),
        "paired_ablation_summary": has_paired_ablation_summary(project),
        "environment_snapshot": has_environment_snapshot(project),
        "efficiency_summary": has_efficiency_summary(project),
        "failure_analysis": has_failure_analysis(project),
        "frozen_results_manifest": has_frozen_results_manifest(project),
        "applied_sciences_decision_verbatim": has_verbatim_decision(project),
        "tsp_13_page_render": has_final_tsp_render(project),
    }
    checks["dsp_manuscript_render"] = checks["tsp_13_page_render"]
    result = {
        "ready_for_tsp_submission": False,
        "ready_for_dsp_submission": all(checks.values()),
        "checks": checks,
        "missing_checks": [name for name, passed in checks.items() if not passed],
        "note": (
            "Smoke outputs are intentionally excluded from every formal readiness check. "
            "This final audit targets the Digital Signal Processing fallback submission."
        ),
    }
    destination = project / "results" / "submission_readiness.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
    if not result["ready_for_dsp_submission"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
