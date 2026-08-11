from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if pd.isna(value):
        return None
    return value


def require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{name} columns missing: {sorted(missing)}")


def full_failure_summary(frame: pd.DataFrame, top_n: int) -> dict[str, object]:
    require_columns(
        frame,
        {
            "method",
            "training_seed",
            "recording_id",
            "frame_id",
            "array",
            "task",
            "refinement_steps",
            "ospa_deg",
            "predicted_count",
            "target_count",
            "angular_error_deg",
            "latency_ms",
        },
        "formal full metrics",
    )
    final = frame[frame["refinement_steps"].astype(str) == "3"].copy()
    if final.empty:
        raise SystemExit("formal full metrics contain no refinement=3 rows")
    final["source_count_error"] = final["predicted_count"] - final["target_count"]
    recording = (
        final.groupby("recording_id", as_index=False)
        .agg(
            ospa_deg_mean=("ospa_deg", "mean"),
            angular_error_deg_p95=("angular_error_deg", lambda values: values.dropna().quantile(0.95)),
            source_count_error_rate=("source_count_error", lambda values: float((values != 0).mean())),
            frames=("frame_id", "count"),
        )
        .sort_values(["ospa_deg_mean", "source_count_error_rate"], ascending=False)
    )
    source_count = (
        final.assign(source_count_correct=final["source_count_error"] == 0)
        .groupby(["target_count", "predicted_count"], as_index=False)
        .agg(frames=("frame_id", "count"), ospa_deg_mean=("ospa_deg", "mean"))
        .sort_values(["target_count", "predicted_count"])
    )
    arrays = (
        final.groupby("array", as_index=False)
        .agg(
            ospa_deg_mean=("ospa_deg", "mean"),
            angular_error_deg_p95=("angular_error_deg", lambda values: values.dropna().quantile(0.95)),
            source_count_error_rate=("source_count_error", lambda values: float((values != 0).mean())),
            recordings=("recording_id", "nunique"),
            frames=("frame_id", "count"),
        )
        .sort_values(["ospa_deg_mean", "source_count_error_rate"], ascending=False)
    )
    tasks = (
        final.groupby("task", as_index=False)
        .agg(
            ospa_deg_mean=("ospa_deg", "mean"),
            angular_error_deg_p95=("angular_error_deg", lambda values: values.dropna().quantile(0.95)),
            source_count_error_rate=("source_count_error", lambda values: float((values != 0).mean())),
            recordings=("recording_id", "nunique"),
            frames=("frame_id", "count"),
        )
        .sort_values(["ospa_deg_mean", "source_count_error_rate"], ascending=False)
    )
    tail_threshold = float(final["angular_error_deg"].dropna().quantile(0.95))
    tail = final[final["angular_error_deg"] >= tail_threshold].sort_values(
        ["angular_error_deg", "ospa_deg"], ascending=False
    )
    return {
        "schema_version": "2026-08-08",
        "scope": "formal_full_refinement3_failure_analysis",
        "frames": int(len(final)),
        "recordings": int(final["recording_id"].nunique()),
        "tail_threshold_angular_error_deg": tail_threshold,
        "source_count_error_rate": float((final["source_count_error"] != 0).mean()),
        "worst_recordings": recording.head(top_n).to_dict(orient="records"),
        "arrays": arrays.to_dict(orient="records"),
        "tasks": tasks.to_dict(orient="records"),
        "source_count_confusion": source_count.to_dict(orient="records"),
        "tail_frames": tail.head(top_n).to_dict(orient="records"),
    }


def baseline_failure_summary(path: Path | None, top_n: int) -> dict[str, object] | None:
    if path is None or not path.exists():
        return None
    frame = pd.read_csv(path)
    require_columns(
        frame,
        {
            "method",
            "recording_id",
            "array",
            "source_count_mode",
            "ospa_deg",
            "angular_error_deg",
            "predicted_count",
            "target_count",
        },
        "baseline metrics",
    )
    frame["source_count_error"] = frame["predicted_count"] - frame["target_count"]
    worst = (
        frame.groupby(["method", "source_count_mode", "recording_id"], as_index=False)
        .agg(
            ospa_deg_mean=("ospa_deg", "mean"),
            source_count_error_rate=("source_count_error", lambda values: float((values != 0).mean())),
            frames=("recording_id", "count"),
        )
        .sort_values(["ospa_deg_mean", "source_count_error_rate"], ascending=False)
        .head(top_n)
    )
    return {
        "scope": "classical_baseline_failure_analysis",
        "worst_method_recordings": worst.to_dict(orient="records"),
    }


def synthetic_stress_summary(path: Path | None, top_n: int) -> dict[str, object] | None:
    if path is None or not path.exists():
        return None
    frame = pd.read_csv(path)
    require_columns(
        frame,
        {
            "synthetic_scenario",
            "recording_id",
            "frame_id",
            "refinement_steps",
            "ospa_deg",
            "angular_error_deg",
            "predicted_count",
            "target_count",
        },
        "synthetic stress metrics",
    )
    final = frame[frame["refinement_steps"].astype(str) == "3"].copy()
    if final.empty:
        raise SystemExit("synthetic stress metrics contain no refinement=3 rows")
    final["source_count_error"] = final["predicted_count"] - final["target_count"]
    scenarios = (
        final.groupby("synthetic_scenario", as_index=False)
        .agg(
            ospa_deg_mean=("ospa_deg", "mean"),
            angular_error_deg_p95=("angular_error_deg", lambda values: values.dropna().quantile(0.95)),
            source_count_error_rate=("source_count_error", lambda values: float((values != 0).mean())),
            frames=("frame_id", "count"),
        )
        .sort_values(["ospa_deg_mean", "source_count_error_rate"], ascending=False)
    )
    worst_frames = final.sort_values(["ospa_deg", "angular_error_deg"], ascending=False).head(top_n)
    return {
        "scope": "formal_synthetic_stress_refinement3_failure_analysis",
        "scenarios": scenarios.to_dict(orient="records"),
        "worst_stress_frames": worst_frames.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate failure-analysis evidence from formal metrics.")
    parser.add_argument("--full", type=Path, default=ROOT / "results" / "formal" / "full.csv")
    parser.add_argument("--synthetic", type=Path, default=ROOT / "results" / "formal" / "synthetic.csv")
    parser.add_argument("--baselines", type=Path, default=ROOT / "results" / "baselines" / "baseline_frame_metrics.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "formal" / "failure_analysis.json")
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()
    full = pd.read_csv(args.full)
    result = full_failure_summary(full, args.top_n)
    baseline = baseline_failure_summary(args.baselines, args.top_n)
    if baseline is not None:
        result["baselines"] = baseline
    synthetic = synthetic_stress_summary(args.synthetic, args.top_n)
    if synthetic is not None:
        result["synthetic_stress"] = synthetic
    result = json_safe(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
