from __future__ import annotations

import argparse
import json
import math
import sys
from time import perf_counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcpr_doa.data import LocataFrameDataset, collate_locata, discover_locata_records  # noqa: E402
from gcpr_doa.metrics import (  # noqa: E402
    assignment_aware_existence_targets,
    assigned_angular_errors,
    existence_calibration_scores,
    localized_detection_scores,
    ospa_distance,
    recording_bootstrap_interval,
    source_count_scores,
)
from gcpr_doa.losses import covariance_reconstruction_loss  # noqa: E402
from gcpr_doa.model import GeometryConditionedDoANet  # noqa: E402
from gcpr_doa.refinement import refine_directions  # noqa: E402
from gcpr_doa.simulation import SimulationConfig, simulate_batch  # noqa: E402


LOCATA_METRIC_COLUMNS = {
    "recording_id",
    "frame_id",
    "array",
    "direction_domain",
    "task",
    "refinement_steps",
    "predicted_count",
    "target_count",
    "ospa_deg",
    "angular_error_deg",
    "source_acc5",
    "source_acc10",
    "loc_precision5",
    "loc_precision10",
    "loc_recall5",
    "loc_recall10",
    "loc_f1_5",
    "loc_f1_10",
    "acc5",
    "acc10",
    "existence_brier",
    "existence_ece",
    "reconstruction_loss",
    "ospa_localization_deg",
    "ospa_cardinality_deg",
    "matched_angular_count",
    "latency_ms",
}


def load_model(path: Path, device: torch.device) -> tuple[GeometryConditionedDoANet, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = GeometryConditionedDoANet(**checkpoint["model"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def frame_rows(
    model,
    batch,
    recording_ids,
    frame_ids,
    tasks,
    refinement_steps: int,
    arrays: list[str] | None = None,
) -> list[dict]:
    start = perf_counter()
    with torch.no_grad():
        initial = model(
            batch.csm,
            batch.positions_m,
            batch.frequencies_hz,
            batch.sensor_mask,
            batch.propagation_speed_m_s,
        )
        prediction = refine_directions(initial, batch, steps=refinement_steps)
    latency_ms = (perf_counter() - start) * 1000.0 / max(int(batch.csm.shape[0]), 1)
    rows = []
    cutoff_rad = math.pi / 2.0
    for item in range(batch.csm.shape[0]):
        predicted_mask = prediction.existence_probability[item] >= 0.5
        predicted = prediction.directions[item, predicted_mask]
        target = batch.target_directions[item, batch.target_mask[item]]
        angular_errors = assigned_angular_errors(predicted, target)
        normalization = max(int(predicted.shape[0]), int(target.shape[0]), 1)
        localization_component_rad = sum(
            min(error, cutoff_rad) for error in angular_errors
        )
        cardinality_component_rad = cutoff_rad * abs(
            int(predicted.shape[0]) - int(target.shape[0])
        )
        angular_error_deg = (
            math.degrees(float(sum(angular_errors) / len(angular_errors)))
            if angular_errors
            else float("nan")
        )
        single_batch = replace(
            batch,
            csm=batch.csm[item : item + 1],
            positions_m=batch.positions_m[item : item + 1]
            if batch.positions_m.ndim == 3
            else batch.positions_m,
            sensor_mask=batch.sensor_mask[item : item + 1],
            target_directions=batch.target_directions[item : item + 1],
            target_mask=batch.target_mask[item : item + 1],
        )
        single_prediction = prediction.with_directions(
            prediction.directions[item : item + 1]
        )
        single_prediction = replace(
            single_prediction,
            existence_logits=prediction.existence_logits[item : item + 1],
            source_power=prediction.source_power[item : item + 1],
            noise_power=prediction.noise_power[item : item + 1],
        )
        reconstruction = float(
            covariance_reconstruction_loss(single_prediction, single_batch).detach()
        )
        target_existence = assignment_aware_existence_targets(
            prediction.directions[item],
            batch.target_directions[item],
            batch.target_mask[item],
        )
        calibration = existence_calibration_scores(
            prediction.existence_probability[item].detach().cpu().numpy(),
            target_existence.detach().cpu().numpy(),
        )
        scores5 = localized_detection_scores(
            angular_errors,
            int(predicted.shape[0]),
            int(target.shape[0]),
            math.radians(5.0),
        )
        scores10 = localized_detection_scores(
            angular_errors,
            int(predicted.shape[0]),
            int(target.shape[0]),
            math.radians(10.0),
        )
        rows.append(
            {
                "recording_id": recording_ids[item],
                "frame_id": frame_ids[item],
                "array": arrays[item] if arrays is not None else None,
                "direction_domain": getattr(batch, "direction_domain", "unknown"),
                "task": tasks[item],
                "refinement_steps": refinement_steps,
                "predicted_count": int(predicted.shape[0]),
                "target_count": int(target.shape[0]),
                "ospa_deg": math.degrees(ospa_distance(predicted, target)),
                "angular_error_deg": angular_error_deg,
                "source_acc5": scores5["source_accuracy"],
                "source_acc10": scores10["source_accuracy"],
                "loc_precision5": scores5["precision"],
                "loc_precision10": scores10["precision"],
                "loc_recall5": scores5["recall"],
                "loc_recall10": scores10["recall"],
                "loc_f1_5": scores5["f1"],
                "loc_f1_10": scores10["f1"],
                "acc5": scores5["source_accuracy"],
                "acc10": scores10["source_accuracy"],
                "existence_brier": calibration["brier"],
                "existence_ece": calibration["ece"],
                "reconstruction_loss": reconstruction,
                "ospa_localization_deg": math.degrees(
                    localization_component_rad / normalization
                ),
                "ospa_cardinality_deg": math.degrees(
                    cardinality_component_rad / normalization
                ),
                "matched_angular_count": int(len(angular_errors)),
                "latency_ms": latency_ms,
            }
        )
    return rows


def synthetic_scenarios(simulation_values: dict) -> list[dict[str, object]]:
    raw = simulation_values.pop("synthetic_stress_scenarios", None)
    if not raw:
        return [{"name": "nominal", "overrides": {}}]
    scenarios = []
    for item in raw:
        if isinstance(item, str):
            scenarios.append({"name": item, "overrides": {}})
        elif isinstance(item, dict):
            overrides = item.get("overrides", {})
            scenarios.append(
                {
                    "name": str(item.get("name", f"scenario_{len(scenarios)}")),
                    "overrides": dict(overrides or {}),
                }
            )
    return scenarios or [{"name": "nominal", "overrides": {}}]


def evaluate_synthetic(model, checkpoint, device, batches: int) -> pd.DataFrame:
    simulation_values = dict(checkpoint["config"]["simulation"])
    training_geometry_kinds = simulation_values.pop("geometry_kinds")
    geometry_kinds = simulation_values.pop(
        "evaluation_geometry_kinds", training_geometry_kinds
    )
    sensor_counts = simulation_values.pop("sensor_counts")
    simulation_values.pop("direction_domain_by_geometry", None)
    scenarios = synthetic_scenarios(simulation_values)
    simulation_values["batch_size"] = 8
    refinement_steps = tuple(
        int(step)
        for step in checkpoint.get("config", {})
        .get("evaluation", {})
        .get("refinement_steps", (0, 3))
    )
    rows = []
    for scenario_index, scenario in enumerate(scenarios):
        config = SimulationConfig(**{**simulation_values, **dict(scenario["overrides"])})
        if config.max_sources > model.max_sources:
            config = replace(config, max_sources=int(model.max_sources))
        scenario_name = str(scenario["name"])
        for index in range(batches):
            geometry = geometry_kinds[index % len(geometry_kinds)]
            sensor_count = sensor_counts[index % len(sensor_counts)]
            batch = simulate_batch(
                replace(config, sensors=sensor_count),
                seed=9_000_000 + scenario_index * 100_000 + index,
                geometry_kind=geometry,
                device=device,
            )
            recording_ids = [
                f"synthetic/{scenario_name}/{geometry}/m{sensor_count}/batch{index}"
            ] * config.batch_size
            frame_ids = [f"{recording_ids[item]}/sample{item}" for item in range(config.batch_size)]
            tasks = [0] * config.batch_size
            for steps in refinement_steps:
                scenario_rows = frame_rows(model, batch, recording_ids, frame_ids, tasks, steps)
                for row in scenario_rows:
                    row["synthetic_scenario"] = scenario_name
                    row["geometry_family"] = geometry
                    row["sensor_count"] = sensor_count
                rows.extend(scenario_rows)
    return pd.DataFrame(rows)


def evaluate_locata(
    model,
    config: dict,
    root: Path,
    device: torch.device,
    batch_size: int,
    max_batches: int | None,
    max_records: int | None,
    arrays: tuple[str, ...],
    tasks: tuple[int, ...],
    output_path: Path | None = None,
    method_label: str | None = None,
    training_seed: int | None = None,
    flush_every: int = 250,
) -> pd.DataFrame:
    records = [
        record
        for record in discover_locata_records(root, arrays=arrays, tasks=tasks)
        if record.split == "eval"
    ]
    if max_records is not None:
        selected = []
        for record in records:
            if len(LocataFrameDataset([record], max_sources=model.max_sources)) > 0:
                selected.append(record)
            if len(selected) >= max_records:
                break
        records = selected
    if not records:
        raise ValueError(f"no LOCATA evaluation records found below {root}")
    dataset = LocataFrameDataset(records, max_sources=model.max_sources)
    if len(dataset) == 0:
        raise ValueError(f"no active LOCATA evaluation frames found below {root}")
    key_columns = ("recording_id", "frame_id", "refinement_steps")
    seen_keys: set[tuple[str, str, str]] = set()
    seen_frame_steps: dict[tuple[str, str], set[str]] = {}
    if output_path and output_path.exists() and output_path.stat().st_size > 0:
        columns = set(pd.read_csv(output_path, nrows=0).columns)
        if LOCATA_METRIC_COLUMNS - columns:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            legacy = output_path.with_name(
                f"{output_path.stem}.legacy_{timestamp}{output_path.suffix}"
            )
            output_path.replace(legacy)
            print(
                f"archived incompatible LOCATA metrics to {legacy}",
                flush=True,
            )
        else:
            existing = pd.read_csv(output_path, usecols=list(key_columns))
            seen_keys = {
                tuple(str(row[column]) for column in key_columns)
                for row in existing.to_dict("records")
            }
            for recording_id, frame_id, steps in seen_keys:
                seen_frame_steps.setdefault((recording_id, frame_id), set()).add(steps)
    rows = []

    def flush_rows() -> None:
        nonlocal rows
        if not output_path or not rows:
            return
        fresh_rows = []
        for row in rows:
            key = tuple(str(row[column]) for column in key_columns)
            if key not in seen_keys:
                if method_label is not None:
                    row["method"] = method_label
                if training_seed is not None:
                    row["training_seed"] = training_seed
                fresh_rows.append(row)
                seen_keys.add(key)
                recording_id, frame_id, steps = key
                seen_frame_steps.setdefault((recording_id, frame_id), set()).add(steps)
        rows = []
        if not fresh_rows:
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(fresh_rows)
        frame.to_csv(output_path, mode="a", header=not output_path.exists(), index=False)
        print(f"flushed {len(frame)} LOCATA rows to {output_path}", flush=True)

    refinement_steps = tuple(
        int(step)
        for step in config.get("evaluation", {}).get("refinement_steps", (0, 3))
    )
    expected_steps = {str(step) for step in refinement_steps}
    for batch_index in range(len(dataset)):
        record_index, time_index = dataset.frames[batch_index]
        record = dataset.records[record_index]
        loaded = dataset._load(record)
        timestamp = float(loaded.required_times[time_index])
        frame_id = f"{record.recording_id}/{timestamp:.6f}"
        if expected_steps <= seen_frame_steps.get((record.recording_id, frame_id), set()):
            continue

        item = dataset[batch_index]
        batch, metadata = collate_locata([item])
        try:
            batch = batch.to(device)
            for steps in refinement_steps:
                rows.extend(
                    frame_rows(
                        model,
                        batch,
                        metadata["recording_id"],
                        [
                            f"{recording_id}/{timestamp:.6f}"
                            for recording_id, timestamp in zip(
                                metadata["recording_id"], metadata["timestamp"], strict=True
                            )
                        ],
                        metadata["task"],
                        steps,
                        metadata["array"],
                    )
                )
        finally:
            dataset._frame_cache.pop(batch_index, None)
            del batch
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if output_path and flush_every > 0 and (batch_index + 1) % flush_every == 0:
            flush_rows()
        if max_batches is not None and batch_index + 1 >= max_batches:
            break
    flush_rows()
    if output_path:
        return pd.read_csv(output_path)
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> dict:
    summaries = {}
    for steps, part in frame.groupby("refinement_steps"):
        counts = source_count_scores(
            part["predicted_count"].to_numpy(), part["target_count"].to_numpy()
        )
        summaries[str(steps)] = {
            "ospa_deg": recording_bootstrap_interval(part, "ospa_deg"),
            "mean_angular_error_deg": (
                float(part["angular_error_deg"].dropna().mean())
                if part["angular_error_deg"].notna().any()
                else None
            ),
            "median_angular_error_deg": (
                float(part["angular_error_deg"].dropna().median())
                if part["angular_error_deg"].notna().any()
                else None
            ),
            "p95_angular_error_deg": (
                float(part["angular_error_deg"].dropna().quantile(0.95))
                if part["angular_error_deg"].notna().any()
                else None
            ),
            "acc5": recording_bootstrap_interval(part, "acc5"),
            "acc10": recording_bootstrap_interval(part, "acc10"),
            "source_acc5": recording_bootstrap_interval(part, "source_acc5"),
            "source_acc10": recording_bootstrap_interval(part, "source_acc10"),
            "loc_f1_5": recording_bootstrap_interval(part, "loc_f1_5"),
            "loc_f1_10": recording_bootstrap_interval(part, "loc_f1_10"),
            "existence_brier": recording_bootstrap_interval(part, "existence_brier"),
            "existence_ece": recording_bootstrap_interval(part, "existence_ece"),
            "latency_ms": recording_bootstrap_interval(part, "latency_ms"),
            "source_count": counts,
            "frames": int(len(part)),
        }
        if "synthetic_scenario" in part.columns:
            summaries[str(steps)]["scenarios"] = {
                str(name): {
                    "ospa_deg": recording_bootstrap_interval(scenario_part, "ospa_deg"),
                    "mean_angular_error_deg": (
                        float(scenario_part["angular_error_deg"].dropna().mean())
                        if scenario_part["angular_error_deg"].notna().any()
                        else None
                    ),
                    "acc5": recording_bootstrap_interval(scenario_part, "acc5"),
                    "acc10": recording_bootstrap_interval(scenario_part, "acc10"),
                    "frames": int(len(scenario_part)),
                }
                for name, scenario_part in part.groupby("synthetic_scenario")
            }
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked GCPR-DOA evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Evaluation protocol config; overrides checkpoint-stored config.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "evaluation")
    parser.add_argument("--locata-root", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--synthetic-batches", type=int, default=20)
    parser.add_argument("--max-locata-batches", type=int)
    parser.add_argument("--max-locata-records", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--flush-every", type=int, default=250)
    parser.add_argument("--method-label", default="gcpr")
    args = parser.parse_args()
    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    if args.config:
        with args.config.open("r", encoding="utf-8") as stream:
            checkpoint = {**checkpoint, "config": yaml.safe_load(stream)}
    args.output.mkdir(parents=True, exist_ok=True)
    synthetic = evaluate_synthetic(model, checkpoint, device, args.synthetic_batches)
    synthetic["method"] = args.method_label
    synthetic["training_seed"] = int(checkpoint["seed"])
    synthetic.to_csv(args.output / "synthetic_frame_metrics.csv", index=False)
    result = {"synthetic": summarize(synthetic)}
    if args.locata_root:
        data_config = checkpoint.get("config", {}).get("data", {})
        locata = evaluate_locata(
            model,
            checkpoint.get("config", {}),
            args.locata_root,
            device,
            args.batch_size,
            args.max_locata_batches,
            args.max_locata_records,
            tuple(data_config.get("eval_arrays", data_config.get("arrays", ["benchmark2"]))),
            tuple(data_config.get("tasks", [1, 3, 4, 5, 6])),
            args.output / "locata_frame_metrics.csv",
            args.method_label,
            int(checkpoint["seed"]),
            args.flush_every,
        )
        if "method" not in locata.columns:
            locata["method"] = args.method_label
        if "training_seed" not in locata.columns:
            locata["training_seed"] = int(checkpoint["seed"])
        result["locata"] = summarize(locata)
    with (args.output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
