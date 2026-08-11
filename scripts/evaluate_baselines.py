from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcpr_doa.baselines import (  # noqa: E402
    music_spectrum,
    norm_music_spectrum,
    select_spectrum_peaks,
    select_spectrum_peaks_auto,
    sparse_bayesian_spectrum,
    spherical_grid,
    srp_phat_spectrum,
)
from gcpr_doa.data import LocataFrameDataset, collate_locata, discover_locata_records  # noqa: E402
from gcpr_doa.metrics import (  # noqa: E402
    assigned_angular_errors,
    ospa_distance,
    recording_bootstrap_interval,
    source_count_scores,
    threshold_accuracy,
)
from gcpr_doa.simulation import SimulationConfig, simulate_batch  # noqa: E402
from gcpr_doa.training import load_config  # noqa: E402


METHODS = {
    "srp_phat": srp_phat_spectrum,
    "music": music_spectrum,
    "norm_music": norm_music_spectrum,
    "sbl": sparse_bayesian_spectrum,
}


def _metric_row(
    *,
    recording_id: str,
    frame_id: str,
    array: str | None,
    task: int,
    method: str,
    source_count_mode: str,
    oracle_source_count: bool,
    predicted: torch.Tensor,
    target: torch.Tensor,
    latency_ms: float,
) -> dict:
    angular_errors = assigned_angular_errors(predicted, target)
    angular_error_deg = (
        math.degrees(float(sum(angular_errors) / len(angular_errors)))
        if angular_errors
        else float("nan")
    )
    return {
        "recording_id": recording_id,
        "frame_id": frame_id,
        "array": array,
        "task": task,
        "method": method,
        "source_count_mode": source_count_mode,
        "oracle_source_count": oracle_source_count,
        "predicted_count": int(predicted.shape[0]),
        "target_count": int(target.shape[0]),
        "ospa_deg": math.degrees(ospa_distance(predicted, target)),
        "angular_error_deg": angular_error_deg,
        "acc5": threshold_accuracy(angular_error_deg, 5.0),
        "acc10": threshold_accuracy(angular_error_deg, 10.0),
        "latency_ms": latency_ms,
    }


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


def evaluate_batch(batch, recording_ids, frame_ids, arrays, tasks, methods, grid, max_sources: int) -> list[dict]:
    rows = []
    for item in range(batch.csm.shape[0]):
        target = batch.target_directions[item, batch.target_mask[item]]
        source_count = int(target.shape[0])
        positions = batch.positions_m[item] if batch.positions_m.ndim == 3 else batch.positions_m
        frequencies = (
            batch.frequencies_hz[item]
            if batch.frequencies_hz.ndim == 2
            else batch.frequencies_hz
        )
        for method in methods:
            start = perf_counter()
            kwargs = {
                "csm": batch.csm[item],
                "positions_m": positions,
                "frequencies_hz": frequencies,
                "grid_directions": grid,
                "propagation_speed_m_s": float(batch.propagation_speed_m_s),
            }
            if method in {"music", "norm_music"}:
                kwargs["source_count"] = source_count
            oracle_spectrum = METHODS[method](**kwargs)
            predicted = select_spectrum_peaks(oracle_spectrum, grid, source_count)
            latency_ms = (perf_counter() - start) * 1000.0
            rows.append(
                _metric_row(
                    recording_id=recording_ids[item],
                    frame_id=frame_ids[item],
                    array=arrays[item] if arrays is not None else None,
                    task=tasks[item],
                    method=method,
                    source_count_mode="oracle",
                    oracle_source_count=True,
                    predicted=predicted,
                    target=target,
                    latency_ms=latency_ms,
                )
            )

            start = perf_counter()
            if method in {"srp_phat", "sbl"}:
                estimated_spectrum = oracle_spectrum
            else:
                estimated_kwargs = dict(kwargs)
                estimated_kwargs["source_count"] = max_sources
                estimated_spectrum = METHODS[method](**estimated_kwargs)
            estimated = select_spectrum_peaks_auto(
                estimated_spectrum,
                grid,
                max_sources=max_sources,
            )
            estimated_latency_ms = (perf_counter() - start) * 1000.0
            rows.append(
                _metric_row(
                    recording_id=recording_ids[item],
                    frame_id=frame_ids[item],
                    array=arrays[item] if arrays is not None else None,
                    task=tasks[item],
                    method=method,
                    source_count_mode="estimated",
                    oracle_source_count=False,
                    predicted=estimated,
                    target=target,
                    latency_ms=estimated_latency_ms,
                )
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate locked classical DOA baselines.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tsp_protocol.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "baselines")
    parser.add_argument("--locata-root", type=Path)
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=list(METHODS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--synthetic-batches", type=int, default=10)
    parser.add_argument("--max-locata-batches", type=int)
    parser.add_argument("--azimuth-points", type=int, default=73)
    parser.add_argument("--elevation-points", type=int, default=19)
    parser.add_argument("--flush-every", type=int, default=250)
    args = parser.parse_args()
    device = torch.device(args.device)
    grid = spherical_grid(args.azimuth_points, args.elevation_points).to(device)
    config = load_config(args.config)
    values = dict(config["simulation"])
    training_geometries = values.pop("geometry_kinds")
    geometries = values.pop("evaluation_geometry_kinds", training_geometries)
    sensor_counts = values.pop("sensor_counts")
    values.pop("direction_domain_by_geometry", None)
    scenarios = synthetic_scenarios(values)
    values["batch_size"] = 2
    args.output.mkdir(parents=True, exist_ok=True)
    frame_path = args.output / "baseline_frame_metrics.csv"
    key_columns = ("recording_id", "frame_id", "method", "source_count_mode")
    seen_keys: set[tuple[str, str, str, str]] = set()
    seen_frame_modes: dict[tuple[str, str], set[tuple[str, str]]] = {}
    if frame_path.exists() and frame_path.stat().st_size > 0:
        existing = pd.read_csv(frame_path, usecols=list(key_columns))
        seen_keys = {
            tuple(str(row[column]) for column in key_columns)
            for row in existing.to_dict("records")
        }
        for recording_id, frame_id, method, mode in seen_keys:
            seen_frame_modes.setdefault((recording_id, frame_id), set()).add((method, mode))
    rows = []

    def flush_rows() -> None:
        nonlocal rows
        if not rows:
            return
        fresh_rows = []
        for row in rows:
            key = tuple(str(row[column]) for column in key_columns)
            if key not in seen_keys:
                fresh_rows.append(row)
                seen_keys.add(key)
                recording_id, frame_id, method, mode = key
                seen_frame_modes.setdefault((recording_id, frame_id), set()).add((method, mode))
        rows = []
        if not fresh_rows:
            return
        frame = pd.DataFrame(fresh_rows)
        frame.to_csv(
            frame_path,
            mode="a",
            header=not frame_path.exists(),
            index=False,
        )
        print(f"flushed {len(frame)} baseline rows to {frame_path}", flush=True)

    for scenario_index, scenario in enumerate(scenarios):
        simulation = SimulationConfig(**{**values, **dict(scenario["overrides"])})
        scenario_name = str(scenario["name"])
        for index in range(args.synthetic_batches):
            geometry = geometries[index % len(geometries)]
            sensors = sensor_counts[index % len(sensor_counts)]
            batch = simulate_batch(
                replace(simulation, sensors=sensors),
                8_000_000 + scenario_index * 100_000 + index,
                geometry,
                device,
            )
            recording_ids = [f"synthetic/{scenario_name}/{geometry}/m{sensors}/batch{index}"] * batch.csm.shape[0]
            scenario_rows = evaluate_batch(
                batch,
                recording_ids,
                [
                    f"{recording_ids[item]}/sample{item}"
                    for item in range(batch.csm.shape[0])
                ],
                [None] * batch.csm.shape[0],
                [0] * batch.csm.shape[0],
                args.methods,
                grid,
                config["model"]["max_sources"],
            )
            for row in scenario_rows:
                row["synthetic_scenario"] = scenario_name
            rows.extend(scenario_rows)
    flush_rows()
    if args.locata_root:
        data_config = config.get("data", {})
        records = [
            record
            for record in discover_locata_records(
                args.locata_root,
                arrays=tuple(data_config.get("eval_arrays", data_config.get("arrays", ["benchmark2"]))),
                tasks=tuple(data_config.get("tasks", [1, 3, 4, 5, 6])),
            )
            if record.split == "eval"
        ]
        dataset = LocataFrameDataset(records, max_sources=config["model"]["max_sources"])
        expected_frame_keys = {
            (method, mode)
            for method in args.methods
            for mode in ("oracle", "estimated")
        }
        for batch_index in range(len(dataset)):
            record_index, time_index = dataset.frames[batch_index]
            record = dataset.records[record_index]
            loaded = dataset._load(record)
            timestamp = float(loaded.required_times[time_index])
            frame_id = f"{record.recording_id}/{timestamp:.6f}"
            observed_frame_keys = seen_frame_modes.get((record.recording_id, frame_id), set())
            if expected_frame_keys <= observed_frame_keys:
                continue

            item = dataset[batch_index]
            batch, metadata = collate_locata([item])
            try:
                rows.extend(
                    evaluate_batch(
                        batch.to(device),
                        metadata["recording_id"],
                        [
                            f"{recording_id}/{timestamp:.6f}"
                            for recording_id, timestamp in zip(
                                metadata["recording_id"], metadata["timestamp"], strict=True
                            )
                        ],
                        metadata["array"],
                        metadata["task"],
                        args.methods,
                        grid,
                        config["model"]["max_sources"],
                    )
                )
            finally:
                dataset._frame_cache.pop(batch_index, None)
                del batch
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if args.flush_every > 0 and (batch_index + 1) % args.flush_every == 0:
                flush_rows()
            if args.max_locata_batches is not None and batch_index + 1 >= args.max_locata_batches:
                break
    flush_rows()
    frame = pd.read_csv(frame_path)
    summary = {}
    for (method, mode), part in frame.groupby(["method", "source_count_mode"]):
        counts = source_count_scores(
            part["predicted_count"].to_numpy(), part["target_count"].to_numpy()
        )
        summary[f"{method}_{mode}"] = {
            "method": method,
            "source_count_mode": mode,
            "oracle_source_count": bool(part["oracle_source_count"].iloc[0]),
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
            "latency_ms": recording_bootstrap_interval(part, "latency_ms"),
            "source_count": counts,
        }
        if "synthetic_scenario" in part.columns:
            summary[f"{method}_{mode}"]["scenarios"] = {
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
    with (args.output / "baseline_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
