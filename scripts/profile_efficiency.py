from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcpr_doa.model import GeometryConditionedDoANet  # noqa: E402
from gcpr_doa.simulation import SimulationConfig, simulate_batch  # noqa: E402


def load_model(path: Path, device: torch.device) -> tuple[GeometryConditionedDoANet, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = GeometryConditionedDoANet(**checkpoint["model"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def simulation_config(checkpoint: dict, config_path: Path | None) -> SimulationConfig:
    if "config" in checkpoint and "simulation" in checkpoint["config"]:
        values = dict(checkpoint["config"]["simulation"])
    elif config_path is not None:
        with config_path.open("r", encoding="utf-8") as stream:
            values = dict(yaml.safe_load(stream)["simulation"])
    else:
        values = {}
    values.pop("geometry_kinds", None)
    values.pop("evaluation_geometry_kinds", None)
    sensor_counts = values.pop("sensor_counts", None)
    values.pop("synthetic_stress_scenarios", None)
    if sensor_counts:
        values["sensors"] = int(sensor_counts[0])
    values["batch_size"] = 1
    return SimulationConfig(**values)


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(int(round((len(ordered) - 1) * quantile)), len(ordered) - 1)
    return float(ordered[index])


def linear_flops(instances: int, input_dim: int, output_dim: int) -> int:
    return int(instances * 2 * input_dim * output_dim)


def mlp_flops(instances: int, dimensions: list[int]) -> int:
    return int(
        sum(
            linear_flops(instances, input_dim, output_dim)
            for input_dim, output_dim in zip(dimensions, dimensions[1:])
        )
    )


def estimate_forward_flops(model: GeometryConditionedDoANet, config: SimulationConfig) -> int:
    batch = 1
    frequencies = int(config.frequencies)
    sensors = int(config.sensors)
    sources = int(model.max_sources)
    hidden = int(model.hidden_dim)
    pair_instances = batch * frequencies * sensors * sensors
    frequency_instances = batch * frequencies
    query_instances = batch * sources
    power_instances = batch * frequencies * sources
    return int(
        mlp_flops(pair_instances, [10, hidden, hidden])
        + mlp_flops(frequency_instances, [hidden + 1, hidden, hidden])
        + mlp_flops(batch, [hidden, hidden])
        + mlp_flops(query_instances, [hidden, hidden])
        + linear_flops(query_instances, hidden, 1)
        + linear_flops(query_instances, hidden, 3)
        + mlp_flops(power_instances, [hidden, hidden // 2, 1])
        + mlp_flops(frequency_instances, [hidden, hidden // 2, 1])
    )


def profile_device(
    checkpoint_path: Path,
    config_path: Path | None,
    device_name: str,
    warmups: int,
    runs: int,
) -> dict[str, object]:
    device = torch.device(device_name)
    model, checkpoint = load_model(checkpoint_path, device)
    config = simulation_config(checkpoint, config_path)
    batch = simulate_batch(
        replace(config, batch_size=1),
        seed=12_345,
        geometry_kind="ula",
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(warmups):
            model(
                batch.csm,
                batch.positions_m,
                batch.frequencies_hz,
                batch.sensor_mask,
                batch.propagation_speed_m_s,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings = []
        for _ in range(runs):
            start = perf_counter()
            model(
                batch.csm,
                batch.positions_m,
                batch.frequencies_hz,
                batch.sensor_mask,
                batch.propagation_speed_m_s,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((perf_counter() - start) * 1000.0)
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    return {
        "device": device_name,
        "scope": "model_forward_batch1_synthetic_csm",
        "warmups": warmups,
        "runs": runs,
        "mean_latency_ms": float(statistics.fmean(timings)),
        "median_latency_ms": float(statistics.median(timings)),
        "p95_latency_ms": percentile(timings, 0.95),
        "peak_memory_bytes": peak_memory,
        "input": {
            "batch_size": 1,
            "sensors": config.sensors,
            "frequencies": config.frequencies,
            "snapshots": config.snapshots,
            "max_sources": config.max_sources,
            "geometry_kind": "ula",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile locked GCPR-DOA efficiency evidence.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "formal" / "efficiency_summary.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    cpu_model, checkpoint = load_model(args.checkpoint, torch.device("cpu"))
    profiles = [
        profile_device(args.checkpoint, args.config, "cpu", args.warmups, args.runs)
    ]
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA profiling requested but CUDA is unavailable")
        profiles.append(
            profile_device(args.checkpoint, args.config, "cuda", args.warmups, args.runs)
        )
    parameters = sum(parameter.numel() for parameter in cpu_model.parameters())
    trainable = sum(parameter.numel() for parameter in cpu_model.parameters() if parameter.requires_grad)
    config = simulation_config(checkpoint, args.config)
    result = {
        "schema_version": "2026-08-08",
        "checkpoint": str(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "parameter_count": int(parameters),
        "trainable_parameter_count": int(trainable),
        "estimated_forward_flops": estimate_forward_flops(cpu_model, config),
        "flop_estimate_scope": "model_forward_batch1_linear_layers_only",
        "model": checkpoint["model"],
        "profiles": profiles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
