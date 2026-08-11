from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcpr_doa.metrics import existence_calibration_scores  # noqa: E402
from gcpr_doa.model import GeometryConditionedDoANet  # noqa: E402
from gcpr_doa.refinement import refine_directions  # noqa: E402
from gcpr_doa.simulation import SimulationConfig, simulate_batch  # noqa: E402
from gcpr_doa.steering import normalize_csm  # noqa: E402


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = min(int(round((len(ordered) - 1) * quantile)), len(ordered) - 1)
    return float(ordered[index])


def load_model(path: Path, device: torch.device) -> tuple[GeometryConditionedDoANet, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = GeometryConditionedDoANet(**checkpoint["model"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def synthetic_batch(
    checkpoint: dict,
    model: GeometryConditionedDoANet,
    device: torch.device,
    seed: int,
) -> tuple:
    values = dict(checkpoint["config"]["simulation"])
    values.pop("geometry_kinds", None)
    values.pop("evaluation_geometry_kinds", None)
    values.pop("sensor_counts", None)
    values.pop("synthetic_stress_scenarios", None)
    values.pop("direction_domain_by_geometry", None)
    config = SimulationConfig(**values)
    config = replace(config, batch_size=1, sensors=min(config.sensors, 12))
    batch = simulate_batch(
        config,
        seed=seed,
        geometry_kind="ula",
        device=device,
    )
    if config.max_sources > model.max_sources:
        config = replace(config, max_sources=int(model.max_sources))
    return batch, config


def profile_stage(runs: int, warmups: int, fn) -> dict[str, float]:
    for _ in range(warmups):
        fn()
    times = []
    for _ in range(runs):
        start = perf_counter()
        fn()
        times.append((perf_counter() - start) * 1000.0)
    return {
        "mean_ms": float(statistics.fmean(times)),
        "median_ms": float(statistics.median(times)),
        "p95_ms": percentile(times, 0.95),
    }


def build_pair_features(model: GeometryConditionedDoANet, batch) -> tuple[torch.Tensor, torch.Tensor]:
    positions = batch.positions_m
    if positions.ndim == 2:
        positions = positions.unsqueeze(0)
    frequencies = batch.frequencies_hz
    if frequencies.ndim == 1:
        frequencies = frequencies.unsqueeze(0)
    speed = torch.as_tensor(batch.propagation_speed_m_s, device=batch.csm.device, dtype=batch.csm.real.dtype)
    if speed.ndim == 0:
        speed = speed.expand(batch.csm.shape[0])
    normalized = normalize_csm(batch.csm, batch.sensor_mask)
    diagonal = batch.csm.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-8)
    denominator = (diagonal[:, :, :, None] * diagonal[:, :, None, :]).sqrt()
    coherence = batch.csm / denominator
    delta = positions[:, :, None, :] - positions[:, None, :, :]
    geometry = delta[:, None] * frequencies[:, :, None, None, None] / speed[:, None, None, None, None]
    if not model.use_geometry:
        geometry = torch.zeros_like(geometry)
    log_frequency = frequencies.clamp_min(1.0).log()
    center = log_frequency.mean(dim=1, keepdim=True)
    scale = log_frequency.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    freq_feature = (log_frequency - center) / scale
    freq_grid = freq_feature[:, :, None, None, None].expand(-1, -1, batch.csm.shape[-1], batch.csm.shape[-1], -1)
    features = torch.cat(
        [
            normalized.real[..., None],
            normalized.imag[..., None],
            normalized.abs()[..., None],
            coherence.real[..., None],
            coherence.imag[..., None],
            coherence.abs()[..., None],
            geometry,
            freq_grid,
        ],
        dim=-1,
    )
    pair_mask = batch.sensor_mask[:, None, :, None] & batch.sensor_mask[:, None, None, :]
    off_diagonal = ~torch.eye(batch.csm.shape[-1], device=batch.csm.device, dtype=torch.bool)
    pair_mask = pair_mask & off_diagonal[None, None]
    return features, pair_mask


def measure_breakdown(
    model: GeometryConditionedDoANet,
    batch,
    warmups: int,
    runs: int,
) -> dict[str, object]:
    features, pair_mask = build_pair_features(model, batch)
    timings = {}

    def csm_prep() -> None:
        build_pair_features(model, batch)

    timings["csm_feature_extraction"] = profile_stage(runs, warmups, csm_prep)

    def pair_encoder() -> torch.Tensor:
        return model.pair_encoder(features)

    for _ in range(warmups):
        pair_encoder()
    pair_times = []
    encoded = None
    for _ in range(runs):
        start = perf_counter()
        encoded = pair_encoder()
        pair_times.append((perf_counter() - start) * 1000.0)
    timings["pair_encoder"] = {
        "mean_ms": float(statistics.fmean(pair_times)),
        "median_ms": float(statistics.median(pair_times)),
        "p95_ms": percentile(pair_times, 0.95),
    }

    weights = pair_mask[..., None].to(encoded.dtype)

    def masked_pooling() -> torch.Tensor:
        pooled = (encoded * weights).sum(dim=(2, 3))
        return pooled / weights.sum(dim=(2, 3)).clamp_min(1.0)

    for _ in range(warmups):
        masked_pooling()
    pool_times = []
    pooled = None
    for _ in range(runs):
        start = perf_counter()
        pooled = masked_pooling()
        pool_times.append((perf_counter() - start) * 1000.0)
    timings["masked_symmetric_pooling"] = {
        "mean_ms": float(statistics.fmean(pool_times)),
        "median_ms": float(statistics.median(pool_times)),
        "p95_ms": percentile(pool_times, 0.95),
    }

    def set_head() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        frequency_context = model.frequency_encoder(
            torch.cat([pooled, ((features[..., -1].mean(dim=(2, 3))))[..., None]], dim=-1)
        )
        global_context = model.global_encoder(frequency_context.mean(dim=1))
        query = global_context[:, None, :] + model.queries[None]
        query = model.query_decoder(query)
        directions = torch.nn.functional.normalize(model.direction_head(query), dim=-1, eps=1e-8)
        existence_logits = model.existence_head(query).squeeze(-1)
        power_features = torch.tanh(frequency_context[:, :, None, :] + query[:, None, :, :])
        source_power = torch.nn.functional.softplus(model.power_head(power_features).squeeze(-1)) + 1e-6
        noise_power = torch.nn.functional.softplus(model.noise_head(frequency_context).squeeze(-1)) + 1e-6
        return existence_logits, directions, source_power, noise_power

    for _ in range(warmups):
        set_head()
    head_times = []
    prediction = None
    for _ in range(runs):
        start = perf_counter()
        prediction = set_head()
        head_times.append((perf_counter() - start) * 1000.0)
    timings["set_valued_head"] = {
        "mean_ms": float(statistics.fmean(head_times)),
        "median_ms": float(statistics.median(head_times)),
        "p95_ms": percentile(head_times, 0.95),
    }

    initial = model(
        batch.csm,
        batch.positions_m,
        batch.frequencies_hz,
        batch.sensor_mask,
        batch.propagation_speed_m_s,
    )

    def refinement() -> None:
        refine_directions(initial, batch, steps=3)

    for _ in range(warmups):
        refinement()
    refine_times = []
    for _ in range(runs):
        start = perf_counter()
        refinement()
        refine_times.append((perf_counter() - start) * 1000.0)
    timings["refinement_3_steps"] = {
        "mean_ms": float(statistics.fmean(refine_times)),
        "median_ms": float(statistics.median(refine_times)),
        "p95_ms": percentile(refine_times, 0.95),
    }

    total = sum(value["mean_ms"] for value in timings.values())
    stages = [
        {
            "stage": stage,
            **values,
            "share": float(values["mean_ms"] / total if total > 0 else 0.0),
        }
        for stage, values in timings.items()
    ]
    return {
        "checkpoint": str(model.__class__.__name__),
        "stages": stages,
        "settings": {
            "warmups": warmups,
            "runs": runs,
            "batch_size": int(batch.csm.shape[0]),
            "sensors": int(batch.csm.shape[-1]),
            "frequencies": int(batch.csm.shape[1]),
            "snapshots": int(getattr(batch, "snapshots", 0) or 0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile GCPR-DOA runtime breakdown.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "formal" / "runtime_breakdown.json")
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260807)
    args = parser.parse_args()
    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    batch, _ = synthetic_batch(checkpoint, model, device, args.seed)
    result = measure_breakdown(model, batch, args.warmups, args.runs)
    result["checkpoint_path"] = str(args.checkpoint)
    result["seed"] = args.seed
    result["device"] = args.device
    result["calibration_probe"] = existence_calibration_scores(
        torch.tensor([0.1, 0.5, 0.9]).numpy(),
        torch.tensor([0.0, 1.0, 1.0]).numpy(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
