from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .steering import steering_vectors
from .types import DoABatch


@dataclass(frozen=True)
class SimulationConfig:
    batch_size: int = 16
    sensors: int = 12
    frequencies: int = 8
    snapshots: int = 32
    max_sources: int = 3
    min_snr_db: float = -15.0
    max_snr_db: float = 10.0
    min_frequency_hz: float = 500.0
    max_frequency_hz: float = 3500.0
    aperture_m: float = 0.30
    propagation_speed_m_s: float = 343.0
    sensor_position_jitter_m: float = 0.0
    sensor_dropout_prob: float = 0.0
    coherent_sources: bool = False
    direction_domain: str = "auto"


def make_geometry(
    kind: str,
    sensors: int,
    aperture_m: float,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    if sensors < 2:
        raise ValueError("at least two sensors are required")
    if kind == "ula":
        x = torch.linspace(-aperture_m / 2, aperture_m / 2, sensors, device=device)
        return torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=-1)
    if kind == "planar":
        side = math.ceil(math.sqrt(sensors))
        axis = torch.linspace(-aperture_m / 2, aperture_m / 2, side, device=device)
        x, y = torch.meshgrid(axis, axis, indexing="ij")
        positions = torch.stack(
            [x.flatten(), y.flatten(), torch.zeros(side * side, device=device)], dim=-1
        )[:sensors]
        return positions - positions.mean(dim=0, keepdim=True)
    if kind == "spherical":
        index = torch.arange(sensors, device=device, dtype=torch.float32) + 0.5
        phi = torch.acos(1.0 - 2.0 * index / sensors)
        theta = math.pi * (1.0 + math.sqrt(5.0)) * index
        radius = aperture_m / 2.0
        return radius * torch.stack(
            [torch.sin(phi) * torch.cos(theta), torch.sin(phi) * torch.sin(theta), torch.cos(phi)],
            dim=-1,
        )
    if kind == "random":
        positions = torch.rand(
            sensors, 3, generator=generator, device=device
        ) - 0.5
        positions = positions / positions.norm(dim=-1).amax().clamp_min(1e-8)
        return positions * aperture_m
    raise ValueError(f"unknown geometry kind: {kind}")


def random_directions(
    count: int,
    generator: torch.Generator,
    device: torch.device | str,
    domain: str = "full_sphere",
) -> torch.Tensor:
    if domain == "azimuth_front":
        azimuth = (
            torch.rand(count, generator=generator, device=device) - 0.5
        ) * math.pi
        return torch.stack(
            [torch.sin(azimuth), torch.cos(azimuth), torch.zeros_like(azimuth)],
            dim=-1,
        )
    if domain == "upper_hemisphere":
        vectors = torch.randn(count, 3, generator=generator, device=device)
        vectors[:, 2] = vectors[:, 2].abs().clamp_min(1e-6)
        return F.normalize(vectors, dim=-1)
    if domain != "full_sphere":
        raise ValueError(f"unknown direction domain: {domain}")
    vectors = torch.randn(count, 3, generator=generator, device=device)
    return F.normalize(vectors, dim=-1)


def resolve_direction_domain(geometry_kind: str, requested_domain: str = "auto") -> str:
    if requested_domain != "auto":
        return requested_domain
    if geometry_kind == "ula":
        return "azimuth_front"
    if geometry_kind == "planar":
        return "upper_hemisphere"
    return "full_sphere"


def _complex_normal(
    shape: tuple[int, ...],
    generator: torch.Generator,
    device: torch.device | str,
) -> torch.Tensor:
    real = torch.randn(shape, generator=generator, device=device)
    imaginary = torch.randn(shape, generator=generator, device=device)
    return torch.complex(real, imaginary) / math.sqrt(2.0)


def simulate_batch(
    config: SimulationConfig,
    seed: int,
    geometry_kind: str = "ula",
    device: torch.device | str = "cpu",
) -> DoABatch:
    generator = torch.Generator(device=device).manual_seed(seed)
    direction_domain = resolve_direction_domain(geometry_kind, config.direction_domain)
    positions = make_geometry(
        geometry_kind,
        config.sensors,
        config.aperture_m,
        generator,
        device,
    )
    positions_batch = positions.unsqueeze(0).expand(config.batch_size, -1, -1).clone()
    sensor_mask = torch.ones(
        config.batch_size, config.sensors, dtype=torch.bool, device=device
    )
    frequencies = torch.linspace(
        config.min_frequency_hz,
        config.max_frequency_hz,
        config.frequencies,
        device=device,
    )
    target_directions = torch.zeros(
        config.batch_size, config.max_sources, 3, device=device
    )
    target_mask = torch.zeros(
        config.batch_size, config.max_sources, dtype=torch.bool, device=device
    )
    csm = torch.zeros(
        config.batch_size,
        config.frequencies,
        config.sensors,
        config.sensors,
        dtype=torch.complex64,
        device=device,
    )
    for item in range(config.batch_size):
        item_positions = positions_batch[item]
        if config.sensor_position_jitter_m > 0:
            jitter = torch.randn(
                item_positions.shape, generator=generator, device=device
            ) * config.sensor_position_jitter_m
            item_positions = item_positions + jitter
            item_positions = item_positions - item_positions.mean(dim=0, keepdim=True)
            positions_batch[item] = item_positions
        if config.sensor_dropout_prob > 0:
            keep = torch.rand(config.sensors, generator=generator, device=device) >= config.sensor_dropout_prob
            if int(keep.sum().item()) < 2:
                keep[:] = False
                keep[:2] = True
            sensor_mask[item] = keep
        source_count = int(
            torch.randint(
                1, config.max_sources + 1, (1,), generator=generator, device=device
            ).item()
        )
        directions = random_directions(source_count, generator, device, direction_domain)
        target_directions[item, :source_count] = directions
        target_mask[item, :source_count] = True
        steering = steering_vectors(
            directions[None],
            item_positions,
            frequencies,
            config.propagation_speed_m_s,
        )[0]
        snr_db = torch.empty(1, device=device).uniform_(
            config.min_snr_db, config.max_snr_db, generator=generator
        )
        noise_variance = 10.0 ** (-snr_db / 10.0)
        source_power = torch.empty(
            config.frequencies, source_count, device=device
        ).uniform_(0.5, 1.5, generator=generator)
        if config.coherent_sources and source_count > 1:
            base = _complex_normal((config.frequencies, 1, config.snapshots), generator, device)
            gains = _complex_normal((config.frequencies, source_count, 1), generator, device)
            sources = base * gains * source_power.sqrt()[:, :, None]
        else:
            sources = _complex_normal(
                (config.frequencies, source_count, config.snapshots), generator, device
            ) * source_power.sqrt()[:, :, None]
        noise = _complex_normal(
            (config.frequencies, config.sensors, config.snapshots), generator, device
        ) * noise_variance.sqrt()
        snapshots = steering @ sources + noise
        item_csm = snapshots @ snapshots.conj().transpose(-2, -1) / config.snapshots
        if config.sensor_dropout_prob > 0:
            mask = sensor_mask[item]
            item_csm = item_csm * (mask[:, None] & mask[None, :])
        csm[item] = item_csm
    positions_out = positions_batch if (config.sensor_position_jitter_m > 0 or config.sensor_dropout_prob > 0) else positions
    batch = DoABatch(
        csm=csm,
        positions_m=positions_out,
        frequencies_hz=frequencies,
        sensor_mask=sensor_mask,
        target_directions=target_directions,
        target_mask=target_mask,
        propagation_speed_m_s=config.propagation_speed_m_s,
        direction_domain=direction_domain,
    )
    batch.validate()
    return batch
