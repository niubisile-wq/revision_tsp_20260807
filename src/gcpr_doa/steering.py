from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def _batched_positions(positions_m: torch.Tensor, batch: int) -> torch.Tensor:
    if positions_m.ndim == 2:
        return positions_m.unsqueeze(0).expand(batch, -1, -1)
    return positions_m


def _batched_frequencies(frequencies_hz: torch.Tensor, batch: int) -> torch.Tensor:
    if frequencies_hz.ndim == 1:
        return frequencies_hz.unsqueeze(0).expand(batch, -1)
    return frequencies_hz


def _batched_speed(
    propagation_speed_m_s: float | torch.Tensor,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    speed = torch.as_tensor(propagation_speed_m_s, device=device, dtype=dtype)
    if speed.ndim == 0:
        speed = speed.expand(batch)
    return speed


def steering_vectors(
    directions: torch.Tensor,
    positions_m: torch.Tensor,
    frequencies_hz: torch.Tensor,
    propagation_speed_m_s: float | torch.Tensor,
) -> torch.Tensor:
    """Return far-field steering vectors with shape [B, F, M, K]."""
    if directions.ndim != 3 or directions.shape[-1] != 3:
        raise ValueError("directions must have shape [batch, source, 3]")
    batch = directions.shape[0]
    positions = _batched_positions(positions_m, batch)
    frequencies = _batched_frequencies(frequencies_hz, batch)
    speed = _batched_speed(
        propagation_speed_m_s, batch, directions.device, directions.dtype
    )
    directions = F.normalize(directions, dim=-1, eps=1e-8)
    delay_m = torch.einsum("bmc,bkc->bmk", positions, directions)
    phase = -2.0 * math.pi * frequencies[:, :, None, None] * delay_m[:, None]
    phase = phase / speed[:, None, None, None]
    return torch.polar(torch.ones_like(phase), phase)


def normalize_csm(csm: torch.Tensor, sensor_mask: torch.Tensor | None = None) -> torch.Tensor:
    if sensor_mask is not None:
        mask = sensor_mask[:, None, :, None] & sensor_mask[:, None, None, :]
        csm = csm * mask
    norm = (csm.real.square() + csm.imag.square()).sum(
        dim=(-2, -1),
        keepdim=True,
    ).sqrt().clamp_min(1e-8)
    return csm / norm


def reconstruct_covariance(
    directions: torch.Tensor,
    source_power: torch.Tensor,
    noise_power: torch.Tensor,
    existence_probability: torch.Tensor,
    positions_m: torch.Tensor,
    frequencies_hz: torch.Tensor,
    sensor_mask: torch.Tensor,
    propagation_speed_m_s: float | torch.Tensor,
) -> torch.Tensor:
    """Reconstruct a PSD cross-spectral matrix from a predicted source set."""
    steering = steering_vectors(
        directions, positions_m, frequencies_hz, propagation_speed_m_s
    )
    active_power = source_power * existence_probability[:, None, :]
    weighted = steering * active_power.clamp_min(0.0).sqrt()[:, :, None, :]
    csm = weighted @ weighted.conj().transpose(-2, -1)
    sensors = csm.shape[-1]
    eye = torch.eye(sensors, device=csm.device, dtype=csm.dtype)[None, None]
    csm = csm + noise_power.clamp_min(1e-8)[:, :, None, None] * eye
    mask = sensor_mask[:, None, :, None] & sensor_mask[:, None, None, :]
    return csm * mask
