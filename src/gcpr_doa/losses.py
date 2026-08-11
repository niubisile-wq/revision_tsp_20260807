from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import torch
from torch.nn import functional as F

from .steering import reconstruct_covariance
from .types import DoABatch, DoAPrediction


@dataclass(frozen=True)
class LossWeights:
    direction: float = 1.0
    existence: float = 0.25
    reconstruction: float = 0.1


def angular_distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first = F.normalize(first, dim=-1, eps=1e-8)
    second = F.normalize(second, dim=-1, eps=1e-8)
    cosine = (first * second).sum(dim=-1).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    return torch.acos(cosine)


def optimal_assignments(
    prediction: DoAPrediction, batch: DoABatch
) -> list[list[tuple[int, int]]]:
    """Match present targets to unique prediction slots for K <= 3."""
    assignments: list[list[tuple[int, int]]] = []
    max_sources = prediction.directions.shape[1]
    for item in range(prediction.directions.shape[0]):
        target_indices = batch.target_mask[item].nonzero(as_tuple=False).flatten().tolist()
        if not target_indices:
            assignments.append([])
            continue
        if len(target_indices) > max_sources:
            raise ValueError("target count exceeds model max_sources")
        best_cost = None
        best_pairs: list[tuple[int, int]] = []
        for prediction_indices in permutations(range(max_sources), len(target_indices)):
            pairs = list(zip(prediction_indices, target_indices, strict=True))
            cost = sum(
                angular_distance(
                    prediction.directions[item, pred_idx],
                    batch.target_directions[item, target_idx],
                )
                for pred_idx, target_idx in pairs
            )
            score = float(cost.detach())
            if best_cost is None or score < best_cost:
                best_cost = score
                best_pairs = pairs
        assignments.append(best_pairs)
    return assignments


def covariance_reconstruction_loss(
    prediction: DoAPrediction, batch: DoABatch
) -> torch.Tensor:
    reconstructed = reconstruct_covariance(
        prediction.directions,
        prediction.source_power,
        prediction.noise_power,
        prediction.existence_probability,
        batch.positions_m,
        batch.frequencies_hz,
        batch.sensor_mask,
        batch.propagation_speed_m_s,
    )
    observed_diagonal = batch.csm.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-8)
    reconstructed_diagonal = reconstructed.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-8)
    observed_coherence = batch.csm / (
        observed_diagonal[:, :, :, None] * observed_diagonal[:, :, None, :]
    ).sqrt()
    reconstructed_coherence = reconstructed / (
        reconstructed_diagonal[:, :, :, None] * reconstructed_diagonal[:, :, None, :]
    ).sqrt()
    batch_size, _, sensors, _ = batch.csm.shape
    sensor_mask = batch.sensor_mask
    pair_mask = sensor_mask[:, None, :, None] & sensor_mask[:, None, None, :]
    off_diagonal = ~torch.eye(sensors, device=batch.csm.device, dtype=torch.bool)
    off_diagonal_mask = pair_mask & off_diagonal[None, None]
    off_diagonal_residual = (
        observed_coherence - reconstructed_coherence
    ).abs().square()
    off_diagonal_loss = (
        off_diagonal_residual * off_diagonal_mask.to(off_diagonal_residual.dtype)
    ).sum() / off_diagonal_mask.sum().clamp_min(1)

    diagonal_mask = sensor_mask[:, None, :].expand(batch_size, batch.csm.shape[1], sensors)
    observed_energy = observed_diagonal.log()
    reconstructed_energy = reconstructed_diagonal.log()
    diagonal_residual = (observed_energy - reconstructed_energy).square()
    diagonal_loss = (
        diagonal_residual * diagonal_mask.to(diagonal_residual.dtype)
    ).sum() / diagonal_mask.sum().clamp_min(1)
    return off_diagonal_loss + 0.1 * diagonal_loss


def gcpr_loss(
    prediction: DoAPrediction,
    batch: DoABatch,
    weights: LossWeights = LossWeights(),
) -> dict[str, torch.Tensor]:
    batch.validate()
    assignments = optimal_assignments(prediction, batch)
    existence_target = torch.zeros_like(prediction.existence_logits)
    direction_terms: list[torch.Tensor] = []
    for item, pairs in enumerate(assignments):
        for prediction_index, target_index in pairs:
            existence_target[item, prediction_index] = 1.0
            direction_terms.append(
                angular_distance(
                    prediction.directions[item, prediction_index],
                    batch.target_directions[item, target_index],
                )
            )
    direction_loss = (
        torch.stack(direction_terms).mean()
        if direction_terms
        else prediction.directions.sum() * 0.0
    )
    existence_loss = F.binary_cross_entropy_with_logits(
        prediction.existence_logits, existence_target
    )
    reconstruction_loss = covariance_reconstruction_loss(prediction, batch)
    total = (
        weights.direction * direction_loss
        + weights.existence * existence_loss
        + weights.reconstruction * reconstruction_loss
    )
    return {
        "total": total,
        "direction_rad": direction_loss,
        "existence": existence_loss,
        "reconstruction": reconstruction_loss,
    }
