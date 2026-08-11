from __future__ import annotations

import torch
from torch.nn import functional as F

from .losses import covariance_reconstruction_loss
from .types import DoABatch, DoAPrediction


def refine_directions(
    prediction: DoAPrediction,
    batch: DoABatch,
    steps: int = 3,
    step_size: float = 0.05,
) -> DoAPrediction:
    """Refine directions with a short, backtracked physics-only update."""
    if steps <= 0:
        return prediction
    directions = prediction.directions.detach()
    with torch.enable_grad():
        for _ in range(steps):
            directions = directions.requires_grad_(True)
            current = prediction.with_directions(directions)
            loss = covariance_reconstruction_loss(current, batch)
            gradient = torch.autograd.grad(loss, directions)[0]
            accepted = directions.detach()
            current_value = float(loss.detach())
            trial_step = step_size
            for _ in range(6):
                candidate = F.normalize(
                    directions.detach() - trial_step * gradient.detach(), dim=-1
                )
                candidate_value = float(
                    covariance_reconstruction_loss(
                        prediction.with_directions(candidate), batch
                    ).detach()
                )
                if candidate_value <= current_value:
                    accepted = candidate
                    break
                trial_step *= 0.5
            directions = accepted
    return prediction.with_directions(directions.detach())
