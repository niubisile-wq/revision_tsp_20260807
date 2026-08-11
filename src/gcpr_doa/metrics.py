from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F


def pairwise_angular_distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first = F.normalize(first, dim=-1, eps=1e-8)
    second = F.normalize(second, dim=-1, eps=1e-8)
    cosine = torch.einsum("ic,jc->ij", first, second).clamp(-1.0, 1.0)
    return torch.acos(cosine)


def assigned_angular_errors(
    predicted: torch.Tensor, target: torch.Tensor
) -> list[float]:
    if predicted.numel() == 0 or target.numel() == 0:
        return []
    distances = pairwise_angular_distance(predicted, target)
    if predicted.shape[0] <= target.shape[0]:
        smaller, larger = predicted.shape[0], target.shape[0]
        candidates = permutations(range(larger), smaller)
        return min(
            ([float(distances[i, j]) for i, j in enumerate(choice)] for choice in candidates),
            key=sum,
        )
    candidates = permutations(range(predicted.shape[0]), target.shape[0])
    return min(
        ([float(distances[i, j]) for j, i in enumerate(choice)] for choice in candidates),
        key=sum,
    )


def assignment_aware_existence_targets(
    prediction_slots: torch.Tensor,
    target_slots: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    """Mark prediction slots that are closest to present targets under set matching."""
    targets = target_slots[target_mask]
    existence = torch.zeros(
        prediction_slots.shape[0],
        dtype=torch.float32,
        device=prediction_slots.device,
    )
    if targets.numel() == 0:
        return existence
    distances = pairwise_angular_distance(prediction_slots, targets)
    target_count = targets.shape[0]
    if target_count > prediction_slots.shape[0]:
        raise ValueError("target count exceeds prediction slots")
    best_cost = None
    best_indices: tuple[int, ...] | None = None
    for prediction_indices in permutations(range(prediction_slots.shape[0]), target_count):
        cost = sum(float(distances[prediction_index, target_index]) for target_index, prediction_index in enumerate(prediction_indices))
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_indices = prediction_indices
    if best_indices is not None:
        existence[list(best_indices)] = 1.0
    return existence


def ospa_distance(
    predicted: torch.Tensor,
    target: torch.Tensor,
    cutoff_rad: float = np.pi / 2,
) -> float:
    predicted_count = predicted.shape[0]
    target_count = target.shape[0]
    if predicted_count == 0 and target_count == 0:
        return 0.0
    errors = assigned_angular_errors(predicted, target)
    localization = sum(min(error, cutoff_rad) for error in errors)
    cardinality = cutoff_rad * abs(predicted_count - target_count)
    return (localization + cardinality) / max(predicted_count, target_count)


def source_count_scores(predicted_counts: np.ndarray, target_counts: np.ndarray) -> dict[str, float]:
    predicted_counts = np.asarray(predicted_counts)
    target_counts = np.asarray(target_counts)
    if predicted_counts.shape != target_counts.shape:
        raise ValueError("predicted_counts and target_counts must have the same shape")
    true_positive = np.minimum(predicted_counts, target_counts).sum()
    false_positive = np.maximum(predicted_counts - target_counts, 0).sum()
    false_negative = np.maximum(target_counts - predicted_counts, 0).sum()
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    exact_accuracy = float((predicted_counts == target_counts).mean()) if predicted_counts.size else 0.0
    return {
        "exact_accuracy": exact_accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def threshold_accuracy(angular_error_deg: float, threshold_deg: float) -> float:
    if not np.isfinite(angular_error_deg):
        return 0.0
    return float(angular_error_deg <= threshold_deg)


def localized_detection_scores(
    angular_errors: list[float],
    predicted_count: int,
    target_count: int,
    threshold_rad: float,
) -> dict[str, float]:
    """Score localization after assignment, with misses and false alarms visible."""
    true_positive = sum(error <= threshold_rad for error in angular_errors)
    precision = true_positive / max(predicted_count, 1)
    recall = true_positive / max(target_count, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    source_accuracy = (
        true_positive / len(angular_errors) if angular_errors else 0.0
    )
    return {
        "source_accuracy": float(source_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def existence_calibration_scores(
    probabilities: np.ndarray,
    targets: np.ndarray,
    bins: int = 10,
) -> dict[str, float]:
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    targets = np.asarray(targets, dtype=float).reshape(-1)
    if probabilities.shape != targets.shape:
        raise ValueError("probabilities and targets must have the same shape")
    if probabilities.size == 0:
        return {"brier": float("nan"), "ece": float("nan")}
    probabilities = np.clip(probabilities, 0.0, 1.0)
    brier = float(np.mean((probabilities - targets) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        left = edges[index]
        right = edges[index + 1]
        if index == bins - 1:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)
        if not mask.any():
            continue
        confidence = float(probabilities[mask].mean())
        accuracy = float(targets[mask].mean())
        ece += float(mask.mean()) * abs(confidence - accuracy)
    return {"brier": brier, "ece": float(ece)}


def recording_bootstrap_interval(
    frame: pd.DataFrame,
    value_column: str,
    recording_column: str = "recording_id",
    draws: int = 10_000,
    seed: int = 20260807,
) -> dict[str, float]:
    """Bootstrap whole recordings so correlated frames are never resampled alone."""
    grouped = frame.groupby(recording_column)[value_column].mean()
    if grouped.empty:
        raise ValueError("no recordings available for bootstrap")
    values = grouped.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "recordings": int(len(values)),
    }
