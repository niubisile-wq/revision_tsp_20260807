from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .steering import steering_vectors


def spherical_grid(azimuth_points: int = 181, elevation_points: int = 61) -> torch.Tensor:
    azimuth = torch.linspace(-math.pi, math.pi, azimuth_points)
    elevation = torch.linspace(-math.pi / 2, math.pi / 2, elevation_points)
    az, el = torch.meshgrid(azimuth, elevation, indexing="ij")
    directions = torch.stack(
        [torch.cos(el) * torch.sin(az), torch.cos(el) * torch.cos(az), torch.sin(el)],
        dim=-1,
    )
    return directions.reshape(-1, 3)


def _steering_grid(
    grid_directions: torch.Tensor,
    positions_m: torch.Tensor,
    frequencies_hz: torch.Tensor,
    propagation_speed_m_s: float,
) -> torch.Tensor:
    return steering_vectors(
        grid_directions[None], positions_m, frequencies_hz, propagation_speed_m_s
    )[0]


def srp_phat_spectrum(
    csm: torch.Tensor,
    positions_m: torch.Tensor,
    frequencies_hz: torch.Tensor,
    grid_directions: torch.Tensor,
    propagation_speed_m_s: float = 343.0,
) -> torch.Tensor:
    diagonal = csm.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-8)
    coherence = csm / (diagonal[:, :, None] * diagonal[:, None, :]).sqrt()
    steering = _steering_grid(
        grid_directions.to(csm.device), positions_m, frequencies_hz, propagation_speed_m_s
    )
    power = torch.einsum("fmg,fmn,fng->fg", steering.conj(), coherence, steering).real
    return power.mean(dim=0)


def music_spectrum(
    csm: torch.Tensor,
    positions_m: torch.Tensor,
    frequencies_hz: torch.Tensor,
    grid_directions: torch.Tensor,
    source_count: int,
    propagation_speed_m_s: float = 343.0,
) -> torch.Tensor:
    steering = _steering_grid(
        grid_directions.to(csm.device), positions_m, frequencies_hz, propagation_speed_m_s
    )
    spectra = []
    for frequency_index in range(csm.shape[0]):
        _, eigenvectors = torch.linalg.eigh(csm[frequency_index])
        noise = eigenvectors[:, : max(csm.shape[-1] - source_count, 1)]
        projection = noise @ noise.conj().T
        denominator = torch.einsum(
            "mg,mn,ng->g",
            steering[frequency_index].conj(),
            projection,
            steering[frequency_index],
        ).real.clamp_min(1e-8)
        spectra.append(1.0 / denominator)
    return torch.stack(spectra).mean(dim=0)


def norm_music_spectrum(
    csm: torch.Tensor,
    positions_m: torch.Tensor,
    frequencies_hz: torch.Tensor,
    grid_directions: torch.Tensor,
    source_count: int,
    propagation_speed_m_s: float = 343.0,
) -> torch.Tensor:
    steering = _steering_grid(
        grid_directions.to(csm.device), positions_m, frequencies_hz, propagation_speed_m_s
    )
    spectra = []
    for frequency_index in range(csm.shape[0]):
        _, eigenvectors = torch.linalg.eigh(csm[frequency_index])
        noise = eigenvectors[:, : max(csm.shape[-1] - source_count, 1)]
        projection = noise @ noise.conj().T
        denominator = torch.einsum(
            "mg,mn,ng->g",
            steering[frequency_index].conj(),
            projection,
            steering[frequency_index],
        ).real.clamp_min(1e-8)
        spectrum = 1.0 / denominator
        spectra.append(spectrum / spectrum.max().clamp_min(1e-8))
    return torch.stack(spectra).mean(dim=0)


def sparse_bayesian_spectrum(
    csm: torch.Tensor,
    positions_m: torch.Tensor,
    frequencies_hz: torch.Tensor,
    grid_directions: torch.Tensor,
    propagation_speed_m_s: float = 343.0,
    iterations: int = 20,
) -> torch.Tensor:
    """Covariance-domain fixed-point SBL spectrum, averaged over frequencies."""
    steering = _steering_grid(
        grid_directions.to(csm.device), positions_m, frequencies_hz, propagation_speed_m_s
    )
    spectra = []
    sensors = csm.shape[-1]
    eye = torch.eye(sensors, device=csm.device, dtype=csm.dtype)
    for frequency_index in range(csm.shape[0]):
        matrix = csm[frequency_index]
        dictionary = steering[frequency_index]
        gamma = torch.ones(dictionary.shape[1], device=csm.device) / dictionary.shape[1]
        noise = (matrix.diagonal().real.mean() * 0.05).clamp_min(1e-6)
        for _ in range(iterations):
            covariance = (dictionary * gamma[None]) @ dictionary.conj().T + noise * eye
            inverse = torch.linalg.pinv(covariance)
            inverse_dictionary = inverse @ dictionary
            numerator = torch.einsum(
                "mg,mn,ng->g",
                inverse_dictionary.conj(),
                matrix,
                inverse_dictionary,
            ).real.clamp_min(1e-12)
            denominator = torch.einsum(
                "mg,mg->g", dictionary.conj(), inverse_dictionary
            ).real.clamp_min(1e-12)
            gamma = gamma * torch.sqrt(numerator / denominator)
            gamma = gamma / gamma.mean().clamp_min(1e-8)
        spectra.append(gamma)
    return torch.stack(spectra).mean(dim=0)


def select_spectrum_peaks(
    spectrum: torch.Tensor,
    grid_directions: torch.Tensor,
    source_count: int,
    minimum_separation_deg: float = 5.0,
) -> torch.Tensor:
    selected: list[int] = []
    cosine_limit = math.cos(math.radians(minimum_separation_deg))
    for index in spectrum.argsort(descending=True).tolist():
        direction = F.normalize(grid_directions[index], dim=-1)
        if all(float(direction @ F.normalize(grid_directions[other], dim=-1)) < cosine_limit for other in selected):
            selected.append(index)
        if len(selected) == source_count:
            break
    return grid_directions[selected]


def estimate_source_count_from_spectrum(
    spectrum: torch.Tensor,
    max_sources: int,
    relative_threshold: float = 0.5,
) -> int:
    if max_sources < 1:
        raise ValueError("max_sources must be at least 1")
    values = spectrum.detach().real
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return 1
    floor = finite.median()
    peak = finite.max()
    dynamic_range = (peak - floor).clamp_min(1e-8)
    normalized = (values - floor) / dynamic_range
    count = int((normalized >= relative_threshold).sum().item())
    return max(1, min(max_sources, count))


def select_spectrum_peaks_auto(
    spectrum: torch.Tensor,
    grid_directions: torch.Tensor,
    max_sources: int,
    relative_threshold: float = 0.5,
    minimum_separation_deg: float = 5.0,
) -> torch.Tensor:
    source_count = estimate_source_count_from_spectrum(
        spectrum, max_sources=max_sources, relative_threshold=relative_threshold
    )
    return select_spectrum_peaks(
        spectrum,
        grid_directions,
        source_count=source_count,
        minimum_separation_deg=minimum_separation_deg,
    )
