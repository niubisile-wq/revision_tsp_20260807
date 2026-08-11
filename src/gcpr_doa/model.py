from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .steering import _batched_frequencies, _batched_positions, normalize_csm
from .types import DoAPrediction


class GeometryConditionedDoANet(nn.Module):
    """Permutation-invariant covariance set predictor for arbitrary arrays."""

    def __init__(
        self,
        max_sources: int = 3,
        hidden_dim: int = 128,
        use_geometry: bool = True,
    ):
        super().__init__()
        self.max_sources = max_sources
        self.hidden_dim = hidden_dim
        self.use_geometry = use_geometry
        self.pair_encoder = nn.Sequential(
            nn.Linear(10, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.frequency_encoder = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.global_encoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.queries = nn.Parameter(torch.randn(max_sources, hidden_dim) * 0.02)
        self.query_decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.existence_head = nn.Linear(hidden_dim, 1)
        self.direction_head = nn.Linear(hidden_dim, 3)
        self.power_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.noise_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    @staticmethod
    def _frequency_feature(frequencies: torch.Tensor) -> torch.Tensor:
        log_frequency = frequencies.clamp_min(1.0).log()
        center = log_frequency.mean(dim=1, keepdim=True)
        scale = log_frequency.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        return (log_frequency - center) / scale

    def _encode_pairs(
        self,
        csm: torch.Tensor,
        positions_m: torch.Tensor,
        frequencies_hz: torch.Tensor,
        sensor_mask: torch.Tensor,
        propagation_speed_m_s: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, sensors, _ = csm.shape
        positions = _batched_positions(positions_m, batch)
        frequencies = _batched_frequencies(frequencies_hz, batch)
        speed = torch.as_tensor(
            propagation_speed_m_s, device=csm.device, dtype=csm.real.dtype
        )
        if speed.ndim == 0:
            speed = speed.expand(batch)

        normalized = normalize_csm(csm, sensor_mask)
        diagonal = csm.diagonal(dim1=-2, dim2=-1).real.clamp_min(1e-8)
        denominator = (diagonal[:, :, :, None] * diagonal[:, :, None, :]).sqrt()
        coherence = csm / denominator

        delta = positions[:, :, None, :] - positions[:, None, :, :]
        geometry = (
            delta[:, None]
            * frequencies[:, :, None, None, None]
            / speed[:, None, None, None, None]
        )
        if not self.use_geometry:
            geometry = torch.zeros_like(geometry)
        freq_feature = self._frequency_feature(frequencies)
        freq_grid = freq_feature[:, :, None, None, None].expand(
            -1, -1, sensors, sensors, -1
        )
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
        encoded = self.pair_encoder(features)
        pair_mask = sensor_mask[:, None, :, None] & sensor_mask[:, None, None, :]
        off_diagonal = ~torch.eye(sensors, device=csm.device, dtype=torch.bool)
        pair_mask = pair_mask & off_diagonal[None, None]
        weights = pair_mask[..., None].to(encoded.dtype)
        pooled = (encoded * weights).sum(dim=(2, 3))
        pooled = pooled / weights.sum(dim=(2, 3)).clamp_min(1.0)
        frequency_context = self.frequency_encoder(
            torch.cat([pooled, freq_feature[..., None]], dim=-1)
        )
        global_context = self.global_encoder(frequency_context.mean(dim=1))
        return frequency_context, global_context

    def forward(
        self,
        csm: torch.Tensor,
        positions_m: torch.Tensor,
        frequencies_hz: torch.Tensor,
        sensor_mask: torch.Tensor,
        propagation_speed_m_s: float | torch.Tensor = 343.0,
    ) -> DoAPrediction:
        frequency_context, global_context = self._encode_pairs(
            csm,
            positions_m,
            frequencies_hz,
            sensor_mask,
            propagation_speed_m_s,
        )
        query = global_context[:, None, :] + self.queries[None]
        query = self.query_decoder(query)
        directions = F.normalize(self.direction_head(query), dim=-1, eps=1e-8)
        existence_logits = self.existence_head(query).squeeze(-1)
        power_features = torch.tanh(
            frequency_context[:, :, None, :] + query[:, None, :, :]
        )
        source_power = F.softplus(self.power_head(power_features).squeeze(-1)) + 1e-6
        noise_power = F.softplus(self.noise_head(frequency_context).squeeze(-1)) + 1e-6
        return DoAPrediction(
            existence_logits=existence_logits,
            directions=directions,
            source_power=source_power,
            noise_power=noise_power,
        )
