from __future__ import annotations

from dataclasses import dataclass, replace

import torch


@dataclass(frozen=True)
class DoABatch:
    """A padded batch of cross-spectral matrices and source directions.

    Directions use the local Cartesian frame of the array and must be unit
    vectors. Invalid sensors and target slots are identified by boolean masks.
    """

    csm: torch.Tensor
    positions_m: torch.Tensor
    frequencies_hz: torch.Tensor
    sensor_mask: torch.Tensor
    target_directions: torch.Tensor
    target_mask: torch.Tensor
    propagation_speed_m_s: float | torch.Tensor = 343.0
    direction_domain: str = "unknown"

    def validate(self) -> None:
        if not torch.is_complex(self.csm) or self.csm.ndim != 4:
            raise ValueError("csm must be complex with shape [batch, frequency, sensor, sensor]")
        batch, _, sensors, sensors_2 = self.csm.shape
        if sensors != sensors_2:
            raise ValueError("csm matrices must be square")
        if self.positions_m.shape not in {(sensors, 3), (batch, sensors, 3)}:
            raise ValueError("positions_m must have shape [sensor, 3] or [batch, sensor, 3]")
        if self.sensor_mask.shape != (batch, sensors):
            raise ValueError("sensor_mask must have shape [batch, sensor]")
        if self.target_directions.ndim != 3 or self.target_directions.shape[0] != batch:
            raise ValueError("target_directions must have shape [batch, target, 3]")
        if self.target_directions.shape[-1] != 3:
            raise ValueError("target directions must be three-dimensional")
        if self.target_mask.shape != self.target_directions.shape[:2]:
            raise ValueError("target_mask shape does not match target_directions")

    def to(self, device: torch.device | str) -> "DoABatch":
        speed = self.propagation_speed_m_s
        if isinstance(speed, torch.Tensor):
            speed = speed.to(device)
        return replace(
            self,
            csm=self.csm.to(device),
            positions_m=self.positions_m.to(device),
            frequencies_hz=self.frequencies_hz.to(device),
            sensor_mask=self.sensor_mask.to(device),
            target_directions=self.target_directions.to(device),
            target_mask=self.target_mask.to(device),
            propagation_speed_m_s=speed,
        )


@dataclass(frozen=True)
class DoAPrediction:
    existence_logits: torch.Tensor
    directions: torch.Tensor
    source_power: torch.Tensor
    noise_power: torch.Tensor

    @property
    def existence_probability(self) -> torch.Tensor:
        return self.existence_logits.sigmoid()

    def with_directions(self, directions: torch.Tensor) -> "DoAPrediction":
        return replace(self, directions=directions)
