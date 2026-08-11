import torch

from gcpr_doa.model import GeometryConditionedDoANet
from gcpr_doa.simulation import SimulationConfig, simulate_batch


def test_model_supports_variable_source_count_and_finite_outputs():
    batch = simulate_batch(
        SimulationConfig(batch_size=3, sensors=6, frequencies=3, snapshots=8),
        seed=7,
        geometry_kind="planar",
    )
    model = GeometryConditionedDoANet(max_sources=3, hidden_dim=32)
    prediction = model(
        batch.csm,
        batch.positions_m,
        batch.frequencies_hz,
        batch.sensor_mask,
    )
    assert prediction.directions.shape == (3, 3, 3)
    assert prediction.source_power.shape == (3, 3, 3)
    assert prediction.noise_power.shape == (3, 3)
    assert torch.isfinite(prediction.directions).all()
    assert torch.allclose(prediction.directions.norm(dim=-1), torch.ones(3, 3), atol=1e-5)


def test_sensor_permutation_does_not_change_prediction():
    torch.manual_seed(3)
    batch = simulate_batch(
        SimulationConfig(batch_size=2, sensors=6, frequencies=3, snapshots=8),
        seed=9,
        geometry_kind="random",
    )
    model = GeometryConditionedDoANet(max_sources=3, hidden_dim=32).eval()
    original = model(
        batch.csm,
        batch.positions_m,
        batch.frequencies_hz,
        batch.sensor_mask,
    )
    order = torch.tensor([4, 1, 5, 0, 3, 2])
    permuted_csm = batch.csm[:, :, order][:, :, :, order]
    permuted = model(
        permuted_csm,
        batch.positions_m[order],
        batch.frequencies_hz,
        batch.sensor_mask[:, order],
    )
    assert torch.allclose(original.existence_logits, permuted.existence_logits, atol=1e-6)
    assert torch.allclose(original.directions, permuted.directions, atol=1e-6)
    assert torch.allclose(original.source_power, permuted.source_power, atol=1e-6)


def test_no_geometry_ablation_retains_public_output_contract():
    batch = simulate_batch(
        SimulationConfig(batch_size=1, sensors=4, frequencies=2, snapshots=8),
        seed=19,
    )
    model = GeometryConditionedDoANet(
        max_sources=2, hidden_dim=16, use_geometry=False
    )
    prediction = model(
        batch.csm,
        batch.positions_m,
        batch.frequencies_hz,
        batch.sensor_mask,
    )
    assert prediction.directions.shape == (1, 2, 3)
