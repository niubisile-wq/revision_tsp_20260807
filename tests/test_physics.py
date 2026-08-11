import torch

from gcpr_doa.losses import covariance_reconstruction_loss, gcpr_loss
from gcpr_doa.refinement import refine_directions
from gcpr_doa.simulation import SimulationConfig, simulate_batch
from gcpr_doa.steering import normalize_csm, reconstruct_covariance, steering_vectors
from gcpr_doa.types import DoABatch, DoAPrediction


def test_steering_vector_matches_known_delay():
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    direction = torch.tensor([[[1.0, 0.0, 0.0]]])
    steering = steering_vectors(direction, positions, torch.tensor([1.0]), 1.0)
    assert torch.allclose(steering[0, 0, :, 0], torch.tensor([1.0 + 0j, -1.0 + 0j]), atol=1e-5)


def test_exact_physical_prediction_has_negligible_reconstruction_loss():
    directions = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]])
    positions = torch.tensor(
        [[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]
    )
    frequencies = torch.tensor([500.0, 1000.0])
    power = torch.tensor([[[1.0, 0.7], [0.8, 1.1]]])
    noise = torch.tensor([[0.1, 0.1]])
    logits = torch.full((1, 2), 20.0)
    mask = torch.ones(1, 3, dtype=torch.bool)
    csm = reconstruct_covariance(
        directions,
        power,
        noise,
        logits.sigmoid(),
        positions,
        frequencies,
        mask,
        343.0,
    )
    batch = DoABatch(
        csm=csm,
        positions_m=positions,
        frequencies_hz=frequencies,
        sensor_mask=mask,
        target_directions=directions,
        target_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    prediction = DoAPrediction(logits, directions, power, noise)
    losses = gcpr_loss(prediction, batch)
    assert covariance_reconstruction_loss(prediction, batch) < 1e-10
    assert losses["direction_rad"] < 1e-3


def test_refinement_does_not_increase_physics_residual():
    batch = simulate_batch(
        SimulationConfig(batch_size=2, sensors=6, frequencies=3, snapshots=16),
        seed=11,
    )
    prediction = DoAPrediction(
        existence_logits=torch.full((2, 3), 2.0),
        directions=torch.nn.functional.normalize(torch.randn(2, 3, 3), dim=-1),
        source_power=torch.ones(2, 3, 3),
        noise_power=torch.ones(2, 3) * 0.2,
    )
    before = covariance_reconstruction_loss(prediction, batch)
    refined = refine_directions(prediction, batch, steps=3)
    after = covariance_reconstruction_loss(refined, batch)
    assert after <= before + 1e-7


def test_complex_csm_normalization_matches_frobenius_norm():
    csm = torch.tensor(
        [[[[1.0 + 2.0j, 0.5 - 0.5j], [0.5 + 0.5j, 3.0 + 0.0j]]]],
        dtype=torch.complex64,
    )
    normalized = normalize_csm(csm)
    expected = csm / (csm.real.square() + csm.imag.square()).sum(
        dim=(-2, -1),
        keepdim=True,
    ).sqrt()
    assert torch.allclose(normalized, expected)


def test_complex_csm_normalization_cuda_backward_smoke():
    if not torch.cuda.is_available():
        return
    real = torch.randn(2, 3, 4, 4, device="cuda", requires_grad=True)
    imaginary = torch.randn(2, 3, 4, 4, device="cuda", requires_grad=True)
    csm = torch.complex(real, imaginary)
    loss = normalize_csm(csm).abs().square().mean()
    loss.backward()
    assert real.grad is not None
    assert imaginary.grad is not None
    assert torch.isfinite(real.grad).all()
    assert torch.isfinite(imaginary.grad).all()
