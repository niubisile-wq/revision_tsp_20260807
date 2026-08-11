import math

import numpy as np
import pandas as pd
import torch

from gcpr_doa.baselines import (
    estimate_source_count_from_spectrum,
    music_spectrum,
    norm_music_spectrum,
    select_spectrum_peaks,
    select_spectrum_peaks_auto,
    sparse_bayesian_spectrum,
    srp_phat_spectrum,
)
from gcpr_doa.simulation import SimulationConfig, simulate_batch
from gcpr_doa.metrics import (
    assignment_aware_existence_targets,
    existence_calibration_scores,
    localized_detection_scores,
    ospa_distance,
    recording_bootstrap_interval,
    source_count_scores,
    threshold_accuracy,
)


def test_ospa_penalizes_cardinality_and_angle():
    target = torch.tensor([[0.0, 1.0, 0.0]])
    exact = target.clone()
    orthogonal = torch.tensor([[1.0, 0.0, 0.0]])
    assert ospa_distance(exact, target) == 0.0
    assert math.isclose(ospa_distance(orthogonal, target), math.pi / 2, rel_tol=1e-6)
    assert ospa_distance(torch.empty(0, 3), target) == math.pi / 2


def test_source_count_scores_and_recording_bootstrap():
    scores = source_count_scores(np.array([1, 2, 1]), np.array([1, 1, 2]))
    assert math.isclose(scores["exact_accuracy"], 1 / 3)
    assert 0 < scores["f1"] < 1
    frame = pd.DataFrame(
        {"recording_id": ["a", "a", "b", "b"], "value": [1.0, 3.0, 5.0, 7.0]}
    )
    summary = recording_bootstrap_interval(frame, "value", draws=100, seed=2)
    assert summary["mean"] == 4.0
    assert summary["recordings"] == 2


def test_threshold_accuracy_and_existence_calibration_scores():
    assert threshold_accuracy(4.9, 5.0) == 1.0
    assert threshold_accuracy(5.1, 5.0) == 0.0
    assert threshold_accuracy(float("nan"), 5.0) == 0.0
    calibration = existence_calibration_scores(
        np.array([0.9, 0.8, 0.2, 0.1]),
        np.array([1.0, 1.0, 0.0, 0.0]),
        bins=2,
    )
    assert math.isclose(calibration["brier"], 0.025, rel_tol=1e-6)
    assert math.isclose(calibration["ece"], 0.15, rel_tol=1e-6)


def test_assignment_aware_existence_targets_follow_nearest_slots():
    prediction_slots = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    target_slots = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    target_mask = torch.tensor([True, True, False])
    targets = assignment_aware_existence_targets(
        prediction_slots, target_slots, target_mask
    )
    assert torch.equal(targets.cpu(), torch.tensor([1.0, 1.0, 0.0]))


def test_localized_detection_scores_penalize_false_alarms_and_misses():
    scores = localized_detection_scores(
        [math.radians(4.0)],
        predicted_count=2,
        target_count=3,
        threshold_rad=math.radians(5.0),
    )
    assert math.isclose(scores["source_accuracy"], 1.0)
    assert math.isclose(scores["precision"], 0.5)
    assert math.isclose(scores["recall"], 1 / 3)
    assert 0.0 < scores["f1"] < 1.0


def test_peak_selection_enforces_angular_separation():
    grid = torch.tensor(
        [[0.0, 1.0, 0.0], [0.01, 0.99995, 0.0], [1.0, 0.0, 0.0]]
    )
    selected = select_spectrum_peaks(torch.tensor([3.0, 2.0, 1.0]), grid, source_count=2)
    assert torch.allclose(selected, grid[[0, 2]])


def test_non_oracle_spectrum_peak_selection_estimates_source_count():
    grid = torch.tensor(
        [[0.0, 1.0, 0.0], [0.01, 0.99995, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    spectrum = torch.tensor([10.0, 9.0, 8.0, 1.0])
    assert estimate_source_count_from_spectrum(spectrum, max_sources=3, relative_threshold=0.5) == 2
    selected = select_spectrum_peaks_auto(
        spectrum,
        grid,
        max_sources=3,
        relative_threshold=0.5,
    )
    assert selected.shape == (2, 3)


def test_classical_spectra_are_finite_on_a_small_problem():
    batch = simulate_batch(
        SimulationConfig(
            batch_size=1,
            sensors=4,
            frequencies=2,
            snapshots=16,
            max_sources=1,
        ),
        seed=13,
        geometry_kind="planar",
    )
    grid = torch.nn.functional.normalize(torch.randn(20, 3), dim=-1)
    common = (batch.csm[0], batch.positions_m, batch.frequencies_hz, grid)
    spectra = [
        srp_phat_spectrum(*common),
        music_spectrum(*common, source_count=1),
        norm_music_spectrum(*common, source_count=1),
        sparse_bayesian_spectrum(*common, iterations=2),
    ]
    assert all(spectrum.shape == (20,) for spectrum in spectra)
    assert all(torch.isfinite(spectrum).all() for spectrum in spectra)


def test_synthetic_stress_simulation_marks_sensor_dropout_and_jitter():
    batch = simulate_batch(
        SimulationConfig(
            batch_size=2,
            sensors=6,
            frequencies=2,
            snapshots=8,
            max_sources=2,
            sensor_position_jitter_m=0.005,
            sensor_dropout_prob=0.5,
            coherent_sources=True,
        ),
        seed=17,
        geometry_kind="random",
    )
    assert batch.positions_m.shape == (2, 6, 3)
    assert batch.sensor_mask.shape == (2, 6)
    assert (batch.sensor_mask.sum(dim=1) >= 2).all()
    assert (~batch.sensor_mask).any()
    inactive = ~batch.sensor_mask
    for item in range(batch.csm.shape[0]):
        if inactive[item].any():
            assert torch.all(batch.csm[item, :, inactive[item], :] == 0)
            assert torch.all(batch.csm[item, :, :, inactive[item]] == 0)


def test_identifiability_domains_are_geometry_aware():
    ula = simulate_batch(
        SimulationConfig(batch_size=4, sensors=6, frequencies=2, snapshots=8),
        seed=23,
        geometry_kind="ula",
    )
    planar = simulate_batch(
        SimulationConfig(batch_size=4, sensors=6, frequencies=2, snapshots=8),
        seed=24,
        geometry_kind="planar",
    )
    random = simulate_batch(
        SimulationConfig(batch_size=4, sensors=6, frequencies=2, snapshots=8),
        seed=25,
        geometry_kind="random",
    )
    assert ula.direction_domain == "azimuth_front"
    assert torch.allclose(
        ula.target_directions[..., 2][ula.target_mask],
        torch.zeros_like(ula.target_directions[..., 2][ula.target_mask]),
        atol=1e-6,
    )
    assert (ula.target_directions[..., 1][ula.target_mask] >= -1e-6).all()
    assert planar.direction_domain == "upper_hemisphere"
    assert (planar.target_directions[..., 2][planar.target_mask] >= -1e-6).all()
    assert random.direction_domain == "full_sphere"
