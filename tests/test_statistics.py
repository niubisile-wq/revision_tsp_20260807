import pandas as pd

from gcpr_doa.statistics import hierarchical_paired_difference, holm_adjust_p_values


def test_hierarchical_paired_difference_preserves_pairing():
    rows = []
    for seed in (1, 2):
        for recording in ("a", "b"):
            for frame in (0, 1):
                frame_id = f"{recording}/{frame}"
                rows.append(
                    {
                        "method": "full",
                        "training_seed": seed,
                        "recording_id": recording,
                        "frame_id": frame_id,
                        "ospa_deg": 2.0,
                    }
                )
                rows.append(
                    {
                        "method": "ablation",
                        "training_seed": seed,
                        "recording_id": recording,
                        "frame_id": frame_id,
                        "ospa_deg": 3.0,
                    }
                )
    result = hierarchical_paired_difference(
        pd.DataFrame(rows), "full", "ablation", draws=100, random_seed=4
    )
    assert result["difference_reference_minus_comparator_deg"] == -1.0
    assert result["ci95_low_deg"] == -1.0
    assert result["bootstrap_p_value"] == 0.0
    assert result["training_seeds"] == 2


def test_holm_adjust_p_values_preserves_monotonic_family_correction():
    rows = [
        {"comparator": "a", "bootstrap_p_value": 0.01},
        {"comparator": "b", "bootstrap_p_value": 0.03},
        {"comparator": "c", "bootstrap_p_value": 0.20},
    ]
    adjusted = holm_adjust_p_values(rows)
    assert [row["holm_family_size"] for row in adjusted] == [3, 3, 3]
    assert adjusted[0]["holm_adjusted_p_value"] == 0.03
    assert adjusted[1]["holm_adjusted_p_value"] == 0.06
    assert adjusted[2]["holm_adjusted_p_value"] == 0.20
