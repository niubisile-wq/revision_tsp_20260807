from __future__ import annotations

import numpy as np
import pandas as pd


def hierarchical_paired_difference(
    frame: pd.DataFrame,
    reference: str,
    comparator: str,
    value_column: str = "ospa_deg",
    draws: int = 10_000,
    random_seed: int = 20260807,
) -> dict[str, float | int | str]:
    required = {"method", "training_seed", "recording_id", "frame_id", value_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"paired comparison columns missing: {sorted(missing)}")
    keys = ["training_seed", "recording_id", "frame_id"]
    left = frame[frame["method"] == reference][keys + [value_column]].rename(
        columns={value_column: "reference_value"}
    )
    right = frame[frame["method"] == comparator][keys + [value_column]].rename(
        columns={value_column: "comparator_value"}
    )
    paired = left.merge(right, on=keys, validate="one_to_one")
    if paired.empty:
        raise ValueError(f"no paired frames for {reference} and {comparator}")
    paired["difference"] = paired["reference_value"] - paired["comparator_value"]
    units = (
        paired.groupby(["training_seed", "recording_id"], as_index=False)["difference"]
        .mean()
        .sort_values(["training_seed", "recording_id"])
    )
    seeds = units["training_seed"].unique()
    rng = np.random.default_rng(random_seed)
    samples = np.empty(draws, dtype=float)
    for draw in range(draws):
        selected_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        seed_values = []
        for seed in selected_seeds:
            values = units.loc[units["training_seed"] == seed, "difference"].to_numpy()
            seed_values.append(rng.choice(values, size=len(values), replace=True).mean())
        samples[draw] = np.mean(seed_values)
    observed = units.groupby("training_seed")["difference"].mean().mean()
    less_equal_zero = float(np.mean(samples <= 0.0))
    greater_equal_zero = float(np.mean(samples >= 0.0))
    p_value = min(1.0, 2.0 * min(less_equal_zero, greater_equal_zero))
    return {
        "reference": reference,
        "comparator": comparator,
        "difference_reference_minus_comparator_deg": float(observed),
        "ci95_low_deg": float(np.quantile(samples, 0.025)),
        "ci95_high_deg": float(np.quantile(samples, 0.975)),
        "bootstrap_p_value": float(p_value),
        "training_seeds": int(len(seeds)),
        "paired_recording_seed_units": int(len(units)),
        "paired_frames": int(len(paired)),
    }


def holm_adjust_p_values(rows: list[dict[str, object]], p_column: str = "bootstrap_p_value") -> list[dict[str, object]]:
    if not rows:
        return []
    order = sorted(range(len(rows)), key=lambda index: float(rows[index][p_column]))
    adjusted = [0.0] * len(rows)
    running = 0.0
    total = len(rows)
    for rank, index in enumerate(order):
        raw = float(rows[index][p_column])
        value = min(1.0, (total - rank) * raw)
        running = max(running, value)
        adjusted[index] = running
    output = [dict(row) for row in rows]
    for index, value in enumerate(adjusted):
        output[index]["holm_adjusted_p_value"] = float(value)
        output[index]["holm_family_size"] = int(total)
    return output
