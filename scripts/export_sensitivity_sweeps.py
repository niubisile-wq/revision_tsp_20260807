from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [20260807, 20260808, 20260809, 20260810, 20260811]
SNR_BINS = [-15, -10, -5, 0, 5, 10]
DROPOUT_BINS = [0.0, 0.05, 0.10]
JITTER_BINS = [0.001, 0.005, 0.010]


def run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_config(base: Path, destination: Path, overrides: dict[str, object]) -> Path:
    with base.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    simulation = config.setdefault("simulation", {})
    for key, value in overrides.items():
        simulation[key] = value
    config.setdefault("evaluation", {})["refinement_steps"] = [3]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    return destination


def best_estimated_baseline(summary: dict[str, object]) -> dict[str, object]:
    candidates = []
    for key, values in summary.items():
        if not key.endswith("_estimated") or not isinstance(values, dict):
            continue
        ospa = values.get("ospa_deg", {})
        source_count = values.get("source_count", {})
        if not isinstance(ospa, dict) or "mean" not in ospa:
            continue
        candidates.append(
            {
                "name": key,
                "ospa_deg": float(ospa["mean"]),
                "source_count_f1": float(source_count.get("f1", float("nan"))),
            }
        )
    if not candidates:
        raise SystemExit("baseline summary contains no estimated-count candidates")
    return min(candidates, key=lambda row: row["ospa_deg"])


def model_synthetic_score(summary: dict[str, object], step: int = 3) -> dict[str, float]:
    synthetic = summary.get("synthetic", {})
    if not isinstance(synthetic, dict):
        raise SystemExit("synthetic summary is missing")
    row = synthetic.get(str(step))
    if not isinstance(row, dict):
        raise SystemExit(f"synthetic summary is missing refinement step {step}")
    ospa = row.get("ospa_deg", {})
    source_count = row.get("source_count", {})
    return {
        "ospa_deg": float(ospa.get("mean", float("nan"))),
        "source_count_f1": float(source_count.get("f1", float("nan"))),
        "latency_ms": float(row.get("latency_ms", {}).get("mean", float("nan"))),
    }


def evaluate_condition(
    project: Path,
    base_config: Path,
    label: str,
    overrides: dict[str, object],
    seeds: list[int],
    synthetic_batches: int,
    device: str,
    locata_root: Path | None,
) -> dict[str, object]:
    rows = []
    with tempfile.TemporaryDirectory(prefix=f"sensitivity_{label}_", dir=str(project / "results")) as temp_dir:
        temp_root = Path(temp_dir)
        config_path = write_config(base_config, temp_root / "config.yaml", overrides)
        for seed in seeds:
            checkpoint = project / "results" / "checkpoints" / f"gcpr_seed_{seed}.pt"
            output_dir = temp_root / f"seed_{seed}"
            command = [
                sys.executable,
                "scripts/evaluate.py",
                "--checkpoint",
                str(checkpoint),
                "--config",
                str(config_path),
                "--output",
                str(output_dir),
                "--device",
                device,
                "--synthetic-batches",
                str(synthetic_batches),
                "--method-label",
                "full",
            ]
            if locata_root is not None:
                command.extend(["--locata-root", str(locata_root)])
            run(command, cwd=project)
            summary = load_json(output_dir / "summary.json")
            score = model_synthetic_score(summary)
            rows.append(
                {
                    "seed": seed,
                    "model_ospa_deg": score["ospa_deg"],
                    "model_source_count_f1": score["source_count_f1"],
                    "model_latency_ms": score["latency_ms"],
                }
            )
        baseline_dir = temp_root / "baseline"
        baseline_command = [
            sys.executable,
            "scripts/evaluate_baselines.py",
            "--config",
            str(config_path),
            "--output",
            str(baseline_dir),
            "--device",
            device,
            "--synthetic-batches",
            str(synthetic_batches),
        ]
        if locata_root is not None:
            baseline_command.extend(["--locata-root", str(locata_root)])
        run(baseline_command, cwd=project)
        baseline_summary = load_json(baseline_dir / "baseline_summary.json")
        baseline = best_estimated_baseline(baseline_summary)
    model_ospa = sum(row["model_ospa_deg"] for row in rows) / len(rows)
    model_f1 = sum(row["model_source_count_f1"] for row in rows) / len(rows)
    model_latency = sum(row["model_latency_ms"] for row in rows) / len(rows)
    return {
        "condition": label,
        "overrides": overrides,
        "seeds": seeds,
        "model_ospa_deg_mean": model_ospa,
        "model_source_count_f1_mean": model_f1,
        "model_latency_ms_mean": model_latency,
        "best_estimated_baseline": baseline["name"],
        "best_estimated_baseline_ospa_deg": baseline["ospa_deg"],
        "best_estimated_baseline_source_count_f1": baseline["source_count_f1"],
        "ospa_gap_vs_baseline_deg": model_ospa - baseline["ospa_deg"],
    }


def run_family(
    project: Path,
    base_config: Path,
    output: Path,
    seeds: list[int],
    synthetic_batches: int,
    device: str,
    locata_root: Path | None,
) -> None:
    rows = []
    for snr in SNR_BINS:
        rows.append(
            evaluate_condition(
                project,
                base_config,
                f"snr_{snr}",
                {
                    "min_snr_db": float(snr),
                    "max_snr_db": float(snr),
                    "sensor_dropout_prob": 0.0,
                    "sensor_position_jitter_m": 0.0,
                    "synthetic_stress_scenarios": [{"name": "nominal", "overrides": {}}],
                },
                seeds,
                synthetic_batches,
                device,
                locata_root,
            )
        )
    for dropout in DROPOUT_BINS:
        rows.append(
            evaluate_condition(
                project,
                base_config,
                f"dropout_{int(round(dropout * 100))}pct",
                {
                    "min_snr_db": 0.0,
                    "max_snr_db": 0.0,
                    "sensor_dropout_prob": float(dropout),
                    "sensor_position_jitter_m": 0.0,
                    "synthetic_stress_scenarios": [{"name": "nominal", "overrides": {}}],
                },
                seeds,
                synthetic_batches,
                device,
                locata_root,
            )
        )
    for jitter in JITTER_BINS:
        rows.append(
            evaluate_condition(
                project,
                base_config,
                f"jitter_{int(round(jitter * 1000))}mm",
                {
                    "min_snr_db": 0.0,
                    "max_snr_db": 0.0,
                    "sensor_dropout_prob": 0.0,
                    "sensor_position_jitter_m": float(jitter),
                    "synthetic_stress_scenarios": [{"name": "nominal", "overrides": {}}],
                },
                seeds,
                synthetic_batches,
                device,
                locata_root,
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=2, ensure_ascii=False)
    print(json.dumps(rows, indent=2, ensure_ascii=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SNR/dropout/jitter sensitivity sweeps.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tsp_protocol.yaml")
    parser.add_argument("--locata-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "formal" / "sensitivity_sweeps.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--synthetic-batches", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    args = parser.parse_args()
    project = args.project.resolve()
    locata_root = args.locata_root.resolve() if args.locata_root is not None else None
    run_family(
        project=project,
        base_config=args.config.resolve(),
        output=args.output.resolve(),
        seeds=[int(seed) for seed in args.seeds],
        synthetic_batches=args.synthetic_batches,
        device=args.device,
        locata_root=locata_root,
    )


if __name__ == "__main__":
    main()
