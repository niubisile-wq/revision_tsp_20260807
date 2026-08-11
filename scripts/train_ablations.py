from __future__ import annotations

import argparse
import copy
import gc
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcpr_doa.training import load_config, train_one_seed  # noqa: E402


def release_accelerator_memory(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def checkpoint_matches_run(path: Path, smoke: bool, locata_root: Path | None) -> bool:
    if not path.exists():
        return False
    try:
        metadata = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    if smoke:
        return metadata.get("evidence_state") == "smoke"
    if locata_root:
        return (
            metadata.get("formal_candidate") is True
            and metadata.get("evidence_state") == "formal_candidate"
        )
    return metadata.get("evidence_state") == "simulation_pretrain_only"


def ablation_configs(base: dict) -> dict[str, dict]:
    variants = {}
    no_geometry = copy.deepcopy(base)
    no_geometry["model"]["use_geometry"] = False
    variants["no_geometry"] = no_geometry
    no_reconstruction = copy.deepcopy(base)
    no_reconstruction["loss_weights"]["reconstruction"] = 0.0
    variants["no_reconstruction"] = no_reconstruction
    fixed_two = copy.deepcopy(base)
    fixed_two["model"]["max_sources"] = 2
    fixed_two["simulation"]["max_sources"] = 2
    variants["fixed_k2"] = fixed_two
    return variants


def main() -> None:
    parser = argparse.ArgumentParser(description="Train locked GCPR-DOA ablations.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tsp_protocol.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ablations")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--locata-root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip ablation seeds whose final checkpoint exists.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ablation", choices=("no_geometry", "no_reconstruction", "fixed_k2"), help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.smoke and args.device == "cpu":
        parser.error("the full ablation protocol requires CUDA; use --smoke for CPU validation")
    base = load_config(args.config)
    if args.locata_root:
        base.setdefault("data", {})["locata_root"] = str(args.locata_root.resolve())
    variants = ablation_configs(base)
    if args.worker:
        if args.ablation is None or args.seed is None:
            parser.error("--worker requires --ablation and --seed")
        checkpoint = train_one_seed(
            variants[args.ablation],
            int(args.seed),
            args.output / args.ablation,
            torch.device(args.device),
            smoke=args.smoke,
        )
        print(f"{args.ablation}: {checkpoint}")
        return

    for name, config in variants.items():
        seeds = [config["training"]["seeds"][0]] if args.smoke else config["training"]["seeds"]
        for seed in seeds:
            release_accelerator_memory(args.device)
            checkpoint_path = args.output / name / f"gcpr_seed_{int(seed)}.pt"
            if args.resume and checkpoint_matches_run(
                checkpoint_path, args.smoke, args.locata_root
            ):
                print(f"{name}: skip existing {checkpoint_path}")
                continue
            try:
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--config",
                    str(args.config),
                    "--output",
                    str(args.output),
                    "--device",
                    args.device,
                    "--worker",
                    "--ablation",
                    name,
                    "--seed",
                    str(int(seed)),
                ]
                if args.locata_root:
                    command.extend(["--locata-root", str(args.locata_root)])
                if args.smoke:
                    command.append("--smoke")
                subprocess.run(command, cwd=ROOT, check=True)
            finally:
                release_accelerator_memory(args.device)


if __name__ == "__main__":
    main()
