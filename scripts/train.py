from __future__ import annotations

import argparse
import gc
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
        except torch.AcceleratorError:
            pass
        torch.cuda.empty_cache()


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train geometry-conditioned GCPR-DOA models.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tsp_protocol.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--locata-root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip seeds whose final checkpoint already exists.")
    args = parser.parse_args()
    if not args.smoke and args.device == "cpu":
        parser.error("the full locked protocol requires CUDA; use --smoke for CPU validation")
    config = load_config(args.config)
    if args.locata_root:
        config.setdefault("data", {})["locata_root"] = str(args.locata_root.resolve())
    seeds = [int(config["training"]["seeds"][0])] if args.smoke else config["training"]["seeds"]
    for seed in seeds:
        release_accelerator_memory(args.device)
        checkpoint_path = args.output / f"gcpr_seed_{int(seed)}.pt"
        if args.resume and checkpoint_matches_run(
            checkpoint_path, args.smoke, args.locata_root
        ):
            print(f"skip existing: {checkpoint_path}")
            continue
        try:
            checkpoint = train_one_seed(
                config,
                int(seed),
                args.output,
                torch.device(args.device),
                smoke=args.smoke,
            )
            print(checkpoint)
        finally:
            release_accelerator_memory(args.device)


if __name__ == "__main__":
    main()
