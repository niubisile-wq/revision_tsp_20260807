from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .data.locata import (
    LocataFrameDataset,
    collate_locata,
    discover_locata_records,
    split_development_records,
)
from .losses import LossWeights, gcpr_loss
from .model import GeometryConditionedDoANet
from .simulation import SimulationConfig, simulate_batch


def load_config(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _simulation_config(
    config: dict[str, Any], smoke: bool, batch_size: int | None = None
) -> SimulationConfig:
    values = dict(config["simulation"])
    values.pop("geometry_kinds", None)
    values.pop("evaluation_geometry_kinds", None)
    values.pop("sensor_counts", None)
    values.pop("synthetic_stress_scenarios", None)
    values.pop("direction_domain_by_geometry", None)
    values["batch_size"] = 2 if smoke else int(
        batch_size if batch_size is not None else config["training"]["batch_size"]
    )
    if smoke:
        values.update({"sensors": 6, "frequencies": 3, "snapshots": 8})
    return SimulationConfig(**values)


def _simulation_execution_batch_size(
    config: dict[str, Any], device: torch.device, smoke: bool
) -> int:
    if smoke:
        return 2
    protocol_batch_size = int(config["training"]["batch_size"])
    configured = config["training"].get("execution_batch_size")
    if configured is not None:
        execution_batch_size = int(configured)
    elif device.type == "cuda":
        execution_batch_size = min(protocol_batch_size, 4)
    else:
        execution_batch_size = protocol_batch_size
    if execution_batch_size <= 0:
        raise ValueError("training.execution_batch_size must be positive")
    if protocol_batch_size % execution_batch_size != 0:
        raise ValueError(
            "training.execution_batch_size must divide training.batch_size "
            f"({execution_batch_size} does not divide {protocol_batch_size})"
        )
    return execution_batch_size


def _loss_weights(config: dict[str, Any]) -> LossWeights:
    values = {
        key: value
        for key, value in config["loss_weights"].items()
        if key in LossWeights.__dataclass_fields__
    }
    return LossWeights(**values)


def _scheduled_loss_weights(
    base: LossWeights, config: dict[str, Any], epoch: int
) -> LossWeights:
    schedule = config.get("loss_weights", {}).get("reconstruction_schedule")
    if not schedule:
        return base
    warmup_epochs = int(schedule.get("warmup_epochs", 0))
    if warmup_epochs <= 0:
        return base
    scale = min(max(epoch, 0), warmup_epochs) / warmup_epochs
    return replace(base, reconstruction=base.reconstruction * scale)


def _write_training_progress(
    output_dir: Path,
    values: dict[str, float | int | str | bool],
) -> None:
    progress_dir = output_dir / "training_progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        **values,
    }
    seed = int(row["seed"])
    current = progress_dir / f"gcpr_seed_{seed}_current.json"
    temporary = progress_dir / f"gcpr_seed_{seed}_current.{random.randrange(1_000_000_000):09d}.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(row, stream, indent=2)
    for attempt in range(10):
        try:
            temporary.replace(current)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2 * (attempt + 1))
    with (progress_dir / f"gcpr_seed_{seed}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=True) + "\n")


def _mean_loss(
    model: GeometryConditionedDoANet,
    batches: list,
    weights: LossWeights,
) -> dict[str, float]:
    totals: dict[str, list[float]] = {}
    model.eval()
    with torch.no_grad():
        for batch in batches:
            prediction = model(
                batch.csm,
                batch.positions_m,
                batch.frequencies_hz,
                batch.sensor_mask,
                batch.propagation_speed_m_s,
            )
            losses = gcpr_loss(prediction, batch, weights)
            for name, value in losses.items():
                totals.setdefault(name, []).append(float(value))
    return {name: float(np.mean(values)) for name, values in totals.items()}


def _fine_tune_locata(
    model: GeometryConditionedDoANet,
    optimizer: AdamW,
    config: dict[str, Any],
    weights: LossWeights,
    device: torch.device,
    smoke: bool,
    seed: int,
    output_dir: Path,
) -> list[dict[str, float | int | str]]:
    data_config = config.get("data", {})
    locata_root = data_config.get("locata_root")
    if not locata_root:
        return []
    records = discover_locata_records(
        locata_root,
        arrays=tuple(data_config.get("arrays", ["benchmark2"])),
        tasks=tuple(data_config.get("tasks", [1, 3, 4, 5, 6])),
    )
    validation_ids = set(data_config.get("validation_recordings", []))
    train_records, validation_records = split_development_records(records, validation_ids)
    if not train_records or not validation_records:
        raise ValueError("LOCATA training and validation recordings must both be non-empty")
    dataset_options = {
        "max_sources": model.max_sources,
        "window_seconds": data_config.get("window_seconds", 0.5),
        "n_fft": data_config.get("n_fft", 1024),
        "frequency_bins": data_config.get("frequency_bins", 8),
        "csm_frames": data_config.get("csm_frames", config["simulation"].get("snapshots", 32)),
    }
    train_dataset = LocataFrameDataset(train_records, **dataset_options)
    validation_dataset = LocataFrameDataset(validation_records, **dataset_options)
    if len(train_dataset) == 0 or len(validation_dataset) == 0:
        raise ValueError(
            "LOCATA train and validation datasets must both contain active frames: "
            f"train={len(train_dataset)}, validation={len(validation_dataset)}"
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=2 if smoke else config["training"]["batch_size"],
        shuffle=True,
        collate_fn=collate_locata,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=2 if smoke else config["training"]["batch_size"],
        shuffle=False,
        collate_fn=collate_locata,
    )
    history: list[dict[str, float | int | str]] = []
    epochs = 1 if smoke else int(config["training"]["locata_epochs"])
    for epoch in range(1, epochs + 1):
        model.train()
        train_values = []
        total_steps = len(train_loader)
        progress_interval = max(1, min(50, total_steps // 10 or 1))
        for step, (batch, _) in enumerate(train_loader, start=1):
            batch = batch.to(device)
            prediction = model(
                batch.csm,
                batch.positions_m,
                batch.frequencies_hz,
                batch.sensor_mask,
                batch.propagation_speed_m_s,
            )
            loss = gcpr_loss(prediction, batch, weights)["total"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_values.append(float(loss.detach()))
            if step == 1 or step == total_steps or step % progress_interval == 0:
                _write_training_progress(
                    output_dir,
                    {
                        "seed": seed,
                        "stage": "locata",
                        "epoch": epoch,
                        "epochs": epochs,
                        "step": step,
                        "steps": total_steps,
                        "smoke": smoke,
                        "train_total_running": float(np.mean(train_values)),
                    },
                )
            if smoke:
                break
        validation_batches = []
        for batch, _ in validation_loader:
            validation_batches.append(batch.to(device))
            if smoke or len(validation_batches) >= 20:
                break
        validation = _mean_loss(model, validation_batches, weights)
        history.append(
            {
                "stage": "locata",
                "epoch": epoch,
                "train_total": float(np.mean(train_values)),
                **{f"validation_{name}": value for name, value in validation.items()},
            }
        )
        _write_training_progress(
            output_dir,
            {
                "seed": seed,
                "stage": "locata_epoch_complete",
                "epoch": epoch,
                "epochs": epochs,
                "step": total_steps if not smoke else 1,
                "steps": total_steps,
                "smoke": smoke,
                "train_total": float(np.mean(train_values)),
                **{f"validation_{name}": value for name, value in validation.items()},
            },
        )
    return history


def train_one_seed(
    config: dict[str, Any],
    seed: int,
    output_dir: Path,
    device: torch.device,
    smoke: bool = False,
) -> Path:
    set_deterministic_seed(seed)
    hidden_dim = 32 if smoke else int(config["model"]["hidden_dim"])
    model = GeometryConditionedDoANet(
        max_sources=int(config["model"]["max_sources"]),
        hidden_dim=hidden_dim,
        use_geometry=bool(config["model"].get("use_geometry", True)),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    protocol_batch_size = 2 if smoke else int(config["training"]["batch_size"])
    execution_batch_size = _simulation_execution_batch_size(config, device, smoke)
    accumulation_steps = protocol_batch_size // execution_batch_size
    simulation = _simulation_config(config, smoke, execution_batch_size)
    weights = _loss_weights(config)
    geometry_kinds = config["simulation"]["geometry_kinds"]
    sensor_counts = config["simulation"]["sensor_counts"]
    epochs = 1 if smoke else int(config["training"]["simulation_epochs"])
    steps = 2 if smoke else int(config["training"]["steps_per_epoch"])
    history: list[dict[str, float | int | str]] = []
    best_validation = float("inf")
    best_state = None
    output_dir.mkdir(parents=True, exist_ok=True)
    pretrain_checkpoint = output_dir / f"gcpr_seed_{seed}_pretrain.pt"
    can_resume_pretrain = (
        not smoke
        and bool(config.get("data", {}).get("locata_root"))
        and pretrain_checkpoint.exists()
    )
    if can_resume_pretrain:
        metadata = torch.load(pretrain_checkpoint, map_location=device, weights_only=False)
        if (
            metadata.get("seed") == seed
            and metadata.get("evidence_state") == "simulation_pretrain_only"
            and metadata.get("formal_candidate") is False
        ):
            model.load_state_dict(metadata["model_state"])
            history = list(metadata.get("history", []))
            _write_training_progress(
                output_dir,
                {
                    "seed": seed,
                    "stage": "simulation_pretrain_loaded",
                    "epoch": epochs,
                    "epochs": epochs,
                    "step": steps,
                    "steps": steps,
                    "smoke": smoke,
                },
            )
        else:
            can_resume_pretrain = False
    if not can_resume_pretrain:
        for epoch in range(1, epochs + 1):
            model.train()
            train_values: list[float] = []
            epoch_weights = _scheduled_loss_weights(weights, config, epoch)
            for step in range(steps):
                geometry = geometry_kinds[(epoch + step - 1) % len(geometry_kinds)]
                sensors = 6 if smoke else sensor_counts[(epoch + step - 1) % len(sensor_counts)]
                optimizer.zero_grad(set_to_none=True)
                protocol_losses: list[float] = []
                for micro_step in range(accumulation_steps):
                    batch = simulate_batch(
                        replace(simulation, sensors=int(sensors)),
                        seed=(
                            seed * 1_000_000
                            + epoch * steps * accumulation_steps
                            + step * accumulation_steps
                            + micro_step
                        ),
                        geometry_kind=geometry,
                        device=device,
                    )
                    prediction = model(
                        batch.csm,
                        batch.positions_m,
                        batch.frequencies_hz,
                        batch.sensor_mask,
                        batch.propagation_speed_m_s,
                    )
                    loss = gcpr_loss(prediction, batch, epoch_weights)["total"]
                    protocol_losses.append(float(loss.detach()))
                    (loss / accumulation_steps).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                train_values.append(float(np.mean(protocol_losses)))
                progress_step = step + 1
                if progress_step == 1 or progress_step == steps or progress_step % 50 == 0:
                    _write_training_progress(
                        output_dir,
                        {
                            "seed": seed,
                            "stage": "simulation",
                            "epoch": epoch,
                            "epochs": epochs,
                            "step": progress_step,
                            "steps": steps,
                            "smoke": smoke,
                            "train_total_running": float(np.mean(train_values)),
                            "execution_batch_size": execution_batch_size,
                            "accumulation_steps": accumulation_steps,
                            "reconstruction_weight": epoch_weights.reconstruction,
                        },
                    )
            validation_batches = []
            for index, kind in enumerate(geometry_kinds):
                validation_sensors = 6 if smoke else int(sensor_counts[index % len(sensor_counts)])
                for micro_step in range(accumulation_steps):
                    validation_batches.append(
                        simulate_batch(
                            replace(simulation, sensors=validation_sensors),
                            seed=(
                                seed * 2_000_000
                                + epoch * 100 * accumulation_steps
                                + index * accumulation_steps
                                + micro_step
                            ),
                            geometry_kind=kind,
                            device=device,
                        )
                    )
            validation = _mean_loss(model, validation_batches, epoch_weights)
            row = {
                "stage": "simulation",
                "epoch": epoch,
                "train_total": float(np.mean(train_values)),
                **{f"validation_{name}": value for name, value in validation.items()},
            }
            history.append(row)
            _write_training_progress(
                output_dir,
                {
                    "seed": seed,
                    "stage": "simulation_epoch_complete",
                    "epoch": epoch,
                    "epochs": epochs,
                    "step": steps,
                    "steps": steps,
                    "smoke": smoke,
                    "train_total": row["train_total"],
                    "execution_batch_size": execution_batch_size,
                    "accumulation_steps": accumulation_steps,
                    "reconstruction_weight": epoch_weights.reconstruction,
                    **{name: value for name, value in row.items() if name.startswith("validation_")},
                },
            )
            if validation["total"] < best_validation:
                best_validation = validation["total"]
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
        if best_state is not None:
            model.load_state_dict(best_state)
        torch.save(
            {
                "model_state": model.state_dict(),
                "model": {
                    "max_sources": model.max_sources,
                    "hidden_dim": hidden_dim,
                    "use_geometry": model.use_geometry,
                },
                "seed": seed,
                "config": config,
                "history": history,
                "formal_candidate": False,
                "evidence_state": "smoke" if smoke else "simulation_pretrain_only",
            },
            pretrain_checkpoint,
        )
    history.extend(
        _fine_tune_locata(
            model,
            optimizer,
            config,
            weights,
            device,
            smoke,
            seed,
            output_dir,
        )
    )
    checkpoint = output_dir / f"gcpr_seed_{seed}.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model": {
                "max_sources": model.max_sources,
                "hidden_dim": hidden_dim,
                "use_geometry": model.use_geometry,
            },
            "seed": seed,
            "config": config,
            "history": history,
            "formal_candidate": not smoke and bool(config.get("data", {}).get("locata_root")),
            "evidence_state": (
                "smoke"
                if smoke
                else "formal_candidate"
                if config.get("data", {}).get("locata_root")
                else "simulation_pretrain_only"
            ),
        },
        checkpoint,
    )
    with (output_dir / f"gcpr_seed_{seed}_history.json").open("w", encoding="utf-8") as stream:
        json.dump(history, stream, indent=2)
    return checkpoint
