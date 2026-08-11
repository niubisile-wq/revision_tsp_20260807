from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from experiment_status import has_experiments_complete_marker  # noqa: E402

REQUIRED_FILES = (
    "results/formal/experiments_complete.json",
    "results/formal/full.csv",
    "results/formal/synthetic.csv",
    "results/formal/no_geometry.csv",
    "results/formal/no_reconstruction.csv",
    "results/formal/fixed_k2.csv",
    "results/formal/paired_ablation_summary.csv",
    "results/formal/efficiency_summary.json",
    "results/formal/failure_analysis.json",
    "results/formal/environment_snapshot.json",
    "results/evaluation/summary.json",
    "results/baselines/baseline_frame_metrics.csv",
    "results/baselines/baseline_summary.json",
    "manuscript/generated_results_tables.tex",
    "manuscript/generated_results_text.tex",
    "results/experiment_status.json",
)

INCLUDE_GLOBS = (
    "results/formal/**/*.csv",
    "results/formal/**/*.json",
    "results/evaluation/*.json",
    "results/baselines/*.csv",
    "results/baselines/*.json",
    "results/experiment_status.json",
    "manuscript/generated_results_*.tex",
    "results/checkpoints/gcpr_seed_*.pt",
    "results/ablations/*/gcpr_seed_*.pt",
)

MANIFEST_RELATIVE_PATH = "results/formal/frozen_results_manifest.json"


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def require_ready(project: Path) -> None:
    missing = [relative for relative in REQUIRED_FILES if not (project / relative).is_file()]
    if missing:
        raise SystemExit(f"formal experiment outputs are not complete: {missing}")
    empty = [relative for relative in REQUIRED_FILES if (project / relative).stat().st_size == 0]
    if empty:
        raise SystemExit(f"formal experiment outputs are empty: {empty}")
    if not has_experiments_complete_marker(project):
        raise SystemExit(
            "formal experiments marker is not backed by audited outputs: "
            f"{project / 'results' / 'formal' / 'experiments_complete.json'}"
        )
    status_path = project / "results" / "experiment_status.json"
    with status_path.open("r", encoding="utf-8") as stream:
        status = json.load(stream)
    if status.get("ready_for_experiment_delivery") is not True:
        missing_checks = status.get("missing_checks", [])
        raise SystemExit(f"experiment status is not ready: {missing_checks}")


def manifest_files(project: Path) -> list[Path]:
    files: set[Path] = set()
    manifest_path = project / MANIFEST_RELATIVE_PATH
    excluded_names = {
        "frozen_article_experiment_snapshot_20260811.json",
        "frozen_article_experiment_snapshot_20260811.md",
    }
    for pattern in INCLUDE_GLOBS:
        files.update(
            path
            for path in project.glob(pattern)
            if path.is_file()
            and path.resolve() != manifest_path.resolve()
            and path.name not in excluded_names
        )
    return sorted(files)


def build_manifest(project: Path, locata_root: Path) -> dict[str, object]:
    files = []
    for path in manifest_files(project):
        relative = path.relative_to(project).as_posix()
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    locata_manifest = locata_root / "dataset_manifest.json"
    if not locata_manifest.is_file():
        raise SystemExit(f"LOCATA dataset manifest is missing: {locata_manifest}")
    return {
        "frozen": True,
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "DSP experiments-only result freeze",
        "target_journal": "Digital Signal Processing",
        "ready_for_dsp_writing": True,
        "project": "revision_tsp_20260807",
        "locata_root": str(locata_root).replace("\\", "/"),
        "locata_dataset_manifest": {
            "path": str(locata_manifest),
            "bytes": locata_manifest.stat().st_size,
            "sha256": sha256(locata_manifest),
        },
        "files": files,
    }


def write_manifest(project: Path, manifest: dict[str, object], force: bool) -> Path:
    destination = project / MANIFEST_RELATIVE_PATH
    if destination.exists() and not force:
        raise SystemExit(f"freeze manifest already exists; use --force to overwrite: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze audited experiments-only result artifacts.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    project = args.project
    require_ready(project)
    manifest = build_manifest(project, args.locata_root)
    if args.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=True))
        return
    destination = write_manifest(project, manifest, args.force)
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
