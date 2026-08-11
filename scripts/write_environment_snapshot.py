from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def run(command: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
    result = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
        encoding="utf-8",
        errors="replace",
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def git_state(project: Path) -> dict[str, object]:
    code, inside, error = run(["git", "rev-parse", "--is-inside-work-tree"], project)
    if code != 0 or inside.lower() != "true":
        return {"available": False, "reason": error or inside or "not a git worktree"}
    _, commit, _ = run(["git", "rev-parse", "HEAD"], project)
    _, status, _ = run(["git", "status", "--short"], project)
    return {
        "available": True,
        "commit": commit,
        "dirty": bool(status),
        "status_short": status.splitlines(),
    }


def pip_freeze() -> list[str]:
    code, output, _ = run([sys.executable, "-m", "pip", "freeze"])
    return output.splitlines() if code == 0 else []


def torch_state() -> dict[str, object]:
    values: dict[str, object] = {
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        values["device_count"] = torch.cuda.device_count()
        values["devices"] = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": torch.cuda.get_device_capability(index),
                "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
            }
            for index in range(torch.cuda.device_count())
        ]
    return values


def snapshot(project: Path, locata_root: Path) -> dict[str, object]:
    return {
        "schema_version": "2026-08-08",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "project": str(project),
        "locata_root": str(locata_root),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "torch": torch_state(),
        "thread_environment": {name: os.environ.get(name) for name in THREAD_ENV},
        "git": git_state(project),
        "pip_freeze": pip_freeze(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write formal run environment provenance.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "formal" / "environment_snapshot.json",
    )
    args = parser.parse_args()
    values = snapshot(args.project.resolve(), args.locata_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(values, stream, indent=2, ensure_ascii=False)
    print(json.dumps(values, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
