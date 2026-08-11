from __future__ import annotations

import argparse
from datetime import datetime
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch pinned external learned baselines.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "external_baselines.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        baselines = yaml.safe_load(stream)["baselines"]
    args.output.mkdir(parents=True, exist_ok=True)
    entries = []
    for baseline in baselines:
        destination = args.output / baseline["name"]
        if not destination.exists():
            run(["git", "clone", "--filter=blob:none", baseline["repository"], str(destination)])
        run(["git", "fetch", "origin", baseline["commit"]], destination)
        run(["git", "checkout", "--detach", baseline["commit"]], destination)
        actual = run(["git", "rev-parse", "HEAD"], destination)
        if actual != baseline["commit"]:
            raise RuntimeError(f"commit mismatch for {baseline['name']}: {actual}")
        entries.append({**baseline, "path": str(destination.resolve()), "verified_commit": actual})
    manifest = {
        "schema_version": "2026-08-08",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "baselines": entries,
    }
    with (args.output / "external_baselines_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)


if __name__ == "__main__":
    main()
