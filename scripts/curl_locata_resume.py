from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from download_locata import FILES, _md5, extraction_summary, require_free_space, safe_extract, update_manifest


def run_curl(specification: dict[str, str | int], destination: Path) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    command = [
        "curl.exe",
        "--fail",
        "--location",
        "--continue-at",
        "-",
        "--retry",
        "999",
        "--retry-all-errors",
        "--retry-delay",
        "10",
        "--speed-time",
        "300",
        "--speed-limit",
        "1024",
        "--output",
        str(partial),
        str(specification["url"]),
    ]
    subprocess.run(command, check=True)
    expected = int(specification["size"])
    actual = partial.stat().st_size if partial.exists() else 0
    if actual != expected:
        raise RuntimeError(f"unexpected size for {partial}: {actual}, expected {expected}")
    partial.replace(destination)


def archive_ready(archive: Path, expected_size: int) -> bool:
    return archive.exists() and archive.stat().st_size == expected_size


def quarantine_invalid_archive(archive: Path, expected_size: int) -> None:
    if not archive.exists() or archive.stat().st_size == expected_size:
        return
    backup = archive.with_name(f"{archive.name}.invalid")
    if backup.exists():
        backup.unlink()
    archive.replace(backup)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume a LOCATA download using curl.exe.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--part", choices=("dev", "eval"), required=True)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--accept-license", action="store_true")
    args = parser.parse_args()
    if not args.accept_license:
        parser.error("--accept-license is required")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.extract:
        require_free_space(args.output, args.part)
    specification = FILES[args.part]
    archive = args.output / str(specification["name"])
    expected = int(specification["size"])
    quarantine_invalid_archive(archive, expected)
    if not archive_ready(archive, expected):
        run_curl(specification, archive)
    checksum = _md5(archive)
    if checksum != specification["md5"]:
        raise RuntimeError(f"checksum mismatch for {archive}: {checksum}")
    if args.extract:
        require_free_space(args.output, args.part)
        safe_extract(archive, args.output / args.part)
    summary = extraction_summary(args.output / args.part) if (args.output / args.part).is_dir() else {}
    update_manifest(
        args.output,
        {
            args.part: {
                **specification,
                "verified": True,
                "archive": str(archive),
                "extraction": summary,
            }
        },
    )
    print(f"{args.part} ready: {archive}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
