from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCATA_SIZES = {"dev.zip": 6_207_354_195, "eval.zip": 13_045_105_034}


def timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{timestamp()} {message}\n")


def active_size(root: Path) -> int:
    total = 0
    for name in ("dev.zip.part", "eval.zip.part", "dev.zip", "eval.zip"):
        path = root / name
        if path.exists():
            total += path.stat().st_size
    for name in ("dev.zip.segments", "eval.zip.segments"):
        path = root / name
        if path.exists():
            total += sum(segment.stat().st_size for segment in path.glob("*.part"))
    return total


def part_size(root: Path, part: str) -> int:
    total = 0
    for suffix in (".zip.part", ".zip"):
        path = root / f"{part}{suffix}"
        if path.exists():
            total += path.stat().st_size
    segments = root / f"{part}.zip.segments"
    if segments.exists():
        total += sum(segment.stat().st_size for segment in segments.glob("*.part"))
    return total


def archive_complete(root: Path, part: str) -> bool:
    archive = root / f"{part}.zip"
    return archive.exists() and archive.stat().st_size == LOCATA_SIZES[f"{part}.zip"]


def stop_downloaders(part: str | None = None) -> None:
    predicates = [
        "$_.ExecutablePath -like '*python.exe'",
        "($_.CommandLine -like '*download_locata.py*' -or $_.CommandLine -like '*curl_locata_resume.py*')",
    ]
    if part:
        predicates.append(f"$_.CommandLine -like '*--part*{part}*'")
    predicate_checks = " -and ".join(predicates)
    command = (
        "$procs = Get-CimInstance Win32_Process | "
        f"Where-Object {{ {predicate_checks} }}; "
        "foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force }"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def clear_download_lock(locata_root: Path, part: str) -> None:
    (locata_root / f".{part}.download.lock").unlink(missing_ok=True)


def start_downloader(project: Path, locata_root: Path, part: str | None = None) -> None:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    parts = (part,) if part else ("dev", "eval")
    for selected in parts:
        stdout = (
            project / "results" / f"locata_download.{selected}.stdout.log"
        ).open("a", encoding="utf-8")
        stderr = (
            project / "results" / f"locata_download.{selected}.stderr.log"
        ).open("a", encoding="utf-8")
        subprocess.Popen(
            [
                sys.executable,
                "scripts/download_locata.py",
                "--output",
                str(locata_root),
                "--part",
                selected,
                "--extract",
                "--connections",
                "4",
                "--accept-license",
            ],
            cwd=project,
            stdout=stdout,
            stderr=stderr,
            creationflags=flags,
        )
        stdout.close()
        stderr.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Restart LOCATA download if the partial file stalls.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--locata-root", type=Path, default=Path(r"D:\datasets\LOCATA"))
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--stall-seconds", type=int, default=1800)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    locata_root = args.locata_root.resolve()
    log = project / "results" / "locata_download_watchdog.log"
    last_sizes = {part: part_size(locata_root, part) for part in ("dev", "eval")}
    last_changes = {part: time.monotonic() for part in ("dev", "eval")}
    append_log(log, f"watchdog started sizes={last_sizes}")
    while True:
        time.sleep(args.poll_seconds)
        for part in ("dev", "eval"):
            current = part_size(locata_root, part)
            if archive_complete(locata_root, part):
                append_log(log, f"{part} complete size={current}")
                continue
            if current > last_sizes[part]:
                append_log(log, f"{part} progress size={current}")
                last_sizes[part] = current
                last_changes[part] = time.monotonic()
            elif time.monotonic() - last_changes[part] >= args.stall_seconds:
                append_log(log, f"{part} stalled size={current}; restarting downloader")
                stop_downloaders(part)
                time.sleep(2)
                clear_download_lock(locata_root, part)
                start_downloader(project, locata_root, part)
                last_changes[part] = time.monotonic()
            else:
                append_log(log, f"{part} waiting size={current}")
        if args.once:
            return


if __name__ == "__main__":
    main()
