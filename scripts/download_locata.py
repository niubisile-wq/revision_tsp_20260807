from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import shutil
import time
import urllib.request
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scipy.io import wavfile


FILES = {
    "dev": {
        "name": "dev.zip",
        "url": "https://zenodo.org/api/records/3630471/files/dev.zip/content",
        "size": 6_207_354_195,
        "md5": "d5a5417c3f6b2ed0e43581dd06f504e6",
    },
    "eval": {
        "name": "eval.zip",
        "url": "https://zenodo.org/api/records/3630471/files/eval.zip/content",
        "size": 13_045_105_034,
        "md5": "46709713350bc16c106e788920d30a8b",
    },
}

MINIMUM_FREE_BYTES = {"dev": 18_000_000_000, "eval": 35_000_000_000, "all": 52_000_000_000}
DOWNLOAD_BLOCK_BYTES = 256 * 1024


def require_free_space(output: Path, part: str) -> None:
    required_free = MINIMUM_FREE_BYTES[part]
    free = shutil.disk_usage(output).free
    if free < required_free:
        raise RuntimeError(
            f"insufficient free space: {free / 1e9:.1f} GB available; "
            f"at least {required_free / 1e9:.1f} GB required"
        )


def _md5(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - required to verify the repository checksum
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _lock_pid(lock: Path) -> int | None:
    try:
        first = lock.read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return None
    for field in first.split():
        if field.startswith("pid="):
            try:
                return int(field.removeprefix("pid="))
            except ValueError:
                return None
    return None


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(  # type: ignore[attr-defined]
            process_query_limited_information,
            False,
            pid,
        )
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
            return True
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextlib.contextmanager
def part_lock(output: Path, part: str):
    lock = output / f".{part}.download.lock"
    deadline = time.monotonic() + 300
    stale_after = 3600
    handle = None
    while handle is None:
        try:
            handle = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(handle, f"pid={os.getpid()} created_at={time.time():.0f}\n".encode("utf-8"))
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except OSError:
                age = 0
            owner_pid = _lock_pid(lock)
            if owner_pid is not None and not _pid_is_running(owner_pid):
                lock.unlink(missing_ok=True)
                continue
            if age >= stale_after:
                lock.unlink(missing_ok=True)
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out waiting for download lock: {lock}")
            time.sleep(1)
    try:
        yield
    finally:
        os.close(handle)
        lock.unlink(missing_ok=True)


def download_once(specification: dict[str, str | int], destination: Path) -> int:
    partial = destination.with_suffix(destination.suffix + ".part")
    downloaded = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(
        str(specification["url"]),
        headers={"Range": f"bytes={downloaded}-", "User-Agent": "gcpr-doa/0.1"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        supports_resume = response.status == 206 and downloaded > 0
        mode = "ab" if supports_resume else "wb"
        if not supports_resume:
            downloaded = 0
        with partial.open(mode) as stream:
            while block := response.read(DOWNLOAD_BLOCK_BYTES):
                stream.write(block)
                downloaded += len(block)
                print(f"\r{destination.name}: {downloaded / 1e9:.2f} GB", end="", flush=True)
    print()
    return partial.stat().st_size


def download(specification: dict[str, str | int], destination: Path, retries: int = 50) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    expected = int(specification["size"])
    for attempt in range(1, retries + 1):
        try:
            size = download_once(specification, destination)
        except Exception as error:
            size = partial.stat().st_size if partial.exists() else 0
            print(
                f"{destination.name}: transient download error at {size / 1e9:.2f} GB "
                f"on attempt {attempt}/{retries}: {error}",
                flush=True,
            )
            time.sleep(min(60, 2 * attempt))
            continue
        if size == expected:
            partial.replace(destination)
            return
        if size > expected:
            raise RuntimeError(f"partial file is larger than expected: {partial}")
        print(
            f"{destination.name}: interrupted at {size / 1e9:.2f} GB; "
            f"resuming attempt {attempt + 1}/{retries}",
            flush=True,
        )
        time.sleep(min(60, 2 * attempt))
    raise RuntimeError(f"unexpected size for {partial}")


def _download_range(
    specification: dict[str, str | int],
    segment: Path,
    start: int,
    end: int,
    retries: int = 50,
) -> None:
    expected = end - start + 1
    for attempt in range(1, retries + 1):
        downloaded = segment.stat().st_size if segment.exists() else 0
        if downloaded == expected:
            return
        if downloaded > expected:
            raise RuntimeError(f"segment is larger than expected: {segment}")
        request = urllib.request.Request(
            str(specification["url"]),
            headers={
                "Range": f"bytes={start + downloaded}-{end}",
                "User-Agent": "gcpr-doa/0.1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise RuntimeError(f"server did not honor range request for {segment}")
                with segment.open("ab") as stream:
                    while block := response.read(DOWNLOAD_BLOCK_BYTES):
                        stream.write(block)
                        downloaded += len(block)
                        print(
                            f"\r{segment.name}: {downloaded / 1e9:.2f}/{expected / 1e9:.2f} GB",
                            end="",
                            flush=True,
                        )
                print()
        except Exception as error:
            print(
                f"{segment.name}: transient range error on attempt {attempt}/{retries}: {error}",
                flush=True,
            )
            time.sleep(min(60, 2 * attempt))
            continue
    if segment.stat().st_size != expected:
        raise RuntimeError(f"unexpected segment size for {segment}")


def seed_segments_from_partial(partial: Path, ranges: list[tuple[int, int, int]], segments_dir: Path) -> None:
    if not partial.exists():
        return
    existing = partial.stat().st_size
    if existing == 0:
        partial.unlink()
        return
    with partial.open("rb") as source:
        remaining = existing
        for index, start, end in ranges:
            if remaining <= 0:
                break
            segment = segments_dir / f"segment_{index:03d}.part"
            expected = end - start + 1
            if segment.exists() and segment.stat().st_size > 0:
                consumed = min(segment.stat().st_size, remaining)
                source.seek(consumed, os.SEEK_CUR)
                remaining -= consumed
                continue
            to_copy = min(expected, remaining)
            with segment.open("wb") as target:
                copied = 0
                while copied < to_copy:
                    block = source.read(min(8 * 1024 * 1024, to_copy - copied))
                    if not block:
                        break
                    target.write(block)
                    copied += len(block)
            remaining -= to_copy
    partial.unlink()


def download_parallel(
    specification: dict[str, str | int],
    destination: Path,
    connections: int,
) -> None:
    if connections < 2:
        download(specification, destination)
        return
    size = int(specification["size"])
    partial = destination.with_suffix(destination.suffix + ".part")
    segments_dir = destination.with_suffix(destination.suffix + ".segments")
    if partial.exists() and segments_dir.exists():
        shutil.rmtree(segments_dir)
    segments_dir.mkdir(parents=True, exist_ok=True)
    segment_size = (size + connections - 1) // connections
    ranges = []
    for index in range(connections):
        start = index * segment_size
        if start >= size:
            break
        end = min(size - 1, start + segment_size - 1)
        ranges.append((index, start, end))
    seed_segments_from_partial(partial, ranges, segments_dir)
    with ThreadPoolExecutor(max_workers=len(ranges)) as executor:
        futures = {
            executor.submit(
                _download_range,
                specification,
                segments_dir / f"segment_{index:03d}.part",
                start,
                end,
            ): index
            for index, start, end in ranges
        }
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            print(
                f"{destination.name}: {completed}/{len(ranges)} segments complete",
                flush=True,
            )
    with partial.open("wb") as output:
        for index, _, _ in ranges:
            segment = segments_dir / f"segment_{index:03d}.part"
            with segment.open("rb") as stream:
                shutil.copyfileobj(stream, output, length=8 * 1024 * 1024)
    if partial.stat().st_size != size:
        raise RuntimeError(f"unexpected size for {partial}")
    partial.replace(destination)
    shutil.rmtree(segments_dir)


def safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    temporary = destination.with_name(f"{destination.name}.extracting")
    if temporary.exists():
        shutil.rmtree(temporary)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            resolved = (temporary / member.filename).resolve()
            if temporary not in resolved.parents and resolved != temporary:
                raise RuntimeError(f"unsafe archive path: {member.filename}")
        bundle.extractall(temporary)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.replace(destination)


def _wav_channels(path: Path) -> int | None:
    try:
        with wave.open(str(path), "rb") as stream:
            return int(stream.getnchannels())
    except (OSError, wave.Error, EOFError):
        try:
            _, data = wavfile.read(path, mmap=False)
        except Exception:
            return None
        return 1 if data.ndim == 1 else int(data.shape[1])


def _locata_content_root(root: Path) -> Path:
    if any(path.is_dir() and path.name.startswith("task") for path in root.iterdir()):
        return root
    nested = root / root.name
    if nested.is_dir() and any(path.is_dir() and path.name.startswith("task") for path in nested.iterdir()):
        return nested
    return root


def extraction_summary(root: Path) -> dict[str, object]:
    content_root = _locata_content_root(root)
    files = [path for path in content_root.rglob("*") if path.is_file()]
    recording_dirs = sorted(
        {
            path.parent
            for path in content_root.rglob("required_time.txt")
            if path.parent.name in {"benchmark2", "dicit", "eigenmike", "dummy"}
        }
    )
    tasks = sorted(
        {
            int(path.name.removeprefix("task"))
            for path in content_root.glob("task*")
            if path.is_dir() and path.name.removeprefix("task").isdigit()
        }
    )
    arrays = sorted(
        {
            path.name
            for path in content_root.rglob("*")
            if path.is_dir() and path.name in {"benchmark2", "dicit", "eigenmike", "dummy"}
        }
    )
    wav_files = list(content_root.rglob("audio_array_*.wav"))
    required_time_files = list(content_root.rglob("required_time.txt"))
    vad_files = list(content_root.rglob("VAD_*.txt"))
    position_files = list(content_root.rglob("position_*.txt"))
    channel_counts = sorted(
        {channels for path in wav_files if (channels := _wav_channels(path)) is not None}
    )
    missing_files = []
    for record in recording_dirs:
        array = record.name
        required = [
            record / "required_time.txt",
            record / f"audio_array_{array}.wav",
            record / f"audio_array_timestamps_{array}.txt",
            record / f"position_array_{array}.txt",
        ]
        missing_files.extend(str(path.relative_to(content_root)) for path in required if not path.exists())
        if not list(record.glob("position_source_*.txt")):
            missing_files.append(str((record / "position_source_*.txt").relative_to(content_root)))
    return {
        "file_count": len(files),
        "recording_count": len(recording_dirs),
        "tasks": tasks,
        "arrays": arrays,
        "channel_counts": channel_counts,
        "wav_files": len(wav_files),
        "required_time_files": len(required_time_files),
        "vad_files": len(vad_files),
        "position_files": len(position_files),
        "missing_files": missing_files,
    }


def update_manifest(output: Path, values: dict[str, dict[str, object]]) -> None:
    manifest = output / "dataset_manifest.json"
    lock = output / "dataset_manifest.lock"
    deadline = time.monotonic() + 300
    handle = None
    while handle is None:
        try:
            handle = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_RDWR)
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out waiting for manifest lock: {lock}")
            time.sleep(0.5)
    try:
        current = {}
        if manifest.exists():
            with manifest.open("r", encoding="utf-8") as stream:
                current = json.load(stream)
        current.update(values)
        temporary = output / "dataset_manifest.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(current, stream, indent=2)
        temporary.replace(manifest)
    finally:
        os.close(handle)
        lock.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify the LOCATA final release.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--part", choices=("dev", "eval", "all"), default="all")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument(
        "--connections",
        type=int,
        default=1,
        help="Use parallel HTTP range requests; default preserves single-connection behavior.",
    )
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="Confirm acceptance of the LOCATA ODC-By 1.0 data license.",
    )
    args = parser.parse_args()
    if not args.accept_license:
        parser.error("--accept-license is required")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.extract:
        require_free_space(args.output, args.part)
    selected = FILES if args.part == "all" else {args.part: FILES[args.part]}
    manifest_updates = {}
    for part, specification in selected.items():
        with part_lock(args.output, part):
            archive = args.output / str(specification["name"])
            if not archive.exists():
                download_parallel(specification, archive, args.connections)
            checksum = _md5(archive)
            if checksum != specification["md5"]:
                raise RuntimeError(f"checksum mismatch for {archive}: {checksum}")
            if args.extract:
                require_free_space(args.output, part)
                safe_extract(archive, args.output / part)
            summary = extraction_summary(args.output / part) if (args.output / part).is_dir() else {}
            manifest_updates[part] = {
                **specification,
                "verified": True,
                "archive": str(archive),
                "extraction": summary,
            }
    update_manifest(args.output, manifest_updates)


if __name__ == "__main__":
    main()
