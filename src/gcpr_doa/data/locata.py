from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import struct

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile
from torch.nn import functional as F
from torch.utils.data import Dataset

from ..types import DoABatch


@dataclass(frozen=True)
class LocataRecord:
    split: str
    task: int
    recording: str
    array: str
    path: Path

    @property
    def recording_id(self) -> str:
        return f"{self.split}/task{self.task}/{self.recording}/{self.array}"


def discover_locata_records(
    root: Path | str,
    arrays: tuple[str, ...] = ("benchmark2",),
    tasks: tuple[int, ...] = (1, 3, 4, 5, 6),
) -> list[LocataRecord]:
    root = Path(root)
    records: list[LocataRecord] = []
    for array in arrays:
        for audio_path in root.rglob(f"audio_array_{array}.wav"):
            names = [parent.name.lower() for parent in audio_path.parents]
            task_name = next((name for name in names if name.startswith("task")), None)
            recording_name = next(
                (name for name in names if name.startswith("recording")), None
            )
            if task_name is None or recording_name is None:
                continue
            task = int(task_name.removeprefix("task"))
            if task not in tasks:
                continue
            record_path = audio_path.parent
            required_files = (
                record_path / "required_time.txt",
                record_path / f"audio_array_timestamps_{array}.txt",
                record_path / f"position_array_{array}.txt",
            )
            if not all(path.exists() for path in required_files):
                continue
            split = "eval" if "eval" in names or "evaluation" in names else "dev"
            records.append(
                LocataRecord(split, task, recording_name, array, record_path)
            )
    return sorted(records, key=lambda item: item.recording_id)


def split_development_records(
    records: list[LocataRecord], validation_recordings: set[str]
) -> tuple[list[LocataRecord], list[LocataRecord]]:
    """Split complete recordings; frame-level random splitting is prohibited."""
    development = [record for record in records if record.split == "dev"]
    training = [
        record for record in development if record.recording_id not in validation_recordings
    ]
    validation = [
        record for record in development if record.recording_id in validation_recordings
    ]
    overlap = {record.recording_id for record in training} & {
        record.recording_id for record in validation
    }
    if overlap:
        raise RuntimeError(f"recording leakage detected: {sorted(overlap)}")
    return training, validation


def _read_table(path: Path, nrows: int | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep=r"\s+", nrows=nrows)


def _timestamp_seconds(frame: pd.DataFrame) -> np.ndarray:
    required = {"year", "month", "day", "hour", "minute", "second"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"timestamp columns missing: {sorted(missing)}")
    seconds = frame["second"].to_numpy(dtype=float)
    whole_seconds = np.floor(seconds).astype(int)
    components = pd.DataFrame(
        {
            "year": frame["year"].astype(int),
            "month": frame["month"].astype(int),
            "day": frame["day"].astype(int),
            "hour": frame["hour"].astype(int),
            "minute": frame["minute"].astype(int),
            "second": whole_seconds,
        }
    )
    base = pd.to_datetime(components, utc=True).astype("int64").to_numpy() / 1e9
    return base + seconds - whole_seconds


def _timestamp_line_seconds(header: list[str], line: str) -> float:
    values = line.split()
    row = {name: values[index] for index, name in enumerate(header) if index < len(values)}
    frame = pd.DataFrame([row])
    return float(_timestamp_seconds(frame)[0])


def _timestamp_file_bounds(path: Path) -> tuple[float, float] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        header_line = stream.readline()
        if not header_line:
            return None
        header = header_line.split()
        first = ""
        last = ""
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            if not first:
                first = stripped
            last = stripped
    if not first or not last:
        return None
    return _timestamp_line_seconds(header, first), _timestamp_line_seconds(header, last)


def _nearest_row(frame: pd.DataFrame, timestamp: float) -> pd.Series:
    times = _timestamp_seconds(frame)
    return frame.iloc[_nearest_index(times, timestamp)]


def _nearest_row_from_times(
    frame: pd.DataFrame, times: np.ndarray, timestamp: float
) -> pd.Series:
    return frame.iloc[_nearest_index(times, timestamp)]


def _nearest_index(times: np.ndarray, timestamp: float) -> int:
    if len(times) == 0:
        raise ValueError("cannot select from an empty timestamp array")
    index = int(np.searchsorted(times, timestamp, side="left"))
    if index <= 0:
        return 0
    if index >= len(times):
        return len(times) - 1
    before = index - 1
    return before if abs(timestamp - times[before]) <= abs(times[index] - timestamp) else index


def _rotation(row: pd.Series) -> np.ndarray:
    matrix: list[list[float]] = []
    for axis in range(1, 4):
        values: list[float] = []
        for column in range(1, 4):
            separated = f"rotation_{axis}_{column}"
            compact = f"rotation_{axis}{column}"
            if separated in row.index:
                values.append(row[separated])
            elif compact in row.index:
                values.append(row[compact])
            else:
                raise KeyError(
                    f"rotation column missing: expected {separated} or {compact}"
                )
        matrix.append(values)
    return np.array(matrix, dtype=np.float32)


def _position(row: pd.Series) -> np.ndarray:
    return np.array([row["x"], row["y"], row["z"]], dtype=np.float32)


def _local_microphones(row: pd.Series) -> np.ndarray:
    indices = sorted(
        {
            int(column.split("_")[0].removeprefix("mic"))
            for column in row.index
            if column.startswith("mic") and column.endswith("_x")
        }
    )
    reference = _position(row)
    rotation = _rotation(row)
    global_positions = np.array(
        [[row[f"mic{index}_x"], row[f"mic{index}_y"], row[f"mic{index}_z"]] for index in indices],
        dtype=np.float32,
    )
    return (rotation.T @ (global_positions - reference).T).T


def _to_float_audio(audio: np.ndarray) -> np.ndarray:
    if np.issubdtype(audio.dtype, np.integer):
        limit = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
        return audio.astype(np.float32) / limit
    return audio.astype(np.float32)


@dataclass(frozen=True)
class _WavMetadata:
    sample_rate: int
    channels: int
    format_tag: int
    bit_depth: int
    block_align: int
    data_offset: int
    data_size: int

    @property
    def frames(self) -> int:
        return self.data_size // self.block_align


def _wav_metadata(path: Path) -> _WavMetadata:
    with path.open("rb") as stream:
        if stream.read(4) != b"RIFF":
            raise ValueError(f"not a RIFF WAV file: {path}")
        stream.seek(8)
        if stream.read(4) != b"WAVE":
            raise ValueError(f"not a WAVE file: {path}")
        fmt: tuple[int, int, int, int, int] | None = None
        data_offset = 0
        data_size = 0
        while True:
            chunk_id = stream.read(4)
            if not chunk_id:
                break
            chunk_size_bytes = stream.read(4)
            if len(chunk_size_bytes) != 4:
                break
            chunk_size = struct.unpack("<I", chunk_size_bytes)[0]
            payload_start = stream.tell()
            if chunk_id == b"fmt ":
                payload = stream.read(chunk_size)
                if len(payload) < 16:
                    raise ValueError(f"invalid fmt chunk in {path}")
                format_tag, channels, sample_rate, _, block_align, bit_depth = struct.unpack(
                    "<HHIIHH",
                    payload[:16],
                )
                fmt = (
                    int(format_tag),
                    int(channels),
                    int(sample_rate),
                    int(block_align),
                    int(bit_depth),
                )
            elif chunk_id == b"data":
                data_offset = payload_start
                data_size = chunk_size
                stream.seek(chunk_size, 1)
            else:
                stream.seek(chunk_size, 1)
            if chunk_size % 2:
                stream.seek(1, 1)
        if fmt is None:
            raise ValueError(f"fmt chunk missing in {path}")
        if not data_offset or not data_size:
            raise ValueError(f"data chunk missing in {path}")
        format_tag, channels, sample_rate, block_align, bit_depth = fmt
        return _WavMetadata(
            sample_rate=sample_rate,
            channels=channels,
            format_tag=format_tag,
            bit_depth=bit_depth,
            block_align=block_align,
            data_offset=data_offset,
            data_size=data_size,
        )


def _read_wav_window(path: Path, start: int, stop: int) -> tuple[int, np.ndarray]:
    metadata = _wav_metadata(path)
    start = max(0, min(start, metadata.frames))
    stop = max(start, min(stop, metadata.frames))
    frame_count = stop - start
    if frame_count == 0:
        return metadata.sample_rate, np.zeros((0, metadata.channels), dtype=np.float32)
    if metadata.format_tag == 3 and metadata.bit_depth in {32, 64}:
        dtype = "<f4" if metadata.bit_depth == 32 else "<f8"
        audio = np.fromfile(
            path,
            dtype=np.dtype(dtype),
            count=frame_count * metadata.channels,
            offset=metadata.data_offset + start * metadata.block_align,
        )
        return metadata.sample_rate, audio.reshape(frame_count, metadata.channels)
    elif metadata.format_tag == 1 and metadata.bit_depth in {16, 32}:
        dtype = "<i2" if metadata.bit_depth == 16 else "<i4"
        audio = np.fromfile(
            path,
            dtype=np.dtype(dtype),
            count=frame_count * metadata.channels,
            offset=metadata.data_offset + start * metadata.block_align,
        )
        return metadata.sample_rate, audio.reshape(frame_count, metadata.channels)
    elif metadata.format_tag == 1 and metadata.bit_depth == 24:
        with path.open("rb") as stream:
            stream.seek(metadata.data_offset + start * metadata.block_align)
            raw = stream.read(frame_count * metadata.block_align)
        triples = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        audio = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        audio = ((audio ^ 0x800000) - 0x800000).astype(np.int32)
    else:
        raise ValueError(
            f"unsupported WAV format in {path}: "
            f"format={metadata.format_tag}, bits={metadata.bit_depth}"
        )
    return metadata.sample_rate, audio.reshape(frame_count, metadata.channels)


def _wav_sample_rate(path: Path) -> int:
    return _wav_metadata(path).sample_rate


@dataclass
class _ActivityTrack:
    values: np.ndarray
    timestamps: np.ndarray | None = None
    start_time: float | None = None
    end_time: float | None = None
    sample_rate: int | None = None


@dataclass
class _LoadedRecord:
    sample_rate: int
    audio_path: Path
    audio_start: float
    required: pd.DataFrame
    required_times: np.ndarray
    array_positions: pd.DataFrame
    array_position_times: np.ndarray
    source_positions: dict[str, pd.DataFrame]
    source_position_times: dict[str, np.ndarray]
    source_activity: dict[str, _ActivityTrack]


class LocataFrameDataset(Dataset[dict[str, torch.Tensor | str | int | float]]):
    """LOCATA frame adapter with recording-safe synchronization and labels."""

    def __init__(
        self,
        records: list[LocataRecord],
        max_sources: int = 3,
        window_seconds: float = 0.5,
        n_fft: int = 1024,
        min_frequency_hz: float = 500.0,
        max_frequency_hz: float = 3500.0,
        frequency_bins: int = 8,
        csm_frames: int = 32,
        propagation_speed_m_s: float = 343.0,
    ):
        self.records = records
        self.max_sources = max_sources
        self.window_seconds = window_seconds
        self.n_fft = n_fft
        self.min_frequency_hz = min_frequency_hz
        self.max_frequency_hz = max_frequency_hz
        self.frequency_bins = frequency_bins
        self.csm_frames = csm_frames
        self.propagation_speed_m_s = propagation_speed_m_s
        self._cache: dict[str, _LoadedRecord] = {}
        self._audio_cache: dict[str, tuple[int, np.ndarray]] = {}
        self._audio_cache_order: list[str] = []
        self._timestamp_cache: dict[Path, np.ndarray] = {}
        self._frame_cache: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]
        ] = {}
        self.frames: list[tuple[int, int]] = []
        self._targets: list[list[np.ndarray]] = []
        for record_index, record in enumerate(records):
            loaded = self._load(record)
            valid = loaded.required.get(
                "valid_flag", pd.Series(np.ones(len(loaded.required), dtype=int))
            ).to_numpy(dtype=bool)
            for time_index in np.flatnonzero(valid):
                timestamp = float(loaded.required_times[time_index])
                targets = self._target_directions(loaded, timestamp, int(time_index))
                if 1 <= len(targets) <= max_sources:
                    self.frames.append((record_index, int(time_index)))
                    self._targets.append(targets)
            loaded.source_positions.clear()
            loaded.source_position_times.clear()
            loaded.source_activity.clear()
            self._timestamp_cache.clear()

    def _load(self, record: LocataRecord) -> _LoadedRecord:
        if record.recording_id in self._cache:
            return self._cache[record.recording_id]
        audio_path = record.path / f"audio_array_{record.array}.wav"
        sample_rate = _wav_sample_rate(audio_path)
        timestamps = _read_table(
            record.path / f"audio_array_timestamps_{record.array}.txt", nrows=1
        )
        source_positions: dict[str, pd.DataFrame] = {}
        source_position_times: dict[str, np.ndarray] = {}
        source_activity: dict[str, _ActivityTrack] = {}
        for path in record.path.glob("position_source_*.txt"):
            source = path.stem.removeprefix("position_source_")
            positions = _read_table(path)
            source_positions[source] = positions
            source_position_times[source] = _timestamp_seconds(positions)
        required = _read_table(record.path / "required_time.txt")
        array_positions = _read_table(record.path / f"position_array_{record.array}.txt")
        audio_start = float(_timestamp_seconds(timestamps)[0])
        for source in source_positions:
            activity = self._load_source_activity(record, source, audio_start, sample_rate)
            if activity is not None:
                source_activity[source] = activity
        loaded = _LoadedRecord(
            sample_rate=int(sample_rate),
            audio_path=audio_path,
            audio_start=audio_start,
            required=required,
            required_times=_timestamp_seconds(required),
            array_positions=array_positions,
            array_position_times=_timestamp_seconds(array_positions),
            source_positions=source_positions,
            source_position_times=source_position_times,
            source_activity=source_activity,
        )
        self._cache[record.recording_id] = loaded
        return loaded

    def _load_audio(self, loaded: _LoadedRecord, recording_id: str) -> tuple[int, np.ndarray]:
        if recording_id in self._audio_cache:
            return self._audio_cache[recording_id]
        sample_rate, audio = wavfile.read(loaded.audio_path, mmap=False)
        if len(self._audio_cache_order) >= 2:
            expired = self._audio_cache_order.pop(0)
            self._audio_cache.pop(expired, None)
        self._audio_cache[recording_id] = (int(sample_rate), audio)
        self._audio_cache_order.append(recording_id)
        return int(sample_rate), audio

    def _timestamp_file_seconds(self, path: Path) -> np.ndarray:
        if path not in self._timestamp_cache:
            self._timestamp_cache[path] = _timestamp_seconds(_read_table(path))
        return self._timestamp_cache[path]

    def _load_activity_track(
        self,
        activity_path: Path,
        timestamps_path: Path | None = None,
        start_time: float | None = None,
        sample_rate: int | None = None,
    ) -> _ActivityTrack | None:
        activity_frame = _read_table(activity_path)
        field = next(
            (name for name in ("VAD", "vad", "active") if name in activity_frame.columns),
            None,
        )
        if field is None:
            if timestamps_path is None:
                return None
            raise ValueError(f"activity column missing in {activity_path}")
        timestamps: np.ndarray | None = None
        if {"year", "month", "day", "hour", "minute", "second"}.issubset(
            activity_frame.columns
        ):
            timestamps = _timestamp_seconds(activity_frame)
        bounds = _timestamp_file_bounds(timestamps_path) if timestamps_path else None
        return _ActivityTrack(
            values=activity_frame[field].to_numpy(dtype=bool),
            timestamps=timestamps,
            start_time=bounds[0] if bounds else start_time,
            end_time=bounds[1] if bounds else None,
            sample_rate=sample_rate,
        )

    def _load_source_activity(
        self,
        record: LocataRecord,
        source: str,
        audio_start: float,
        sample_rate: int,
    ) -> _ActivityTrack | None:
        array_vad = record.path / f"VAD_{record.array}_{source}.txt"
        if array_vad.exists():
            return self._load_activity_track(
                array_vad,
                record.path / f"audio_array_timestamps_{record.array}.txt",
                audio_start,
                sample_rate,
            )
        candidates = (
            (
                record.path / f"VAD_source_{source}.txt",
                record.path / f"audio_source_timestamps_{source}.txt",
            ),
        )
        for activity_path, timestamps_path in candidates:
            if activity_path.exists():
                return self._load_activity_track(
                    activity_path,
                    timestamps_path,
                    audio_start,
                    sample_rate,
                )
        return None

    @staticmethod
    def _is_active(
        track: _ActivityTrack | None,
        timestamp: float,
        time_index: int,
        required_length: int,
    ) -> bool:
        if track is None:
            return True
        if track.timestamps is not None:
            index = _nearest_index(track.timestamps, timestamp)
        elif len(track.values) == required_length:
            index = time_index
        elif track.start_time is not None and track.end_time is not None:
            if track.end_time <= track.start_time:
                index = 0
            else:
                fraction = (timestamp - track.start_time) / (track.end_time - track.start_time)
                index = int(round(fraction * (len(track.values) - 1)))
                index = min(max(index, 0), len(track.values) - 1)
        elif track.start_time is not None and track.sample_rate:
            index = int(round((timestamp - track.start_time) * track.sample_rate))
            index = min(max(index, 0), len(track.values) - 1)
        else:
            raise ValueError(
                "activity track without timestamps must align with required_time: "
                f"{len(track.values)} activity rows for {required_length} required rows"
            )
        return bool(track.values[index])

    def _target_directions(
        self,
        loaded: _LoadedRecord,
        timestamp: float,
        time_index: int,
    ) -> list[np.ndarray]:
        array_row = _nearest_row_from_times(
            loaded.array_positions, loaded.array_position_times, timestamp
        )
        array_position = _position(array_row)
        rotation = _rotation(array_row)
        directions: list[np.ndarray] = []
        for source, positions in sorted(loaded.source_positions.items()):
            if not self._is_active(
                loaded.source_activity.get(source),
                timestamp,
                time_index,
                len(loaded.required),
            ):
                continue
            source_position = _position(
                _nearest_row_from_times(
                    positions,
                    loaded.source_position_times[source],
                    timestamp,
                )
            )
            local = rotation.T @ (source_position - array_position)
            norm = np.linalg.norm(local)
            if norm > 1e-8:
                directions.append((local / norm).astype(np.float32))
        return directions

    def _cross_spectral_matrix(
        self, loaded: _LoadedRecord, timestamp: float, recording_id: str
    ) -> tuple[np.ndarray, np.ndarray]:
        sample_rate = loaded.sample_rate
        center = int(round((timestamp - loaded.audio_start) * sample_rate))
        window_samples = max(int(round(self.window_seconds * sample_rate)), self.n_fft)
        start = center - window_samples // 2
        stop = start + window_samples
        clipped_start = max(start, 0)
        clipped_stop = stop
        sample_rate, window = _read_wav_window(loaded.audio_path, clipped_start, clipped_stop)
        segment = window
        if window.shape[0] < window_samples:
            before = max(-start, 0)
            after = window_samples - window.shape[0] - before
            segment = np.pad(
                _to_float_audio(window),
                ((before, after), (0, 0)),
            )
        hop = self.n_fft // 2
        available_frames = max(1, 1 + (segment.shape[0] - self.n_fft) // hop)
        frame_count = min(max(1, int(self.csm_frames)), available_frames)
        max_start = max((available_frames - 1) * hop, 0)
        starts = np.linspace(0, max_start, frame_count).round().astype(int)
        all_frequencies = np.fft.rfftfreq(self.n_fft, 1.0 / sample_rate)
        available = np.flatnonzero(
            (all_frequencies >= self.min_frequency_hz)
            & (all_frequencies <= self.max_frequency_hz)
        )
        chosen = available[
            np.linspace(0, len(available) - 1, self.frequency_bins).round().astype(int)
        ]
        window_function = np.hanning(self.n_fft).astype(np.float32)
        csm = np.zeros(
            (self.frequency_bins, segment.shape[1], segment.shape[1]),
            dtype=np.complex64,
        )
        for frame_start in starts:
            frame = (
                _to_float_audio(segment[frame_start : frame_start + self.n_fft])
                * window_function[:, None]
            )
            spectrum = np.fft.rfft(frame, axis=0)[chosen].astype(np.complex64, copy=False)
            csm += np.einsum("fm,fn->fmn", spectrum, spectrum.conj(), optimize=True)
        csm /= frame_count
        return csm.astype(np.complex64), all_frequencies[chosen].astype(np.float32)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int | float]:
        record_index, time_index = self.frames[index]
        record = self.records[record_index]
        loaded = self._load(record)
        timestamp = float(loaded.required_times[time_index])
        if index in self._frame_cache:
            csm, frequencies, positions, targets = self._frame_cache[index]
        else:
            csm, frequencies = self._cross_spectral_matrix(
                loaded, timestamp, record.recording_id
            )
            positions = _local_microphones(
                _nearest_row_from_times(
                    loaded.array_positions, loaded.array_position_times, timestamp
                )
            )
            targets = self._targets[index]
            self._frame_cache[index] = (csm, frequencies, positions, targets)
        padded_targets = np.zeros((self.max_sources, 3), dtype=np.float32)
        target_mask = np.zeros(self.max_sources, dtype=bool)
        padded_targets[: len(targets)] = targets
        target_mask[: len(targets)] = True
        return {
            "csm": torch.from_numpy(csm),
            "positions_m": torch.from_numpy(positions),
            "frequencies_hz": torch.from_numpy(frequencies),
            "sensor_mask": torch.ones(len(positions), dtype=torch.bool),
            "target_directions": torch.from_numpy(padded_targets),
            "target_mask": torch.from_numpy(target_mask),
            "recording_id": record.recording_id,
            "array": record.array,
            "split": record.split,
            "timestamp": timestamp,
            "task": record.task,
            "direction_domain": "locata",
        }


def collate_locata(
    items: list[dict[str, torch.Tensor | str | int | float]],
) -> tuple[DoABatch, dict[str, list[str] | list[int] | list[float]]]:
    if not items:
        raise ValueError("cannot collate an empty LOCATA batch")
    csms = [item["csm"] for item in items]
    positions = [item["positions_m"] for item in items]
    masks = [item["sensor_mask"] for item in items]
    max_sensors = max(int(csm.shape[-1]) for csm in csms)  # type: ignore[union-attr]
    padded_csms = []
    padded_positions = []
    padded_masks = []
    for csm, position, mask in zip(csms, positions, masks, strict=True):
        sensor_count = int(csm.shape[-1])  # type: ignore[union-attr]
        padded_csm = csm.new_zeros(  # type: ignore[union-attr]
            (csm.shape[0], max_sensors, max_sensors)  # type: ignore[union-attr]
        )
        padded_csm[:, :sensor_count, :sensor_count] = csm  # type: ignore[index]
        padded_position = position.new_zeros((max_sensors, 3))  # type: ignore[union-attr]
        padded_position[:sensor_count] = position  # type: ignore[index]
        padded_mask = torch.zeros(max_sensors, dtype=torch.bool)
        padded_mask[:sensor_count] = mask  # type: ignore[index]
        padded_csms.append(padded_csm)
        padded_positions.append(padded_position)
        padded_masks.append(padded_mask)
    tensors = {
        "csm": torch.stack(padded_csms),
        "positions_m": torch.stack(padded_positions),
        "frequencies_hz": torch.stack(
            [item["frequencies_hz"] for item in items]  # type: ignore[list-item]
        ),
        "sensor_mask": torch.stack(padded_masks),
        "target_directions": torch.stack(
            [item["target_directions"] for item in items]  # type: ignore[list-item]
        ),
        "target_mask": torch.stack(
            [item["target_mask"] for item in items]  # type: ignore[list-item]
        ),
    }
    batch = DoABatch(
        **tensors,
        propagation_speed_m_s=343.0,
        direction_domain="locata",
    )
    batch.validate()
    metadata = {
        "recording_id": [str(item["recording_id"]) for item in items],
        "array": [str(item["array"]) for item in items],
        "split": [str(item["split"]) for item in items],
        "timestamp": [float(item["timestamp"]) for item in items],
        "task": [int(item["task"]) for item in items],
        "direction_domain": [str(item.get("direction_domain", "locata")) for item in items],
    }
    return batch, metadata
