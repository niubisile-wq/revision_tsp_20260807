from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile

import gcpr_doa.data.locata as locata_module
from gcpr_doa.data.locata import (
    LocataFrameDataset,
    collate_locata,
    discover_locata_records,
    split_development_records,
)


def _timestamp_columns(second: float, valid_flag: int | None = None):
    row = {
        "year": 2026,
        "month": 8,
        "day": 7,
        "hour": 12,
        "minute": 0,
        "second": second,
    }
    if valid_flag is not None:
        row["valid_flag"] = valid_flag
    return row


def _write_table(path: Path, rows):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def _add_rotation(row):
    for axis in range(1, 4):
        for column in range(1, 4):
            row[f"rotation_{axis}{column}"] = float(axis == column)
    return row


def _make_record(root: Path, vad: int = 1) -> Path:
    record = root / "dev" / "task1" / "recording1" / "benchmark2"
    record.mkdir(parents=True)
    sample_rate = 8000
    rng = np.random.default_rng(2)
    audio = (rng.normal(size=(sample_rate * 2, 4)) * 1000).astype(np.int16)
    wavfile.write(record / "audio_array_benchmark2.wav", sample_rate, audio)
    _write_table(
        record / "audio_array_timestamps_benchmark2.txt", [_timestamp_columns(0.0)]
    )
    _write_table(record / "required_time.txt", [_timestamp_columns(1.0, 1)])
    array_row = {
        **_timestamp_columns(1.0),
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "ref_vec_x": 0.0,
        "ref_vec_y": 1.0,
        "ref_vec_z": 0.0,
    }
    _add_rotation(array_row)
    for index, position in enumerate(
        [(-0.1, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, -0.1, 0.0), (0.0, 0.1, 0.0)],
        start=1,
    ):
        for axis, value in zip("xyz", position, strict=True):
            array_row[f"mic{index}_{axis}"] = value
    _write_table(record / "position_array_benchmark2.txt", [array_row])
    source_row = {
        **_timestamp_columns(1.0),
        "x": 0.0,
        "y": 2.0,
        "z": 0.0,
        "ref_vec_x": 0.0,
        "ref_vec_y": 1.0,
        "ref_vec_z": 0.0,
    }
    _add_rotation(source_row)
    _write_table(record / "position_source_source1.txt", [source_row])
    _write_table(record / "VAD_benchmark2_source1.txt", [{"VAD": vad}])
    _write_table(
        record / "audio_source_timestamps_source1.txt",
        [{**_timestamp_columns(1.0), "VAD": 1}],
    )
    return record


def test_locata_recording_discovery_loading_and_recording_split(tmp_path):
    _make_record(tmp_path)
    records = discover_locata_records(tmp_path, tasks=(1,))
    assert len(records) == 1
    training, validation = split_development_records(records, {records[0].recording_id})
    assert not training and validation == records
    dataset = LocataFrameDataset(
        records,
        n_fft=128,
        frequency_bins=2,
        min_frequency_hz=500.0,
        max_frequency_hz=1500.0,
    )
    assert len(dataset) == 1
    item = dataset[0]
    assert item["csm"].shape == (2, 4, 4)
    assert torch.allclose(item["target_directions"][0], torch.tensor([0.0, 1.0, 0.0]))
    batch, metadata = collate_locata([item])
    batch.validate()
    assert metadata["recording_id"] == [records[0].recording_id]
    cached = dataset[0]
    assert len(dataset._frame_cache) == 1
    assert torch.allclose(item["csm"], cached["csm"])


def test_locata_csm_uses_bounded_snapshot_frames(tmp_path):
    _make_record(tmp_path)
    records = discover_locata_records(tmp_path, tasks=(1,))
    dataset = LocataFrameDataset(
        records,
        window_seconds=1.5,
        n_fft=128,
        frequency_bins=2,
        csm_frames=3,
        min_frequency_hz=500.0,
        max_frequency_hz=1500.0,
    )
    item = dataset[0]
    assert item["csm"].shape == (2, 4, 4)
    assert dataset.csm_frames == 3
    assert torch.isfinite(item["csm"].real).all()
    assert torch.isfinite(item["csm"].imag).all()


def test_locata_csm_streams_fft_per_snapshot(tmp_path, monkeypatch):
    _make_record(tmp_path)
    records = discover_locata_records(tmp_path, tasks=(1,))
    original_rfft = locata_module.np.fft.rfft
    calls = []

    def tracking_rfft(values, *args, **kwargs):
        calls.append(values.shape)
        return original_rfft(values, *args, **kwargs)

    monkeypatch.setattr(locata_module.np.fft, "rfft", tracking_rfft)
    dataset = LocataFrameDataset(
        records,
        window_seconds=1.5,
        n_fft=128,
        frequency_bins=2,
        csm_frames=3,
        min_frequency_hz=500.0,
        max_frequency_hz=1500.0,
    )

    item = dataset[0]

    assert item["csm"].shape == (2, 4, 4)
    assert calls == [(128, 4), (128, 4), (128, 4)]


def test_collate_locata_pads_mixed_sensor_counts():
    def item(sensors: int, recording_id: str):
        return {
            "csm": torch.ones(2, sensors, sensors, dtype=torch.complex64),
            "positions_m": torch.ones(sensors, 3),
            "frequencies_hz": torch.tensor([500.0, 1500.0]),
            "sensor_mask": torch.ones(sensors, dtype=torch.bool),
            "target_directions": torch.zeros(3, 3),
            "target_mask": torch.tensor([True, False, False]),
            "recording_id": recording_id,
            "array": "array",
            "split": "eval",
            "timestamp": 1.0,
            "task": 1,
        }

    batch, metadata = collate_locata([item(4, "a"), item(6, "b")])

    batch.validate()
    assert batch.csm.shape == (2, 2, 6, 6)
    assert batch.positions_m.shape == (2, 6, 3)
    assert batch.sensor_mask.tolist() == [
        [True, True, True, True, False, False],
        [True, True, True, True, True, True],
    ]
    assert torch.all(batch.csm[0, :, 4:, :] == 0)
    assert torch.all(batch.csm[0, :, :, 4:] == 0)
    assert metadata["recording_id"] == ["a", "b"]


def test_locata_uses_real_vad_files_before_legacy_timestamps(tmp_path):
    _make_record(tmp_path, vad=0)
    records = discover_locata_records(tmp_path, tasks=(1,))
    dataset = LocataFrameDataset(
        records,
        n_fft=128,
        frequency_bins=2,
        min_frequency_hz=500.0,
        max_frequency_hz=1500.0,
    )
    assert len(dataset) == 0


def test_locata_discovery_skips_incomplete_records(tmp_path):
    record = tmp_path / "eval" / "task1" / "recording1" / "benchmark2"
    record.mkdir(parents=True)
    wavfile.write(record / "audio_array_benchmark2.wav", 8000, np.zeros((8, 2), dtype=np.int16))
    assert discover_locata_records(tmp_path, tasks=(1,)) == []


def test_locata_discovery_default_excludes_task2_from_locked_scope(tmp_path):
    _make_record(tmp_path)
    task2 = tmp_path / "dev" / "task2" / "recording1" / "benchmark2"
    task2.mkdir(parents=True)
    for source in tmp_path.glob("dev/task1/recording1/benchmark2/*"):
        target = task2 / source.name
        if source.is_file():
            target.write_bytes(source.read_bytes())
    records = discover_locata_records(tmp_path)
    assert {record.task for record in records} == {1}


def test_locata_discovery_handles_nested_archive_prefix(tmp_path):
    _make_record(tmp_path / "dev")
    records = discover_locata_records(tmp_path, tasks=(1,))
    assert len(records) == 1
    assert records[0].recording_id == "dev/task1/recording1/benchmark2"
