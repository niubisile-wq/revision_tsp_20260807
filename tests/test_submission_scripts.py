import importlib.util
import hashlib
import json
import os
import time
import wave
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import yaml

from gcpr_doa.model import GeometryConditionedDoANet
from gcpr_doa.types import DoABatch, DoAPrediction


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    specification.loader.exec_module(module)
    return module


def test_final_render_rejects_placeholder_tex(tmp_path):
    audit = load_script("audit_submission")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    source = manuscript / "tsp_manuscript.tex"
    pdf = manuscript / "tsp_manuscript.pdf"
    (manuscript / "generated_results_tables.tex").write_text("% generated", encoding="utf-8")
    (manuscript / "generated_results_text.tex").write_text("% generated", encoding="utf-8")
    source.write_text("[Insert audited results.]", encoding="utf-8")
    pdf.write_bytes(b"%PDF-1.4\n")
    assert not audit.has_final_tsp_render(tmp_path)


def test_audit_writes_missing_checks(tmp_path, capsys):
    audit = load_script("audit_submission")
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "audit_submission.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(tmp_path / "baselines"),
        ]
        try:
            audit.main()
        except SystemExit as error:
            assert error.code == 1
        else:
            raise AssertionError("incomplete audit should fail")
    finally:
        sys.argv = original
    result = json.loads((tmp_path / "results" / "submission_readiness.json").read_text())
    assert "missing_checks" in result
    assert "locata_dataset_manifest" in result["missing_checks"]
    assert result["ready_for_dsp_submission"] is False
    assert result["checks"]["dsp_manuscript_render"] is result["checks"]["tsp_13_page_render"]
    assert "ready_for_tsp_submission" in capsys.readouterr().out


def test_final_audit_requires_frozen_results_manifest(tmp_path, monkeypatch, capsys):
    audit = load_script("audit_submission")
    monkeypatch.setattr(audit, "has_formal_checkpoint_files", lambda project: True)
    monkeypatch.setattr(audit, "has_ablation_checkpoint_files", lambda project: True)
    monkeypatch.setattr(audit, "has_locata_manifest", lambda root: True)
    monkeypatch.setattr(audit, "has_external_baselines_manifest", lambda root: True)
    monkeypatch.setattr(audit, "has_formal_full_results", lambda project: True)
    monkeypatch.setattr(audit, "has_synthetic_stress_results", lambda project: True)
    monkeypatch.setattr(audit, "has_classical_baseline_summary", lambda project: True)
    monkeypatch.setattr(audit, "has_paired_ablation_summary", lambda project: True)
    monkeypatch.setattr(audit, "has_environment_snapshot", lambda project: True)
    monkeypatch.setattr(audit, "has_efficiency_summary", lambda project: True)
    monkeypatch.setattr(audit, "has_failure_analysis", lambda project: True)
    monkeypatch.setattr(audit, "has_verbatim_decision", lambda project: True)
    monkeypatch.setattr(audit, "has_final_tsp_render", lambda project: True)
    monkeypatch.setattr(audit, "has_frozen_results_manifest", lambda project: False)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "audit_submission.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(tmp_path / "baselines"),
        ]
        try:
            audit.main()
        except SystemExit as error:
            assert error.code == 1
        else:
            raise AssertionError("final audit should require frozen results manifest")
    finally:
        sys.argv = original
    result = json.loads((tmp_path / "results" / "submission_readiness.json").read_text())
    assert result["checks"]["frozen_results_manifest"] is False
    assert "frozen_results_manifest" in result["missing_checks"]
    assert result["ready_for_dsp_submission"] is False


def test_final_render_requires_pdf_newer_than_source(tmp_path):
    audit = load_script("audit_submission")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    source = manuscript / "tsp_manuscript.tex"
    pdf = manuscript / "tsp_manuscript.pdf"
    (manuscript / "generated_results_tables.tex").write_text("% generated", encoding="utf-8")
    (manuscript / "generated_results_text.tex").write_text("% generated", encoding="utf-8")
    pdf.write_bytes(b"%PDF-1.4\n")
    old_time = time.time() - 60
    os.utime(pdf, (old_time, old_time))
    source.write_text("Final text without placeholders.", encoding="utf-8")
    assert not audit.has_final_tsp_render(tmp_path)


def test_final_render_requires_pdf_newer_than_generated_results(tmp_path):
    audit = load_script("audit_submission")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    source = manuscript / "tsp_manuscript.tex"
    tables = manuscript / "generated_results_tables.tex"
    generated_text = manuscript / "generated_results_text.tex"
    pdf = manuscript / "tsp_manuscript.pdf"
    source.write_text("Final text without placeholders.", encoding="utf-8")
    tables.write_text("% generated", encoding="utf-8")
    generated_text.write_text("% generated", encoding="utf-8")
    pdf.write_bytes(b"%PDF-1.4\n")
    old_time = time.time() - 60
    os.utime(pdf, (old_time, old_time))
    generated_text.write_text("% regenerated after pdf", encoding="utf-8")
    assert not audit.has_final_tsp_render(tmp_path)
    new_time = time.time() + 60
    os.utime(pdf, (new_time, new_time))
    assert audit.has_final_tsp_render(tmp_path)


def test_collect_metrics_preserves_distinct_outputs(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    full_input = tmp_path / "full_seed.csv"
    ablation_input = tmp_path / "ablation_seed.csv"
    pd.DataFrame([{"method": "full", "ospa_deg": 1.0}]).to_csv(full_input, index=False)
    pd.DataFrame([{"method": "full", "ospa_deg": 2.0}]).to_csv(
        ablation_input, index=False
    )
    main_output = tmp_path / "full.csv"
    ablation_output = tmp_path / "ablation_full.csv"
    pipeline.collect_metrics([full_input], main_output)
    pipeline.collect_metrics([ablation_input], ablation_output)
    assert main_output.exists()
    assert ablation_output.exists()
    assert pd.read_csv(main_output)["ospa_deg"].iloc[0] == 1.0
    assert pd.read_csv(ablation_output)["ospa_deg"].iloc[0] == 2.0


def test_run_if_missing_can_require_formal_checkpoint_metadata(tmp_path, monkeypatch):
    pipeline = load_script("run_formal_pipeline")
    checkpoint = tmp_path / "results" / "checkpoints" / "gcpr_seed_20260807.pt"
    _write_formal_checkpoint(checkpoint, formal=False)
    calls = []

    def fake_run(command, cwd, dry_run):
        calls.append(command)

    monkeypatch.setattr(pipeline, "run", fake_run)
    pipeline.run_if_missing(
        ["python", "scripts/train.py"],
        tmp_path,
        dry_run=False,
        outputs=[checkpoint],
        force=False,
        ready=pipeline._formal_checkpoint_ready,
    )
    assert calls == [["python", "scripts/train.py"]]

    calls.clear()
    _write_formal_checkpoint(checkpoint, formal=True)
    pipeline.run_if_missing(
        ["python", "scripts/train.py"],
        tmp_path,
        dry_run=False,
        outputs=[checkpoint],
        force=False,
        ready=pipeline._formal_checkpoint_ready,
    )
    assert calls == []


def _write_formal_metric_file(path: Path, method: str, seeds):
    rows = []
    arrays = ["benchmark2", "dicit", "eigenmike", "dummy"]
    for seed in seeds:
        for array in arrays:
            for steps in (0, 3):
                rows.append(
                    {
                        "method": method,
                        "training_seed": seed,
                        "recording_id": f"eval/task1/recording1/{array}",
                        "frame_id": f"eval/task1/recording1/{array}/{seed}/{steps}",
                        "array": array,
                        "refinement_steps": steps,
                        "ospa_deg": 1.0,
                        "predicted_count": 1,
                        "target_count": 1,
                        "angular_error_deg": 1.0,
                        "acc5": 1.0,
                        "acc10": 1.0,
                        "existence_brier": 0.01,
                        "existence_ece": 0.05,
                        "latency_ms": 1.0,
                    }
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _locata_extraction_summary(
    tasks: list[int] | None = None,
    arrays: list[str] | None = None,
) -> dict:
    return {
        "file_count": 10,
        "recording_count": 1,
        "tasks": tasks or [1, 3, 4, 5, 6],
        "arrays": arrays or ["benchmark2"],
        "channel_counts": [12],
        "wav_files": 1,
        "required_time_files": 1,
        "vad_files": 1,
        "position_files": 2,
        "missing_files": [],
    }


def _locata_manifest_text(dev_md5: str = "dev-md5", eval_md5: str = "eval-md5") -> str:
    dev_extraction = _locata_extraction_summary()
    eval_extraction = _locata_extraction_summary(arrays=["benchmark2", "dicit", "eigenmike", "dummy"])
    return json.dumps(
        {
            "dev": {"name": "dev.zip", "verified": True, "md5": dev_md5, "extraction": dev_extraction},
            "eval": {"name": "eval.zip", "verified": True, "md5": eval_md5, "extraction": eval_extraction},
        }
    )


def _write_complete_experiment_outputs(project: Path, pipeline) -> None:
    (project / "results" / "evaluation").mkdir(parents=True, exist_ok=True)
    (project / "results" / "evaluation" / "summary.json").write_text("{}", encoding="utf-8")
    _write_formal_metric_file(project / "results" / "formal" / "full.csv", "full", pipeline.SEEDS)
    _write_formal_metric_file(project / "results" / "formal" / "synthetic.csv", "full", pipeline.SEEDS)
    synthetic = pd.read_csv(project / "results" / "formal" / "synthetic.csv")
    scenarios = [
        "nominal",
        "low_snapshots",
        "sensor_position_5mm",
        "sensor_dropout_25pct",
        "coherent_sources",
    ]
    synthetic = pd.concat(
        [
            synthetic.assign(
                synthetic_scenario=scenario,
                recording_id=synthetic["recording_id"].astype(str) + f"/{scenario}",
                frame_id=synthetic["frame_id"].astype(str) + f"/{scenario}",
            )
            for scenario in scenarios
        ],
        ignore_index=True,
    )
    synthetic.to_csv(project / "results" / "formal" / "synthetic.csv", index=False)
    for ablation in pipeline.ABLATIONS:
        _write_formal_metric_file(
            project / "results" / "formal" / f"{ablation}.csv",
            ablation,
            pipeline.SEEDS,
        )
    pd.DataFrame(
        [
            {
                "reference": "full",
                "comparator": ablation,
                "difference_reference_minus_comparator_deg": -1.0,
                "ci95_low_deg": -2.0,
                "ci95_high_deg": 0.0,
                "bootstrap_p_value": 0.01,
                "holm_adjusted_p_value": 0.03,
                "holm_family_size": len(pipeline.ABLATIONS),
                "training_seeds": len(pipeline.SEEDS),
                "paired_frames": 10,
            }
            for ablation in pipeline.ABLATIONS
        ]
    ).to_csv(project / "results" / "formal" / "paired_ablation_summary.csv", index=False)
    manuscript = project / "manuscript"
    manuscript.mkdir(parents=True, exist_ok=True)
    (manuscript / "generated_results_tables.tex").write_text("% generated", encoding="utf-8")
    (manuscript / "generated_results_text.tex").write_text("% generated", encoding="utf-8")
    baseline_dir = project / "results" / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    frame_rows = []
    for method in pipeline.CLASSICAL_BASELINES:
        for mode in pipeline.SOURCE_COUNT_MODES:
            summary[f"{method}_{mode}"] = {
                "method": method,
                "source_count_mode": mode,
                "oracle_source_count": mode == "oracle",
                "ospa_deg": {"mean": 1.0, "ci95_low": 1.0, "ci95_high": 1.0},
                "mean_angular_error_deg": 1.0,
                "median_angular_error_deg": 1.0,
                "p95_angular_error_deg": 1.0,
                "acc5": {"mean": 1.0, "ci95_low": 1.0, "ci95_high": 1.0},
                "acc10": {"mean": 1.0, "ci95_low": 1.0, "ci95_high": 1.0},
                "latency_ms": {"mean": 1.0, "ci95_low": 1.0, "ci95_high": 1.0},
                "source_count": {
                    "exact_accuracy": 1.0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                },
            }
            for array in ("benchmark2", "dicit", "eigenmike", "dummy"):
                frame_rows.append(
                    {
                        "method": method,
                        "array": array,
                        "recording_id": f"eval/task1/recording1/{array}",
                        "frame_id": f"eval/task1/recording1/{array}/{method}/{mode}/0",
                        "source_count_mode": mode,
                        "oracle_source_count": mode == "oracle",
                        "predicted_count": 1,
                        "target_count": 1,
                        "ospa_deg": 1.0,
                        "angular_error_deg": 1.0,
                        "acc5": 1.0,
                        "acc10": 1.0,
                        "latency_ms": 1.0,
                    }
                )
    (baseline_dir / "baseline_summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )
    pd.DataFrame(frame_rows).to_csv(baseline_dir / "baseline_frame_metrics.csv", index=False)
    (project / "results" / "formal" / "efficiency_summary.json").write_text(
        json.dumps(
            {
                "checkpoint_bytes": 123,
                "parameter_count": 10,
                "trainable_parameter_count": 10,
                "estimated_forward_flops": 1000,
                "flop_estimate_scope": "model_forward_batch1_linear_layers_only",
                "profiles": [
                    {
                        "device": "cpu",
                        "scope": "model_forward_batch1_synthetic_csm",
                        "warmups": 1,
                        "runs": 2,
                        "mean_latency_ms": 1.0,
                        "median_latency_ms": 1.0,
                        "p95_latency_ms": 1.0,
                        "peak_memory_bytes": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (project / "results" / "formal" / "failure_analysis.json").write_text(
        json.dumps(
            {
                "schema_version": "2026-08-08",
                "scope": "formal_full_refinement3_failure_analysis",
                "frames": 1,
                "recordings": 1,
                "tail_threshold_angular_error_deg": 1.0,
                "source_count_error_rate": 0.0,
                "worst_recordings": [{"recording_id": "rec", "ospa_deg_mean": 1.0}],
                "arrays": [{"array": "benchmark2", "ospa_deg_mean": 1.0}],
                "tasks": [{"task": 1, "ospa_deg_mean": 1.0}],
                "source_count_confusion": [{"target_count": 1, "predicted_count": 1, "frames": 1}],
                "tail_frames": [{"frame_id": "rec/0", "angular_error_deg": 1.0}],
                "synthetic_stress": {
                    "scope": "formal_synthetic_stress_refinement3_failure_analysis",
                    "scenarios": [
                        {"synthetic_scenario": scenario, "ospa_deg_mean": 1.0}
                        for scenario in [
                            "nominal",
                            "low_snapshots",
                            "sensor_position_5mm",
                            "sensor_dropout_25pct",
                            "coherent_sources",
                        ]
                    ],
                    "worst_stress_frames": [{"frame_id": "rec/0", "ospa_deg": 1.0}],
                },
            }
        ),
        encoding="utf-8",
    )
    (project / "results" / "formal" / "environment_snapshot.json").write_text(
        json.dumps(
            {
                "schema_version": "2026-08-08",
                "generated_at": "2026-08-08T00:00:00",
                "project": str(project),
                "locata_root": str(project / "locata"),
                "python": {"executable": "python", "version": "3"},
                "platform": {"system": "Windows"},
                "torch": {"version": "test", "cuda_available": False},
                "thread_environment": {},
                "git": {"available": False, "reason": "test"},
                "pip_freeze": [],
            }
        ),
        encoding="utf-8",
    )


def test_formal_pipeline_experiment_complete_gate_requires_all_outputs(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_formal_metric_file(tmp_path / "results" / "formal" / "full.csv", "full", pipeline.SEEDS)
    (tmp_path / "results" / "evaluation").mkdir(parents=True)
    (tmp_path / "results" / "evaluation" / "summary.json").write_text("{}", encoding="utf-8")
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "missing" in str(error)
    else:
        raise AssertionError("experiment completion gate should reject incomplete output sets")


def test_formal_pipeline_experiment_complete_gate_accepts_locked_outputs(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)


def _write_formal_checkpoint(path: Path, formal: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "formal_candidate": formal,
            "evidence_state": "formal_candidate" if formal else "smoke",
        },
        path,
    )


def _write_complete_formal_delivery(project: Path, pipeline) -> None:
    _write_complete_experiment_outputs(project, pipeline)
    for seed in pipeline.SEEDS:
        _write_formal_checkpoint(
            project / "results" / "checkpoints" / f"gcpr_seed_{seed}.pt",
            formal=True,
        )
    for ablation in pipeline.ABLATIONS:
        for seed in pipeline.SEEDS:
            _write_formal_checkpoint(
                project
                / "results"
                / "ablations"
                / ablation
                / f"gcpr_seed_{seed}.pt",
                formal=True,
            )
    (project / "results" / "formal" / "experiments_complete.json").write_text(
        json.dumps(
            {
                "completed": True,
                "target_journal": "Digital Signal Processing",
                "ready_for_experiment_delivery": True,
                "seeds": sorted(pipeline.SEEDS),
                "ablations": list(pipeline.ABLATIONS),
            }
        ),
        encoding="utf-8",
    )


def test_formal_pipeline_checkpoint_gate_rejects_smoke_metadata(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    for seed in pipeline.SEEDS:
        _write_formal_checkpoint(
            tmp_path / "results" / "checkpoints" / f"gcpr_seed_{seed}.pt",
            formal=True,
        )
    for ablation in pipeline.ABLATIONS:
        for seed in pipeline.SEEDS:
            _write_formal_checkpoint(
                tmp_path / "results" / "ablations" / ablation / f"gcpr_seed_{seed}.pt",
                formal=True,
            )
    bad = tmp_path / "results" / "checkpoints" / f"gcpr_seed_{pipeline.SEEDS[0]}.pt"
    _write_formal_checkpoint(bad, formal=False)
    try:
        pipeline.require_checkpoint_outputs(tmp_path, require_ablations=True)
    except SystemExit as error:
        assert "formal checkpoints missing" in str(error)
    else:
        raise AssertionError("checkpoint gate should reject non-formal checkpoint metadata")

    _write_formal_checkpoint(bad, formal=True)
    bad_ablation = (
        tmp_path
        / "results"
        / "ablations"
        / pipeline.ABLATIONS[0]
        / f"gcpr_seed_{pipeline.SEEDS[0]}.pt"
    )
    _write_formal_checkpoint(bad_ablation, formal=False)
    try:
        pipeline.require_checkpoint_outputs(tmp_path, require_ablations=True)
    except SystemExit as error:
        assert "formal ablation checkpoints missing" in str(error)
    else:
        raise AssertionError("checkpoint gate should reject non-formal ablation metadata")

    _write_formal_checkpoint(bad_ablation, formal=True)
    pipeline.require_checkpoint_outputs(tmp_path, require_ablations=True)


def test_formal_gates_reject_missing_locata_eval_array(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    audit = load_script("audit_submission")
    status = load_script("experiment_status")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    full = tmp_path / "results" / "formal" / "full.csv"
    frame = pd.read_csv(full)
    frame = frame[frame["array"] != "eigenmike"]
    frame.to_csv(full, index=False)

    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "missing eval arrays" in str(error)
    else:
        raise AssertionError("formal pipeline gate should reject missing eval arrays")
    assert not audit.has_formal_full_results(tmp_path)
    assert not status.has_full_results(tmp_path)


def test_formal_pipeline_experiment_complete_gate_rejects_duplicate_frames(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    full = tmp_path / "results" / "formal" / "full.csv"
    frame = pd.read_csv(full)
    pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_csv(full, index=False)
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "duplicate frame/refinement" in str(error)
    else:
        raise AssertionError("formal gate should reject duplicate learned metric rows")


def test_formal_pipeline_experiment_complete_gate_rejects_nonfinite_metrics(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    full = tmp_path / "results" / "formal" / "full.csv"
    frame = pd.read_csv(full)
    frame.loc[0, "ospa_deg"] = float("inf")
    frame.to_csv(full, index=False)
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "non-finite values in ospa_deg" in str(error)
    else:
        raise AssertionError("formal gate should reject non-finite learned metrics")


def test_formal_gates_require_all_locked_synthetic_stress_scenarios(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    audit = load_script("audit_submission")
    status = load_script("experiment_status")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    synthetic = tmp_path / "results" / "formal" / "synthetic.csv"
    frame = pd.read_csv(synthetic)
    frame = frame[frame["synthetic_scenario"] != "coherent_sources"]
    frame.to_csv(synthetic, index=False)

    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "missing locked stress scenarios" in str(error)
        assert "coherent_sources" in str(error)
    else:
        raise AssertionError("formal gate should reject missing locked synthetic stress scenarios")
    assert not audit.has_synthetic_stress_results(tmp_path)
    assert not status.has_synthetic_stress_results(tmp_path)


def test_formal_pipeline_experiment_complete_gate_rejects_bad_baseline_frames(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    baseline = tmp_path / "results" / "baselines" / "baseline_frame_metrics.csv"
    frame = pd.read_csv(baseline)
    pd.concat([frame, frame.iloc[[0]]], ignore_index=True).to_csv(baseline, index=False)
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "duplicate frame rows" in str(error)
    else:
        raise AssertionError("formal gate should reject duplicate baseline metric rows")

    _write_complete_experiment_outputs(tmp_path, pipeline)
    frame = pd.read_csv(baseline)
    frame.loc[0, "latency_ms"] = float("inf")
    frame.to_csv(baseline, index=False)
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "non-finite values in latency_ms" in str(error)
    else:
        raise AssertionError("formal gate should reject non-finite baseline metrics")


def test_baseline_gates_require_each_method_mode_on_each_eval_array(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    audit = load_script("audit_submission")
    status = load_script("experiment_status")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    baseline = tmp_path / "results" / "baselines" / "baseline_frame_metrics.csv"
    frame = pd.read_csv(baseline)
    frame = frame[
        ~(
            (frame["method"] == "srp_phat")
            & (frame["source_count_mode"] == "oracle")
            & (frame["array"] == "eigenmike")
        )
    ]
    frame.to_csv(baseline, index=False)
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "method/mode/array coverage" in str(error)
        assert "eigenmike" in str(error)
    else:
        raise AssertionError("formal gate should reject incomplete baseline array coverage")
    assert not audit.has_classical_baseline_summary(tmp_path)
    assert not status.has_baselines(tmp_path)


def test_formal_pipeline_experiment_complete_gate_requires_efficiency_summary(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    (tmp_path / "results" / "formal" / "efficiency_summary.json").unlink()
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "efficiency summary is missing" in str(error)
    else:
        raise AssertionError("experiment completion gate should require efficiency evidence")


def test_formal_pipeline_experiment_complete_gate_requires_environment_snapshot(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    (tmp_path / "results" / "formal" / "environment_snapshot.json").unlink()
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "environment snapshot is missing" in str(error)
    else:
        raise AssertionError("experiment completion gate should require environment provenance")


def test_formal_pipeline_experiment_complete_gate_requires_failure_analysis(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    (tmp_path / "results" / "formal" / "failure_analysis.json").unlink()
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "failure analysis is missing" in str(error)
    else:
        raise AssertionError("experiment completion gate should require failure analysis")


def test_formal_pipeline_experiment_complete_gate_requires_synthetic_failure_analysis(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    failure = tmp_path / "results" / "formal" / "failure_analysis.json"
    values = json.loads(failure.read_text(encoding="utf-8"))
    values.pop("synthetic_stress")
    failure.write_text(json.dumps(values), encoding="utf-8")
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "failure analysis fields missing" in str(error)
    else:
        raise AssertionError("experiment completion gate should require synthetic stress failure analysis")


def test_failure_analysis_requires_all_locked_synthetic_stress_scenarios(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    audit = load_script("audit_submission")
    status = load_script("experiment_status")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    failure = tmp_path / "results" / "formal" / "failure_analysis.json"
    values = json.loads(failure.read_text(encoding="utf-8"))
    values["synthetic_stress"]["scenarios"] = [
        row
        for row in values["synthetic_stress"]["scenarios"]
        if row["synthetic_scenario"] != "coherent_sources"
    ]
    failure.write_text(json.dumps(values), encoding="utf-8")
    try:
        pipeline.require_experiment_outputs(tmp_path, require_baselines=True, require_ablations=True)
    except SystemExit as error:
        assert "failure analysis missing synthetic stress scenarios" in str(error)
        assert "coherent_sources" in str(error)
    else:
        raise AssertionError("experiment completion gate should reject incomplete stress failure coverage")
    assert not audit.has_failure_analysis(tmp_path)
    assert not status.has_failure_analysis(tmp_path)


def test_input_arguments_flattens_paths():
    pipeline = load_script("run_formal_pipeline")
    assert pipeline.input_arguments([Path("a.csv"), Path("b.csv")]) == [
        "--input",
        "a.csv",
        "--input",
        "b.csv",
    ]


def test_locked_protocol_excludes_nonexistent_locata_task2():
    with (ROOT / "configs" / "tsp_protocol.yaml").open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    assert 2 not in config["data"]["tasks"]
    assert all("task2" not in recording for recording in config["data"]["validation_recordings"])
    assert config["submission_gate"]["fallback_journal"] == "Digital Signal Processing"
    assert set(config["data"]["eval_arrays"]) == {"benchmark2", "dicit", "eigenmike", "dummy"}
    assert "source_count_exact_accuracy" in config["evaluation"]["secondary_metrics"]
    assert "mean_angular_error_deg" in config["evaluation"]["secondary_metrics"]
    assert "median_angular_error_deg" in config["evaluation"]["secondary_metrics"]


def test_run_if_missing_skips_existing_outputs(tmp_path, capsys):
    pipeline = load_script("run_formal_pipeline")
    output = tmp_path / "done.txt"
    output.write_text("done", encoding="utf-8")
    pipeline.run_if_missing(
        ["python", "-c", "raise SystemExit(99)"],
        tmp_path,
        dry_run=False,
        outputs=[output],
        force=False,
    )
    assert "skip existing" in capsys.readouterr().out


def test_run_if_missing_reruns_empty_outputs(tmp_path, capsys):
    pipeline = load_script("run_formal_pipeline")
    output = tmp_path / "empty.csv"
    output.write_text("", encoding="utf-8")
    pipeline.run_if_missing(
        ["python", "-c", "print('rerun')"],
        tmp_path,
        dry_run=True,
        outputs=[output],
        force=False,
    )
    text = capsys.readouterr().out
    assert "skip existing" not in text
    assert "empty.csv" not in text
    assert "python -c print('rerun')" in text


def test_locata_metric_output_ready_rejects_partial_recording_coverage(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    pipeline.LOCATA_EVAL_METRIC_ROWS = 1
    rows = []
    expected = {
        "benchmark2": 14,
        "dicit": 14,
        "eigenmike": 14,
        "dummy": 10,
    }
    for array, count in expected.items():
        for index in range(count):
            rows.append(
                {
                    "array": array,
                    "recording_id": f"eval/task1/recording{index}/{array}",
                    "frame_id": f"eval/task1/recording{index}/{array}/0.0",
                    "refinement_steps": 0,
                    "source_acc5": 1.0,
                    "source_acc10": 1.0,
                    "loc_f1_5": 1.0,
                    "loc_f1_10": 1.0,
                    "existence_brier": 0.0,
                    "existence_ece": 0.0,
                }
            )
    output = tmp_path / "locata_frame_metrics.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    assert not pipeline.locata_metric_output_ready(output)

    rows.append(
        {
            "array": "dummy",
            "recording_id": "eval/task1/recording10/dummy",
            "frame_id": "eval/task1/recording10/dummy/0.0",
            "refinement_steps": 0,
            "source_acc5": 1.0,
            "source_acc10": 1.0,
            "loc_f1_5": 1.0,
            "loc_f1_10": 1.0,
            "existence_brier": 0.0,
            "existence_ece": 0.0,
        }
    )
    pd.DataFrame(rows).to_csv(output, index=False)
    assert pipeline.locata_metric_output_ready(output)


def test_generated_result_outputs_must_be_fresh_and_placeholder_free(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    inputs = [
        tmp_path / "results" / "formal" / "full.csv",
        tmp_path / "results" / "formal" / "synthetic.csv",
        tmp_path / "results" / "formal" / "paired_ablation_summary.csv",
        tmp_path / "results" / "baselines" / "baseline_summary.json",
    ]
    for path in inputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("input", encoding="utf-8")
    output = tmp_path / "manuscript" / "generated_results_text.tex"
    output.parent.mkdir(parents=True)
    output.write_text("% generated", encoding="utf-8")
    assert pipeline.generated_result_output_ready(tmp_path, output)

    stale_time = inputs[0].stat().st_mtime - 10
    os.utime(output, (stale_time, stale_time))
    assert not pipeline.generated_result_output_ready(tmp_path, output)

    output.write_text("[Insert audited results]", encoding="utf-8")
    assert not pipeline.generated_result_output_ready(tmp_path, output)


def test_formal_pipeline_requires_locked_locata_md5(tmp_path, monkeypatch):
    pipeline = load_script("run_formal_pipeline")
    pipeline.LOCATA_SPECS = {
        "dev.zip": {"size": 3, "md5": "dev-md5"},
        "eval.zip": {"size": 4, "md5": "eval-md5"},
    }
    monkeypatch.setattr(
        pipeline,
        "md5",
        lambda path: "dev-md5" if path.name == "dev.zip" else "bad-md5",
    )
    (tmp_path / "dev").mkdir()
    (tmp_path / "eval").mkdir()
    (tmp_path / "dev.zip").write_bytes(b"dev")
    (tmp_path / "eval.zip").write_bytes(b"eval")
    (tmp_path / "dataset_manifest.json").write_text(
        _locata_manifest_text(),
        encoding="utf-8",
    )
    try:
        pipeline.require_locata(tmp_path)
    except SystemExit as error:
        assert "checksum mismatch" in str(error)
    else:
        raise AssertionError("bad checksum should fail formal LOCATA gate")


def test_locata_manifest_gate_requires_locked_tasks_and_eval_arrays(tmp_path, monkeypatch):
    pipeline = load_script("run_formal_pipeline")
    audit = load_script("audit_submission")
    status = load_script("experiment_status")
    for module in (pipeline, audit, status):
        module.LOCATA_SPECS = {
            "dev.zip": {"size": 3, "md5": "dev-md5"},
            "eval.zip": {"size": 4, "md5": "eval-md5"},
        }
        monkeypatch.setattr(
            module,
            "md5",
            lambda path: "dev-md5" if path.name == "dev.zip" else "eval-md5",
        )
    (tmp_path / "dev").mkdir()
    (tmp_path / "eval").mkdir()
    (tmp_path / "dev.zip").write_bytes(b"dev")
    (tmp_path / "eval.zip").write_bytes(b"eval")
    dev_with_extra_task = _locata_extraction_summary(tasks=[1, 2, 3, 4, 5, 6])
    bad_eval = _locata_extraction_summary(arrays=["benchmark2"])
    (tmp_path / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "dev": {"verified": True, "md5": "dev-md5", "extraction": dev_with_extra_task},
                "eval": {"verified": True, "md5": "eval-md5", "extraction": bad_eval},
            }
        ),
        encoding="utf-8",
    )
    try:
        pipeline.require_locata(tmp_path)
    except SystemExit as error:
        assert "missing required arrays" in str(error)
    else:
        raise AssertionError("LOCATA gate should reject missing eval arrays")
    assert not audit.has_locata_manifest(tmp_path)
    assert not status.has_locata_manifest(tmp_path)

    good_dev = _locata_extraction_summary()
    bad_eval = _locata_extraction_summary(arrays=["benchmark2", "dicit"])
    (tmp_path / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "dev": {"verified": True, "md5": "dev-md5", "extraction": good_dev},
                "eval": {"verified": True, "md5": "eval-md5", "extraction": bad_eval},
            }
        ),
        encoding="utf-8",
    )
    try:
        pipeline.require_locata(tmp_path)
    except SystemExit as error:
        assert "missing required arrays" in str(error)
    else:
        raise AssertionError("LOCATA gate should reject missing eval arrays")
    assert not audit.has_locata_manifest(tmp_path)
    assert not status.has_locata_manifest(tmp_path)


def test_status_locata_manifest_skips_md5_when_required_archive_missing(tmp_path, monkeypatch):
    audit = load_script("audit_submission")
    status = load_script("experiment_status")
    for module in (audit, status):
        module.LOCATA_SPECS = {
            "dev.zip": {"size": 3, "md5": "dev-md5"},
            "eval.zip": {"size": 4, "md5": "eval-md5"},
        }

        def fail_md5(path):
            raise AssertionError(f"md5 should not be called while archives are incomplete: {path}")

        monkeypatch.setattr(module, "md5", fail_md5)
    (tmp_path / "dev").mkdir()
    (tmp_path / "eval").mkdir()
    (tmp_path / "dev.zip").write_bytes(b"dev")
    (tmp_path / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "dev": {
                    "verified": True,
                    "md5": "dev-md5",
                    "extraction": _locata_extraction_summary(),
                },
                "eval": {
                    "verified": True,
                    "md5": "eval-md5",
                    "extraction": _locata_extraction_summary(),
                },
            }
        ),
        encoding="utf-8",
    )
    assert not audit.has_locata_manifest(tmp_path)
    assert not status.has_locata_manifest(tmp_path)


def test_formal_pipeline_refreshes_effective_config_before_locata_gate(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    config = tmp_path / "tsp_protocol.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "protocol_version": "test",
                "model": {"name": "GCPR-DOA"},
                "simulation": {
                    "synthetic_stress_scenarios": [
                        {"name": "nominal", "overrides": {}}
                    ]
                },
                "training": {"seeds": [20260807]},
                "loss_weights": {},
                "data": {
                    "locata_root": None,
                    "arrays": ["benchmark2"],
                    "eval_arrays": ["benchmark2", "dicit", "eigenmike", "dummy"],
                    "tasks": [1, 3, 4, 5, 6],
                    "validation_recordings": ["dev/task1/recording3/benchmark2"],
                },
                "evaluation": {},
                "submission_gate": {"fallback_journal": "Digital Signal Processing"},
            }
        ),
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_pipeline.py",
            "--project",
            str(tmp_path),
            "--config",
            str(config),
            "--locata-root",
            str(tmp_path / "missing_locata"),
            "--device",
            "cpu",
            "--experiments-only",
        ]
        try:
            pipeline.main()
        except SystemExit as error:
            assert "LOCATA manifest is missing" in str(error)
        else:
            raise AssertionError("missing LOCATA should still stop formal pipeline")
    finally:
        sys.argv = original
    effective = yaml.safe_load(
        (tmp_path / "results" / "formal" / "tsp_protocol.effective.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert effective["data"]["tasks"] == [1, 3, 4, 5, 6]
    assert effective["data"]["eval_arrays"] == ["benchmark2", "dicit", "eigenmike", "dummy"]
    assert effective["submission_gate"]["fallback_journal"] == "Digital Signal Processing"


def test_train_resume_rejects_smoke_checkpoint_for_formal_run(tmp_path):
    train = load_script("train")
    checkpoint = tmp_path / "gcpr_seed_20260807.pt"
    torch.save({"evidence_state": "smoke", "formal_candidate": False}, checkpoint)
    assert train.checkpoint_matches_run(checkpoint, smoke=True, locata_root=None)
    assert not train.checkpoint_matches_run(
        checkpoint,
        smoke=False,
        locata_root=tmp_path / "locata",
    )


def test_populate_manuscript_results_generates_tables(tmp_path):
    populate = load_script("populate_manuscript_results")
    formal = tmp_path / "results" / "formal"
    baselines = tmp_path / "results" / "baselines"
    formal.mkdir(parents=True)
    baselines.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "method": "full",
                "training_seed": 1,
                "recording_id": "eval/task1/recording1/benchmark2",
                "frame_id": "eval/task1/recording1/benchmark2/1/3",
                "array": "benchmark2",
                "task": 1,
                "refinement_steps": 3,
                "ospa_deg": 10.0,
                "predicted_count": 2,
                "target_count": 2,
                "angular_error_deg": 5.0,
                "latency_ms": 1.0,
            },
            {
                "method": "full",
                "training_seed": 2,
                "recording_id": "eval/task3/recording1/dicit",
                "frame_id": "eval/task3/recording1/dicit/2/3",
                "array": "dicit",
                "task": 3,
                "refinement_steps": 3,
                "ospa_deg": 12.0,
                "predicted_count": 1,
                "target_count": 2,
                "angular_error_deg": 7.0,
                "latency_ms": 2.0,
            },
        ]
    ).to_csv(formal / "full.csv", index=False)
    synthetic = pd.read_csv(formal / "full.csv")
    synthetic["synthetic_scenario"] = ["nominal", "coherent_sources"]
    synthetic.to_csv(formal / "synthetic.csv", index=False)
    pd.DataFrame(
        [
            {
                "reference": "full",
                "comparator": "no_geometry",
                "difference_reference_minus_comparator_deg": -2.0,
                "ci95_low_deg": -3.0,
                "ci95_high_deg": -1.0,
                "bootstrap_p_value": 0.01,
                "holm_adjusted_p_value": 0.01,
                "holm_family_size": 1,
                "training_seeds": 2,
                "paired_frames": 20,
            }
        ]
    ).to_csv(formal / "paired_ablation_summary.csv", index=False)
    (baselines / "baseline_summary.json").write_text(
        (
            '{"music": {'
            '"ospa_deg": {"mean": 20.0, "ci95_low": 19.0, "ci95_high": 21.0}, '
            '"mean_angular_error_deg": 25.0, '
            '"median_angular_error_deg": 24.0, '
            '"p95_angular_error_deg": 30.0, '
            '"latency_ms": {"mean": 2.0, "ci95_low": 1.0, "ci95_high": 3.0}'
            "}}"
        ),
        encoding="utf-8",
    )
    output = tmp_path / "manuscript" / "generated_results_tables.tex"
    populate.main_from_test = None
    full = populate.summarize_full(pd.read_csv(formal / "full.csv"))
    assert full["source_count_exact_accuracy"].iloc[0] == 0.5
    assert full["source_count_f1"].iloc[0] < 1.0
    table = populate.latex_table(
        full,
        "Caption",
        "tab:test",
        [
            "method",
            "condition",
            "ospa_deg",
            "mean_angular_error_deg",
            "median_angular_error_deg",
            "p95_angular_error_deg",
            "latency_ms",
            "source_count_exact_accuracy",
            "source_count_f1",
            "seeds",
            "frames",
        ],
    )
    assert "\\begin{table}" in table
    assert "GCPR-DOA" in table
    command = [
        "--project",
        str(tmp_path),
        "--output",
        str(output),
    ]
    import sys

    original = sys.argv
    try:
        sys.argv = ["populate_manuscript_results.py", *command]
        populate.main()
    finally:
        sys.argv = original
    text = output.read_text(encoding="utf-8")
    assert "tab:formal-main" in text
    assert "tab:locata-array-task" in text
    assert "benchmark2" in text
    assert "dicit" in text
    assert "tab:synthetic-stress" in text
    assert "tab:classical-baselines" in text
    assert "tab:ablations" in text
    assert "ospa\\_deg" in text
    assert "\\resizebox{\\columnwidth}{!}" in text
    generated_text = (tmp_path / "manuscript" / "generated_results_text.tex").read_text(
        encoding="utf-8"
    )
    assert "locked five-seed evaluation" in generated_text
    assert "strongest classical baseline" in generated_text
    assert "coherent\\_sources" in generated_text


def test_render_manuscript_rejects_missing_generated_tables(tmp_path):
    render = load_script("render_manuscript")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    source = manuscript / "tsp_manuscript.tex"
    source.write_text("Final text without placeholders.", encoding="utf-8")
    try:
        render.assert_final_source(source, manuscript / "generated_results_tables.tex")
    except SystemExit as error:
        assert "generated result tables are missing" in str(error)
    else:
        raise AssertionError("missing generated tables should fail")


def test_render_manuscript_rejects_missing_generated_text(tmp_path):
    render = load_script("render_manuscript")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    source = manuscript / "tsp_manuscript.tex"
    source.write_text("Final text without placeholders.", encoding="utf-8")
    tables = manuscript / "generated_results_tables.tex"
    tables.write_text("% table", encoding="utf-8")
    try:
        render.assert_final_source(source, tables, manuscript / "generated_results_text.tex")
    except SystemExit as error:
        assert "generated result text is missing" in str(error)
    else:
        raise AssertionError("missing generated result text should fail")


def test_render_manuscript_rejects_placeholders(tmp_path):
    render = load_script("render_manuscript")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    source = manuscript / "tsp_manuscript.tex"
    tables = manuscript / "generated_results_tables.tex"
    source.write_text("[Insert audited results.]", encoding="utf-8")
    tables.write_text("% table", encoding="utf-8")
    try:
        render.assert_final_source(source, tables)
    except SystemExit as error:
        assert "placeholders" in str(error)
    else:
        raise AssertionError("placeholder source should fail")


def test_render_manuscript_uses_relative_command_paths(tmp_path):
    render = load_script("render_manuscript")
    project = tmp_path / "项目"
    source = project / "manuscript" / "tsp_manuscript.tex"
    outside = tmp_path / "outside.tex"
    assert render.command_path(source, project) == "manuscript/tsp_manuscript.tex"
    assert render.command_path(outside, project) == outside.as_posix()


def test_manuscript_source_declares_synthetic_stress_tests():
    text = (ROOT / "manuscript" / "tsp_manuscript.tex").read_text(encoding="utf-8")
    assert "Synthetic stress tests" in text
    assert "reduced snapshots" in text
    assert "sensor-position perturbation" in text
    assert "sensor dropout" in text
    assert "coherent sources" in text
    assert "tab:synthetic-stress" in text


def test_manuscript_source_has_no_render_forbidden_markers():
    render = load_script("render_manuscript")
    text = (ROOT / "manuscript" / "tsp_manuscript.tex").read_text(encoding="utf-8")
    assert not [marker for marker in render.FORBIDDEN_MARKERS if marker in text]


def test_formal_status_reports_experiment_and_submission_layers(tmp_path, capsys):
    formal_status = load_script("formal_status")
    results = tmp_path / "results"
    results.mkdir()
    (results / "submission_readiness.json").write_text(
        '{"ready_for_tsp_submission": false, "checks": {"tsp_13_page_render": false}}',
        encoding="utf-8",
    )
    (results / "experiment_status.json").write_text(
        json.dumps(
            {
                "ready_for_experiment_delivery": False,
                "missing_checks": ["five_formal_checkpoint_files"],
                "locata_total_progress": {"percent": 42.0},
                "storage": {"locata": {"free": "10.0 GB"}},
            }
        ),
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "formal_status.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
        ]
        formal_status.main()
    finally:
        sys.argv = original
    values = json.loads(capsys.readouterr().out)
    assert values["ready_for_tsp_submission"] is False
    assert values["ready_for_experiment_delivery"] is False
    assert values["experiment_missing_checks"] == ["five_formal_checkpoint_files"]
    assert values["locata_total_progress"]["percent"] == 0.0
    assert values["storage"]["locata"]["free_bytes"] > 0


def test_formal_status_audits_effective_protocol(tmp_path):
    formal_status = load_script("formal_status")
    effective = tmp_path / "results" / "formal" / "tsp_protocol.effective.yaml"
    effective.parent.mkdir(parents=True)
    effective.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "tasks": [1, 2, 3],
                    "eval_arrays": ["benchmark2"],
                },
                "submission_gate": {"fallback_journal": "Signal Processing"},
            }
        ),
        encoding="utf-8",
    )
    stale = formal_status.effective_protocol_status(tmp_path)
    assert stale["ready"] is False
    assert any("task 2" in issue for issue in stale["issues"])

    effective.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "tasks": [1, 3, 4, 5, 6],
                    "eval_arrays": ["benchmark2", "dicit", "eigenmike", "dummy"],
                },
                "submission_gate": {"fallback_journal": "Digital Signal Processing"},
            }
        ),
        encoding="utf-8",
    )
    ready = formal_status.effective_protocol_status(tmp_path)
    assert ready["ready"] is True
    assert ready["issues"] == []


def test_experiment_status_reports_storage(tmp_path):
    experiment_status = load_script("experiment_status")
    status = experiment_status.storage_status(tmp_path)
    assert status["root"] == tmp_path.anchor
    assert status["checked_path"] == str(tmp_path)
    assert status["free_bytes"] > 0
    assert status["free"].endswith(("B", "KB", "MB", "GB"))


def test_experiment_status_estimates_download_rate_from_watchdog_log(tmp_path):
    experiment_status = load_script("experiment_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 dev progress size=1000",
                "2026-08-07T12:00:00 eval progress size=2000",
                "2026-08-07T12:05:00 dev progress size=31000",
                "2026-08-07T12:05:00 eval progress size=62000",
            ]
        ),
        encoding="utf-8",
    )
    status = experiment_status.download_rate_status(
        log,
        remaining_bytes=90_000,
        now=datetime.fromisoformat("2026-08-07T12:06:00"),
    )
    assert status["bytes_per_second"] == 300
    assert status["eta_seconds"] == 300


def test_experiment_status_rejects_stale_download_rate(tmp_path):
    experiment_status = load_script("experiment_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 dev progress size=1000",
                "2026-08-07T12:00:00 eval progress size=2000",
                "2026-08-07T12:05:00 dev progress size=31000",
                "2026-08-07T12:05:00 eval progress size=62000",
            ]
        ),
        encoding="utf-8",
    )
    status = experiment_status.download_rate_status(
        log,
        remaining_bytes=90_000,
        now=datetime.fromisoformat("2026-08-07T12:25:01"),
    )
    assert status["available"] is False
    assert "stale" in status["reason"]


def test_experiment_status_reports_download_health_from_watchdog_log(tmp_path):
    experiment_status = load_script("experiment_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 eval progress size=1000",
                "2026-08-07T12:05:00 eval waiting size=1000",
            ]
        ),
        encoding="utf-8",
    )
    status = experiment_status.download_health_status(
        log,
        now=datetime.fromisoformat("2026-08-07T12:20:00"),
        stall_seconds=1800,
    )
    assert status["eval"]["last_event"] == "waiting"
    assert status["eval"]["seconds_since_progress"] == 1200
    assert status["eval"]["seconds_until_stall"] == 600
    assert status["eval"]["stalled"] is False


def test_formal_status_marks_download_health_stalled_after_threshold(tmp_path):
    formal_status = load_script("formal_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 eval progress size=1000",
                "2026-08-07T12:05:00 eval waiting size=1000",
            ]
        ),
        encoding="utf-8",
    )
    status = formal_status.download_health_status(
        log,
        now=datetime.fromisoformat("2026-08-07T12:40:00"),
        stall_seconds=1800,
    )
    assert status["eval"]["seconds_since_progress"] == 2400
    assert status["eval"]["seconds_until_stall"] == 0
    assert status["eval"]["stalled"] is True


def test_formal_status_reports_supporting_document_placeholders(tmp_path):
    formal_status = load_script("formal_status")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    (manuscript / "COVER_LETTER_TSP_TEMPLATE.md").write_text(
        "Dear Editor, [final title]",
        encoding="utf-8",
    )
    (manuscript / "REJECTION_DISCLOSURE_TEMPLATE.md").write_text(
        "Date: 2026-08-01",
        encoding="utf-8",
    )
    status = formal_status.supporting_document_status(tmp_path)
    assert status["ready"] is False
    assert status["documents"]["cover_letter"]["ready"] is False
    assert "[final title]" in status["documents"]["cover_letter"]["placeholders"]
    assert status["documents"]["rejection_disclosure"]["ready"] is True


def test_formal_status_reports_completion_marker_state(tmp_path):
    formal_status = load_script("formal_status")
    marker = tmp_path / "results" / "formal" / "pipeline_complete.json"
    missing = formal_status.marker_status(marker)
    assert missing["exists"] is False
    assert missing["completed"] is False
    marker.parent.mkdir(parents=True)
    marker.write_text(
        '{"completed": true, "completed_by": "finalize_submission.py"}',
        encoding="utf-8",
    )
    status = formal_status.marker_status(marker)
    assert status["exists"] is True
    assert status["completed"] is True
    assert status["completed_by"] == "finalize_submission.py"


def test_formal_status_reports_decision_inbox_placeholder(tmp_path):
    formal_status = load_script("formal_status")
    inbox = tmp_path / "决策.txt"
    inbox.write_text(
        "DECISION_TEXT_PLACEHOLDER\nPaste the complete Applied Sciences decision email here.",
        encoding="utf-8",
    )
    status = formal_status.decision_inbox_status(inbox)
    assert status["exists"] is True
    assert status["placeholder"] is True
    assert status["ready_to_import"] is False


def test_formal_status_reports_decision_inbox_ready(tmp_path):
    formal_status = load_script("formal_status")
    inbox = tmp_path / "决策.txt"
    inbox.write_text(
        (
            "Applied Sciences decision: the manuscript is rejected before external review. "
            "This editorial decision explains that the paper requires substantially stronger "
            "experimental evidence and clearer novelty before resubmission. "
        )
        * 2,
        encoding="utf-8",
    )
    status = formal_status.decision_inbox_status(inbox)
    assert status["placeholder"] is False
    assert status["too_short"] is False
    assert status["missing_terms"] == []
    assert status["ready_to_import"] is True


def test_formal_status_reports_locata_stage(tmp_path):
    formal_status = load_script("formal_status")
    formal_status.LOCATA_SIZES = {"dev.zip": 3, "eval.zip": 4}
    formal_status.LOCATA_MD5 = {"dev": "dev-md5", "eval": "eval-md5"}
    locata = tmp_path / "locata"
    locata.mkdir()
    (locata / "dev.zip.part").write_bytes(b"dev")
    (locata / "eval.zip").write_bytes(b"eval")
    status = formal_status.locata_stage_status(locata)
    assert status["overall"] == "downloading"
    assert status["parts"]["dev"]["stage"] == "downloading"
    assert status["parts"]["eval"]["stage"] == "downloaded_waiting_extract"
    (locata / "dev.zip.part").unlink()
    (locata / "dev").mkdir()
    (locata / "eval").mkdir()
    status = formal_status.locata_stage_status(locata)
    assert status["overall"] == "extracted_waiting_verified_archives"
    (locata / "dev.zip").write_bytes(b"dev")
    (locata / "dataset_manifest.json").write_text(
        _locata_manifest_text(),
        encoding="utf-8",
    )
    status = formal_status.locata_stage_status(locata)
    assert status["overall"] == "ready"


def test_formal_status_prioritizes_active_segmented_replacement(tmp_path):
    formal_status = load_script("formal_status")
    formal_status.LOCATA_SIZES = {"dev.zip": 3, "eval.zip": 4}
    locata = tmp_path / "locata"
    stale_extract = locata / "dev"
    stale_extract.mkdir(parents=True)
    segments = locata / "dev.zip.segments"
    segments.mkdir()
    (segments / "segment_000.part").write_bytes(b"d")
    status = formal_status.locata_stage_status(locata)
    assert status["overall"] == "downloading"
    assert status["parts"]["dev"]["stage"] == "downloading_replacement_archive"
    assert status["parts"]["dev"]["segments_active"] is True


def test_formal_status_reports_active_extraction(tmp_path):
    formal_status = load_script("formal_status")
    formal_status.LOCATA_SIZES = {"dev.zip": 3, "eval.zip": 4}
    formal_status.LOCATA_MD5 = {"dev": "dev-md5", "eval": "eval-md5"}
    locata = tmp_path / "locata"
    locata.mkdir()
    (locata / "dev.zip").write_bytes(b"dev")
    (locata / "dev").mkdir()
    (locata / "dev.extracting").mkdir()
    status = formal_status.locata_stage_status(locata)
    assert status["parts"]["dev"]["stage"] == "extracting"
    assert status["parts"]["dev"]["extracting_dir_exists"] is True


def test_status_progress_counts_parallel_segments(tmp_path):
    formal_status = load_script("formal_status")
    experiment_status = load_script("experiment_status")
    segments = tmp_path / "dev.zip.segments"
    segments.mkdir()
    (segments / "segment_000.part").write_bytes(b"abc")
    (segments / "segment_001.part").write_bytes(b"de")
    assert formal_status.locata_part_progress(tmp_path, "dev", 10)["bytes"] == 5
    assert experiment_status.locata_part_progress(tmp_path, "dev", 10)["bytes"] == 5


def test_formal_status_reports_storage_projection():
    formal_status = load_script("formal_status")
    storage = {
        "locata": {"free_bytes": 40_000_000_000},
        "project": {"free_bytes": 40_000_000_000},
    }
    progress = {
        "dev": {"bytes": 5_500_000_000, "target_bytes": 6_207_354_195},
        "eval": {"bytes": 4_000_000_000, "target_bytes": 13_045_105_034},
    }
    projection = formal_status.storage_projection(
        storage,
        remaining_bytes=9_752_459_229,
        locata_progress=progress,
    )
    assert projection["projected_free_after_download_bytes"] == 30_247_540_771
    assert projection["pipeline_gate_expected_to_pass_after_download"] is True
    assert projection["all_parts_extract_threshold_currently_met"] is False
    assert projection["parts"]["dev"]["extract_gate_expected_to_pass"] is True
    assert projection["parts"]["eval"]["extract_gate_expected_to_pass"] is False


def test_formal_status_reports_remaining_actions(tmp_path, capsys):
    formal_status = load_script("formal_status")
    results = tmp_path / "results"
    manuscript = tmp_path / "manuscript"
    results.mkdir()
    manuscript.mkdir()
    (results / "submission_readiness.json").write_text(
        json.dumps(
            {
                "ready_for_tsp_submission": False,
                "checks": {
                    "locata_dataset_manifest": False,
                    "applied_sciences_decision_verbatim": False,
                    "tsp_13_page_render": False,
                },
            }
        ),
        encoding="utf-8",
    )
    (results / "experiment_status.json").write_text(
        json.dumps({"ready_for_experiment_delivery": False}),
        encoding="utf-8",
    )
    (manuscript / "COVER_LETTER_TSP_TEMPLATE.md").write_text(
        "Dear Editor, [final title]",
        encoding="utf-8",
    )
    (manuscript / "REJECTION_DISCLOSURE_TEMPLATE.md").write_text(
        "Decision id: [insert identifier]",
        encoding="utf-8",
    )
    inbox = tmp_path / "decision.txt"
    inbox.write_text(
        "DECISION_TEXT_PLACEHOLDER\nPaste the complete Applied Sciences decision email here.",
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "formal_status.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--decision-inbox",
            str(inbox),
        ]
        formal_status.main()
    finally:
        sys.argv = original
    values = json.loads(capsys.readouterr().out)
    action_ids = {action["id"] for action in values["remaining_actions"]}
    assert {
        "locata_dataset",
        "formal_experiments",
        "applied_sciences_decision",
        "supporting_documents",
        "manuscript_render",
        "final_submission_gate",
    }.issubset(action_ids)
    decision_action = [
        action
        for action in values["remaining_actions"]
        if action["id"] == "applied_sciences_decision"
    ][0]
    assert decision_action["owner"] == "user"
    assert "placeholder" in decision_action["action"]


def test_write_status_report_renders_progress_and_actions():
    reporter = load_script("write_status_report")
    status = {
        "ready_for_experiment_delivery": False,
        "ready_for_tsp_submission": False,
        "experiments_complete": {"completed": False},
        "pipeline_complete": {"completed": False},
        "locata_total_progress": {
            "percent": 41.0,
            "downloaded": "7.9 GB",
            "remaining": "10.5 GB",
        },
        "locata_progress": {
            "dev": {"percent": 76.0, "bytes": 900, "target_bytes": 1024},
            "eval": {"percent": 24.0, "bytes": 1024, "target_bytes": 2048},
        },
        "locata_stage": {
            "overall": "downloading",
            "parts": {
                "dev": {"stage": "downloading"},
                "eval": {"stage": "downloaded_waiting_extract"},
            },
        },
        "download_rate": {"eta_hours": 5.0, "eta_seconds": 18_000},
        "download_health": {
            "dev": {"stalled": False},
            "eval": {"stalled": False},
        },
        "checks": {
            "locata_dataset_manifest": False,
            "applied_sciences_decision_verbatim": False,
        },
        "decision_inbox": {"placeholder": True},
        "remaining_actions": [
            {
                "id": "applied_sciences_decision",
                "owner": "user",
                "action": "Replace placeholder text.",
            }
        ],
        "background_processes": {
            "checked": True,
            "all_required_running": True,
            "total_matching_python_processes": 5,
            "tasks": {
                "locata_watchdog": {"running": True, "count": 1},
            },
        },
        "storage_projection": {
            "current_free": "40.0 GB",
            "projected_free_after_download": "30.0 GB",
            "pipeline_gate_expected_to_pass_after_download": True,
            "all_parts_extract_threshold_currently_met": False,
            "parts": {
                "dev": {
                    "extract_gate_expected_to_pass": True,
                    "projected_free_after_part_download": "39.0 GB",
                    "required_extract_free": "18.0 GB",
                }
            },
        },
        "history_trend": {
            "available": True,
            "window_seconds": 60,
            "downloaded_delta": "1.0 MB",
            "mb_per_second": 0.017,
            "percent_delta": 0.25,
        },
        "watchdog_trend": {
            "available": True,
            "window_seconds": 300,
            "downloaded_delta": "90.0 MB",
            "mb_per_second": 0.3,
            "dev_delta": "30.0 MB",
            "eval_delta": "60.0 MB",
        },
        "training_progress": {
            "available": True,
            "seed": 20260807,
            "stage": "simulation",
            "epoch": 2,
            "epochs": 30,
            "step": 50,
            "steps": 500,
            "timestamp": "2026-08-08T12:30:00",
        },
        "storage_warnings": ["Low free space."],
    }
    report = reporter.render_report(
        status,
        generated_at=datetime.fromisoformat("2026-08-07T13:30:00"),
    )
    assert "Total progress: 41.0%" in report
    assert "Estimated completion: 2026-08-07T18:30:00" in report
    assert "Stage: downloading" in report
    assert "eval stage: downloaded_waiting_extract" in report
    assert "dev remaining: 124.0 B" in report
    assert "eval remaining: 1.0 KB" in report
    assert "waiting for verified LOCATA extraction" in report
    assert "Ready for DSP writing: no" in report
    assert "DSP writing gate is waiting for audited formal experiments." in report
    assert "waiting for completed audited experiments" in report
    assert "All required running: yes" in report
    assert "locata_watchdog: yes (count=1)" in report
    assert "Downloaded in window: 1.0 MB" in report
    assert "Rate: 0.017 MB/s" in report
    assert "Watchdog trend" in report
    assert "dev delta: 30.0 MB" in report
    assert "Training Progress" in report
    assert "Seed: 20260807" in report
    assert "Epoch: 2/30" in report
    assert "Step: 50/500" in report
    assert "Projected free after remaining downloads: 30.0 GB" in report
    assert "dev extract gate expected to pass: yes" in report
    assert "[user] applied_sciences_decision: Replace placeholder text." in report
    assert "Low free space." in report


def test_write_status_report_gate_summary_waits_for_freeze_after_experiments():
    reporter = load_script("write_status_report")
    report = reporter.render_report(
        {
            "ready_for_experiment_delivery": True,
            "ready_for_writing": False,
            "ready_for_tsp_submission": False,
            "checks": {
                "applied_sciences_decision_verbatim": False,
                "tsp_13_page_render": False,
            },
            "decision_inbox": {"placeholder": True},
        },
        generated_at=datetime.fromisoformat("2026-08-07T13:30:00"),
    )
    assert "Experiment delivery gate is satisfied." in report
    assert "DSP writing gate is waiting for the frozen formal result manifest." in report
    assert "Final submission gate is waiting for the frozen formal result manifest." in report


def test_write_status_report_gate_summary_waits_for_decision_after_freeze():
    reporter = load_script("write_status_report")
    report = reporter.render_report(
        {
            "ready_for_experiment_delivery": True,
            "ready_for_writing": True,
            "ready_for_tsp_submission": False,
            "checks": {
                "applied_sciences_decision_verbatim": False,
                "tsp_13_page_render": False,
            },
            "decision_inbox": {"placeholder": True},
        },
        generated_at=datetime.fromisoformat("2026-08-07T13:30:00"),
    )
    assert "DSP writing gate is satisfied; frozen formal result manifest is available." in report
    assert "waiting for the real Applied Sciences decision text" in report


def test_write_status_report_prefers_dsp_submission_alias():
    reporter = load_script("write_status_report")
    report = reporter.render_report(
        {
            "ready_for_tsp_submission": False,
            "ready_for_dsp_submission": True,
            "checks": {"dsp_manuscript_render": True},
        },
        generated_at=datetime.fromisoformat("2026-08-07T13:30:00"),
    )
    assert "Ready for final submission: yes" in report
    assert "Final submission gate is satisfied." in report


def test_write_status_report_names_missing_synthetic_stress_summary():
    reporter = load_script("write_status_report")
    report = reporter.render_report(
        {
            "ready_for_experiment_delivery": False,
            "checks": {
                "locata_dataset_manifest": True,
                "five_formal_checkpoint_files": True,
                "synthetic_stress_summary": False,
            },
        },
        generated_at=datetime.fromisoformat("2026-08-07T13:30:00"),
    )
    assert "formal synthetic stress-test summary" in report


def test_formal_status_action_names_missing_synthetic_stress_summary(tmp_path, capsys):
    formal_status = load_script("formal_status")
    results = tmp_path / "results"
    results.mkdir()
    (results / "submission_readiness.json").write_text(
        json.dumps({"ready_for_tsp_submission": False, "checks": {}}),
        encoding="utf-8",
    )
    (results / "experiment_status.json").write_text(
        json.dumps(
            {
                "ready_for_experiment_delivery": False,
                "missing_checks": ["synthetic_stress_summary"],
                "checks": {"synthetic_stress_summary": False},
            }
        ),
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "formal_status.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
        ]
        formal_status.main()
    finally:
        sys.argv = original
    values = json.loads(capsys.readouterr().out)
    formal_action = [
        action
        for action in values["remaining_actions"]
        if action["id"] == "formal_experiments"
    ][0]
    assert "synthetic stress-test metrics" in formal_action["action"]


def test_formal_status_action_prioritizes_locata_before_synthetic_summary(tmp_path, capsys):
    formal_status = load_script("formal_status")
    results = tmp_path / "results"
    results.mkdir()
    (results / "submission_readiness.json").write_text(
        json.dumps({"ready_for_tsp_submission": False, "checks": {}}),
        encoding="utf-8",
    )
    (results / "experiment_status.json").write_text(
        json.dumps(
            {
                "ready_for_experiment_delivery": False,
                "missing_checks": ["locata_dataset_manifest", "synthetic_stress_summary"],
                "checks": {
                    "locata_dataset_manifest": False,
                    "synthetic_stress_summary": False,
                },
            }
        ),
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "formal_status.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
        ]
        formal_status.main()
    finally:
        sys.argv = original
    values = json.loads(capsys.readouterr().out)
    formal_action = [
        action
        for action in values["remaining_actions"]
        if action["id"] == "formal_experiments"
    ][0]
    assert "verified LOCATA" in formal_action["action"]
    assert "synthetic stress-test metrics" not in formal_action["action"]


def test_write_status_report_accepts_utf8_bom_status_file(tmp_path, capsys):
    reporter = load_script("write_status_report")
    status = tmp_path / "status.json"
    output = tmp_path / "status.md"
    status.write_text(
        "\ufeff" + json.dumps({"locata_total_progress": {"percent": 12.5}}),
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "write_status_report.py",
            "--status",
            str(status),
            "--output",
            str(output),
        ]
        reporter.main()
    finally:
        sys.argv = original
    assert "wrote" in capsys.readouterr().out
    assert "Total progress: 12.5%" in output.read_text(encoding="utf-8")


def test_refresh_status_writes_json_and_markdown(tmp_path, capsys):
    refresher = load_script("refresh_status")
    results = tmp_path / "results"
    manuscript = tmp_path / "manuscript"
    locata = tmp_path / "locata"
    results.mkdir()
    manuscript.mkdir()
    locata.mkdir()
    (results / "submission_readiness.json").write_text(
        json.dumps(
            {
                "ready_for_tsp_submission": False,
                "checks": {"locata_dataset_manifest": False},
            }
        ),
        encoding="utf-8",
    )
    (results / "experiment_status.json").write_text(
        json.dumps({"ready_for_experiment_delivery": False}),
        encoding="utf-8",
    )
    inbox = tmp_path / "决策.txt"
    inbox.write_text("DECISION_TEXT_PLACEHOLDER", encoding="utf-8")
    json_output = tmp_path / "status.json"
    markdown_output = tmp_path / "status.md"
    history_output = tmp_path / "status.jsonl"
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "refresh_status.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(locata),
            "--decision-inbox",
            str(inbox),
            "--json-output",
            str(json_output),
            "--markdown-output",
            str(markdown_output),
            "--history-output",
            str(history_output),
        ]
        refresher.main()
    finally:
        sys.argv = original
    assert "wrote" in capsys.readouterr().out
    values = json.loads(json_output.read_text(encoding="utf-8"))
    assert values["ready_for_tsp_submission"] is False
    assert values["ready_for_dsp_submission"] is False
    assert "\\u" in json_output.read_text(encoding="utf-8")
    report = markdown_output.read_text(encoding="utf-8")
    assert "Current submission progress" in report
    assert "locata_dataset" in report
    history = [
        json.loads(line)
        for line in history_output.read_text(encoding="utf-8").splitlines()
    ]
    assert len(history) == 1
    assert history[0]["ready_for_tsp_submission"] is False
    assert history[0]["ready_for_dsp_submission"] is False
    assert "timestamp" in history[0]
    assert "locata_bytes" in history[0]
    assert "locata_remaining_bytes" in history[0]
    assert "dev_bytes" in history[0]
    assert "eval_bytes" in history[0]
    assert "locata_free_bytes" in history[0]


def test_refresh_status_collects_fresh_experiment_status(tmp_path, monkeypatch):
    refresher = load_script("refresh_status")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return refresher.subprocess.CompletedProcess(command, 0)

    def fake_formal_main():
        print('{"ready_for_experiment_delivery": false}')

    monkeypatch.setattr(refresher.subprocess, "run", fake_run)
    monkeypatch.setattr(refresher.formal_status, "main", fake_formal_main)
    status = refresher.collect_status(tmp_path, tmp_path / "locata", tmp_path / "decision.txt")
    assert status["ready_for_experiment_delivery"] is False
    assert calls
    assert "scripts/experiment_status.py" in calls[0]


def test_refresh_status_can_skip_history(tmp_path, capsys):
    refresher = load_script("refresh_status")
    (tmp_path / "results").mkdir()
    locata = tmp_path / "locata"
    locata.mkdir()
    history_output = tmp_path / "status.jsonl"
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "refresh_status.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(locata),
            "--history-output",
            str(history_output),
            "--no-history",
        ]
        refresher.main()
    finally:
        sys.argv = original
    assert "appended" not in capsys.readouterr().out
    assert not history_output.exists()


def test_refresh_status_computes_history_trend():
    refresher = load_script("refresh_status")
    trend = refresher.history_trend(
        [
            {
                "timestamp": "2026-08-07T13:00:00",
                "locata_bytes": 1_000_000,
                "locata_percent": 10.0,
            },
            {
                "timestamp": "2026-08-07T13:01:00",
                "locata_bytes": 4_000_000,
                "locata_percent": 10.2,
            },
        ]
    )
    assert trend["available"] is True
    assert trend["window_seconds"] == 60
    assert trend["byte_delta"] == 3_000_000
    assert trend["mb_per_second"] == 0.05
    assert trend["percent_delta"] == 0.2


def test_refresh_status_uses_eval_trend_after_dev_is_extracted():
    refresher = load_script("refresh_status")
    trend = refresher.history_trend(
        [
            {
                "timestamp": "2026-08-07T15:00:00",
                "locata_bytes": 6_000_000_000,
                "locata_percent": 31.2,
                "dev_stage": "extracted",
                "eval_bytes": 4_000_000_000,
                "eval_percent": 20.0,
            },
            {
                "timestamp": "2026-08-07T15:01:00",
                "locata_bytes": 12_200_000_000,
                "locata_percent": 63.4,
                "dev_stage": "extracted",
                "eval_bytes": 4_060_000_000,
                "eval_percent": 20.3,
            },
        ]
    )
    assert trend["available"] is True
    assert trend["byte_delta"] == 60_000_000
    assert trend["mb_per_second"] == 1.0
    assert trend["percent_delta"] == 0.3


def test_refresh_status_summarizes_background_processes():
    refresher = load_script("refresh_status")
    summary = refresher.summarize_background_processes(
        [
            "python scripts/curl_locata_resume.py --part dev",
            "python scripts/curl_locata_resume.py --part eval",
            "python scripts/watch_locata_download.py",
            "python scripts/run_formal_when_ready.py --experiments-only",
            "python scripts/finalize_when_ready.py",
        ]
    )
    assert summary["checked"] is True
    assert summary["all_required_running"] is True
    assert summary["tasks"]["locata_dev_downloader"]["running"] is True
    assert summary["tasks"]["locata_eval_downloader"]["count"] == 1


def test_refresh_status_collapses_venv_launcher_children():
    refresher = load_script("refresh_status")
    summary = refresher.summarize_background_processes(
        [
            {
                "ProcessId": 10,
                "ParentProcessId": 1,
                "CommandLine": "venv\\python.exe scripts/curl_locata_resume.py --part eval",
            },
            {
                "ProcessId": 11,
                "ParentProcessId": 10,
                "CommandLine": "base\\python.exe scripts/curl_locata_resume.py --part eval",
            },
            {
                "ProcessId": 12,
                "ParentProcessId": 1,
                "CommandLine": "venv\\python.exe scripts/watch_locata_download.py",
            },
            {
                "ProcessId": 13,
                "ParentProcessId": 12,
                "CommandLine": "base\\python.exe scripts/watch_locata_download.py",
            },
        ]
    )
    assert summary["raw_matching_python_processes"] == 4
    assert summary["total_matching_python_processes"] == 2
    assert summary["tasks"]["locata_eval_downloader"]["count"] == 1
    assert summary["tasks"]["locata_watchdog"]["count"] == 1


def test_refresh_status_recognizes_parallel_locata_downloaders():
    refresher = load_script("refresh_status")
    summary = refresher.summarize_background_processes(
        [
            {
                "ProcessId": 10,
                "ParentProcessId": 1,
                "CommandLine": "venv\\python.exe scripts/download_locata.py --part dev --connections 4",
            },
            {
                "ProcessId": 11,
                "ParentProcessId": 10,
                "CommandLine": "base\\python.exe scripts/download_locata.py --part dev --connections 4",
            },
            {
                "ProcessId": 12,
                "ParentProcessId": 1,
                "CommandLine": "venv\\python.exe scripts/download_locata.py --part eval --connections 4",
            },
        ]
    )
    assert summary["total_matching_python_processes"] == 2
    assert summary["tasks"]["locata_dev_parallel_downloader"]["count"] == 1
    assert summary["tasks"]["locata_eval_parallel_downloader"]["running"] is True


def test_refresh_status_does_not_require_completed_dev_downloader():
    refresher = load_script("refresh_status")
    background = refresher.summarize_background_processes(
        [
            "python scripts/curl_locata_resume.py --part eval",
            "python scripts/watch_locata_download.py",
            "python scripts/run_formal_when_ready.py --experiments-only",
            "python scripts/finalize_when_ready.py",
        ]
    )
    status = {
        "locata_stage": {
            "overall": "downloading",
            "parts": {
                "dev": {"stage": "extracted"},
                "eval": {"stage": "downloading"},
            },
        },
        "ready_for_experiment_delivery": False,
        "ready_for_tsp_submission": False,
    }
    updated = refresher.apply_required_background_tasks(background, status)
    assert "locata_dev_downloader" not in updated["required_tasks"]
    assert updated["all_required_running"] is True


def test_refresh_status_accepts_parallel_downloader_without_watchdog():
    refresher = load_script("refresh_status")
    background = refresher.summarize_background_processes(
        [
            "python scripts/download_locata.py --part dev --connections 4",
            "python scripts/download_locata.py --part eval --connections 4",
            "python scripts/run_formal_when_ready.py --experiments-only",
            "python scripts/finalize_when_ready.py",
        ]
    )
    status = {
        "locata_stage": {
            "overall": "downloading",
            "parts": {
                "dev": {"stage": "downloading"},
                "eval": {"stage": "downloading"},
            },
        },
        "ready_for_experiment_delivery": False,
        "ready_for_tsp_submission": False,
    }
    updated = refresher.apply_required_background_tasks(background, status)
    assert updated["all_required_running"] is True
    assert updated["missing_required_tasks"] == []


def test_refresh_status_requires_freeze_watcher_after_experiment_delivery():
    refresher = load_script("refresh_status")
    background = refresher.summarize_background_processes(
        [
            "python scripts/freeze_when_ready.py --poll-seconds 600",
            "python scripts/finalize_when_ready.py",
        ]
    )
    status = {
        "locata_stage": {
            "overall": "ready",
            "parts": {
                "dev": {"stage": "extracted"},
                "eval": {"stage": "extracted"},
            },
        },
        "ready_for_experiment_delivery": True,
        "ready_for_writing": False,
        "ready_for_tsp_submission": False,
    }
    updated = refresher.apply_required_background_tasks(background, status)
    assert "freeze_watcher" in updated["required_tasks"]
    assert updated["all_required_running"] is True


def test_refresh_status_accepts_dsp_submission_without_tsp_readiness():
    refresher = load_script("refresh_status")
    background = refresher.summarize_background_processes([])
    status = {
        "locata_stage": {
            "overall": "ready",
            "parts": {
                "dev": {"stage": "extracted"},
                "eval": {"stage": "extracted"},
            },
        },
        "ready_for_experiment_delivery": True,
        "ready_for_writing": True,
        "ready_for_tsp_submission": False,
        "ready_for_dsp_submission": True,
    }
    updated = refresher.apply_required_background_tasks(background, status)
    assert "finalize_watcher" not in updated["required_tasks"]
    assert updated["all_required_running"] is True


def test_experiment_status_uses_segment_mtime_for_download_health(tmp_path):
    experiment_status = load_script("experiment_status")
    segments = tmp_path / "dev.zip.segments"
    segments.mkdir()
    segment = segments / "segment_000.part"
    segment.write_bytes(b"abc")
    os.utime(segment, (1_700_000_000, 1_700_000_000))
    health = experiment_status.download_health_status(
        tmp_path / "missing_watchdog.log",
        tmp_path,
        now=datetime.fromtimestamp(1_700_000_010),
    )
    assert health["dev"]["size"] == 3
    assert health["dev"]["last_event"] == "progress"
    assert health["dev"]["seconds_since_progress"] == 10
    assert health["dev"]["stalled"] is False


def test_experiment_status_reports_storage_warnings():
    experiment_status = load_script("experiment_status")
    storage = {
        "locata": {"free_bytes": 10_000_000_000},
        "project": {"free_bytes": 10_000_000_000},
    }
    warnings = experiment_status.storage_warnings(storage, remaining_bytes=5_000_000_000)
    assert any("52 GB" in warning for warning in warnings)


def test_experiment_status_reports_part_specific_extract_risk():
    experiment_status = load_script("experiment_status")
    storage = {
        "locata": {"free_bytes": 38_000_000_000},
        "project": {"free_bytes": 38_000_000_000},
    }
    progress = {
        "dev": {"bytes": 6_000_000_000, "target_bytes": 6_207_354_195},
        "eval": {"bytes": 10_000_000_000, "target_bytes": 13_045_105_034},
    }
    warnings = experiment_status.storage_warnings(
        storage,
        remaining_bytes=3_252_459_229,
        locata_progress=progress,
    )
    assert any("eval download may finish" in warning for warning in warnings)


def test_formal_status_estimates_download_rate_from_watchdog_log(tmp_path):
    formal_status = load_script("formal_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 dev progress size=1000",
                "2026-08-07T12:00:00 eval progress size=2000",
                "2026-08-07T12:05:00 dev progress size=31000",
                "2026-08-07T12:05:00 eval progress size=62000",
            ]
        ),
        encoding="utf-8",
    )
    status = formal_status.download_rate_status(
        log,
        remaining_bytes=90_000,
        now=datetime.fromisoformat("2026-08-07T12:06:00"),
    )
    assert status["bytes_per_second"] == 300
    assert status["eta_seconds"] == 300


def test_formal_status_rejects_stale_download_rate(tmp_path):
    formal_status = load_script("formal_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 dev progress size=1000",
                "2026-08-07T12:00:00 eval progress size=2000",
                "2026-08-07T12:05:00 dev progress size=31000",
                "2026-08-07T12:05:00 eval progress size=62000",
            ]
        ),
        encoding="utf-8",
    )
    status = formal_status.download_rate_status(
        log,
        remaining_bytes=90_000,
        now=datetime.fromisoformat("2026-08-07T12:25:01"),
    )
    assert status["available"] is False
    assert "stale" in status["reason"]


def test_formal_status_reports_watchdog_trend(tmp_path):
    formal_status = load_script("formal_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 dev progress size=1000",
                "2026-08-07T12:00:00 eval progress size=2000",
                "2026-08-07T12:05:00 dev progress size=31000",
                "2026-08-07T12:05:00 eval progress size=62000",
            ]
        ),
        encoding="utf-8",
    )
    trend = formal_status.watchdog_trend_status(
        log,
        now=datetime.fromisoformat("2026-08-07T12:06:00"),
    )
    assert trend["available"] is True
    assert trend["window_seconds"] == 300
    assert trend["byte_delta"] == 90_000
    assert trend["bytes_per_second"] == 300
    assert trend["dev_delta"] == "29.3 KB"
    assert trend["eval_delta"] == "58.6 KB"


def test_formal_status_watchdog_trend_uses_complete_part_samples(tmp_path):
    formal_status = load_script("formal_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 dev complete size=1000",
                "2026-08-07T12:00:00 eval progress size=2000",
                "2026-08-07T12:05:00 dev complete size=1000",
                "2026-08-07T12:05:00 eval progress size=62000",
            ]
        ),
        encoding="utf-8",
    )
    trend = formal_status.watchdog_trend_status(
        log,
        now=datetime.fromisoformat("2026-08-07T12:06:00"),
    )
    assert trend["available"] is True
    assert trend["byte_delta"] == 60_000
    assert trend["dev_delta"] == "0.0 B"
    assert trend["eval_delta"] == "58.6 KB"


def test_formal_status_rejects_stale_watchdog_trend(tmp_path):
    formal_status = load_script("formal_status")
    log = tmp_path / "watchdog.log"
    log.write_text(
        "\n".join(
            [
                "2026-08-07T12:00:00 dev progress size=1000",
                "2026-08-07T12:00:00 eval progress size=2000",
                "2026-08-07T12:05:00 dev progress size=31000",
                "2026-08-07T12:05:00 eval progress size=62000",
            ]
        ),
        encoding="utf-8",
    )
    trend = formal_status.watchdog_trend_status(
        log,
        now=datetime.fromisoformat("2026-08-07T12:25:01"),
    )
    assert trend["available"] is False
    assert "stale" in trend["reason"]
    assert trend["latest_sample_at"] == "2026-08-07T12:05:00"


def test_formal_status_reports_storage_warnings():
    formal_status = load_script("formal_status")
    storage = {
        "locata": {"free_bytes": 10_000_000_000},
        "project": {"free_bytes": 10_000_000_000},
    }
    warnings = formal_status.storage_warnings(storage, remaining_bytes=5_000_000_000)
    assert any("52 GB" in warning for warning in warnings)


def test_watcher_prerequisite_detection(tmp_path):
    watcher = load_script("run_formal_when_ready")
    watcher.has_locata_manifest.__globals__["LOCATA_SPECS"] = {
        "dev.zip": {"size": 3, "md5": "dev-md5"},
        "eval.zip": {"size": 4, "md5": "eval-md5"},
    }
    watcher.has_locata_manifest.__globals__["md5"] = (
        lambda path: "dev-md5" if path.name == "dev.zip" else "eval-md5"
    )
    locata = tmp_path / "locata"
    locata.mkdir()
    assert not watcher.locata_ready(locata)
    (locata / "dev.zip").write_bytes(b"dev")
    (locata / "eval.zip").write_bytes(b"eval")
    (locata / "dataset_manifest.json").write_text(
        _locata_manifest_text(),
        encoding="utf-8",
    )
    assert not watcher.locata_ready(locata)
    (locata / "dev").mkdir()
    (locata / "eval").mkdir()
    assert watcher.locata_ready(locata)
    (locata / "dev.zip").unlink()
    (locata / "eval.zip").unlink()
    assert not watcher.locata_ready(locata)
    assert not watcher.decision_ready(tmp_path)
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    decision_text = (
        "Applied Sciences decision: this manuscript is rejected before external review. "
        "The editorial decision states that the manuscript does not meet the journal "
        "requirements for novelty and experimental evidence. "
    ) * 2
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        decision_text, encoding="utf-8"
    )
    digest = hashlib.sha256(decision_text.strip().encode("utf-8")).hexdigest()
    (manuscript / "applied_sciences_decision_metadata.json").write_text(
        f'{{"sha256": "{digest}"}}', encoding="utf-8"
    )
    assert watcher.decision_ready(tmp_path)


def test_audit_manifest_requires_verified_archives_and_extracted_parts(tmp_path):
    audit = load_script("audit_submission")
    audit.LOCATA_SPECS = {
        "dev.zip": {"size": 3, "md5": "dev-md5"},
        "eval.zip": {"size": 4, "md5": "eval-md5"},
    }
    audit.md5 = lambda path: "dev-md5" if path.name == "dev.zip" else "eval-md5"
    locata = tmp_path / "locata"
    locata.mkdir()
    (locata / "dataset_manifest.json").write_text(
        _locata_manifest_text(),
        encoding="utf-8",
    )
    (locata / "dev").mkdir()
    (locata / "eval").mkdir()
    assert not audit.has_locata_manifest(locata)
    (locata / "dev.zip").write_bytes(b"dev")
    (locata / "eval.zip").write_bytes(b"eval")
    assert audit.has_locata_manifest(locata)


def test_watcher_once_logs_missing_prerequisites(tmp_path):
    watcher = load_script("run_formal_when_ready")
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_when_ready.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--once",
            "--poll-seconds",
            "1",
            "--decision-inbox",
            str(tmp_path / "missing_decision.txt"),
        ]
        watcher.main()
    finally:
        sys.argv = original
    log = (tmp_path / "results" / "formal_watcher.log").read_text(encoding="utf-8")
    assert "waiting locata_ready=False decision_ready=False" in log


def test_experiments_only_watcher_logs_decision_not_required(tmp_path):
    watcher = load_script("run_formal_when_ready")
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_when_ready.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--once",
            "--poll-seconds",
            "1",
            "--experiments-only",
            "--decision-inbox",
            str(tmp_path / "missing_decision.txt"),
        ]
        watcher.main()
    finally:
        sys.argv = original
    log = (tmp_path / "results" / "formal_watcher.log").read_text(encoding="utf-8")
    assert "decision_required=False mode=experiments-only" in log
    assert "decision_ready=True" not in log


def test_experiments_only_watcher_rejects_legacy_experiment_marker(tmp_path):
    watcher = load_script("run_formal_when_ready")
    formal = tmp_path / "results" / "formal"
    formal.mkdir(parents=True)
    (formal / "experiments_complete.json").write_text(
        json.dumps({"completed": True}),
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_when_ready.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--once",
            "--poll-seconds",
            "1",
            "--experiments-only",
        ]
        watcher.main()
    finally:
        sys.argv = original
    log = (tmp_path / "results" / "formal_watcher.log").read_text(encoding="utf-8")
    assert "experiments already complete" not in log
    assert "decision_required=False mode=experiments-only" in log


def test_experiments_only_watcher_exits_after_audited_experiment_marker(
    tmp_path,
    monkeypatch,
):
    watcher = load_script("run_formal_when_ready")
    monkeypatch.setattr(watcher, "has_experiments_complete_marker", lambda project: True)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_when_ready.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--once",
            "--poll-seconds",
            "1",
            "--experiments-only",
        ]
        watcher.main()
    finally:
        sys.argv = original
    log = (tmp_path / "results" / "formal_watcher.log").read_text(encoding="utf-8")
    assert "experiments already complete; watcher exiting" in log


def test_formal_watcher_requires_dsp_pipeline_marker_metadata(tmp_path):
    watcher = load_script("run_formal_when_ready")
    formal = tmp_path / "results" / "formal"
    formal.mkdir(parents=True)
    marker = formal / "pipeline_complete.json"
    marker.write_text(json.dumps({"completed": True}), encoding="utf-8")
    assert not watcher.pipeline_complete(tmp_path)
    marker.write_text(
        json.dumps(
            {
                "completed": True,
                "ready_for_dsp_submission": True,
                "target_journal": "Digital Signal Processing",
            }
        ),
        encoding="utf-8",
    )
    assert watcher.pipeline_complete(tmp_path)


def test_watcher_torch_preflight_logs_unavailable_runtime(tmp_path, monkeypatch):
    watcher = load_script("run_formal_when_ready")
    log = tmp_path / "results" / "formal_watcher.log"

    def fake_run(*args, **kwargs):
        return watcher.subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="",
            stderr="OSError: [WinError 1455] page file too small",
        )

    monkeypatch.setattr(watcher.subprocess, "run", fake_run)

    assert not watcher.torch_runtime_ready(tmp_path, "cuda", log)
    text = log.read_text(encoding="utf-8")
    assert "torch runtime not ready for device=cuda" in text
    assert "WinError 1455" in text


def test_watcher_logs_pipeline_failure_for_retry(tmp_path, monkeypatch):
    watcher = load_script("run_formal_when_ready")
    log = tmp_path / "results" / "formal_watcher.log"
    (tmp_path / "results").mkdir()

    def fake_run(command, **kwargs):
        return watcher.subprocess.CompletedProcess(command, 17)

    monkeypatch.setattr(watcher.subprocess, "run", fake_run)
    ok = watcher.launch_formal_pipeline(
        tmp_path,
        tmp_path / "locata",
        tmp_path / "baselines",
        "cuda",
        True,
        log,
    )
    assert ok is False
    assert "formal pipeline failed with exit code 17; will retry" in log.read_text(
        encoding="utf-8"
    )


def test_formal_children_force_single_blas_thread(monkeypatch):
    pipeline = load_script("run_formal_pipeline")
    watcher = load_script("run_formal_when_ready")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "64")
    assert pipeline.child_environment()["OPENBLAS_NUM_THREADS"] == "1"
    assert watcher.child_environment()["OPENBLAS_NUM_THREADS"] == "1"


def test_formal_pipeline_refreshes_experiment_status_before_freeze(tmp_path, monkeypatch):
    pipeline = load_script("run_formal_pipeline")
    commands = []

    def fake_run(command, cwd, dry_run):
        commands.append(command)

    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pipeline, "require_locata", lambda locata_root: None)
    monkeypatch.setattr(pipeline, "run", fake_run)
    monkeypatch.setattr(pipeline, "collect_metrics", lambda inputs, output: None)
    monkeypatch.setattr(pipeline, "require_checkpoint_outputs", lambda project, require_ablations: None)
    monkeypatch.setattr(
        pipeline,
        "require_experiment_outputs",
        lambda project, require_baselines, require_ablations: None,
    )
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        "Applied Sciences decision: rejected before external review. " * 8,
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_pipeline.py",
            "--project",
            str(tmp_path),
            "--config",
            str(ROOT / "configs" / "tsp_protocol.yaml"),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(tmp_path / "external"),
            "--experiments-only",
            "--skip-training",
            "--skip-ablations",
            "--skip-baselines",
        ]
        pipeline.main()
    finally:
        sys.argv = original
    rendered = [" ".join(command) for command in commands]
    status_index = next(index for index, command in enumerate(rendered) if "scripts/experiment_status.py" in command)
    freeze_index = next(index for index, command in enumerate(rendered) if "scripts/freeze_experiment_results.py" in command)
    assert status_index < freeze_index


def test_experiments_only_pipeline_populates_generated_results_before_freeze(tmp_path, monkeypatch):
    pipeline = load_script("run_formal_pipeline")
    commands = []

    def fake_run(command, cwd, dry_run):
        commands.append(command)

    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pipeline, "require_locata", lambda locata_root: None)
    monkeypatch.setattr(pipeline, "run", fake_run)
    monkeypatch.setattr(pipeline, "collect_metrics", lambda inputs, output: None)
    monkeypatch.setattr(pipeline, "has_external_baselines_manifest", lambda root: True)
    monkeypatch.setattr(pipeline, "require_checkpoint_outputs", lambda project, require_ablations: None)
    monkeypatch.setattr(
        pipeline,
        "require_experiment_outputs",
        lambda project, require_baselines, require_ablations: None,
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_pipeline.py",
            "--project",
            str(tmp_path),
            "--config",
            str(ROOT / "configs" / "tsp_protocol.yaml"),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(tmp_path / "external"),
            "--experiments-only",
            "--skip-training",
        ]
        pipeline.main()
    finally:
        sys.argv = original
    rendered = [" ".join(command) for command in commands]
    populate_index = next(
        index for index, command in enumerate(rendered) if "scripts/populate_manuscript_results.py" in command
    )
    status_index = next(index for index, command in enumerate(rendered) if "scripts/experiment_status.py" in command)
    freeze_index = next(index for index, command in enumerate(rendered) if "scripts/freeze_experiment_results.py" in command)
    assert populate_index < status_index < freeze_index
    assert not any("scripts/render_manuscript.py" in command for command in rendered)


def test_formal_pipeline_full_marker_is_dsp_ready(tmp_path, monkeypatch):
    pipeline = load_script("run_formal_pipeline")
    watcher = load_script("run_formal_when_ready")

    def fake_run(command, cwd, dry_run):
        return None

    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pipeline, "require_locata", lambda locata_root: None)
    monkeypatch.setattr(pipeline, "run", fake_run)
    monkeypatch.setattr(pipeline, "collect_metrics", lambda inputs, output: None)
    monkeypatch.setattr(pipeline, "require_checkpoint_outputs", lambda project, require_ablations: None)
    monkeypatch.setattr(
        pipeline,
        "require_experiment_outputs",
        lambda project, require_baselines, require_ablations: None,
    )
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        "Applied Sciences decision: rejected before external review. " * 8,
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_pipeline.py",
            "--project",
            str(tmp_path),
            "--config",
            str(ROOT / "configs" / "tsp_protocol.yaml"),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(tmp_path / "external"),
            "--skip-training",
            "--skip-ablations",
            "--skip-baselines",
        ]
        pipeline.main()
    finally:
        sys.argv = original
    marker = tmp_path / "results" / "formal" / "pipeline_complete.json"
    values = json.loads(marker.read_text(encoding="utf-8"))
    assert values["ready_for_dsp_submission"] is True
    assert values["ready_for_tsp_submission"] is False
    assert watcher.pipeline_complete(tmp_path)


def test_watcher_storage_preflight_logs_low_space(tmp_path, monkeypatch):
    watcher = load_script("run_formal_when_ready")
    log = tmp_path / "results" / "formal_watcher.log"

    def fake_disk_usage(path):
        return type("Usage", (), {"free": 1_000_000_000})()

    monkeypatch.setattr(watcher.shutil, "disk_usage", fake_disk_usage)
    assert not watcher.storage_ready(tmp_path, tmp_path / "locata", 8.0, log)
    text = log.read_text(encoding="utf-8")
    assert "storage not ready" in text
    assert "requires at least 8.0 GB" in text


def test_watcher_ignores_decision_placeholder(tmp_path):
    watcher = load_script("run_formal_when_ready")
    inbox = tmp_path / "decision.txt"
    inbox.write_text(
        "DECISION_TEXT_PLACEHOLDER\nPaste the complete Applied Sciences decision email here.",
        encoding="utf-8",
    )
    log = tmp_path / "watcher.log"
    assert not watcher.import_decision_if_available(tmp_path, inbox, log)
    assert not watcher.decision_ready(tmp_path)
    assert "placeholder" in log.read_text(encoding="utf-8")


def test_import_decision_text_produces_audit_ready_metadata(tmp_path):
    importer = load_script("import_decision_text")
    audit = load_script("audit_submission")
    source = tmp_path / "decision.txt"
    source.write_text(
        (
            "Applied Sciences decision: the manuscript is rejected before external review. "
            "This editorial decision explains that the paper requires substantially stronger "
            "experimental evidence and clearer novelty before resubmission. "
        )
        * 2,
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "import_decision_text.py",
            str(source),
            "--project",
            str(tmp_path),
        ]
        importer.main()
    finally:
        sys.argv = original
    assert audit.has_verbatim_decision(tmp_path)


def test_finalize_submission_requires_completed_experiments(tmp_path):
    finalize = load_script("finalize_submission")
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_submission.py",
            "--project",
            str(tmp_path),
            "--dry-run",
        ]
        try:
            finalize.main()
        except SystemExit as error:
            assert "formal experiments are not complete" in str(error)
        else:
            raise AssertionError("finalization should require completed experiments")
    finally:
        sys.argv = original


def test_freeze_experiment_results_requires_ready_status(tmp_path):
    freezer = load_script("freeze_experiment_results")
    try:
        freezer.require_ready(tmp_path)
    except SystemExit as error:
        assert "formal experiment outputs are not complete" in str(error)
    else:
        raise AssertionError("freeze should fail before formal outputs are complete")


def test_freeze_experiment_results_rejects_empty_required_files(tmp_path):
    freezer = load_script("freeze_experiment_results")
    pipeline = load_script("run_formal_pipeline")
    _write_complete_formal_delivery(tmp_path, pipeline)
    (tmp_path / "results" / "experiment_status.json").write_text(
        '{"ready_for_experiment_delivery": true}',
        encoding="utf-8",
    )
    (tmp_path / "manuscript" / "generated_results_text.tex").write_text("", encoding="utf-8")
    try:
        freezer.require_ready(tmp_path)
    except SystemExit as error:
        assert "formal experiment outputs are empty" in str(error)
    else:
        raise AssertionError("freeze should reject empty required outputs")


def test_freeze_experiment_results_writes_manifest(tmp_path):
    freezer = load_script("freeze_experiment_results")
    pipeline = load_script("run_formal_pipeline")
    _write_complete_formal_delivery(tmp_path, pipeline)
    (tmp_path / "results" / "experiment_status.json").write_text(
        '{"ready_for_experiment_delivery": true}',
        encoding="utf-8",
    )
    locata = tmp_path / "locata"
    locata.mkdir()
    (locata / "dataset_manifest.json").write_text(
        '{"dev": {}, "eval": {}}',
        encoding="utf-8",
    )
    freezer.require_ready(tmp_path)
    manifest = freezer.build_manifest(tmp_path, locata)
    destination = freezer.write_manifest(tmp_path, manifest, force=False)
    values = json.loads(destination.read_text(encoding="utf-8"))
    paths = {entry["path"] for entry in values["files"]}
    assert values["purpose"] == "DSP experiments-only result freeze"
    assert values["target_journal"] == "Digital Signal Processing"
    assert values["ready_for_dsp_writing"] is True
    assert values["locata_dataset_manifest"]["path"] == str(locata / "dataset_manifest.json")
    assert len(values["locata_dataset_manifest"]["sha256"]) == 64
    assert "results/formal/full.csv" in paths
    assert "results/formal/frozen_results_manifest.json" not in paths
    assert "results/formal/synthetic.csv" in paths
    assert "results/formal/efficiency_summary.json" in paths
    assert "results/formal/failure_analysis.json" in paths
    assert "results/formal/environment_snapshot.json" in paths
    assert "results/experiment_status.json" in paths
    assert "manuscript/generated_results_tables.tex" in paths
    assert "manuscript/generated_results_text.tex" in paths
    assert "results/checkpoints/gcpr_seed_20260807.pt" in paths
    assert len([path for path in paths if path.startswith("results/checkpoints/")]) == 5
    assert len([path for path in paths if path.startswith("results/ablations/")]) == 15
    assert all(entry["sha256"] for entry in values["files"])


def test_experiment_status_validates_frozen_results_manifest(tmp_path):
    freezer = load_script("freeze_experiment_results")
    experiment_status = load_script("experiment_status")
    files = [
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
        "results/experiment_status.json",
        "manuscript/generated_results_tables.tex",
        "manuscript/generated_results_text.tex",
    ]
    for relative in files:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    locata = tmp_path / "locata"
    locata.mkdir()
    (locata / "dataset_manifest.json").write_text(
        '{"dev": {}, "eval": {}}',
        encoding="utf-8",
    )
    manifest = freezer.build_manifest(tmp_path, locata)
    freezer.write_manifest(tmp_path, manifest, force=False)
    assert experiment_status.has_frozen_results_manifest(tmp_path)
    (locata / "dataset_manifest.json").write_text("changed", encoding="utf-8")
    assert not experiment_status.has_frozen_results_manifest(tmp_path)
    (locata / "dataset_manifest.json").write_text(
        '{"dev": {}, "eval": {}}',
        encoding="utf-8",
    )
    assert experiment_status.has_frozen_results_manifest(tmp_path)
    (tmp_path / "results" / "formal" / "full.csv").write_text("changed", encoding="utf-8")
    assert not experiment_status.has_frozen_results_manifest(tmp_path)
    (tmp_path / "results" / "formal" / "full.csv").write_text(
        "results/formal/full.csv",
        encoding="utf-8",
    )
    assert experiment_status.has_frozen_results_manifest(tmp_path)
    (tmp_path / "manuscript" / "generated_results_text.tex").unlink()
    assert not experiment_status.has_frozen_results_manifest(tmp_path)
    (tmp_path / "manuscript" / "generated_results_text.tex").write_text(
        "manuscript/generated_results_text.tex",
        encoding="utf-8",
    )
    assert experiment_status.has_frozen_results_manifest(tmp_path)
    manifest["ready_for_dsp_writing"] = False
    freezer.write_manifest(tmp_path, manifest, force=True)
    assert not experiment_status.has_frozen_results_manifest(tmp_path)


def test_experiment_status_validates_experiments_complete_marker(tmp_path):
    experiment_status = load_script("experiment_status")
    pipeline = load_script("run_formal_pipeline")
    marker = tmp_path / "results" / "formal" / "experiments_complete.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"completed": True}), encoding="utf-8")
    assert not experiment_status.has_experiments_complete_marker(tmp_path)

    marker.write_text(
        json.dumps(
            {
                "completed": True,
                "target_journal": "Digital Signal Processing",
                "ready_for_experiment_delivery": True,
                "seeds": [20260807, 20260808, 20260809, 20260810, 20260811],
                "ablations": ["no_geometry", "no_reconstruction", "fixed_k2"],
            }
        ),
        encoding="utf-8",
    )
    assert not experiment_status.has_experiments_complete_marker(tmp_path)

    _write_complete_formal_delivery(tmp_path, pipeline)
    assert experiment_status.has_experiments_complete_marker(tmp_path)


def test_experiment_status_rejects_incomplete_experiments_complete_marker(tmp_path):
    experiment_status = load_script("experiment_status")
    marker = tmp_path / "results" / "formal" / "experiments_complete.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {
                "completed": True,
                "target_journal": "Digital Signal Processing",
                "ready_for_experiment_delivery": True,
                "seeds": [20260807],
                "ablations": ["no_geometry", "no_reconstruction", "fixed_k2"],
            }
        ),
        encoding="utf-8",
    )
    assert not experiment_status.has_experiments_complete_marker(tmp_path)


def test_finalize_submission_dry_run_commands_after_prerequisites(tmp_path, capsys):
    finalize = load_script("finalize_submission")
    pipeline = load_script("run_formal_pipeline")
    _write_complete_formal_delivery(tmp_path, pipeline)
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir(exist_ok=True)
    decision_text = "Applied Sciences decision: rejected. " * 10
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(decision_text, encoding="utf-8")
    (manuscript / "applied_sciences_decision_metadata.json").write_text(
        json.dumps({"sha256": hashlib.sha256(decision_text.strip().encode("utf-8")).hexdigest()}),
        encoding="utf-8",
    )
    (manuscript / "COVER_LETTER_TSP_TEMPLATE.md").write_text(
        "Dear Editor, final title and audited results are present.",
        encoding="utf-8",
    )
    (manuscript / "REJECTION_DISCLOSURE_TEMPLATE.md").write_text(
        "Prior rejection disclosure with exact date and manuscript identifier.",
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_submission.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(tmp_path / "baselines"),
            "--dry-run",
        ]
        finalize.main()
    finally:
        sys.argv = original
    output = capsys.readouterr().out
    assert "scripts/populate_manuscript_results.py" in output
    assert "scripts/render_manuscript.py" in output
    assert "scripts/audit_submission.py" in output
    assert output.index("scripts/populate_manuscript_results.py") < output.index(
        "scripts/render_manuscript.py"
    )
    assert output.index("scripts/render_manuscript.py") < output.index(
        "scripts/audit_submission.py"
    )
    assert not (tmp_path / "results" / "formal" / "pipeline_complete.json").exists()


def test_finalize_submission_writes_pipeline_complete_after_success(tmp_path, monkeypatch):
    finalize = load_script("finalize_submission")
    pipeline = load_script("run_formal_pipeline")
    _write_complete_formal_delivery(tmp_path, pipeline)
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir(exist_ok=True)
    decision_text = "Applied Sciences decision: rejected. " * 10
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        decision_text,
        encoding="utf-8",
    )
    (manuscript / "applied_sciences_decision_metadata.json").write_text(
        json.dumps({"sha256": hashlib.sha256(decision_text.strip().encode("utf-8")).hexdigest()}),
        encoding="utf-8",
    )
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return finalize.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(finalize.subprocess, "run", fake_run)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_submission.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(tmp_path / "baselines"),
        ]
        finalize.main()
    finally:
        sys.argv = original
    marker = tmp_path / "results" / "formal" / "pipeline_complete.json"
    assert marker.exists()
    values = json.loads(marker.read_text(encoding="utf-8"))
    assert values["completed"] is True
    assert values["completed_by"] == "finalize_submission.py"
    assert values["target_journal"] == "Digital Signal Processing"
    assert values["ready_for_dsp_submission"] is True
    assert values["ready_for_tsp_submission"] is False
    assert values["locata_root"] == str((tmp_path / "locata").resolve())
    assert len(commands) == 3


def test_finalize_submission_rejects_supporting_placeholders(tmp_path):
    finalize = load_script("finalize_submission")
    pipeline = load_script("run_formal_pipeline")
    _write_complete_formal_delivery(tmp_path, pipeline)
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir(exist_ok=True)
    decision_text = "Applied Sciences decision: rejected. " * 10
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(decision_text, encoding="utf-8")
    (manuscript / "applied_sciences_decision_metadata.json").write_text(
        json.dumps({"sha256": hashlib.sha256(decision_text.strip().encode("utf-8")).hexdigest()}),
        encoding="utf-8",
    )
    (manuscript / "COVER_LETTER_TSP_TEMPLATE.md").write_text(
        "We submit [final title].",
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_submission.py",
            "--project",
            str(tmp_path),
            "--dry-run",
        ]
        try:
            finalize.main()
        except SystemExit as error:
            assert "supporting submission documents still contain placeholders" in str(error)
        else:
            raise AssertionError("finalization should reject supporting placeholders")
    finally:
        sys.argv = original


def test_finalize_submission_requires_audit_ready_decision_metadata(tmp_path):
    finalize = load_script("finalize_submission")
    pipeline = load_script("run_formal_pipeline")
    _write_complete_formal_delivery(tmp_path, pipeline)
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir(exist_ok=True)
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        "Applied Sciences decision: rejected. " * 10,
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_submission.py",
            "--project",
            str(tmp_path),
            "--dry-run",
        ]
        try:
            finalize.main()
        except SystemExit as error:
            assert "decision text or metadata is not audit-ready" in str(error)
        else:
            raise AssertionError("finalization should require decision metadata")
    finally:
        sys.argv = original


def test_finalize_submission_rejects_legacy_experiment_marker(tmp_path):
    finalize = load_script("finalize_submission")
    (tmp_path / "results" / "formal").mkdir(parents=True)
    (tmp_path / "results" / "formal" / "experiments_complete.json").write_text(
        json.dumps(
            {
                "completed": True,
                "target_journal": "Digital Signal Processing",
                "ready_for_experiment_delivery": True,
                "seeds": [20260807, 20260808, 20260809, 20260810, 20260811],
                "ablations": ["no_geometry", "no_reconstruction", "fixed_k2"],
            }
        ),
        encoding="utf-8",
    )
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    decision_text = "Applied Sciences decision: rejected. " * 10
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(decision_text, encoding="utf-8")
    (manuscript / "applied_sciences_decision_metadata.json").write_text(
        json.dumps({"sha256": hashlib.sha256(decision_text.strip().encode("utf-8")).hexdigest()}),
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_submission.py",
            "--project",
            str(tmp_path),
            "--dry-run",
        ]
        try:
            finalize.main()
        except SystemExit as error:
            assert "formal experiments are not complete" in str(error)
        else:
            raise AssertionError("finalization should reject marker without audited outputs")
    finally:
        sys.argv = original


def test_finalize_watcher_once_logs_missing_prerequisites(tmp_path):
    watcher = load_script("finalize_when_ready")
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_when_ready.py",
            "--project",
            str(tmp_path),
            "--decision-inbox",
            str(tmp_path / "missing_decision.txt"),
            "--once",
        ]
        watcher.main()
    finally:
        sys.argv = original
    log = (tmp_path / "results" / "finalize_watcher.log").read_text(encoding="utf-8")
    assert "waiting experiments_complete=False" in log
    assert "decision_ready=" not in log
    assert "supporting_ready=" not in log


def test_finalize_watcher_requires_dsp_pipeline_marker(tmp_path):
    watcher = load_script("finalize_when_ready")
    formal = tmp_path / "results" / "formal"
    formal.mkdir(parents=True)
    marker = formal / "pipeline_complete.json"
    marker.write_text(json.dumps({"completed": True}), encoding="utf-8")
    assert not watcher.pipeline_complete(tmp_path)
    marker.write_text(
        json.dumps(
            {
                "completed": True,
                "ready_for_dsp_submission": True,
                "target_journal": "Digital Signal Processing",
            }
        ),
        encoding="utf-8",
    )
    assert watcher.pipeline_complete(tmp_path)


def test_freeze_watcher_once_logs_waiting_for_experiments(tmp_path, monkeypatch):
    watcher = load_script("freeze_when_ready")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return watcher.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(watcher.subprocess, "run", fake_run)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "freeze_when_ready.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--once",
        ]
        watcher.main()
    finally:
        sys.argv = original
    log = (tmp_path / "results" / "freeze_watcher.log").read_text(encoding="utf-8")
    assert "waiting experiments_complete=False" in log
    assert any("scripts/experiment_status.py" in command for command in calls)
    assert not any("scripts/freeze_experiment_results.py" in command for command in calls)


def test_freeze_watcher_launches_after_experiments_complete(tmp_path, monkeypatch):
    watcher = load_script("freeze_when_ready")
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return watcher.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(watcher, "experiments_complete", lambda project: True)
    monkeypatch.setattr(watcher.subprocess, "run", fake_run)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "freeze_when_ready.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--once",
        ]
        watcher.main()
    finally:
        sys.argv = original
    assert any("scripts/freeze_experiment_results.py" in command for command in commands)


def test_freeze_watcher_rejects_legacy_experiment_marker(tmp_path, monkeypatch):
    watcher = load_script("freeze_when_ready")
    (tmp_path / "results" / "formal").mkdir(parents=True)
    (tmp_path / "results" / "formal" / "experiments_complete.json").write_text(
        json.dumps({"completed": True}),
        encoding="utf-8",
    )
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return watcher.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(watcher.subprocess, "run", fake_run)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "freeze_when_ready.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--once",
        ]
        watcher.main()
    finally:
        sys.argv = original
    assert not any("scripts/freeze_experiment_results.py" in command for command in commands)


def test_finalize_watcher_launches_when_experiments_and_decision_ready(tmp_path, monkeypatch):
    watcher = load_script("finalize_when_ready")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    decision_text = "Applied Sciences decision: rejected. " * 10
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        decision_text, encoding="utf-8"
    )
    (manuscript / "applied_sciences_decision_metadata.json").write_text(
        json.dumps({"sha256": hashlib.sha256(decision_text.strip().encode("utf-8")).hexdigest()}),
        encoding="utf-8",
    )
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return watcher.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(watcher, "experiments_complete", lambda project: True)
    monkeypatch.setattr(watcher, "frozen_results_ready", lambda project: True)
    monkeypatch.setattr(watcher.subprocess, "run", fake_run)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_when_ready.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(tmp_path / "baselines"),
            "--once",
        ]
        watcher.main()
    finally:
        sys.argv = original
    assert commands
    assert "scripts/finalize_submission.py" in commands[0]


def test_finalize_watcher_waits_for_frozen_results_after_experiments(tmp_path, monkeypatch):
    watcher = load_script("finalize_when_ready")
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return watcher.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(watcher, "experiments_complete", lambda project: True)
    monkeypatch.setattr(watcher, "frozen_results_ready", lambda project: False)
    monkeypatch.setattr(watcher.subprocess, "run", fake_run)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_when_ready.py",
            "--project",
            str(tmp_path),
            "--once",
        ]
        watcher.main()
    finally:
        sys.argv = original
    assert not commands
    log = (tmp_path / "results" / "finalize_watcher.log").read_text(encoding="utf-8")
    assert "waiting frozen_results_manifest=False" in log


def test_finalize_watcher_defers_supporting_checks_until_experiments_complete(tmp_path):
    watcher = load_script("finalize_when_ready")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    (manuscript / "COVER_LETTER_TSP_TEMPLATE.md").write_text(
        "Dear Editor, [final title]",
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_when_ready.py",
            "--project",
            str(tmp_path),
            "--once",
        ]
        watcher.main()
    finally:
        sys.argv = original
    log = (tmp_path / "results" / "finalize_watcher.log").read_text(encoding="utf-8")
    assert "waiting experiments_complete=False" in log
    assert "supporting documents not ready" not in log
    assert "[final title]" not in log


def test_finalize_watcher_waits_for_supporting_documents_without_placeholders(
    tmp_path,
    monkeypatch,
):
    watcher = load_script("finalize_when_ready")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    decision_text = "Applied Sciences decision: rejected. " * 10
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        decision_text,
        encoding="utf-8",
    )
    (manuscript / "applied_sciences_decision_metadata.json").write_text(
        json.dumps({"sha256": hashlib.sha256(decision_text.strip().encode("utf-8")).hexdigest()}),
        encoding="utf-8",
    )
    (manuscript / "COVER_LETTER_TSP_TEMPLATE.md").write_text(
        "Dear Editor, [final title]",
        encoding="utf-8",
    )
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return watcher.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(watcher, "experiments_complete", lambda project: True)
    monkeypatch.setattr(watcher, "frozen_results_ready", lambda project: True)
    monkeypatch.setattr(watcher.subprocess, "run", fake_run)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "finalize_when_ready.py",
            "--project",
            str(tmp_path),
            "--once",
        ]
        watcher.main()
    finally:
        sys.argv = original
    assert not commands
    log = (tmp_path / "results" / "finalize_watcher.log").read_text(encoding="utf-8")
    assert "supporting documents not ready" in log
    assert "supporting_ready=False" in log


def test_prepare_supporting_documents_requires_decision_text(tmp_path):
    prepare = load_script("prepare_supporting_documents")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    (manuscript / "tsp_manuscript.tex").write_text(
        "\\title{Test Title}",
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "prepare_supporting_documents.py",
            "--project",
            str(tmp_path),
            "--corresponding-author",
            "A. Author",
            "--funding-statement",
            "No external funding.",
            "--conflict-statement",
            "The authors declare no competing interests.",
            "--previous-decision-date",
            "2026-08-01",
            "--previous-manuscript-id",
            "applsci-123456",
        ]
        try:
            prepare.main()
        except SystemExit as error:
            assert "decision text is missing" in str(error)
        else:
            raise AssertionError("supporting document preparation should require decision text")
    finally:
        sys.argv = original


def test_prepare_supporting_documents_rejects_placeholder_arguments(tmp_path):
    prepare = load_script("prepare_supporting_documents")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    (manuscript / "tsp_manuscript.tex").write_text(
        "\\title{Test Title}",
        encoding="utf-8",
    )
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        "Applied Sciences decision: rejected. " * 10,
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "prepare_supporting_documents.py",
            "--project",
            str(tmp_path),
            "--corresponding-author",
            "[Corresponding author]",
            "--funding-statement",
            "No external funding.",
            "--conflict-statement",
            "The authors declare no competing interests.",
            "--previous-decision-date",
            "2026-08-01",
            "--previous-manuscript-id",
            "applsci-123456",
        ]
        try:
            prepare.main()
        except SystemExit as error:
            assert "corresponding author still contains placeholder text" in str(error)
        else:
            raise AssertionError("placeholder arguments should fail")
    finally:
        sys.argv = original


def test_prepare_supporting_documents_writes_clean_files(tmp_path):
    prepare = load_script("prepare_supporting_documents")
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    (manuscript / "tsp_manuscript.tex").write_text(
        "\\title{Geometry-Conditioned Test}",
        encoding="utf-8",
    )
    (manuscript / "applied_sciences_decision_verbatim.txt").write_text(
        "Applied Sciences decision: rejected before external review. " * 8,
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "prepare_supporting_documents.py",
            "--project",
            str(tmp_path),
            "--corresponding-author",
            "A. Author <author@example.com>",
            "--funding-statement",
            "No external funding was received for this work.",
            "--conflict-statement",
            "The authors declare no competing interests.",
            "--previous-decision-date",
            "2026-08-01",
            "--previous-manuscript-id",
            "applsci-123456",
        ]
        prepare.main()
    finally:
        sys.argv = original
    cover = (manuscript / "COVER_LETTER_TSP_TEMPLATE.md").read_text(encoding="utf-8")
    disclosure = (manuscript / "REJECTION_DISCLOSURE_TEMPLATE.md").read_text(encoding="utf-8")
    assert "Geometry-Conditioned Test" in cover
    assert "Digital Signal Processing" in cover
    assert "applsci-123456" in disclosure
    for marker in prepare.PLACEHOLDER_MARKERS:
        assert marker not in cover
        assert marker not in disclosure


def test_download_watchdog_active_size_prefers_partial(tmp_path):
    watchdog = load_script("watch_locata_download")
    assert watchdog.active_size(tmp_path) == 0
    (tmp_path / "dev.zip.part").write_bytes(b"abc")
    assert watchdog.active_size(tmp_path) == 3


def test_download_watchdog_rejects_zero_byte_completed_archive(tmp_path):
    watchdog = load_script("watch_locata_download")
    watchdog.LOCATA_SIZES = {"dev.zip": 3, "eval.zip": 4}
    (tmp_path / "dev.zip").write_bytes(b"")
    assert not watchdog.archive_complete(tmp_path, "dev")
    (tmp_path / "dev.zip").write_bytes(b"dev")
    assert watchdog.archive_complete(tmp_path, "dev")


def test_download_watchdog_counts_parallel_segments(tmp_path):
    watchdog = load_script("watch_locata_download")
    segments = tmp_path / "dev.zip.segments"
    segments.mkdir()
    (segments / "segment_000.part").write_bytes(b"abc")
    (segments / "segment_001.part").write_bytes(b"de")
    assert watchdog.part_size(tmp_path, "dev") == 5
    assert watchdog.active_size(tmp_path) == 5


def test_curl_resume_quarantines_invalid_archive(tmp_path):
    downloader = load_script("curl_locata_resume")
    archive = tmp_path / "dev.zip"
    archive.write_bytes(b"")
    downloader.quarantine_invalid_archive(archive, expected_size=3)
    assert not archive.exists()
    assert (tmp_path / "dev.zip.invalid").exists()


def test_download_locata_extraction_summary_records_dataset_evidence(tmp_path):
    downloader = load_script("download_locata")
    record = tmp_path / "dev" / "task1" / "recording1" / "benchmark2"
    record.mkdir(parents=True)
    (record / "required_time.txt").write_text("year month day hour minute second\n", encoding="utf-8")
    (record / "audio_array_timestamps_benchmark2.txt").write_text(
        "year month day hour minute second\n",
        encoding="utf-8",
    )
    (record / "position_array_benchmark2.txt").write_text("x y z\n", encoding="utf-8")
    (record / "position_source_1.txt").write_text("x y z\n", encoding="utf-8")
    (record / "VAD_benchmark2_1.txt").write_text("VAD\n1\n", encoding="utf-8")
    with wave.open(str(record / "audio_array_benchmark2.wav"), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 2)

    summary = downloader.extraction_summary(tmp_path / "dev")
    assert summary["file_count"] >= 6
    assert summary["recording_count"] == 1
    assert summary["tasks"] == [1]
    assert summary["arrays"] == ["benchmark2"]
    assert summary["channel_counts"] == [2]
    assert summary["missing_files"] == []

    (record / "position_source_1.txt").unlink()
    summary = downloader.extraction_summary(tmp_path / "dev")
    assert summary["missing_files"]


def test_download_locata_extraction_summary_handles_nested_archive_prefix(tmp_path):
    downloader = load_script("download_locata")
    record = tmp_path / "dev" / "dev" / "task3" / "recording2" / "dicit"
    record.mkdir(parents=True)
    (record / "required_time.txt").write_text("year month day hour minute second\n", encoding="utf-8")
    (record / "audio_array_timestamps_dicit.txt").write_text(
        "year month day hour minute second\n",
        encoding="utf-8",
    )
    (record / "position_array_dicit.txt").write_text("x y z\n", encoding="utf-8")
    (record / "position_source_1.txt").write_text("x y z\n", encoding="utf-8")
    with wave.open(str(record / "audio_array_dicit.wav"), "wb") as stream:
        stream.setnchannels(15)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 15)

    summary = downloader.extraction_summary(tmp_path / "dev")
    assert summary["recording_count"] == 1
    assert summary["tasks"] == [3]
    assert summary["arrays"] == ["dicit"]
    assert summary["channel_counts"] == [15]
    assert summary["missing_files"] == []


def test_download_watchdog_stops_curl_and_standard_downloaders(monkeypatch):
    watchdog = load_script("watch_locata_download")
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return watchdog.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(watchdog.subprocess, "run", fake_run)
    watchdog.stop_downloaders("dev")
    joined = " ".join(commands[0])
    assert "$_.ExecutablePath -like '*python.exe'" in joined
    assert "$_.CommandLine -like '*download_locata.py*'" in joined
    assert "$_.CommandLine -like '*curl_locata_resume.py*'" in joined
    assert "$_.CommandLine -like '*--part*dev*'" in joined


def test_download_watchdog_restarts_with_parallel_downloader(tmp_path, monkeypatch):
    watchdog = load_script("watch_locata_download")
    project = tmp_path / "project"
    locata = tmp_path / "locata"
    (project / "results").mkdir(parents=True)
    locata.mkdir()
    popen_calls = []

    class FakeProcess:
        pass

    def fake_popen(command, **kwargs):
        popen_calls.append(command)
        return FakeProcess()

    monkeypatch.setattr(watchdog.subprocess, "Popen", fake_popen)
    watchdog.start_downloader(project, locata, "eval")
    command = popen_calls[0]
    assert "scripts/download_locata.py" in command
    assert "scripts/curl_locata_resume.py" not in command
    assert "--part" in command
    assert "eval" in command
    assert "--connections" in command
    assert "4" in command


def test_locata_downloader_rechecks_free_space_before_extraction(tmp_path, monkeypatch):
    downloader = load_script("download_locata")

    def fake_disk_usage(path):
        return type("Usage", (), {"free": 1_000_000_000})()

    monkeypatch.setattr(downloader.shutil, "disk_usage", fake_disk_usage)
    try:
        downloader.require_free_space(tmp_path, "dev")
    except RuntimeError as error:
        assert "insufficient free space" in str(error)
        assert "at least 18.0 GB required" in str(error)
    else:
        raise AssertionError("low disk space should fail before extraction")


def test_locata_downloader_clears_stale_part_lock(tmp_path, monkeypatch):
    downloader = load_script("download_locata")
    lock = tmp_path / ".dev.download.lock"
    lock.write_text("stale", encoding="utf-8")
    old = time.time() - 7200
    os.utime(lock, (old, old))
    with downloader.part_lock(tmp_path, "dev"):
        assert lock.exists()
        assert "pid=" in lock.read_text(encoding="utf-8")
    assert not lock.exists()


def test_locata_downloader_clears_dead_pid_part_lock(tmp_path, monkeypatch):
    downloader = load_script("download_locata")
    lock = tmp_path / ".dev.download.lock"
    lock.write_text("pid=999999 created_at=1786151013\n", encoding="utf-8")
    monkeypatch.setattr(downloader, "_pid_is_running", lambda pid: False)
    with downloader.part_lock(tmp_path, "dev"):
        text = lock.read_text(encoding="utf-8")
        assert "pid=" in text
        assert "999999" not in text
    assert not lock.exists()


def test_download_watchdog_clears_part_lock(tmp_path):
    watchdog = load_script("watch_locata_download")
    lock = tmp_path / ".eval.download.lock"
    lock.write_text("stale", encoding="utf-8")
    watchdog.clear_download_lock(tmp_path, "eval")
    assert not lock.exists()


def test_locata_safe_extract_replaces_existing_directory(tmp_path):
    downloader = load_script("download_locata")
    archive = tmp_path / "dev.zip"
    destination = tmp_path / "dev"
    destination.mkdir()
    (destination / "stale.txt").write_text("stale", encoding="utf-8")
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("fresh.txt", "fresh")
    downloader.safe_extract(archive, destination)
    assert not (destination / "stale.txt").exists()
    assert (destination / "fresh.txt").read_text(encoding="utf-8") == "fresh"


def test_locata_safe_extract_rejects_path_traversal(tmp_path):
    downloader = load_script("download_locata")
    archive = tmp_path / "dev.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape.txt", "bad")
    try:
        downloader.safe_extract(archive, tmp_path / "dev")
    except RuntimeError as error:
        assert "unsafe archive path" in str(error)
    else:
        raise AssertionError("path traversal should fail")


def test_audit_requires_all_formal_seeds(tmp_path):
    audit = load_script("audit_submission")
    evaluation = tmp_path / "results" / "evaluation"
    formal = tmp_path / "results" / "formal"
    evaluation.mkdir(parents=True)
    formal.mkdir(parents=True)
    (evaluation / "summary.json").write_text("{}", encoding="utf-8")
    pd.DataFrame(
        [
            {
                "method": "full",
                "training_seed": 20260807,
                "recording_id": "rec",
                "frame_id": "rec/1",
                "refinement_steps": 3,
                "ospa_deg": 1.0,
                "predicted_count": 1,
                "target_count": 1,
            }
        ]
    ).to_csv(formal / "full.csv", index=False)
    assert not audit.has_formal_full_results(tmp_path)


def test_experiment_status_accepts_formal_candidate_checkpoints(tmp_path):
    experiment_status = load_script("experiment_status")
    checkpoint_root = tmp_path / "results" / "checkpoints"
    checkpoint_root.mkdir(parents=True)

    for seed in experiment_status.SEEDS:
        torch.save(
            {
                "formal_candidate": True,
                "evidence_state": "formal_candidate",
                "seed": seed,
            },
            checkpoint_root / f"gcpr_seed_{seed}.pt",
        )
    assert set(experiment_status.formal_checkpoints(tmp_path)) == {
        f"gcpr_seed_{seed}.pt" for seed in experiment_status.SEEDS
    }


def test_audit_requires_formal_main_and_ablation_checkpoints(tmp_path):
    audit = load_script("audit_submission")
    pipeline = load_script("run_formal_pipeline")
    for seed in pipeline.SEEDS:
        _write_formal_checkpoint(
            tmp_path / "results" / "checkpoints" / f"gcpr_seed_{seed}.pt",
            formal=True,
        )
    for ablation in pipeline.ABLATIONS:
        for seed in pipeline.SEEDS:
            _write_formal_checkpoint(
                tmp_path / "results" / "ablations" / ablation / f"gcpr_seed_{seed}.pt",
                formal=True,
            )
    assert audit.has_formal_checkpoint_files(tmp_path)
    assert audit.has_ablation_checkpoint_files(tmp_path)

    _write_formal_checkpoint(
        tmp_path / "results" / "checkpoints" / f"gcpr_seed_{pipeline.SEEDS[0]}.pt",
        formal=False,
    )
    assert not audit.has_formal_checkpoint_files(tmp_path)
    _write_formal_checkpoint(
        tmp_path / "results" / "checkpoints" / f"gcpr_seed_{pipeline.SEEDS[0]}.pt",
        formal=True,
    )

    _write_formal_checkpoint(
        tmp_path
        / "results"
        / "ablations"
        / pipeline.ABLATIONS[0]
        / f"gcpr_seed_{pipeline.SEEDS[0]}.pt",
        formal=False,
    )
    assert not audit.has_ablation_checkpoint_files(tmp_path)


def test_evaluate_synthetic_outputs_formal_metric_contract(tmp_path):
    evaluate = load_script("evaluate")
    model = GeometryConditionedDoANet(max_sources=3, hidden_dim=8)
    checkpoint = {
        "model_state": model.state_dict(),
        "model": {"max_sources": 3, "hidden_dim": 8, "use_geometry": True},
        "seed": 20260807,
        "config": {
            "simulation": {
                "batch_size": 1,
                "sensors": 4,
                "sensor_counts": [4],
                "geometry_kinds": ["ula"],
                "evaluation_geometry_kinds": ["ula"],
                "frequencies": 2,
                "snapshots": 8,
                "max_sources": 2,
                "min_snr_db": -5.0,
                "max_snr_db": 0.0,
                "min_frequency_hz": 500.0,
                "max_frequency_hz": 1000.0,
                "aperture_m": 0.20,
                "propagation_speed_m_s": 343.0,
                "synthetic_stress_scenarios": [
                    {"name": "nominal", "overrides": {}},
                    {"name": "dropout", "overrides": {"sensor_dropout_prob": 0.25}},
                ],
            }
        },
    }
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    output = tmp_path / "evaluation"
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "evaluate.py",
            "--checkpoint",
            str(checkpoint_path),
            "--output",
            str(output),
            "--synthetic-batches",
            "1",
            "--device",
            "cpu",
            "--method-label",
            "full",
        ]
        evaluate.main()
    finally:
        sys.argv = original
    frame = pd.read_csv(output / "synthetic_frame_metrics.csv")
    required = {
        "method",
        "training_seed",
        "recording_id",
        "frame_id",
        "refinement_steps",
        "ospa_deg",
        "angular_error_deg",
        "acc5",
        "acc10",
        "existence_brier",
        "existence_ece",
        "latency_ms",
        "predicted_count",
        "target_count",
        "synthetic_scenario",
    }
    assert required.issubset(frame.columns)
    assert set(frame["synthetic_scenario"]) == {"nominal", "dropout"}
    assert set(frame["refinement_steps"]) == {0, 3}
    assert set(frame["method"]) == {"full"}
    assert set(frame["training_seed"]) == {20260807}
    with (output / "summary.json").open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    assert {
        "mean_angular_error_deg",
        "median_angular_error_deg",
        "acc5",
        "acc10",
        "existence_brier",
        "existence_ece",
    }.issubset(
        summary["synthetic"]["3"]
    )
    assert "exact_accuracy" in summary["synthetic"]["3"]["source_count"]
    assert set(summary["synthetic"]["3"]["scenarios"]) == {"nominal", "dropout"}


def test_evaluate_synthetic_caps_sources_to_model_capacity(tmp_path):
    evaluate = load_script("evaluate")
    model = GeometryConditionedDoANet(max_sources=2, hidden_dim=8)
    checkpoint = {
        "model_state": model.state_dict(),
        "model": {"max_sources": 2, "hidden_dim": 8, "use_geometry": True},
        "seed": 20260807,
        "config": {
            "simulation": {
                "batch_size": 1,
                "sensors": 4,
                "sensor_counts": [4],
                "geometry_kinds": ["ula"],
                "evaluation_geometry_kinds": ["ula"],
                "frequencies": 2,
                "snapshots": 8,
                "max_sources": 3,
                "min_snr_db": -5.0,
                "max_snr_db": 0.0,
                "min_frequency_hz": 500.0,
                "max_frequency_hz": 1000.0,
                "aperture_m": 0.20,
                "propagation_speed_m_s": 343.0,
                "synthetic_stress_scenarios": [
                    {"name": "overridden", "overrides": {"max_sources": 4}},
                ],
            }
        },
    }
    frame = evaluate.evaluate_synthetic(
        model,
        checkpoint,
        torch.device("cpu"),
        batches=3,
    )
    assert frame["target_count"].max() <= model.max_sources
    assert set(frame["synthetic_scenario"]) == {"overridden"}


def test_frame_rows_refinement_runs_without_gradients(monkeypatch):
    evaluate = load_script("evaluate")
    observed = {}

    class FakeModel:
        def __call__(self, csm, positions_m, frequencies_hz, sensor_mask, speed):
            return DoAPrediction(
                existence_logits=torch.tensor([[10.0, -10.0]], requires_grad=True),
                directions=torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], requires_grad=True),
                source_power=torch.ones(1, 1, 2, requires_grad=True),
                noise_power=torch.ones(1, 1, requires_grad=True),
            )

    def fake_refine(prediction, batch, steps):
        observed["grad_enabled"] = torch.is_grad_enabled()
        return prediction

    monkeypatch.setattr(evaluate, "refine_directions", fake_refine)
    batch = DoABatch(
        csm=torch.eye(2, dtype=torch.complex64).reshape(1, 1, 2, 2),
        positions_m=torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        frequencies_hz=torch.tensor([1000.0]),
        sensor_mask=torch.ones(1, 2, dtype=torch.bool),
        target_directions=torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
        target_mask=torch.tensor([[True, False]]),
    )
    rows = evaluate.frame_rows(
        FakeModel(),
        batch,
        ["recording"],
        ["frame"],
        [1],
        refinement_steps=3,
        arrays=["dummy"],
    )
    assert observed["grad_enabled"] is False
    assert len(rows) == 1


def test_evaluate_locata_archives_incompatible_resume_csv(tmp_path, monkeypatch):
    evaluate = load_script("evaluate")
    from gcpr_doa.types import DoAPrediction

    class FakeRecord:
        recording_id = "eval/task1/recording1/dummy"
        split = "eval"

    class FakeLoaded:
        required_times = [1.0]

    class FakeDataset:
        def __init__(self, records, max_sources):
            self.records = [FakeRecord()]
            self.frames = [(0, 0)]
            self._frame_cache = {}

        def __len__(self):
            return 1

        def _load(self, record):
            return FakeLoaded()

        def __getitem__(self, index):
            return {
                "csm": torch.eye(2, dtype=torch.complex64).unsqueeze(0),
                "positions_m": torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
                "frequencies_hz": torch.tensor([1000.0]),
                "sensor_mask": torch.ones(2, dtype=torch.bool),
                "target_directions": torch.tensor(
                    [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                ),
                "target_mask": torch.tensor([True, False, False]),
                "recording_id": "eval/task1/recording1/dummy",
                "array": "dummy",
                "split": "eval",
                "timestamp": 1.0,
                "task": 1,
            }

    class FakeModel:
        max_sources = 3

        def __call__(self, csm, positions_m, frequencies_hz, sensor_mask, speed):
            return DoAPrediction(
                existence_logits=torch.tensor([[10.0, -10.0, -10.0]]),
                directions=torch.tensor(
                    [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
                ),
                source_power=torch.ones(1, 1, 3),
                noise_power=torch.ones(1, 1),
            )

    monkeypatch.setattr(evaluate, "discover_locata_records", lambda *args, **kwargs: [FakeRecord()])
    monkeypatch.setattr(evaluate, "LocataFrameDataset", FakeDataset)
    output = tmp_path / "locata_frame_metrics.csv"
    pd.DataFrame(
        [
            {
                "recording_id": "old",
                "frame_id": "old",
                "refinement_steps": 0,
                "ospa_deg": 1.0,
            }
        ]
    ).to_csv(output, index=False)
    frame = evaluate.evaluate_locata(
        FakeModel(),
        tmp_path,
        torch.device("cpu"),
        batch_size=1,
        max_batches=1,
        max_records=None,
        arrays=("dummy",),
        tasks=(1,),
        output_path=output,
        method_label="full",
        training_seed=20260807,
    )
    legacy = list(tmp_path.glob("locata_frame_metrics.legacy_*.csv"))
    assert len(legacy) == 1
    assert {"source_acc5", "loc_f1_5", "existence_brier"}.issubset(frame.columns)
    assert set(frame["array"]) == {"dummy"}


def test_profile_efficiency_outputs_formal_contract(tmp_path):
    profiler = load_script("profile_efficiency")
    model = GeometryConditionedDoANet(max_sources=2, hidden_dim=8)
    checkpoint = {
        "model_state": model.state_dict(),
        "model": {"max_sources": 2, "hidden_dim": 8, "use_geometry": True},
        "config": {
            "simulation": {
                "batch_size": 1,
                "sensors": 4,
                "sensor_counts": [4],
                "geometry_kinds": ["ula"],
                "frequencies": 2,
                "snapshots": 8,
                "max_sources": 1,
                "min_snr_db": -5.0,
                "max_snr_db": 0.0,
                "min_frequency_hz": 500.0,
                "max_frequency_hz": 1000.0,
                "aperture_m": 0.20,
                "propagation_speed_m_s": 343.0,
            }
        },
    }
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    output = tmp_path / "efficiency_summary.json"
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "profile_efficiency.py",
            "--checkpoint",
            str(checkpoint_path),
            "--output",
            str(output),
            "--device",
            "cpu",
            "--warmups",
            "1",
            "--runs",
            "2",
        ]
        profiler.main()
    finally:
        sys.argv = original
    values = json.loads(output.read_text(encoding="utf-8"))
    assert values["parameter_count"] > 0
    assert values["trainable_parameter_count"] == values["parameter_count"]
    assert values["estimated_forward_flops"] > 0
    assert values["flop_estimate_scope"] == "model_forward_batch1_linear_layers_only"
    assert values["profiles"][0]["device"] == "cpu"
    assert values["profiles"][0]["mean_latency_ms"] >= 0


def test_profile_efficiency_flop_estimate_is_positive():
    profiler = load_script("profile_efficiency")
    model = GeometryConditionedDoANet(max_sources=2, hidden_dim=8)
    config = profiler.SimulationConfig(
        batch_size=1,
        sensors=4,
        frequencies=2,
        snapshots=8,
        max_sources=1,
    )
    assert profiler.estimate_forward_flops(model, config) > 0


def test_analyze_failures_outputs_formal_contract(tmp_path):
    analyzer = load_script("analyze_failures")
    full = tmp_path / "full.csv"
    pd.DataFrame(
        [
            {
                "method": "full",
                "training_seed": 20260807,
                "recording_id": "rec_a",
                "frame_id": "rec_a/0",
                "array": "benchmark2",
                "task": 1,
                "refinement_steps": 3,
                "ospa_deg": 1.0,
                "predicted_count": 1,
                "target_count": 1,
                "angular_error_deg": 1.0,
                "latency_ms": 1.0,
            },
            {
                "method": "full",
                "training_seed": 20260807,
                "recording_id": "rec_b",
                "frame_id": "rec_b/0",
                "array": "dicit",
                "task": 3,
                "refinement_steps": 3,
                "ospa_deg": 10.0,
                "predicted_count": 1,
                "target_count": 2,
                "angular_error_deg": 10.0,
                "latency_ms": 1.0,
            },
        ]
    ).to_csv(full, index=False)
    synthetic = tmp_path / "synthetic.csv"
    pd.DataFrame(
        [
            {
                "synthetic_scenario": "nominal",
                "recording_id": "syn_a",
                "frame_id": "syn_a/0",
                "refinement_steps": 3,
                "ospa_deg": 2.0,
                "predicted_count": 1,
                "target_count": 1,
                "angular_error_deg": 2.0,
            },
            {
                "synthetic_scenario": "dropout",
                "recording_id": "syn_b",
                "frame_id": "syn_b/0",
                "refinement_steps": 3,
                "ospa_deg": 12.0,
                "predicted_count": 1,
                "target_count": 2,
                "angular_error_deg": 12.0,
            },
        ]
    ).to_csv(synthetic, index=False)
    output = tmp_path / "failure_analysis.json"
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "analyze_failures.py",
            "--full",
            str(full),
            "--synthetic",
            str(synthetic),
            "--output",
            str(output),
            "--top-n",
            "1",
        ]
        analyzer.main()
    finally:
        sys.argv = original
    values = json.loads(output.read_text(encoding="utf-8"))
    assert values["worst_recordings"][0]["recording_id"] == "rec_b"
    assert values["arrays"][0]["array"] == "dicit"
    assert values["tasks"][0]["task"] == 3
    assert values["source_count_error_rate"] == 0.5
    assert values["tail_frames"]
    assert values["synthetic_stress"]["scenarios"][0]["synthetic_scenario"] == "dropout"
    assert values["synthetic_stress"]["worst_stress_frames"][0]["frame_id"] == "syn_b/0"


def test_write_environment_snapshot_outputs_formal_contract(tmp_path):
    writer = load_script("write_environment_snapshot")
    output = tmp_path / "environment_snapshot.json"
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "write_environment_snapshot.py",
            "--project",
            str(tmp_path),
            "--locata-root",
            str(tmp_path / "locata"),
            "--output",
            str(output),
        ]
        writer.main()
    finally:
        sys.argv = original
    values = json.loads(output.read_text(encoding="utf-8"))
    assert values["schema_version"] == "2026-08-08"
    assert "python" in values
    assert "torch" in values
    assert "thread_environment" in values
    assert values["git"]["available"] is False


def test_fetch_external_baselines_writes_schema_manifest(tmp_path, monkeypatch):
    fetcher = load_script("fetch_external_baselines")
    config = tmp_path / "external_baselines.yaml"
    output = tmp_path / "external"
    config.write_text(
        yaml.safe_dump(
            {
                "baselines": [
                    {
                        "name": "BaselineA",
                        "repository": "https://example.test/repo.git",
                        "commit": "abc123",
                        "scope": "ULA compatible subset only",
                        "license_status": "do not redistribute",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_run(command, cwd=None):
        if command[:2] == ["git", "clone"]:
            Path(command[-1]).mkdir(parents=True, exist_ok=True)
            return ""
        if command[:3] == ["git", "rev-parse", "HEAD"]:
            return "abc123"
        return ""

    monkeypatch.setattr(fetcher, "run", fake_run)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "fetch_external_baselines.py",
            "--config",
            str(config),
            "--output",
            str(output),
        ]
        fetcher.main()
    finally:
        sys.argv = original
    manifest = json.loads((output / "external_baselines_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "2026-08-08"
    assert manifest["baselines"][0]["verified_commit"] == "abc123"


def test_evaluate_baselines_outputs_audit_contract(tmp_path):
    evaluate_baselines = load_script("evaluate_baselines")
    config = {
        "model": {"max_sources": 2},
        "simulation": {
            "batch_size": 1,
            "sensors": 4,
            "sensor_counts": [4],
            "geometry_kinds": ["ula"],
            "evaluation_geometry_kinds": ["ula"],
            "frequencies": 2,
            "snapshots": 8,
            "max_sources": 1,
            "min_snr_db": -5.0,
            "max_snr_db": 0.0,
            "min_frequency_hz": 500.0,
            "max_frequency_hz": 1000.0,
            "aperture_m": 0.20,
            "propagation_speed_m_s": 343.0,
            "synthetic_stress_scenarios": [
                {"name": "nominal", "overrides": {}},
                {"name": "jitter", "overrides": {"sensor_position_jitter_m": 0.001}},
            ],
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "baselines"
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "evaluate_baselines.py",
            "--config",
            str(config_path),
            "--output",
            str(output),
            "--synthetic-batches",
            "1",
            "--azimuth-points",
            "7",
            "--elevation-points",
            "3",
            "--device",
            "cpu",
        ]
        evaluate_baselines.main()
    finally:
        sys.argv = original
    frame = pd.read_csv(output / "baseline_frame_metrics.csv")
    assert {
        "method",
        "array",
        "recording_id",
        "frame_id",
        "source_count_mode",
        "oracle_source_count",
        "predicted_count",
        "target_count",
        "synthetic_scenario",
        "ospa_deg",
        "angular_error_deg",
        "acc5",
        "acc10",
        "latency_ms",
    }.issubset(frame.columns)
    assert set(frame["synthetic_scenario"]) == {"nominal", "jitter"}
    assert set(frame["source_count_mode"]) == {"oracle", "estimated"}
    assert set(frame["oracle_source_count"]) == {True, False}
    with (output / "baseline_summary.json").open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    expected = {
        f"{method}_{mode}"
        for method in ("srp_phat", "music", "norm_music", "sbl")
        for mode in ("oracle", "estimated")
    }
    assert expected.issubset(summary)
    assert {
        "mean_angular_error_deg",
        "median_angular_error_deg",
        "acc5",
        "acc10",
        "source_count",
    }.issubset(summary["srp_phat_oracle"])
    assert "exact_accuracy" in summary["srp_phat_oracle"]["source_count"]
    assert set(summary["srp_phat_oracle"]["scenarios"]) == {"nominal", "jitter"}


def test_aggregate_formal_outputs_populate_ready_ablation_summary(tmp_path):
    aggregate = load_script("aggregate_formal")
    rows = []
    for seed in (20260807, 20260808):
        for recording in ("rec_a", "rec_b"):
            for frame in (0, 1):
                frame_id = f"{recording}/{frame}"
                rows.append(
                    {
                        "method": "full",
                        "training_seed": seed,
                        "recording_id": recording,
                        "frame_id": frame_id,
                        "refinement_steps": 3,
                        "ospa_deg": 1.0,
                    }
                )
                for method, value in (
                    ("no_geometry", 2.0),
                    ("no_reconstruction", 3.0),
                    ("fixed_k2", 4.0),
                ):
                    rows.append(
                        {
                            "method": method,
                            "training_seed": seed,
                            "recording_id": recording,
                            "frame_id": frame_id,
                            "refinement_steps": 3,
                            "ospa_deg": value,
                        }
                    )
    input_path = tmp_path / "ablation_metrics.csv"
    output_path = tmp_path / "paired_ablation_summary.csv"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "aggregate_formal.py",
            "--input",
            str(input_path),
            "--reference",
            "full",
            "--comparators",
            "no_geometry",
            "no_reconstruction",
            "fixed_k2",
            "--draws",
            "100",
            "--output",
            str(output_path),
        ]
        aggregate.main()
    finally:
        sys.argv = original
    summary = pd.read_csv(output_path)
    required = {
        "reference",
        "comparator",
        "difference_reference_minus_comparator_deg",
        "ci95_low_deg",
        "ci95_high_deg",
        "bootstrap_p_value",
        "holm_adjusted_p_value",
        "holm_family_size",
        "training_seeds",
        "paired_frames",
    }
    assert required.issubset(summary.columns)
    assert set(summary["comparator"]) == {
        "no_geometry",
        "no_reconstruction",
        "fixed_k2",
    }


def test_experiment_status_requires_generated_result_text_for_ablation_gate(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    status = load_script("experiment_status")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    assert status.has_ablations(tmp_path)
    (tmp_path / "manuscript" / "generated_results_text.tex").unlink()
    assert not status.has_ablations(tmp_path)
    (tmp_path / "manuscript" / "generated_results_text.tex").write_text("", encoding="utf-8")
    assert not status.has_ablations(tmp_path)
    (tmp_path / "manuscript" / "generated_results_text.tex").write_text(
        "[Insert audited results.]",
        encoding="utf-8",
    )
    assert not status.has_ablations(tmp_path)


def test_audit_accepts_complete_formal_full_results(tmp_path):
    audit = load_script("audit_submission")
    evaluation = tmp_path / "results" / "evaluation"
    formal = tmp_path / "results" / "formal"
    evaluation.mkdir(parents=True)
    formal.mkdir(parents=True)
    (evaluation / "summary.json").write_text("{}", encoding="utf-8")
    rows = []
    for seed in audit.SEEDS:
        for array in ("benchmark2", "dicit", "eigenmike", "dummy"):
            for steps in (0, 3):
                rows.append(
                    {
                        "method": "full",
                        "training_seed": seed,
                        "recording_id": f"eval/task1/recording1/{array}",
                        "frame_id": f"eval/task1/recording1/{array}/{seed}/{steps}",
                        "array": array,
                        "refinement_steps": steps,
                        "ospa_deg": 1.0,
                        "predicted_count": 1,
                        "target_count": 1,
                        "angular_error_deg": 1.0,
                        "acc5": 1.0,
                        "acc10": 1.0,
                        "existence_brier": 0.01,
                        "existence_ece": 0.05,
                        "latency_ms": 1.0,
                    }
                )
    pd.DataFrame(rows).to_csv(formal / "full.csv", index=False)
    assert audit.has_formal_full_results(tmp_path)


def test_audit_rejects_duplicate_or_nonfinite_formal_full_results(tmp_path):
    audit = load_script("audit_submission")
    evaluation = tmp_path / "results" / "evaluation"
    formal = tmp_path / "results" / "formal"
    evaluation.mkdir(parents=True)
    formal.mkdir(parents=True)
    (evaluation / "summary.json").write_text("{}", encoding="utf-8")
    rows = []
    for seed in audit.SEEDS:
        for array in ("benchmark2", "dicit", "eigenmike", "dummy"):
            for steps in (0, 3):
                rows.append(
                    {
                        "method": "full",
                        "training_seed": seed,
                        "recording_id": f"eval/task1/recording1/{array}",
                        "frame_id": f"eval/task1/recording1/{array}/{seed}/{steps}",
                        "array": array,
                        "refinement_steps": steps,
                        "ospa_deg": 1.0,
                        "predicted_count": 1,
                        "target_count": 1,
                        "angular_error_deg": 1.0,
                        "acc5": 1.0,
                        "acc10": 1.0,
                        "existence_brier": 0.01,
                        "existence_ece": 0.05,
                        "latency_ms": 1.0,
                    }
                )
    duplicate = pd.DataFrame([*rows, rows[0]])
    duplicate.to_csv(formal / "full.csv", index=False)
    assert not audit.has_formal_full_results(tmp_path)
    frame = pd.DataFrame(rows)
    frame.loc[0, "latency_ms"] = float("nan")
    frame.to_csv(formal / "full.csv", index=False)
    assert not audit.has_formal_full_results(tmp_path)


def test_audit_and_status_reject_bad_classical_baseline_frames(tmp_path):
    pipeline = load_script("run_formal_pipeline")
    audit = load_script("audit_submission")
    status = load_script("experiment_status")
    _write_complete_experiment_outputs(tmp_path, pipeline)
    assert audit.has_classical_baseline_summary(tmp_path)
    assert status.has_baselines(tmp_path)

    baseline = tmp_path / "results" / "baselines" / "baseline_frame_metrics.csv"
    frame = pd.read_csv(baseline)
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    duplicate.to_csv(baseline, index=False)
    assert not audit.has_classical_baseline_summary(tmp_path)
    assert not status.has_baselines(tmp_path)

    _write_complete_experiment_outputs(tmp_path, pipeline)
    frame = pd.read_csv(baseline)
    oracle_index = frame.index[frame["source_count_mode"] == "oracle"][0]
    frame.loc[oracle_index, "oracle_source_count"] = False
    frame.to_csv(baseline, index=False)
    assert not audit.has_classical_baseline_summary(tmp_path)
    assert not status.has_baselines(tmp_path)

    _write_complete_experiment_outputs(tmp_path, pipeline)
    frame = pd.read_csv(baseline)
    frame.loc[0, "ospa_deg"] = float("inf")
    frame.to_csv(baseline, index=False)
    assert not audit.has_classical_baseline_summary(tmp_path)
    assert not status.has_baselines(tmp_path)


def test_audit_validates_external_baselines_manifest_against_config(tmp_path):
    audit = load_script("audit_submission")
    config = tmp_path / "external_baselines.yaml"
    repo = tmp_path / "repo"
    repo.mkdir()
    config.write_text(
        yaml.safe_dump(
            {
                "baselines": [
                    {
                        "name": "BaselineA",
                        "repository": "https://example.test/repo.git",
                        "commit": "abc123",
                        "scope": "ULA compatible subset only",
                        "license_status": "do not redistribute",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    root = tmp_path / "external"
    root.mkdir()
    manifest = {
        "schema_version": "2026-08-08",
        "baselines": [
            {
                "name": "BaselineA",
                "repository": "https://example.test/repo.git",
                "commit": "abc123",
                "verified_commit": "abc123",
                "scope": "ULA compatible subset only",
                "license_status": "do not redistribute",
                "path": str(repo),
            }
        ],
    }
    (root / "external_baselines_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    assert audit.has_external_baselines_manifest(root, config)
    manifest["baselines"][0]["verified_commit"] = "wrong"
    (root / "external_baselines_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    assert not audit.has_external_baselines_manifest(root, config)


def test_formal_pipeline_fetches_external_baselines_when_manifest_invalid(tmp_path, capsys):
    pipeline = load_script("run_formal_pipeline")
    external = tmp_path / "external"
    external.mkdir()
    (external / "external_baselines_manifest.json").write_text(
        json.dumps({"schema_version": "2026-08-08", "baselines": []}),
        encoding="utf-8",
    )
    import sys

    original = sys.argv
    try:
        sys.argv = [
            "run_formal_pipeline.py",
            "--project",
            str(tmp_path),
            "--config",
            str(Path.cwd() / "configs" / "tsp_protocol.yaml"),
            "--locata-root",
            str(tmp_path / "locata"),
            "--external-baselines-root",
            str(external),
            "--device",
            "cpu",
            "--dry-run",
            "--skip-training",
            "--skip-ablations",
            "--skip-baselines",
            "--experiments-only",
        ]
        pipeline.main()
    finally:
        sys.argv = original
    output = capsys.readouterr().out
    assert "scripts/fetch_external_baselines.py" in output
    assert str(external) in output


def test_audit_requires_all_ablation_comparators(tmp_path):
    audit = load_script("audit_submission")
    formal = tmp_path / "results" / "formal"
    manuscript = tmp_path / "manuscript"
    formal.mkdir(parents=True)
    manuscript.mkdir()
    (manuscript / "generated_results_tables.tex").write_text("% generated", encoding="utf-8")
    (manuscript / "generated_results_text.tex").write_text("% generated", encoding="utf-8")
    pd.DataFrame(
        [
            {
                "reference": "full",
                "comparator": "no_geometry",
                "difference_reference_minus_comparator_deg": -1.0,
                "ci95_low_deg": -2.0,
                "ci95_high_deg": 0.0,
                "bootstrap_p_value": 0.01,
                "holm_adjusted_p_value": 0.01,
                "holm_family_size": 1,
                "training_seeds": 5,
                "paired_frames": 10,
            }
        ]
    ).to_csv(formal / "paired_ablation_summary.csv", index=False)
    assert not audit.has_paired_ablation_summary(tmp_path)

    pd.DataFrame(
        [
            {
                "reference": "full",
                "comparator": comparator,
                "difference_reference_minus_comparator_deg": -1.0,
                "ci95_low_deg": -2.0,
                "ci95_high_deg": 0.0,
                "bootstrap_p_value": 0.01,
                "holm_adjusted_p_value": 0.01,
                "holm_family_size": 3,
                "training_seeds": 5,
                "paired_frames": 10,
            }
            for comparator in audit.ABLATION_COMPARATORS
        ]
    ).to_csv(formal / "paired_ablation_summary.csv", index=False)
    (manuscript / "generated_results_text.tex").unlink()
    assert not audit.has_paired_ablation_summary(tmp_path)
    (manuscript / "generated_results_text.tex").write_text("", encoding="utf-8")
    assert not audit.has_paired_ablation_summary(tmp_path)
    (manuscript / "generated_results_text.tex").write_text(
        "[Insert audited results.]",
        encoding="utf-8",
    )
    assert not audit.has_paired_ablation_summary(tmp_path)
    (manuscript / "generated_results_text.tex").write_text("% generated", encoding="utf-8")
    assert audit.has_paired_ablation_summary(tmp_path)
