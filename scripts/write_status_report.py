from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def value_at(mapping: dict[str, object], *keys: str, default: object = "") -> object:
    current: object = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def bool_text(value: object) -> str:
    return "yes" if value is True else "no"


def final_submission_ready(status: dict[str, object]) -> object:
    return status.get("ready_for_dsp_submission", status.get("ready_for_tsp_submission"))


def byte_size(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def part_remaining(status: dict[str, object], part: str) -> str:
    downloaded = value_at(status, "locata_progress", part, "bytes", default=None)
    target = value_at(status, "locata_progress", part, "target_bytes", default=None)
    if not isinstance(downloaded, int) or not isinstance(target, int):
        return "unknown"
    return byte_size(max(target - downloaded, 0))


def eta_timestamp(status: dict[str, object], generated_at: datetime) -> str:
    seconds = value_at(status, "download_rate", "eta_seconds", default=None)
    if not isinstance(seconds, int) or seconds <= 0:
        return "unknown"
    return (generated_at + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def gate_summary(status: dict[str, object]) -> list[str]:
    checks = status.get("checks", {})
    if not isinstance(checks, dict):
        checks = {}
    supporting = status.get("supporting_documents", {})
    if not isinstance(supporting, dict):
        supporting = {}
    decision = status.get("decision_inbox", {})
    if not isinstance(decision, dict):
        decision = {}
    summary = []
    if status.get("ready_for_experiment_delivery") is True:
        summary.append("Experiment delivery gate is satisfied.")
    elif not checks.get("locata_dataset_manifest"):
        summary.append("Experiment gate is waiting for verified LOCATA extraction and dataset manifest.")
    elif not checks.get("five_formal_checkpoint_files"):
        summary.append("Experiment gate is waiting for all five formal checkpoints.")
    elif not checks.get("synthetic_stress_summary", True):
        summary.append("Experiment gate is waiting for the formal synthetic stress-test summary.")
    elif not checks.get("locata_evaluation_summary", True):
        summary.append("Experiment gate is waiting for the formal LOCATA evaluation summary.")
    elif not checks.get("classical_baseline_summary", True):
        summary.append("Experiment gate is waiting for audited classical baseline outputs.")
    elif not checks.get("paired_ablation_summary", True):
        summary.append("Experiment gate is waiting for paired ablation outputs.")
    else:
        summary.append("Experiment gate is waiting for formal evaluation and aggregation outputs.")

    if status.get("ready_for_writing") is True:
        summary.append("DSP writing gate is satisfied; frozen formal result manifest is available.")
    elif status.get("ready_for_experiment_delivery") is True:
        summary.append("DSP writing gate is waiting for the frozen formal result manifest.")
    else:
        summary.append("DSP writing gate is waiting for audited formal experiments.")

    if final_submission_ready(status) is True:
        summary.append("Final submission gate is satisfied.")
    elif status.get("ready_for_experiment_delivery") is not True:
        summary.append("Final submission gate is waiting for completed audited experiments.")
    elif status.get("ready_for_writing") is not True:
        summary.append("Final submission gate is waiting for the frozen formal result manifest.")
    elif not checks.get("applied_sciences_decision_verbatim"):
        if decision.get("placeholder"):
            summary.append("Final submission gate is waiting for the real Applied Sciences decision text.")
        else:
            summary.append("Final submission gate is waiting for audit-ready Applied Sciences decision metadata.")
    elif not supporting.get("ready"):
        summary.append("Final submission gate is waiting for supporting documents without placeholders.")
    elif not checks.get("dsp_manuscript_render", checks.get("tsp_13_page_render")):
        summary.append("Final submission gate is waiting for the final manuscript render.")
    else:
        summary.append("Final submission gate is waiting for the final fail-closed audit.")
    return summary


def render_report(status: dict[str, object], generated_at: datetime | None = None) -> str:
    generated_at = generated_at or datetime.now()
    actions = status.get("remaining_actions", [])
    if not isinstance(actions, list):
        actions = []
    warnings = status.get("storage_warnings", [])
    if not isinstance(warnings, list):
        warnings = []
    background = status.get("background_processes", {})
    if not isinstance(background, dict):
        background = {}
    projection = status.get("storage_projection", {})
    if not isinstance(projection, dict):
        projection = {}
    trend = status.get("history_trend", {})
    if not isinstance(trend, dict):
        trend = {}
    watchdog_trend = status.get("watchdog_trend", {})
    if not isinstance(watchdog_trend, dict):
        watchdog_trend = {}
    training_progress = status.get("training_progress", {})
    if not isinstance(training_progress, dict):
        training_progress = {}

    lines = [
        "# Current submission progress",
        "",
        f"Generated: {generated_at.isoformat(timespec='seconds')}",
        "",
        "## Readiness",
        "",
        f"- Ready for experiment delivery: {bool_text(status.get('ready_for_experiment_delivery'))}",
        f"- Ready for DSP writing: {bool_text(status.get('ready_for_writing'))}",
        f"- Ready for final submission: {bool_text(final_submission_ready(status))}",
        f"- Experiments complete: {bool_text(value_at(status, 'experiments_complete', 'completed'))}",
        f"- Final pipeline complete: {bool_text(value_at(status, 'pipeline_complete', 'completed'))}",
        "",
        "## Gate summary",
        "",
        *[f"- {line}" for line in gate_summary(status)],
        "",
        "## Effective Protocol",
        "",
        f"- Ready: {bool_text(value_at(status, 'effective_protocol', 'ready'))}",
        f"- Fallback journal: {value_at(status, 'effective_protocol', 'fallback_journal', default='unknown')}",
        f"- Tasks: {value_at(status, 'effective_protocol', 'tasks', default='unknown')}",
        f"- Eval arrays: {value_at(status, 'effective_protocol', 'eval_arrays', default='unknown')}",
        "",
        "## LOCATA download",
        "",
        f"- Total progress: {value_at(status, 'locata_total_progress', 'percent', default=0)}%",
        f"- Downloaded: {value_at(status, 'locata_total_progress', 'downloaded', default='unknown')}",
        f"- Remaining: {value_at(status, 'locata_total_progress', 'remaining', default='unknown')}",
        f"- ETA hours: {value_at(status, 'download_rate', 'eta_hours', default='unknown')}",
        f"- Estimated completion: {eta_timestamp(status, generated_at)}",
        f"- Stage: {value_at(status, 'locata_stage', 'overall', default='unknown')}",
        f"- dev: {value_at(status, 'locata_progress', 'dev', 'percent', default=0)}%",
        f"- dev stage: {value_at(status, 'locata_stage', 'parts', 'dev', 'stage', default='unknown')}",
        f"- dev remaining: {part_remaining(status, 'dev')}",
        f"- eval: {value_at(status, 'locata_progress', 'eval', 'percent', default=0)}%",
        f"- eval stage: {value_at(status, 'locata_stage', 'parts', 'eval', 'stage', default='unknown')}",
        f"- eval remaining: {part_remaining(status, 'eval')}",
        f"- dev stalled: {bool_text(value_at(status, 'download_health', 'dev', 'stalled'))}",
        f"- eval stalled: {bool_text(value_at(status, 'download_health', 'eval', 'stalled'))}",
        "",
        "## Recent trend",
        "",
    ]
    if trend.get("available") is True:
        lines.extend(
            [
                f"- Window: {trend.get('window_seconds', 'unknown')} seconds",
                f"- Downloaded in window: {trend.get('downloaded_delta', 'unknown')}",
                f"- Rate: {trend.get('mb_per_second', 'unknown')} MB/s",
                f"- Progress delta: {trend.get('percent_delta', 'unknown')} percentage points",
            ]
        )
    else:
        lines.append(f"- Not available: {trend.get('reason', 'not enough history')}")
    lines.append("")
    lines.append("## Watchdog trend")
    lines.append("")
    if watchdog_trend.get("available") is True:
        lines.extend(
            [
                f"- Window: {watchdog_trend.get('window_seconds', 'unknown')} seconds",
                f"- Downloaded in window: {watchdog_trend.get('downloaded_delta', 'unknown')}",
                f"- Rate: {watchdog_trend.get('mb_per_second', 'unknown')} MB/s",
                f"- dev delta: {watchdog_trend.get('dev_delta', 'unknown')}",
                f"- eval delta: {watchdog_trend.get('eval_delta', 'unknown')}",
            ]
        )
    else:
        lines.append(f"- Not available: {watchdog_trend.get('reason', 'not enough samples')}")
    lines.extend(["", "## Training Progress", ""])
    if training_progress.get("available") is True:
        lines.extend(
            [
                f"- Seed: {training_progress.get('seed', 'unknown')}",
                f"- Stage: {training_progress.get('stage', 'unknown')}",
                f"- Epoch: {training_progress.get('epoch', 'unknown')}/{training_progress.get('epochs', 'unknown')}",
                f"- Step: {training_progress.get('step', 'unknown')}/{training_progress.get('steps', 'unknown')}",
                f"- Updated: {training_progress.get('timestamp', 'unknown')}",
            ]
        )
    else:
        lines.append(f"- Not available: {training_progress.get('reason', 'no training progress files')}")
    lines.extend(
        [
            "",
        "## Background processes",
        "",
        ]
    )
    if background.get("checked") is True:
        lines.append(f"- All required running: {bool_text(background.get('all_required_running'))}")
        lines.append(
            f"- Matching Python processes: {background.get('total_matching_python_processes', 0)}"
        )
        tasks = background.get("tasks", {})
        if isinstance(tasks, dict):
            for name, task in tasks.items():
                if not isinstance(task, dict):
                    continue
                lines.append(
                    f"- {name}: {bool_text(task.get('running'))} "
                    f"(count={task.get('count', 0)})"
                )
    else:
        reason = background.get("reason", "not checked")
        lines.append(f"- Not checked: {reason}")
    lines.extend(["", "## Remaining actions", ""])
    if actions:
        for action in actions:
            if not isinstance(action, dict):
                continue
            lines.append(
                f"- [{action.get('owner', 'unknown')}] {action.get('id', 'unknown')}: "
                f"{action.get('action', '')}"
            )
    else:
        lines.append("- None.")

    lines.extend(["", "## Storage projection", ""])
    if projection:
        lines.extend(
            [
                f"- Current free: {projection.get('current_free', 'unknown')}",
                "- Projected free after remaining downloads: "
                f"{projection.get('projected_free_after_download', 'unknown')}",
                "- Pipeline minimum after download expected to pass: "
                f"{bool_text(projection.get('pipeline_gate_expected_to_pass_after_download'))}",
                "- All-parts extract threshold currently met: "
                f"{bool_text(projection.get('all_parts_extract_threshold_currently_met'))}",
            ]
        )
        parts = projection.get("parts", {})
        if isinstance(parts, dict):
            for part, part_status in parts.items():
                if not isinstance(part_status, dict):
                    continue
                lines.append(
                    f"- {part} extract gate expected to pass: "
                    f"{bool_text(part_status.get('extract_gate_expected_to_pass'))} "
                    f"(after part download free={part_status.get('projected_free_after_part_download', 'unknown')}, "
                    f"required={part_status.get('required_extract_free', 'unknown')})"
                )
    else:
        lines.append("- Unknown.")

    lines.extend(["", "## Storage warnings", ""])
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a readable Markdown status report.")
    parser.add_argument("--status", type=Path, default=ROOT / "results" / "current_status.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "current_status.md")
    args = parser.parse_args()
    with args.status.open("r", encoding="utf-8-sig") as stream:
        status = json.load(stream)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(status), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
