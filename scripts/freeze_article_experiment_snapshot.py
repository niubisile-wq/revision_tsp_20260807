from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_STEM = "frozen_article_experiment_snapshot_20260811"

KEY_ARTIFACTS = (
    "results/formal/experiments_complete.json",
    "results/formal/frozen_results_manifest.json",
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
    "results/baselines/baseline_summary.json",
    "results/experiment_status.json",
    "results/current_status.json",
    "results/current_status.md",
    "results/submission_readiness.json",
    "manuscript/generated_results_text.tex",
    "manuscript/generated_results_tables.tex",
    "manuscript/tsp_manuscript.tex",
    "manuscript/tsp_manuscript.pdf",
    "results/tex_final/tsp_manuscript.pdf",
    "manuscript/sensors_mdpi_template/sensors_pure_template/sensors_gcpr_doa_sensors_draft.tex",
    "manuscript/sensors_mdpi_template/sensors_pure_template/sensors_gcpr_doa_sensors_draft.pdf",
    "manuscript/sensors_mdpi_template/sensors_pure_template/sensors_gcpr_doa_sensors_draft.log",
    "manuscript/sensors_mdpi_template/sensors_pure_template/sensors_gcpr_doa_sensors_draft_source.zip",
    "manuscript/sensors_mdpi_template/sensors_pure_template/generated_results_text.tex",
    "manuscript/sensors_mdpi_template/sensors_pure_template/generated_results_tables.tex",
)


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    return value if isinstance(value, dict) else {}


def read_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def artifact_entry(project: Path, relative: str) -> dict[str, object]:
    path = project / relative
    entry: dict[str, object] = {"path": relative, "exists": path.is_file()}
    if path.is_file():
        stat = path.stat()
        entry.update(
            {
                "bytes": stat.st_size,
                "last_write_time": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                "sha256": sha256(path),
            }
        )
    return entry


def tex_metadata(path: Path) -> dict[str, object]:
    text = read_text(path)
    title_match = re.search(r"\\Title\{([^{}]+)\}", text)
    author_match = re.search(r"\\Author\{([^{}]+)\}", text)
    class_match = re.search(r"\\documentclass\[([^\]]+)\]\{([^{}]+)\}", text)
    sections = re.findall(r"\\section\{([^{}]+)\}", text)
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "title": title_match.group(1) if title_match else None,
        "author": author_match.group(1) if author_match else None,
        "documentclass": (
            {"options": class_match.group(1), "class": class_match.group(2)}
            if class_match
            else None
        ),
        "sections": sections,
        "contains_generated_results_text": "generated_results_text.tex" in text,
        "contains_generated_results_tables": "generated_results_tables.tex" in text,
    }


def log_status(path: Path) -> dict[str, object]:
    text = read_text(path)
    output_match = re.search(r"Output written on .*\(([^)]+)\)\.", text)
    lines = text.splitlines()
    fatal_count = sum(1 for line in lines if re.search(r"Fatal error|Emergency stop", line, re.IGNORECASE))
    error_count = sum(
        1
        for line in lines
        if "infwarerr" not in line
        and re.search(r"(^|[^A-Za-z])Error([^A-Za-z]|$)|Undefined control sequence", line, re.IGNORECASE)
    )
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "compiled": bool(output_match),
        "output": output_match.group(1) if output_match else None,
        "counts": {
            "fatal": fatal_count,
            "error": error_count,
            "warning": len(re.findall(r"\bWarning\b", text, flags=re.IGNORECASE)),
            "overfull": len(re.findall(r"Overfull \\hbox", text, flags=re.IGNORECASE)),
            "underfull": len(re.findall(r"Underfull \\hbox", text, flags=re.IGNORECASE)),
        },
    }


def zip_status(path: Path) -> dict[str, object]:
    status: dict[str, object] = {"path": path.relative_to(ROOT).as_posix(), "exists": path.is_file()}
    if not path.is_file():
        return status
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        status.update(
            {
                "entries": len(entries),
                "total_uncompressed_bytes": sum(info.file_size for info in entries),
                "top_level_files": sorted(info.filename for info in entries if "/" not in info.filename.rstrip("/")),
            }
        )
    return status


def sanitize(value: object, key_name: str = "") -> object:
    if isinstance(value, dict):
        return {str(key): sanitize(item, str(key)) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item, key_name) for item in value]
    if isinstance(value, str):
        cleaned = "".join(char for char in value if char >= " " or char in "\n\t")
        if key_name in {"path", "project", "locata_root", "checked_path"}:
            return cleaned.replace("\\", "/")
        return cleaned
    return value


def build_snapshot(project: Path) -> dict[str, object]:
    experiment_status = load_json(project / "results" / "experiment_status.json")
    current_status = load_json(project / "results" / "current_status.json")
    submission_readiness = load_json(project / "results" / "submission_readiness.json")
    experiments_complete = load_json(project / "results" / "formal" / "experiments_complete.json")
    results_text = read_text(project / "manuscript" / "generated_results_text.tex")
    sensors_tex = project / "manuscript" / "sensors_mdpi_template" / "sensors_pure_template" / "sensors_gcpr_doa_sensors_draft.tex"
    sensors_log = sensors_tex.with_suffix(".log")
    sensors_zip = sensors_tex.with_name("sensors_gcpr_doa_sensors_draft_source.zip")
    recent_article_files = []
    article_root = project / "manuscript" / "sensors_mdpi_template" / "sensors_pure_template"
    if article_root.is_dir():
        for path in sorted(article_root.rglob("*")):
            if path.is_file() and datetime.fromtimestamp(path.stat().st_mtime) >= datetime(2026, 8, 11):
                recent_article_files.append(artifact_entry(project, path.relative_to(project).as_posix()))
    return {
        "frozen": True,
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "2026-08-11 experiment and article progress snapshot",
        "project": "revision_tsp_20260807",
        "experiment": {
            "ready_for_experiment_delivery": experiment_status.get("ready_for_experiment_delivery"),
            "ready_for_writing_from_experiment_status": experiment_status.get("ready_for_writing"),
            "ready_for_writing_from_formal_status": current_status.get("ready_for_writing"),
            "experiments_complete": experiments_complete,
            "missing_checks": experiment_status.get("missing_checks", []),
            "post_experiment_missing_checks": experiment_status.get("post_experiment_missing_checks", []),
            "locata_total_progress": experiment_status.get("locata_total_progress"),
            "training_progress": current_status.get("training_progress"),
            "formal_outputs": current_status.get("formal_outputs"),
            "generated_results_text": results_text.strip(),
        },
        "article": {
            "latest_direction": "Sensors / MDPI migration draft",
            "tsp_submission_ready": submission_readiness.get("ready_for_tsp_submission"),
            "dsp_submission_ready": submission_readiness.get("ready_for_dsp_submission"),
            "submission_missing_checks": submission_readiness.get("missing_checks", []),
            "current_status_missing_checks": current_status.get("missing_checks", []),
            "sensors_draft": tex_metadata(sensors_tex),
            "sensors_compile": log_status(sensors_log),
            "sensors_source_zip": zip_status(sensors_zip),
            "recent_20260811_article_files": recent_article_files,
            "remaining_actions": current_status.get("remaining_actions", []),
        },
        "artifacts": [artifact_entry(project, relative) for relative in KEY_ARTIFACTS],
    }


def write_markdown(snapshot: dict[str, object], destination: Path) -> None:
    experiment = snapshot["experiment"]
    article = snapshot["article"]
    sensors = article["sensors_draft"]
    compile_status = article["sensors_compile"]
    zip_info = article["sensors_source_zip"]
    lines = [
        "# Frozen Article and Experiment Snapshot 2026-08-11",
        "",
        f"- Frozen at: {snapshot['frozen_at']}",
        f"- Project: `{snapshot['project']}`",
        f"- Purpose: {snapshot['purpose']}",
        "",
        "## Experiment Freeze",
        "",
        f"- Ready for experiment delivery: {experiment.get('ready_for_experiment_delivery')}",
        f"- Ready for writing, formal status: {experiment.get('ready_for_writing_from_formal_status')}",
        f"- Experiment missing checks: {experiment.get('missing_checks')}",
        f"- Post-experiment missing checks from experiment_status.py: {experiment.get('post_experiment_missing_checks')}",
        f"- LOCATA total progress: {experiment.get('locata_total_progress')}",
        f"- Experiments complete marker: {experiment.get('experiments_complete')}",
        "",
        "## Locked Result Text",
        "",
        str(experiment.get("generated_results_text", "")),
        "",
        "## Article Freeze",
        "",
        f"- Latest article direction: {article.get('latest_direction')}",
        f"- TSP submission ready: {article.get('tsp_submission_ready')}",
        f"- DSP submission ready: {article.get('dsp_submission_ready')}",
        f"- Submission missing checks: {article.get('submission_missing_checks')}",
        f"- Current status missing checks: {article.get('current_status_missing_checks')}",
        f"- Sensors title: {sensors.get('title')}",
        f"- Sensors author field: {sensors.get('author')}",
        f"- Sensors documentclass: {sensors.get('documentclass')}",
        f"- Sensors sections: {sensors.get('sections')}",
        f"- Sensors compile output: {compile_status.get('output')}",
        f"- Sensors compile counts: {compile_status.get('counts')}",
        f"- Sensors source zip entries: {zip_info.get('entries')}",
        "",
        "## Remaining Actions",
        "",
    ]
    for item in article.get("remaining_actions", []):
        lines.append(f"- [{item.get('owner')}] {item.get('id')}: {item.get('action')}")
    lines.extend(["", "## Frozen Artifacts", ""])
    for item in snapshot["artifacts"]:
        if item.get("exists"):
            lines.append(
                f"- `{item['path']}` | bytes={item['bytes']} | sha256={item['sha256']}"
            )
        else:
            lines.append(f"- `{item['path']}` | missing")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    project = ROOT
    destination_json = project / "results" / "formal" / f"{SNAPSHOT_STEM}.json"
    destination_md = project / "results" / "formal" / f"{SNAPSHOT_STEM}.md"
    snapshot = sanitize(build_snapshot(project))
    destination_json.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(snapshot, destination_md)
    print(destination_json)
    print(destination_md)


if __name__ == "__main__":
    main()
