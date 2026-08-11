from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_MARKERS = (
    "[Insert",
    "[Author",
    "[condition",
    "[value",
    "Populate only after",
    "must be completed",
    "must be written only after",
)


def assert_clean_generated(path: Path, label: str, missing_message: str) -> None:
    if not path.exists():
        raise SystemExit(f"{missing_message}: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise SystemExit(f"{label} is empty: {path}")
    markers = [marker for marker in FORBIDDEN_MARKERS if marker in text]
    if markers:
        raise SystemExit(f"{label} still contains placeholders: {markers}")


def assert_final_source(source: Path, generated_tables: Path, generated_text: Path | None = None) -> None:
    if not source.exists():
        raise SystemExit(f"manuscript source is missing: {source}")
    assert_clean_generated(
        generated_tables,
        "generated result tables",
        "generated result tables are missing",
    )
    if generated_text is not None:
        assert_clean_generated(
            generated_text,
            "generated result text",
            "generated result text is missing",
        )
    text = source.read_text(encoding="utf-8")
    markers = [marker for marker in FORBIDDEN_MARKERS if marker in text]
    if markers:
        raise SystemExit(f"manuscript still contains placeholders: {markers}")


def command_path(path: Path, project: Path) -> str:
    try:
        return path.relative_to(project).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the final audited manuscript PDF.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=ROOT / "manuscript" / "tsp_manuscript.tex")
    parser.add_argument("--output", type=Path, default=ROOT / "manuscript" / "tsp_manuscript.pdf")
    args = parser.parse_args()
    project = args.project.resolve()
    source = args.source.resolve()
    output = args.output.resolve()
    generated_tables = project / "manuscript" / "generated_results_tables.tex"
    generated_text = project / "manuscript" / "generated_results_text.tex"
    assert_final_source(source, generated_tables, generated_text)
    work = project / "results" / "tex_final"
    work.mkdir(parents=True, exist_ok=True)
    jobname = output.stem
    command = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-output-directory",
        command_path(work, project),
        "-jobname",
        jobname,
        command_path(source, project),
    ]
    subprocess.run(command, cwd=project, check=True)
    rendered = work / f"{jobname}.pdf"
    if not rendered.exists():
        raise SystemExit(f"rendered PDF is missing: {rendered}")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rendered, output)
    print(output)


if __name__ == "__main__":
    main()
