from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcpr_doa.metrics import source_count_scores  # noqa: E402


def require(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"required formal result is missing: {path}")
    return path


def format_interval(values: dict[str, float]) -> str:
    return (
        f"{values['mean']:.2f} "
        f"[{values['ci95_low']:.2f}, {values['ci95_high']:.2f}]"
    )


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in text)


def summarize_full(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "method",
        "training_seed",
        "refinement_steps",
        "ospa_deg",
        "predicted_count",
        "target_count",
        "angular_error_deg",
        "latency_ms",
    }
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"full result columns missing: {sorted(missing)}")
    rows = []
    for steps, part in frame.groupby("refinement_steps"):
        source_count = source_count_scores(
            part["predicted_count"].to_numpy(), part["target_count"].to_numpy()
        )
        rows.append(
            {
                "method": "GCPR-DOA",
                "condition": f"LOCATA, refinement={int(steps)}",
                "ospa_deg": part["ospa_deg"].mean(),
                "mean_angular_error_deg": part["angular_error_deg"].dropna().mean(),
                "median_angular_error_deg": part["angular_error_deg"].dropna().median(),
                "p95_angular_error_deg": part["angular_error_deg"].dropna().quantile(0.95),
                "latency_ms": part["latency_ms"].mean(),
                "source_count_exact_accuracy": source_count["exact_accuracy"],
                "source_count_f1": source_count["f1"],
                "seeds": part["training_seed"].nunique(),
                "frames": len(part),
            }
        )
    return pd.DataFrame(rows).sort_values("condition")


def summarize_locata_strata(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "array",
        "task",
        "training_seed",
        "refinement_steps",
        "ospa_deg",
        "predicted_count",
        "target_count",
        "angular_error_deg",
        "latency_ms",
    }
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"LOCATA stratified result columns missing: {sorted(missing)}")
    final = frame[frame["refinement_steps"].astype(int) == 3].copy()
    if final.empty:
        raise SystemExit("LOCATA stratified results contain no refinement=3 rows")
    rows = []
    for (array, task), part in final.groupby(["array", "task"]):
        source_count = source_count_scores(
            part["predicted_count"].to_numpy(), part["target_count"].to_numpy()
        )
        rows.append(
            {
                "array": str(array),
                "task": int(task),
                "ospa_deg": part["ospa_deg"].mean(),
                "mean_angular_error_deg": part["angular_error_deg"].dropna().mean(),
                "p95_angular_error_deg": part["angular_error_deg"].dropna().quantile(0.95),
                "latency_ms": part["latency_ms"].mean(),
                "source_count_f1": source_count["f1"],
                "seeds": part["training_seed"].nunique(),
                "frames": len(part),
            }
        )
    return pd.DataFrame(rows).sort_values(["array", "task"])


def summarize_synthetic_stress(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "synthetic_scenario",
        "method",
        "training_seed",
        "refinement_steps",
        "ospa_deg",
        "predicted_count",
        "target_count",
        "angular_error_deg",
        "latency_ms",
    }
    if required - set(frame.columns):
        return pd.DataFrame()
    final = frame[frame["refinement_steps"].astype(int) == 3]
    rows = []
    for scenario, part in final.groupby("synthetic_scenario"):
        source_count = source_count_scores(
            part["predicted_count"].to_numpy(), part["target_count"].to_numpy()
        )
        rows.append(
            {
                "method": "GCPR-DOA",
                "scenario": scenario,
                "ospa_deg": part["ospa_deg"].mean(),
                "mean_angular_error_deg": part["angular_error_deg"].dropna().mean(),
                "p95_angular_error_deg": part["angular_error_deg"].dropna().quantile(0.95),
                "latency_ms": part["latency_ms"].mean(),
                "source_count_f1": source_count["f1"],
                "seeds": part["training_seed"].nunique(),
                "frames": len(part),
            }
        )
    return pd.DataFrame(rows).sort_values("scenario")


def latex_table(frame: pd.DataFrame, caption: str, label: str, columns: list[str]) -> str:
    header = " & ".join(latex_escape(column) for column in columns) + r" \\"
    body = []
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.2f}")
            else:
                values.append(latex_escape(value))
        body.append(" & ".join(values) + r" \\")
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\resizebox{\columnwidth}{!}{%",
            r"\begin{tabular}{" + "l" * len(columns) + "}",
            r"\toprule",
            header,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table}",
            "",
        ]
    )


def best_baseline_name(baselines: dict[str, dict]) -> tuple[str, float]:
    candidates = []
    for method, values in baselines.items():
        ospa = values.get("ospa_deg", {})
        if isinstance(ospa, dict) and "mean" in ospa:
            candidates.append((method, float(ospa["mean"])))
    if not candidates:
        raise SystemExit("baseline summary contains no OSPA means")
    return min(candidates, key=lambda item: item[1])


def generated_result_text(
    full: pd.DataFrame,
    locata_strata: pd.DataFrame,
    synthetic_stress: pd.DataFrame,
    ablations: pd.DataFrame,
    baselines: dict[str, dict],
) -> str:
    final_rows = full[full["condition"].astype(str).str.contains("refinement=3")].copy()
    if final_rows.empty:
        raise SystemExit("generated result text requires refinement=3 full results")
    main = final_rows.iloc[0]
    baseline_name, baseline_ospa = best_baseline_name(baselines)
    best_stratum = locata_strata.sort_values("ospa_deg").iloc[0]
    worst_stratum = locata_strata.sort_values("ospa_deg", ascending=False).iloc[0]
    ablation = ablations.sort_values("difference_reference_minus_comparator_deg").iloc[0]
    ablation_name = latex_escape(ablation["comparator"])
    worst_stress = (
        synthetic_stress.sort_values("ospa_deg", ascending=False).iloc[0]
        if not synthetic_stress.empty
        else None
    )
    stress_sentence = (
        "Synthetic stress-test rows were not generated."
        if worst_stress is None
        else (
            "The most difficult synthetic stress condition was "
            f"{latex_escape(worst_stress['scenario'])}, "
            f"with mean OSPA {worst_stress['ospa_deg']:.2f} degrees."
        )
    )
    return "\n\n".join(
        [
            "% Auto-generated by scripts/populate_manuscript_results.py.",
            "% Do not edit this file by hand.",
            (
                "The locked five-seed evaluation gives GCPR-DOA at refinement step 3 "
                f"a mean LOCATA OSPA of {main['ospa_deg']:.2f} degrees, "
                f"source-count F1 of {main['source_count_f1']:.2f}, and mean latency of "
                f"{main['latency_ms']:.2f} ms across {int(main['frames'])} evaluated frames. "
                f"The strongest classical baseline in the locked summary is {baseline_name.replace('_', '-')} "
                f"with mean OSPA {baseline_ospa:.2f} degrees."
            ),
            (
                "The LOCATA array/task breakdown shows the best refinement-three stratum on "
                f"{latex_escape(best_stratum['array'])} task {int(best_stratum['task'])} "
                f"({best_stratum['ospa_deg']:.2f} degrees OSPA) and the most difficult stratum on "
                f"{latex_escape(worst_stratum['array'])} task {int(worst_stratum['task'])} "
                f"({worst_stratum['ospa_deg']:.2f} degrees OSPA)."
            ),
            stress_sentence,
            (
                "The strongest paired ablation effect is for "
                f"{ablation_name}, with reference-minus-comparator "
                f"OSPA difference {ablation['difference_reference_minus_comparator_deg']:.2f} degrees "
                f"and 95\\% confidence interval [{ablation['ci95_low_deg']:.2f}, "
                f"{ablation['ci95_high_deg']:.2f}] degrees after Holm-adjusted "
                f"p={ablation['holm_adjusted_p_value']:.3g}."
            ),
            (
                "The conclusion is therefore limited to the locked DSP fallback evidence package: "
                "five formal seeds, the available LOCATA tasks and arrays, the reported synthetic stress tests, "
                "classical baselines, paired ablations, and the audited efficiency measurements."
            ),
        ]
    ) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LaTeX result tables from formal outputs.")
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "manuscript" / "generated_results_tables.tex")
    parser.add_argument(
        "--text-output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    project = args.project.resolve()
    text_output = (
        args.text_output.resolve()
        if args.text_output is not None
        else project / "manuscript" / "generated_results_text.tex"
    )
    full_path = require(project / "results" / "formal" / "full.csv")
    synthetic_path = project / "results" / "formal" / "synthetic.csv"
    ablation_path = require(project / "results" / "formal" / "paired_ablation_summary.csv")
    baseline_path = require(project / "results" / "baselines" / "baseline_summary.json")
    full_frame = pd.read_csv(full_path)
    full = summarize_full(full_frame)
    locata_strata = summarize_locata_strata(full_frame)
    synthetic_stress = (
        summarize_synthetic_stress(pd.read_csv(synthetic_path))
        if synthetic_path.exists()
        else pd.DataFrame()
    )
    ablations = pd.read_csv(ablation_path)
    with baseline_path.open("r", encoding="utf-8") as stream:
        baselines = json.load(stream)
    baseline_rows = [
        {
            "method": method.replace("_", "-"),
            "ospa_deg_ci": format_interval(values["ospa_deg"]),
            "mean_angular_error_deg": values["mean_angular_error_deg"],
            "median_angular_error_deg": values["median_angular_error_deg"],
            "p95_angular_error_deg": values["p95_angular_error_deg"],
            "latency_ms_ci": format_interval(values["latency_ms"]),
        }
        for method, values in sorted(baselines.items())
    ]
    baseline_frame = pd.DataFrame(baseline_rows)
    ablation_columns = [
        "reference",
        "comparator",
        "difference_reference_minus_comparator_deg",
        "ci95_low_deg",
        "ci95_high_deg",
        "bootstrap_p_value",
        "holm_adjusted_p_value",
        "training_seeds",
        "paired_frames",
    ]
    text = "\n".join(
        [
            "% Auto-generated by scripts/populate_manuscript_results.py.",
            "% Do not edit this file by hand.",
            latex_table(
                full,
                "Formal GCPR-DOA LOCATA results aggregated across training seeds.",
                "tab:formal-main",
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
            ),
            latex_table(
                baseline_frame,
                "Classical baseline OSPA, localization, and latency intervals.",
                "tab:classical-baselines",
                [
                    "method",
                    "ospa_deg_ci",
                    "mean_angular_error_deg",
                    "median_angular_error_deg",
                    "p95_angular_error_deg",
                    "latency_ms_ci",
                ],
            ),
            latex_table(
                locata_strata,
                "LOCATA refinement-three results stratified by evaluation array and task.",
                "tab:locata-array-task",
                [
                    "array",
                    "task",
                    "ospa_deg",
                    "mean_angular_error_deg",
                    "p95_angular_error_deg",
                    "latency_ms",
                    "source_count_f1",
                    "seeds",
                    "frames",
                ],
            ),
            (
                latex_table(
                    synthetic_stress,
                    "Synthetic stress-test performance for the final refinement setting.",
                    "tab:synthetic-stress",
                    [
                        "method",
                        "scenario",
                        "ospa_deg",
                        "mean_angular_error_deg",
                        "p95_angular_error_deg",
                        "latency_ms",
                        "source_count_f1",
                        "seeds",
                        "frames",
                    ],
                )
                if not synthetic_stress.empty
                else "% Synthetic stress-test table pending formal synthetic.csv.\n"
            ),
            latex_table(
                ablations[ablation_columns],
                "Paired ablation differences in OSPA. Negative values favor the reference.",
                "tab:ablations",
                ablation_columns,
            ),
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    text_output.parent.mkdir(parents=True, exist_ok=True)
    text_output.write_text(
        generated_result_text(full, locata_strata, synthetic_stress, ablations, baselines),
        encoding="utf-8",
    )
    print(args.output)
    print(text_output)


if __name__ == "__main__":
    main()
