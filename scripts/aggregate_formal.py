from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcpr_doa.statistics import hierarchical_paired_difference, holm_adjust_p_values  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate paired five-seed formal results.")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--comparators", nargs="+", required=True)
    parser.add_argument("--refinement-steps", type=int, default=3)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "formal" / "paired_ablation_summary.csv",
    )
    args = parser.parse_args()
    frame = pd.concat([pd.read_csv(path) for path in args.input], ignore_index=True)
    frame = frame[frame["refinement_steps"] == args.refinement_steps]
    rows = holm_adjust_p_values([
        hierarchical_paired_difference(
            frame,
            args.reference,
            comparator,
            draws=args.draws,
        )
        for comparator in args.comparators
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
