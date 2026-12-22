r"""Summarize a WOSAC CSV as a LaTeX tabular.

    python scripts/analyze/wosac_to_tex.py results/goal_dropout_wosac.csv
    python scripts/analyze/wosac_to_tex.py results/goal_dropout_wosac.csv -o table.tex --all-metrics

The default output is written next to the CSV with a .tex extension. Metrics are
unweighted means across CSV rows, not agent-weighted; repeated scenario IDs are
included. Empty/NaN values are excluded. The statistic shown after \pm is
controlled by --error-stat: "std" (population standard deviation, default),
"variance" (population variance), or "sem" (standard error of the mean,
std(ddof=1)/sqrt(n); matches Table 9 in the paper, which aggregates over ~10k
scenes). Older CSVs without entry_id are separated by contiguous run blocks;
adjacent entries for the same run cannot be distinguished. The generated
tabular uses only standard LaTeX commands and can be included with \input.
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path
import numpy as np


IDENTITY_COLUMNS = (
    "run_path",
    "checkpoint",
    "entry_id",
    "overrides",
    "dynamics",
    "sp_maps",
    "is_regularized",
    "anchor_maps",
)
SUMMARY_METRICS = ("realism_meta_score", "kinematic_metrics", "interactive_metrics", "map_based_metrics")
OTHER_METRICS = (
    "num_agents_per_scene",
    "likelihood_linear_speed",
    "likelihood_linear_acceleration",
    "likelihood_angular_speed",
    "likelihood_angular_acceleration",
    "likelihood_collision_indication",
    "likelihood_distance_to_nearest_object",
    "likelihood_time_to_collision",
    "likelihood_distance_to_road_edge",
    "likelihood_offroad_indication",
    "unicycle_residual_mean",
    "unicycle_residual_max",
)
LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_latex(value):
    return "".join(LATEX_ESCAPES.get(char, char) for char in value)


def read_summary(
    path,
    all_metrics=False,
    *,
    identity_columns=IDENTITY_COLUMNS,
    summary_metrics=SUMMARY_METRICS,
    other_metrics=OTHER_METRICS,
    required_columns=("checkpoint", "scenario_id", "realism_meta_score"),
    row_id="scenario_id",
):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("CSV has duplicate column names")
        missing = set(required_columns) - set(fields)
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        if "entry_id" not in fields:
            print(
                "Note: legacy CSV entries are inferred from contiguous run blocks; adjacent repeated runs "
                "cannot be distinguished.",
                file=sys.stderr,
            )
        identities = [column for column in identity_columns if column in fields or column == "entry_id"]
        metrics = [column for column in summary_metrics + (other_metrics if all_metrics else ()) if column in fields]
        groups = {}
        previous_run = None
        occurrences = {}
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV row {line} has the wrong number of columns")
            if not row["checkpoint"] or not row[row_id]:
                raise ValueError(f"CSV row {line} must have a checkpoint and {row_id}")
            if "entry_id" not in fields:
                run = row.get("run_path") or row["checkpoint"]
                if run != previous_run:
                    occurrences[run] = occurrences.get(run, 0) + 1
                    previous_run = run
                row["entry_id"] = str(occurrences[run])
            elif not row["entry_id"].strip():
                raise ValueError(f"CSV row {line} must have an entry_id")
            key = tuple(row[column] for column in identities)
            group = groups.setdefault(key, {"count": 0, "values": {metric: [] for metric in metrics}})
            group["count"] += 1
            for metric in metrics:
                value = row[metric].strip()
                if not value or value.lower() == "nan":
                    continue
                try:
                    number = float(value)
                except ValueError as error:
                    raise ValueError(f"CSV row {line}: invalid {metric} value {value!r}") from error
                if not math.isfinite(number):
                    raise ValueError(f"CSV row {line}: non-finite {metric} value {value!r}")
                group["values"][metric].append(number)
    if not groups:
        raise ValueError("CSV contains no data rows")
    return identities, metrics, groups


ERROR_STATS = ("std", "variance", "sem")


def compute_error_stat(values, error_stat):
    """Return the spread statistic shown after the mean for an array of per-scene values."""
    if error_stat == "sem":
        n = values.size
        if n < 2:
            return float("nan")
        return float(values.std(ddof=1) / math.sqrt(n))
    if error_stat == "variance":
        return float(values.var(ddof=0))
    return float(values.std(ddof=0))


def render_table(identities, metrics, groups, precision, error_stat="std"):
    visible = [column for column in identities if column != "checkpoint"]
    if "run_path" not in visible and "checkpoint" in identities:
        visible.insert(0, "checkpoint")
    headers = ["run" if column in ("run_path", "checkpoint") else column.replace("_", " ") for column in visible]
    headers += ["evaluations", *[metric.replace("_", " ") for metric in metrics]]
    rows = [[escape_latex(header) for header in headers]]
    for key, group in groups.items():
        identity = dict(zip(identities, key))
        cells = []
        for column in visible:
            value = identity[column]
            if column in ("run_path", "checkpoint"):
                value = value.rstrip("/").rsplit("/", 1)[-1]
            cells.append(r"$\mbox{" + escape_latex(value) + "}$")
        cells.append(f"${group['count']}$")
        for metric in metrics:
            values = group["values"][metric]
            if values:
                values = np.asarray(values)
                error = compute_error_stat(values, error_stat)
                cells.append(f"${float(values.mean()):.{precision}f} \\pm {error:.{precision}f}$")
            else:
                cells.append(r"$\mbox{--}$")
        rows.append(cells)
    widths = [max(len(row[i]) for row in rows) for i in range(len(headers))]
    lines = [r"\begin{tabular}{" + "l" * len(visible) + "r" * (len(metrics) + 1) + "}", r"\hline"]
    for index, row in enumerate(rows):
        lines.append(" & ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + r" \\")
        if index == 0:
            lines.append(r"\hline")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="Per-scenario WOSAC results CSV")
    parser.add_argument("-o", "--output", type=Path, help="Output .tex file (default: CSV path with .tex extension)")
    parser.add_argument("--all-metrics", action="store_true", help="Include agent count and all likelihood metrics")
    parser.add_argument("--precision", type=int, default=3, help="Decimal places for means (default: 3)")
    parser.add_argument(
        "--error-stat",
        choices=ERROR_STATS,
        default="std",
        help="Statistic shown after \\pm: population std (default), population variance, or SEM (std/sqrt(n))",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.precision <= 15:
        parser.error("--precision must be between 0 and 15")
    output = args.output or args.csv.with_suffix(".tex")
    if output.resolve() == args.csv.resolve():
        parser.error("output must not overwrite the input CSV")
    try:
        identities, metrics, groups = read_summary(args.csv, args.all_metrics)
        output.write_text(
            render_table(identities, metrics, groups, args.precision, args.error_stat), encoding="utf-8"
        )
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
