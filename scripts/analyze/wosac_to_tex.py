r"""Summarize a WOSAC CSV as a LaTeX tabular.

    python scripts/analyze/wosac_to_tex.py results/goal_dropout_wosac.csv
    python scripts/analyze/wosac_to_tex.py results/goal_dropout_wosac.csv -o table.tex --all-metrics

The default output is written next to the CSV with a .tex extension. Scores are
unweighted means across CSV rows, not agent-weighted means; repeated scenario
IDs are included as separate evaluations. Empty/NaN metric values are excluded;
a metric with no values is shown as "--". The generated
tabular uses only standard LaTeX commands and can be included with \input.
"""

import argparse
import csv
import math
from pathlib import Path


IDENTITY_COLUMNS = ("run_path", "checkpoint", "dynamics", "sp_maps", "is_regularized", "anchor_maps")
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
        identities = [column for column in identity_columns if column in fields]
        metrics = [column for column in summary_metrics + (other_metrics if all_metrics else ()) if column in fields]
        groups = {}
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV row {line} has the wrong number of columns")
            key = tuple(row[column] for column in identities)
            if not row["checkpoint"] or not row[row_id]:
                raise ValueError(f"CSV row {line} must have a checkpoint and {row_id}")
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


def render_table(identities, metrics, groups, precision):
    headers = list(identities) + ["evaluations"] + metrics
    lines = [r"\begin{tabular}{" + "l" * len(identities) + "r" * (len(metrics) + 1) + "}", r"\hline"]
    lines.append(" & ".join(escape_latex(header.replace("_", " ")) for header in headers) + r" \\")
    lines.append(r"\hline")
    for key, group in groups.items():
        cells = [escape_latex(value) for value in key] + [str(group["count"])]
        for metric in metrics:
            values = group["values"][metric]
            cells.append(f"{math.fsum(values) / len(values):.{precision}f}" if values else "--")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="Per-scenario WOSAC results CSV")
    parser.add_argument("-o", "--output", type=Path, help="Output .tex file (default: CSV path with .tex extension)")
    parser.add_argument("--all-metrics", action="store_true", help="Include agent count and all likelihood metrics")
    parser.add_argument("--precision", type=int, default=3, help="Decimal places for means (default: 3)")
    args = parser.parse_args(argv)
    if not 0 <= args.precision <= 15:
        parser.error("--precision must be between 0 and 15")
    output = args.output or args.csv.with_suffix(".tex")
    if output.resolve() == args.csv.resolve():
        parser.error("output must not overwrite the input CSV")
    try:
        identities, metrics, groups = read_summary(args.csv, args.all_metrics)
        output.write_text(render_table(identities, metrics, groups, args.precision), encoding="utf-8")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
