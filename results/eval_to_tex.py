r"""Summarize a non-WOSAC evaluation CSV as a LaTeX tabular.

    python scripts/analyze/eval_to_tex.py results/goal_dropout.csv
    python scripts/analyze/eval_to_tex.py results/goal_dropout.csv -o table.tex --all-metrics

Each row groups an evaluation entry and its metadata by dataset and mode.
Metrics are unweighted means of CSV rows (scenes). Repeated scenes are included
separately. Empty/NaN values are excluded; a metric with no values is shown as
"--". Even with --all-metrics, delta_v_max is a mean of scene-level maxima, not
a global maximum. The statistic shown after \pm is controlled by --error-stat:
"std" (population standard deviation, default), "variance" (population
variance), or "sem" (standard error of the mean, std(ddof=1)/sqrt(n); matches
Table 9 in the paper). The generated tabular uses only standard LaTeX commands
and can be included with \input.
"""

import argparse
import csv
from pathlib import Path


if __package__:
    from . import wosac_to_tex
else:
    import wosac_to_tex


IDENTITY_COLUMNS = (
    "run_path",
    "checkpoint",
    "entry_id",
    "overrides",
    "dataset",
    "mode",
    "dynamics",
    "sp_maps",
    "is_regularized",
    "anchor_maps",
)
SUMMARY_METRICS = ("score", "collision_rate", "at_fault_collision_rate", "offroad_rate")
OTHER_METRICS = (
    "n",
    "rear_collision_rate",
    "delta_v_sum",
    "delta_v_max",
    "delta_v_count",
    "delta_v_under_1mph",
    "collisions_per_agent",
    "offroad_per_agent",
    "completion_rate",
    "route_progress",
    "episode_length",
    "episode_return",
    "perc_controlled",
    "lateral_error_avg",
    "longitudinal_error_avg",
    "displacement_error_avg",
)


def read_summary(path, all_metrics=False):
    return wosac_to_tex.read_summary(
        path,
        all_metrics,
        identity_columns=IDENTITY_COLUMNS,
        summary_metrics=SUMMARY_METRICS,
        other_metrics=OTHER_METRICS,
        required_columns=("checkpoint", "dataset", "mode", "scene_idx", "score"),
        row_id="scene_idx",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="Per-scene evaluation results CSV")
    parser.add_argument("-o", "--output", type=Path, help="Output .tex file (default: CSV path with .tex extension)")
    parser.add_argument("--all-metrics", action="store_true", help="Include all available evaluation metrics")
    parser.add_argument("--precision", type=int, default=3, help="Decimal places for means (default: 3)")
    parser.add_argument(
        "--error-stat",
        choices=wosac_to_tex.ERROR_STATS,
        default="std",
        help="Statistic shown after \\pm: population std (default), population variance, or SEM (std/sqrt(n))",
    )
    parser.add_argument("--mode", help="Only include rows with this mode (e.g. sp_val)")
    args = parser.parse_args(argv)
    if not 0 <= args.precision <= 15:
        parser.error("--precision must be between 0 and 15")
    output = args.output or args.csv.with_suffix(".tex")
    if output.resolve() == args.csv.resolve():
        parser.error("output must not overwrite the input CSV")
    try:
        identities, metrics, groups = read_summary(args.csv, args.all_metrics)
        if args.mode is not None:
            mode_index = identities.index("mode")
            groups = {key: group for key, group in groups.items() if key[mode_index] == args.mode}
            if not groups:
                raise ValueError(f"no rows found for mode {args.mode!r}")
        output.write_text(
            wosac_to_tex.render_table(identities, metrics, groups, args.precision, args.error_stat),
            encoding="utf-8",
        )
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
