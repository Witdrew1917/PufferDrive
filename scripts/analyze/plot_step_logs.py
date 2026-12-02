r"""3D scatter plots of NaviPID tracking error vs. per-sample KL vs. scenario time from --log-steps output.

Usage:
    python scripts/analyze/plot_step_logs.py results/kl_reg_joint_steps
    python scripts/analyze/plot_step_logs.py results/kl_reg_joint_steps/RUN__sp_val.npz --abs-errors --kl-scale log1p

Every input .npz (or every .npz in an input directory) produces one folder per KL term (kl_pid, kl_bc)
holding one PNG per PID error: a 3D scatter (left) and a heatmap (right). Samples are binned by scenario
step and error value, and every point/cell is the mean KL over all agents in that (step, error) cell. A
second folder per KL term replaces the step axis with that term's per-sample weight (w_pid / w_bc).
Folders are named <input stem>__<kl>[_<weight>] and saved in a plots/ directory next to the inputs unless
--output-dir is given.
"""

import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ERRORS = {
    "pid_lateral_offset": "lateral offset [m]",
    "pid_heading_error": "heading offset [rad]",
    "pid_speed_error": "speed error [m/s]",
    "pid_gap_error": "position gap error [m]",
    "pid_lead_speed_gap": "lead speed gap [m/s]",
}
KL_TERMS = ("kl_pid", "kl_bc")


WEIGHTS = {"kl_pid": "w_pid", "kl_bc": "w_bc"}


def value_edges(values, num_bins):
    """Equal-width bin edges over the 1-99th percentile."""
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        hi = lo + 1e-6
    return np.linspace(lo, hi, num_bins + 1)


def bin_index(values, edges):
    """Bin index for each value; values outside the edges fall into the edge bins."""
    return np.clip(np.digitize(values, edges) - 1, 0, len(edges) - 2)


def binned_cells(y_idx, num_y, y, error, error_edges, kl, min_count):
    """Per (y bin, error bin) cell: means for the scatter and a mean-KL grid for the heatmap."""
    num_e = len(error_edges) - 1
    cells = y_idx.astype(np.int64) * num_e + bin_index(error, error_edges)
    counts = np.bincount(cells, minlength=num_y * num_e)
    keep = counts >= min_count

    def mean(x):
        sums = np.bincount(cells, weights=x.astype(np.float64), minlength=num_y * num_e)
        return np.divide(sums, counts, out=np.full(len(sums), np.nan), where=keep)

    mean_error, mean_y, mean_kl = mean(error), mean(y), mean(kl)
    return mean_error[keep], mean_y[keep], mean_kl[keep], mean_kl.reshape(num_y, num_e)


def plot_error(
    out, title, error, error_label, kl, kl_name, y, y_idx, y_edges, y_label, error_bins, min_count, kl_scale
):
    error_edges = value_edges(error, error_bins)
    x, yy, z, grid = binned_cells(y_idx, len(y_edges) - 1, y, error, error_edges, kl, min_count)
    z_label = f"mean {kl_name}"
    if kl_scale == "log10":
        # Log of the per-cell mean, floored so zero-KL cells stay finite.
        z, grid = np.log10(np.maximum(z, 1e-8)), np.log10(np.maximum(grid, 1e-8))
        z_label = f"log10({z_label})"
    elif kl_scale == "log1p":
        z, grid = np.log1p(z), np.log1p(grid)
        z_label = f"log(1 + {z_label})"
    fig = plt.figure(figsize=(14, 5.5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)
    if len(z):
        vmin, vmax = np.nanmin(z), np.nanmax(z)
        points = ax3d.scatter(x, yy, z, c=z, cmap="viridis", vmin=vmin, vmax=vmax, s=8, depthshade=False)
        fig.colorbar(points, ax=ax3d, shrink=0.6, pad=0.1, label=z_label)
        mesh = ax2d.pcolormesh(error_edges, y_edges, grid, cmap="viridis", vmin=vmin, vmax=vmax, shading="flat")
        fig.colorbar(mesh, ax=ax2d, label=z_label)
    ax3d.set_xlabel(error_label)
    ax3d.set_ylabel(y_label)
    ax3d.set_zlabel(z_label)
    ax2d.set_xlabel(error_label)
    ax2d.set_ylabel(y_label)
    fig.suptitle(f"{title} | {kl_name} vs {y_label} ({len(error)} samples)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_file(path, output_dir, step_bin, error_bins, weight_bins, min_count, abs_errors, kl_scale):
    data = np.load(path)
    metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
    if "step" not in data.files:
        print(f"Skipping {path}: empty step log")
        return
    errors = [name for name in ERRORS if name in data.files and np.isfinite(data[name]).any()]
    if not errors:
        print(f"Skipping {path.name}: no PID errors recorded (requires a PID-anchored reg_mode)")
        return
    step = data["step"].astype(np.int64)
    step_edges = np.arange(0, step.max() // step_bin + 2) * step_bin
    title = f"{metadata.get('run_path', path.stem)} | {metadata.get('mode', '')}"
    abs_suffix = ("_abs" if abs_errors else "") + ("" if kl_scale == "linear" else f"_{kl_scale}")
    for kl_name in KL_TERMS:
        kl = data[kl_name] if kl_name in data.files else None
        if kl is None or not np.isfinite(kl).any():
            print(f"Skipping {kl_name} for {path.name}: not recorded")
            continue
        axes = [("step", step, step // step_bin, step_edges, "")]
        weight_name = WEIGHTS[kl_name]
        if weight_name in data.files and np.isfinite(data[weight_name]).any():
            weight = data[weight_name]
            weight_edges = value_edges(weight[np.isfinite(weight)], weight_bins)
            axes.append((weight_name, weight, bin_index(weight, weight_edges), weight_edges, f"_{weight_name}"))
        for y_label, y, y_idx, y_edges, suffix in axes:
            folder = output_dir / f"{path.stem}__{kl_name}{suffix}{abs_suffix}"
            folder.mkdir(parents=True, exist_ok=True)
            for name in errors:
                error = np.abs(data[name]) if abs_errors else data[name]
                valid = np.isfinite(error) & np.isfinite(kl) & np.isfinite(y)
                if valid.sum() < min_count:
                    continue
                label = f"|{ERRORS[name]}|" if abs_errors else ERRORS[name]
                plot_error(
                    folder / f"{name}.png",
                    title,
                    error[valid],
                    label,
                    kl[valid],
                    kl_name,
                    y[valid],
                    y_idx[valid],
                    y_edges,
                    y_label,
                    error_bins,
                    min_count,
                    kl_scale,
                )
            print(f"Saved {folder}/")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="Step log .npz files or directories of them")
    parser.add_argument("--output-dir", type=Path, help="Where to save figures (default: <input dir>/plots)")
    parser.add_argument("--step-bin", type=int, default=5, help="Steps per time bin (default: 5)")
    parser.add_argument("--error-bins", type=int, default=30, help="Bins over the 1-99th error percentile")
    parser.add_argument("--weight-bins", type=int, default=30, help="Bins over the 1-99th weight percentile")
    parser.add_argument("--min-count", type=int, default=5, help="Minimum samples per plotted cell")
    parser.add_argument("--abs-errors", action="store_true", help="Plot absolute error magnitudes")
    parser.add_argument(
        "--kl-scale",
        choices=("linear", "log10", "log1p"),
        default="linear",
        help="Scale applied to the per-cell mean KL (log1p = log(1 + KL))",
    )
    args = parser.parse_args(argv)

    files = []
    for path in args.inputs:
        files.extend(sorted(path.glob("*.npz")) if path.is_dir() else [path])
    if not files:
        parser.error("no .npz step logs found")
    for path in files:
        plot_file(
            path,
            args.output_dir or path.parent / "plots",
            args.step_bin,
            args.error_bins,
            args.weight_bins,
            args.min_count,
            args.abs_errors,
            args.kl_scale,
        )


if __name__ == "__main__":
    main()
