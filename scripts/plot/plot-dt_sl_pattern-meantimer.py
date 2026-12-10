#################################################################
### meantimer of the superlayer patterns: D = meantimer(0, 1, 2) - meantimer(1, 2, 3) (dtscint/dt/meantimer.py)
# Every pattern shape has one formula per laterality (meantimer.MEANTIMER_FORMULAS). For a straight track with these
# lateralities, D is a constant (dashed line), independent of t0; random combinations of hits and the other lateralities
# give a broad distribution. Plots (in <store_plots>/dt_sl_pattern_meantimer/):
#   <file>_meantimer_<shape>       the patterns of one shape: D of every laterality formula
#   <file>_meantimer_all_shapes    all shapes, one panel each
# The patterns are read in chunks of --chunk_size rows, so large files work as well.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.dt.meantimer as meantimer
import dtscint.dt.sl_pattern as sl_pattern
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.format.timestamp as timestamp_format
import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_pattern_meantimer"
XLABEL = "D = meantimer(0, 1, 2) - meantimer(1, 2, 3) [ns]"

### the histograms of all formulas of one shape into ax, with the expected values as dashed lines
def draw_shape(ax, shape_name, histograms, args):
    for formula, histogram in zip(meantimer.MEANTIMER_FORMULAS[shape_name], histograms):
        edges_ns = histogram.edges * timestamp_format.TU_NS
        counts = histogram.counts
        expected_ns = meantimer.expected_value(formula) * timestamp_format.TU_NS
        label = f"{formula['lateralities']}: A {formula['A']}, B {formula['B']}, expected {formula['expected_t_max']:+d} T_max"
        lines = ax.step(edges_ns, np.concatenate((counts, [counts[-1]])), where="post", linewidth=1, label=label)
        ax.axvline(expected_ns, color=lines[0].get_color(), linestyle="--", linewidth=1)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(f"patterns / {args.bin_tu * timestamp_format.TU_NS:.2f} ns")
    if args.log_scale:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)

def main():
    parser = argparse.ArgumentParser(description="Meantimer of the superlayer patterns, for every laterality of every shape.")
    parser.add_argument("--patterns_file", type=str, required=True, help="input file path: sl patterns (.root) of dt_hit-to-dt_sl_pattern.py")
    parser.add_argument("--range_tu", type=int, default=3200, help="histogram range: -range_tu ... +range_tu (TU)")
    parser.add_argument("--bin_tu", type=int, default=4, help="bin width (TU)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of patterns read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl pattern meantimer"
    root_load.check_input_file(args.patterns_file)
    n_patterns = root_load.number_of_rows(args.patterns_file, sl_pattern_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.patterns_file))[0]
    log(f"[{label}] START \"{args.patterns_file}\" ({n_patterns:,} patterns)")

    # bin edges in TU, at half-integer values (D is a whole number of TU)
    edges = np.arange(-args.range_tu, args.range_tu + args.bin_tu, args.bin_tu, dtype=np.float64) - 0.5
    # histograms[shape name][k]: formula k of the shape
    histograms = {}
    for shape in sl_pattern.SHAPES:
        histograms[shape["name"]] = []
        for formula in meantimer.MEANTIMER_FORMULAS[shape["name"]]:
            histograms[shape["name"]].append(hist1d.Histogram(edges))
    n_of_shape = {}
    for shape in sl_pattern.SHAPES:
        n_of_shape[shape["name"]] = 0

    for start in range(0, n_patterns, args.chunk_size):
        stop = min(start + args.chunk_size, n_patterns)
        patterns = root_load.read_tree(args.patterns_file, sl_pattern_format.TREE, branches=["pat_type", "ts"], start=start, stop=stop)
        for pat_type, shape in enumerate(sl_pattern.SHAPES):
            ts = patterns["ts"][patterns["pat_type"] == pat_type]
            n_of_shape[shape["name"]] += len(ts)
            for formula, histogram in zip(meantimer.MEANTIMER_FORMULAS[shape["name"]], histograms[shape["name"]]):
                histogram.fill(meantimer.meantimer_difference(ts, formula))
        log(f"[{label}] patterns {start:,} - {stop - 1:,} done")

    # one plot per shape
    for shape in sl_pattern.SHAPES:
        name = shape["name"]
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        draw_shape(ax, name, histograms[name], args)
        ax.legend(fontsize=9)
        ax.set_title(f"{file_name}: shape {name}, {n_of_shape[name]:,} patterns, dashed: expected for a straight track", fontsize=12)
        fig.tight_layout()
        plot_utils.save_figure(fig, plot_utils.safe_name(f"{file_name}_meantimer_{name}"), args, subdir=SUBDIR)

    # all shapes in one figure
    n_columns = 2
    n_rows = (len(sl_pattern.SHAPES) + n_columns - 1) // n_columns
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(16, 4.5 * n_rows), squeeze=False)
    for k, shape in enumerate(sl_pattern.SHAPES):
        ax = axes[k // n_columns][k % n_columns]
        draw_shape(ax, shape["name"], histograms[shape["name"]], args)
        ax.legend(fontsize=7)
        ax.set_title(f"shape {shape['name']} ({n_of_shape[shape['name']]:,} patterns)", fontsize=11)
    fig.suptitle(f"{file_name}: meantimer, dashed: expected for a straight track", fontsize=13)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_meantimer_all_shapes", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()