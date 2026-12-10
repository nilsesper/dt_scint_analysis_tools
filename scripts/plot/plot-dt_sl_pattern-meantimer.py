#################################################################
### meantimer of the superlayer patterns: D = meantimer(0, 1, 2) - meantimer(1, 2, 3) (dtscint/dt/meantimer.py)
# Every pattern shape has one formula per laterality (meantimer.MEANTIMER_FORMULAS). For a straight track with these
# lateralities, D is a constant (dashed line), independent of t0; random combinations of hits and the other lateralities
# give a broad distribution.
# Superlayers: all together (default), only one (--sl), or with --calibration_file (dt_sl_pattern-to-dt_mt_calibration.py)
# every superlayer on its own, with its fitted peaks as solid lines (the peaks are fitted per superlayer). With
# --tolerance_ns the window of the meantimer cut (dt_sl_pattern-to-dt_sl_pattern_mt_cut.py) around the fitted peaks is
# shaded: |D - peak| / formula_scale < tolerance.
# Plots (in <store_plots>/dt_sl_pattern_meantimer/, <sel> = "" for all superlayers together, else "_sl<n>"):
#   <file><sel>_meantimer_<shape>       the patterns of one shape: D of every laterality formula
#   <file><sel>_meantimer_all_shapes    all shapes, one panel each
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
import dtscint.format.dt_mt_calibration as mt_calibration_format
import dtscint.format.dt_sl_pattern as sl_pattern_format
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_pattern_meantimer"
XLABEL = "D = meantimer(0, 1, 2) - meantimer(1, 2, 3) [ns]"

### the histograms of all formulas of one shape into ax, with the expected values as dashed lines
# peaks: fitted peaks (TU) of the formulas of this shape, drawn as solid lines (None: not drawn),
# with args.tolerance_ns the window of the meantimer cut around them shaded
def draw_shape(ax, shape_name, histograms, args, peaks=None):
    for k, (formula, histogram) in enumerate(zip(meantimer.MEANTIMER_FORMULAS[shape_name], histograms)):
        edges_ns = histogram.edges * timestamp_format.TU_NS
        counts = histogram.counts
        expected_ns = meantimer.expected_value(formula) * timestamp_format.TU_NS
        label = f"{formula['lateralities']}: A {formula['A']}, B {formula['B']}, expected {formula['expected_t_max']:+d} T_max"
        if peaks is not None:
            label += f", fitted {peaks[k] * timestamp_format.TU_NS:+.1f} ns"
        lines = ax.step(edges_ns, np.concatenate((counts, [counts[-1]])), where="post", linewidth=1, label=label)
        color = lines[0].get_color()
        ax.axvline(expected_ns, color=color, linestyle="--", linewidth=1)
        if peaks is not None:
            peak_ns = peaks[k] * timestamp_format.TU_NS
            ax.axvline(peak_ns, color=color, linestyle="-", linewidth=1, alpha=0.6)
            if args.tolerance_ns is not None:
                half_width_ns = args.tolerance_ns * meantimer.formula_scale(formula)
                ax.axvspan(peak_ns - half_width_ns, peak_ns + half_width_ns, color=color, alpha=0.15, linewidth=0)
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
    parser.add_argument("--sl", type=int, default=None, help="only the patterns of this superlayer (default: all)")
    parser.add_argument("--calibration_file", type=str, default=None,
                        help="meantimer calibration (.root) of dt_sl_pattern-to-dt_mt_calibration.py: plots per superlayer, with the fitted peaks")
    parser.add_argument("--tolerance_ns", type=float, default=meantimer.DELTA_MT_CUT,
                        help="with --calibration_file: shade the window of the meantimer cut, |D - peak| / formula_scale < tolerance (ns)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of patterns read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)
    if args.tolerance_ns is not None and args.calibration_file is None:
        parser.error("--tolerance_ns needs --calibration_file (the window is drawn around the fitted peaks)")

    label = "sl pattern meantimer"
    root_load.check_input_file(args.patterns_file)
    n_patterns = root_load.number_of_rows(args.patterns_file, sl_pattern_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.patterns_file))[0]
    # the superlayer selections, each gets its own plots: None = all superlayers together
    if args.sl is not None:
        selections = [args.sl]
    elif args.calibration_file is not None:
        selections = dt_cells.superlayers()
    else:
        selections = [None]
    # fitted peaks {sl: {shape name: [peak (TU) per formula]}}, empty: not drawn
    peaks = {}
    if args.calibration_file is not None:
        calibration = root_load.read_tree(args.calibration_file, mt_calibration_format.TREE, schema=mt_calibration_format.SCHEMA)
        peaks = meantimer.peaks_from_calibration(calibration)
        for sl in selections:
            if sl not in peaks:
                log(f"[{label}] WARNING: SL {sl} is not in the calibration file \"{args.calibration_file}\", no fitted peaks drawn")
    log(f"[{label}] START \"{args.patterns_file}\" ({n_patterns:,} patterns)")

    # bin edges in TU, at half-integer values (D is a whole number of TU)
    edges = np.arange(-args.range_tu, args.range_tu + args.bin_tu, args.bin_tu, dtype=np.float64) - 0.5
    # histograms[selection][shape name][k]: formula k of the shape; n_of_shape[selection][shape name]: number of patterns
    histograms = {}
    n_of_shape = {}
    for selection in selections:
        histograms[selection] = {}
        n_of_shape[selection] = {}
        for shape in sl_pattern.SHAPES:
            histograms[selection][shape["name"]] = []
            for formula in meantimer.MEANTIMER_FORMULAS[shape["name"]]:
                histograms[selection][shape["name"]].append(hist1d.Histogram(edges))
            n_of_shape[selection][shape["name"]] = 0

    for start in range(0, n_patterns, args.chunk_size):
        stop = min(start + args.chunk_size, n_patterns)
        patterns = root_load.read_tree(args.patterns_file, sl_pattern_format.TREE, branches=["sl", "pat_type", "ts"], start=start, stop=stop)
        for selection in selections:
            if selection is None:
                of_selection = np.ones(len(patterns["sl"]), dtype=bool)
            else:
                of_selection = patterns["sl"] == selection
            for pat_type, shape in enumerate(sl_pattern.SHAPES):
                ts = patterns["ts"][of_selection & (patterns["pat_type"] == pat_type)]
                n_of_shape[selection][shape["name"]] += len(ts)
                for formula, histogram in zip(meantimer.MEANTIMER_FORMULAS[shape["name"]], histograms[selection][shape["name"]]):
                    histogram.fill(meantimer.meantimer_difference(ts, formula))
        log(f"[{label}] patterns {start:,} - {stop - 1:,} done")

    for selection in selections:
        name_of_selection = file_name if selection is None else f"{file_name}_sl{selection}"
        peaks_of_selection = peaks.get(selection)   # None: no fitted peaks
        lines_text = "dashed: expected for a straight track"
        if peaks_of_selection is not None:
            lines_text += ", solid: fitted"
            if args.tolerance_ns is not None:
                lines_text += f", shaded: cut {args.tolerance_ns:g} ns"

        # one plot per shape
        for shape in sl_pattern.SHAPES:
            name = shape["name"]
            fig, ax = plt.subplots(1, 1, figsize=(12, 7))
            draw_shape(ax, name, histograms[selection][name], args, None if peaks_of_selection is None else peaks_of_selection[name])
            ax.legend(fontsize=9)
            ax.set_title(f"{name_of_selection}: shape {name}, {n_of_shape[selection][name]:,} patterns, {lines_text}", fontsize=12)
            fig.tight_layout()
            plot_utils.save_figure(fig, plot_utils.safe_name(f"{name_of_selection}_meantimer_{name}"), args, subdir=SUBDIR)

        # all shapes in one figure
        n_columns = 2
        n_rows = (len(sl_pattern.SHAPES) + n_columns - 1) // n_columns
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(16, 4.5 * n_rows), squeeze=False)
        for k, shape in enumerate(sl_pattern.SHAPES):
            name = shape["name"]
            ax = axes[k // n_columns][k % n_columns]
            draw_shape(ax, name, histograms[selection][name], args, None if peaks_of_selection is None else peaks_of_selection[name])
            ax.legend(fontsize=7)
            ax.set_title(f"shape {name} ({n_of_shape[selection][name]:,} patterns)", fontsize=11)
        fig.suptitle(f"{name_of_selection}: meantimer, {lines_text}", fontsize=13)
        fig.tight_layout()
        plot_utils.save_figure(fig, f"{name_of_selection}_meantimer_all_shapes", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
