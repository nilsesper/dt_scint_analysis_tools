#################################################################
### plots of the delta_t histograms (time between consecutive hits of the same cell) of dt_hit-to-delta_t.py
# Plots (in <store_plots>/dt_delta_t/):
#   <file>_<histogram>              every histogram of the file (chamber, superlayers, layers, frontend connectors)
#   <file>_compare_superlayers      the superlayers on top of each other, each normalized to its number of entries
#   <file>_compare_sl<n>_layers     the 4 layers of superlayer n, normalized
#   <file>_compare_sl<n>_fe         the frontend connectors of superlayer n, normalized
# x axis in ns or us (--unit); --xmax zooms into small delta_t (e.g. --xmax 1000 --unit ns for the first us);
# --rebin N combines N bins into one. The normalized plots show the fraction of all pairs of the histogram per bin
# (including the overflow), so histograms with different numbers of hits can be compared by their shape.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.format.dt_delta_t as delta_t_format
import dtscint.format.timestamp as timestamp_format
import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_delta_t"
UNITS = {"ns": timestamp_format.TU_NS, "us": timestamp_format.TU_NS * 1e-3}  # factor TU -> unit
UNIT_LABELS = {"ns": "ns", "us": "$\\mu$s"}

### combine every n bins into one (the last bins are left out if the number of bins is not a multiple of n)
def rebin(counts, edges, n):
    if n <= 1:
        return counts, edges
    n_new = len(counts) // n
    counts = counts[:n_new * n].reshape(n_new, n).sum(axis=1)
    edges = edges[:n_new * n + 1:n]
    return counts, edges

### the histogram in the unit of the plot, rebinned and cut at xmax (bins above xmax are added to the overflow)
def prepared_histogram(path, name, args):
    counts, edges, underflow, overflow, title = root_load.read_histogram(path, name)
    counts, edges = rebin(counts, edges, args.rebin)
    edges = edges * UNITS[args.unit]
    if args.xmax is not None:
        n_keep = max(1, int(np.searchsorted(edges, args.xmax, side="right")) - 1)
        overflow += np.sum(counts[n_keep:])
        counts, edges = counts[:n_keep], edges[:n_keep + 1]
    return counts, edges, underflow, overflow, title

def xlabel(args):
    return f"$\\Delta t$ between consecutive hits of a cell [{UNIT_LABELS[args.unit]}]"

### one histogram as one plot
def plot_single(path, key, name, file_name, args):
    counts, edges, underflow, overflow, title = prepared_histogram(path, key, args)
    entries = int(np.sum(counts))
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    hist1d.ax_plot_histogram(ax, counts, edges, entries, int(underflow), int(overflow), xlabel=xlabel(args),
                             log_scale=args.log_scale, bin_unit=UNIT_LABELS[args.unit])
    ax.set_title(f"{file_name}: {title}", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, plot_utils.safe_name(f"{file_name}_{name}"), args, subdir=SUBDIR)

### several histograms on top of each other, each normalized to its number of entries (with overflow)
def plot_compare(path, keys, labels, plot_name, title, args):
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    for key, label in zip(keys, labels):
        counts, edges, underflow, overflow, _ = prepared_histogram(path, key, args)
        total = np.sum(counts) + underflow + overflow
        if total == 0:
            continue
        fraction = np.concatenate((counts / total, [counts[-1] / total]))  # last value repeated for the step line
        ax.step(edges, fraction, where="post", linewidth=1, label=f"{label} ({int(total):,})")
    ax.set_xlabel(xlabel(args))
    ax.set_ylabel("fraction of the pairs per bin")
    if args.log_scale:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, ncols=2 if len(keys) > 8 else 1)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, plot_name, args, subdir=SUBDIR)

def main():
    parser = argparse.ArgumentParser(description="Plots of the delta_t histograms (time between consecutive hits of a cell).")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: delta_t (.root) of dt_hit-to-delta_t.py")
    parser.add_argument("--unit", type=str, default="us", choices=list(UNITS.keys()), help="unit of the x axis")
    parser.add_argument("--xmax", type=float, default=None, help="largest delta_t shown, in --unit (default: the whole histogram)")
    parser.add_argument("--rebin", type=int, default=1, help="combine this number of bins into one")
    parser.add_argument("--no_single", action="store_true", default=True, help="only the comparison plots, not every single histogram")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "plot delta_t"
    root_load.check_input_file(args.input_file)
    file_name = os.path.splitext(os.path.basename(args.input_file))[0]
    ### keys of the delta_t histograms, by their name without a directory ("histograms/delta_t_sl1" -> "delta_t_sl1")
    keys = {key.split("/")[-1]: key for key in root_load.histogram_names(args.input_file)
            if key.split("/")[-1].startswith("delta_t")}
    names = list(keys.keys())
    log(f"[{label}] START \"{args.input_file}\": {len(names)} delta_t histograms")
    if len(names) == 0:
        raise RuntimeError(f"No delta_t histograms in {args.input_file}")

    ### every histogram
    if not args.no_single:
        for name in names:
            plot_single(args.input_file, keys[name], name, file_name, args)

    ### comparisons: superlayers, and per superlayer its layers and frontend connectors
    superlayers = [sl for sl in range(1, 10) if delta_t_format.hist_sl(sl) in names]
    plot_compare(args.input_file, [keys[delta_t_format.hist_sl(sl)] for sl in superlayers], [f"SL {sl}" for sl in superlayers],
                 f"{file_name}_compare_superlayers", f"{file_name}: superlayers (normalized)", args)
    for sl in superlayers:
        layer_names = [name for name in names if name.startswith(f"{delta_t_format.hist_sl(sl)}_ly")]
        plot_compare(args.input_file, [keys[name] for name in layer_names], [name.split("_")[-1] for name in layer_names],
                     f"{file_name}_compare_sl{sl}_layers", f"{file_name}: SL {sl}, layers (normalized)", args)
        fe_names = [name for name in names if name.startswith(f"{delta_t_format.hist_sl(sl)}_fe")]
        plot_compare(args.input_file, [keys[name] for name in fe_names], [name.split("_fe")[-1] for name in fe_names],
                     f"{file_name}_compare_sl{sl}_fe", f"{file_name}: SL {sl}, frontend connectors (normalized)", args)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
