#################################################################
### histograms of all branches of ROOT files (e.g. dumpfile hits and dt hits)
# One plot per branch of every tree: <store_plots>/<file name>_<tree>_<branch>.<format>.
# Branches with timestamps ("ts") get a second plot of the time since the first entry in seconds (= rate over the run).
# The files are read in chunks of --chunk_size rows (twice: first the range of every branch, then the counts), so files
# larger than the memory work as well.
# Binning: whole-number branches over a range of less than 300 values get one bin per value, all others --n_bins
# equal bins over their full range.
#################################################################

import argparse
import os
import sys
import numpy as np

from dtscint.plot import utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
import dtscint.rootfile.utils as root_utils
from dtscint.terminal.output import log

# ---------------------------------------------------------------

TIMESTAMP_BRANCHES = ["ts"]  # branches which also get a plot of the time since the first entry

### histograms of the given branches of one tree, filled chunk by chunk
# returns {branch: [counts, edges, entries, underflow, overflow]}, and the smallest / largest value of every branch {branch: value}
def tree_histograms(path, tree, branches, n_bins, chunk_size):
    schema = root_load.schema_of_tree(path, tree)
    n_rows = root_load.number_of_rows(path, tree)
    chunks = root_utils.chunk_ranges(n_rows, chunk_size)

    # pass 1: range of the values of every branch
    log("reading tree of root file to find branch value ranges...")
    low, high = {}, {}
    for start, stop in chunks:
        rows = root_load.read_tree(path, tree, branches=branches, start=start, stop=stop)
        for branch in branches:
            values = root_utils.finite_values(rows[branch])
            if len(values) == 0:
                continue
            chunk_low, chunk_high = np.amin(values), np.amax(values)
            low[branch] = chunk_low if branch not in low else min(low[branch], chunk_low)
            high[branch] = chunk_high if branch not in high else max(high[branch], chunk_high)

    # bin edges: whole numbers from the data type of the branch
    log("determining histogram edges for each branch of the tree...")
    edges = {}
    for branch in branches:
        if branch not in low:
            edges[branch] = np.array([-0.5, 0.5])  # no values
            continue
        dtype = schema[branch][0] if isinstance(schema[branch], tuple) else schema[branch]
        whole_numbers = np.dtype(dtype).kind in "iub"
        edges[branch] = hist1d.edges_for_range(low[branch], high[branch], whole_numbers, n_bins)

    # pass 2: counts, added up over the chunks
    log("calculating histograms for each branch of the tree...")
    histograms = {}
    for branch in branches:
        histograms[branch] = [np.zeros(len(edges[branch]) - 1, dtype=np.int64), edges[branch], 0, 0, 0]
    for start, stop in chunks:
        rows = root_load.read_tree(path, tree, branches=branches, start=start, stop=stop)
        for branch in branches:
            counts, _, _, entries, underflow, overflow = hist1d.calculate_histogram(root_utils.finite_values(rows[branch]), edges[branch])
            histograms[branch][0] += counts
            histograms[branch][2] += entries
            histograms[branch][3] += underflow
            histograms[branch][4] += overflow
    return histograms, low, high

def plot_one(counts, edges, entries, underflow, overflow, name, xlabel, title, args, bin_unit=None, subdir=""):
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    hist1d.ax_plot_histogram(ax, counts, edges, entries, underflow, overflow, xlabel=xlabel, log_scale=args.log_scale, bin_unit=bin_unit)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, name, args, subdir=subdir)

def main():
    parser = argparse.ArgumentParser(description="Histograms of all branches of ROOT files.")
    parser.add_argument("--input_files", type=str, nargs="+", required=True, help="input file paths (.root)")
    parser.add_argument("--trees", type=str, default=None, help="comma separated trees to plot (default: all trees of each file)")
    parser.add_argument("--branches", type=str, default=None, help="comma separated branches to plot (default: all branches)")
    parser.add_argument("--chunk_size", type=int, default=1_000_000, help="number of rows read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    for path in args.input_files:
        root_load.check_input_file(path)
        file_name = os.path.splitext(os.path.basename(path))[0]
        trees = root_load.tree_names(path)
        if args.trees is not None:
            trees = [tree for tree in trees if tree in args.trees.split(",")]
        for tree in trees:
            branches = list(root_load.schema_of_tree(path, tree).keys())
            if args.branches is not None:
                branches = [branch for branch in branches if branch in args.branches.split(",")]
            n_rows = root_load.number_of_rows(path, tree)
            log(f"[plot histograms] {path}: tree \"{tree}\", {n_rows:,} rows, {len(branches)} branches")
            if n_rows == 0 or len(branches) == 0:
                continue

            histograms, low, high = tree_histograms(path, tree, branches, args.n_bins, args.chunk_size)
            for branch in branches:
                counts, edges, entries, underflow, overflow = histograms[branch]
                name = plot_utils.safe_name(f"{file_name}_{branch}")
                fig, ax = plt.subplots(1, 1, figsize=(12, 8))
                hist1d.ax_plot_histogram(ax, counts, edges, entries, underflow, overflow, xlabel=branch, log_scale=args.log_scale, bin_unit=None)
                ax.set_title(f"{file_name}: {tree} / {branch}", fontsize=12)
                fig.tight_layout()
                plot_utils.save_figure(fig, name, args, subdir=tree)

                if branch in TIMESTAMP_BRANCHES and branch in low:
                    counts, edges, entries, underflow, overflow = hist1d.time_histogram(path, tree, branch, low[branch], high[branch], args.n_bins, args.chunk_size)
                    name = plot_utils.safe_name(f"{file_name}_{tree}_{branch}_seconds")
                    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
                    hist1d.ax_plot_histogram(ax, counts, edges, entries, underflow, overflow, xlabel=f"time since the first entry [s] ({branch})", log_scale=args.log_scale, bin_unit="s")
                    ax.set_title(f"{file_name}: {tree} / {branch}, occupancy over the run", fontsize=12)
                    fig.tight_layout()
                    plot_utils.save_figure(fig, name, args, subdir=tree)

    plot_utils.show_figures(args)
    log("[plot histograms] DONE.")

if __name__ == "__main__":
    main()
