#################################################################
### superlayer fit results split by the hit multiplicity of their hit group and by the layer parity
# Two checks for systematic features in the fit results (e.g. a peak in the middle of the time box):
#   1. multiplicity: number of dt hits in the hit group of the fit (group_idx, root-to-dt_hit.py). A single muon gives
#      about 12 hits (plus secondary and noise hits); much larger groups are showers or noise bursts of many channels.
#      td, x0, tan_alpha, chi2_ndf and the ts spread of the 4 hits are plotted for groups with <= --max_group_hits hits
#      and for larger groups.
#   2. layer parity: td of the hits of the even layers (0, 2) and of the odd layers (1, 3), one plot per superlayer.
#      A time offset between the even and odd layers (e.g. of the TDC, see the testpulse calibration) moves features of
#      the two in opposite directions.
# Plots (in <store_plots>/dt_sl_fit_split/):
#   <file>_group_hits                       number of dt hits in the hit groups of the fits
#   <file>_multiplicity_<branch>            td, x0, tan_alpha, chi2_ndf, ts_spread: small vs large hit groups
#   <file>_parity_td_sl<n>                  td of even vs odd layers
# The dt hits and the fits are read in chunks of --chunk_size rows.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_fit_split"
MAX_GROUP_HITS_PLOTTED = 200   # groups with more hits are counted in the last bin
# histogram ranges: {branch: (low, high, n_bins, x label)}
BRANCHES = {
    "td": (-20, 620, 320, "drift time td [TU]"),
    "x0": (-22, 22, 220, "x0 [mm]"),
    "tan_alpha": (-1.7, 1.7, 170, "tan_alpha"),
    "chi2_ndf": (0, 20, 200, "chi2 / ndf"),
    "ts_spread": (-0.5, 600.5, 601, "ts spread = max(ts) - min(ts) of the 4 hits [TU]"),
}
SELECTIONS = ["small groups", "large groups"]

### step line of a histogram into ax
def draw_step(ax, histogram, label):
    counts = histogram.counts
    ax.step(histogram.edges, np.concatenate((counts, [counts[-1]])), where="post", linewidth=1, label=label)

### number of dt hits of every hit group: array indexed by group_idx
def hits_per_group(dt_hit_file, chunk_size, label):
    n_hits = root_load.number_of_rows(dt_hit_file, dt_hit_format.TREE)
    counts = np.zeros(0, dtype=np.int64)
    for start in range(0, n_hits, chunk_size):
        stop = min(start + chunk_size, n_hits)
        group_idx = root_load.read_tree(dt_hit_file, dt_hit_format.TREE, branches=["group_idx"], start=start, stop=stop)["group_idx"]
        chunk_counts = np.bincount(group_idx.astype(np.int64))
        if len(chunk_counts) > len(counts):
            counts = np.concatenate((counts, np.zeros(len(chunk_counts) - len(counts), dtype=np.int64)))
        counts[:len(chunk_counts)] += chunk_counts
        log(f"[{label}] dt hits {start:,} - {stop - 1:,} counted")
    return counts

def main():
    parser = argparse.ArgumentParser(description="SL fit results split by the hit multiplicity of their hit group and by the layer parity.")
    parser.add_argument("--fits_file", type=str, required=True, help="input file path: sl fits (.root)")
    parser.add_argument("--dt_hit_file", type=str, required=True, help="input file path: dt hits (.root) the fits were made of")
    parser.add_argument("--max_group_hits", type=int, default=20, help="split: hit groups with <= this many dt hits vs larger ones")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of rows read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl fit split"
    root_load.check_input_file(args.fits_file)
    root_load.check_input_file(args.dt_hit_file)
    n_fits = root_load.number_of_rows(args.fits_file, sl_fit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.fits_file))[0]
    log(f"[{label}] START \"{args.fits_file}\" ({n_fits:,} fits), hit groups from \"{args.dt_hit_file}\"")

    group_hits = hits_per_group(args.dt_hit_file, args.chunk_size, label)

    group_size_edges = np.arange(0, MAX_GROUP_HITS_PLOTTED + 2, 1, dtype=np.float64) - 0.5
    group_size = hist1d.Histogram(group_size_edges)
    split = {}
    for branch, (low, high, n_bins, _) in BRANCHES.items():
        split[branch] = {}
        for selection in SELECTIONS:
            split[branch][selection] = hist1d.Histogram(np.linspace(low, high, n_bins + 1))
    td_low, td_high, td_bins, _ = BRANCHES["td"]
    parity = {}
    for sl in dt_cells.superlayers():
        parity[sl] = {"even layers (0, 2)": hist1d.Histogram(np.linspace(td_low, td_high, td_bins + 1)),
                      "odd layers (1, 3)": hist1d.Histogram(np.linspace(td_low, td_high, td_bins + 1))}
    n_large = 0

    branches = ["sl", "ts", "group_idx", "td", "x0", "tan_alpha", "chi2_ndf"]
    for start in range(0, n_fits, args.chunk_size):
        stop = min(start + args.chunk_size, n_fits)
        fits = root_load.read_tree(args.fits_file, sl_fit_format.TREE, branches=branches, start=start, stop=stop)
        ts = fits["ts"].astype(np.int64)
        fits["ts_spread"] = np.max(ts, axis=1) - np.min(ts, axis=1)
        n_group_hits = group_hits[fits["group_idx"].astype(np.int64)]
        group_size.fill(np.minimum(n_group_hits, MAX_GROUP_HITS_PLOTTED))
        large = n_group_hits > args.max_group_hits
        n_large += int(np.count_nonzero(large))
        for branch in BRANCHES:
            values = fits[branch]
            for selection, selected in (("small groups", ~large), ("large groups", large)):
                split[branch][selection].fill(values[selected].reshape(-1))
        for sl in dt_cells.superlayers():
            of_sl = fits["sl"] == sl
            parity[sl]["even layers (0, 2)"].fill(fits["td"][of_sl][:, [0, 2]].reshape(-1))
            parity[sl]["odd layers (1, 3)"].fill(fits["td"][of_sl][:, [1, 3]].reshape(-1))
        log(f"[{label}] fits {start:,} - {stop - 1:,} done")
    log(f"[{label}] {n_fits:,} fits, {n_large:,} in hit groups with > {args.max_group_hits} dt hits ({100 * n_large / max(n_fits, 1):.2f}%)")

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    draw_step(ax, group_size, "fits")
    ax.axvline(args.max_group_hits + 0.5, color="0.5", linestyle="--", linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel(f"dt hits in the hit group of the fit (last bin: >= {MAX_GROUP_HITS_PLOTTED})")
    ax.set_ylabel("fits")
    ax.set_title(f"{file_name}: hit multiplicity of the hit groups of the fits", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_group_hits", args, subdir=SUBDIR)

    for branch, (_, _, _, xlabel) in BRANCHES.items():
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        draw_step(ax, split[branch]["small groups"], f"hit group with <= {args.max_group_hits} dt hits")
        draw_step(ax, split[branch]["large groups"], f"hit group with > {args.max_group_hits} dt hits")
        if args.log_scale or branch == "ts_spread":
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("entries")
        ax.legend(fontsize=9)
        ax.set_title(f"{file_name}: {branch} split by the hit multiplicity of the hit group", fontsize=12)
        fig.tight_layout()
        plot_utils.save_figure(fig, f"{file_name}_multiplicity_{branch}", args, subdir=SUBDIR)

    for sl in dt_cells.superlayers():
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        for name, histogram in parity[sl].items():
            draw_step(ax, histogram, name)
        ax.set_xlabel("drift time td [TU]")
        ax.set_ylabel("hits")
        ax.legend(fontsize=9)
        ax.set_title(f"{file_name}: td of the even and odd layers, SL {sl}", fontsize=12)
        fig.tight_layout()
        plot_utils.save_figure(fig, f"{file_name}_parity_td_sl{sl}", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
