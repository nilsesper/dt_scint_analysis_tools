#################################################################
### time spread of the 4 hits of the superlayer fits, and the fit results split by it
# ts spread = max(ts) - min(ts) of the 4 hits (TU). Four hits at (almost) the same time are fitted perfectly by
#     +a / -a: vertical track through the middle of the half cell (x0 = +-10.5 mm, tan_alpha = 0, td = T_max / 2)
#     +-b, +-c: track at the angle limit (x0 = -+21 mm, tan_alpha = -+21/13 = -+1.6, td = T_max)
# and give the spikes in these distributions. A real muon has a spread of a few TU only in the rare case of a vertical
# track within about 0.1 mm of the middle of the half cell.
# Plots (in <store_plots>/dt_sl_fit_ts_spread/):
#   <file>_ts_spread                  spread of all fits, one line per shape (log scale)
#   <file>_split_<branch>             td, x0, tan_alpha, chi2_ndf: all fits, spread <= --max_spread_tu, spread > --max_spread_tu
# The fits are read in chunks of --chunk_size rows.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.dt.sl_pattern_shapes as sl_pattern_shapes
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_fit_ts_spread"
# histogram ranges of the split plots: {branch: (low, high, n_bins, x label)}
SPLIT_BRANCHES = {
    "td": (-20, 620, 320, "drift time td [TU]"),
    "x0": (-22, 22, 220, "x0 [mm]"),
    "tan_alpha": (-1.7, 1.7, 170, "tan_alpha"),
    "chi2_ndf": (0, 20, 200, "chi2 / ndf"),
}

### step line of a histogram into ax
def draw_step(ax, histogram, label):
    counts = histogram.counts
    ax.step(histogram.edges, np.concatenate((counts, [counts[-1]])), where="post", linewidth=1, label=label)

def main():
    parser = argparse.ArgumentParser(description="Time spread of the 4 hits of the sl fits, and the fit results split by it.")
    parser.add_argument("--fits_file", type=str, required=True, help="input file path: sl fits (.root)")
    parser.add_argument("--max_spread_tu", type=int, default=3, help="split: fits with ts spread <= this (TU) vs the others")
    parser.add_argument("--only_fit_ok", action="store_true", help="only fits with fit_ok = 1")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of fits read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl fit ts spread"
    root_load.check_input_file(args.fits_file)
    n_fits = root_load.number_of_rows(args.fits_file, sl_fit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.fits_file))[0]
    log(f"[{label}] START \"{args.fits_file}\" ({n_fits:,} fits), split at spread {args.max_spread_tu} TU")

    # spread histograms per shape: bins of 1 TU, centered on whole numbers
    spread_edges = np.arange(0, 701, 1, dtype=np.float64) - 0.5
    spread = {}
    for shape in sl_pattern_shapes.SHAPES:
        spread[shape["name"]] = hist1d.Histogram(spread_edges)
    # split histograms: split[branch][selection]
    selections = ["all", "small spread", "large spread"]
    split = {}
    for branch, (low, high, n_bins, _) in SPLIT_BRANCHES.items():
        split[branch] = {}
        for selection in selections:
            split[branch][selection] = hist1d.Histogram(np.linspace(low, high, n_bins + 1))
    n_selected = 0
    n_small = 0

    branches = ["fit_ok", "pat_type", "ts"] + list(SPLIT_BRANCHES.keys())
    for start in range(0, n_fits, args.chunk_size):
        stop = min(start + args.chunk_size, n_fits)
        fits = root_load.read_tree(args.fits_file, sl_fit_format.TREE, branches=branches, start=start, stop=stop)
        if args.only_fit_ok:
            ok = fits["fit_ok"] == 1
            for branch in fits:
                fits[branch] = fits[branch][ok]
        ts = fits["ts"].astype(np.int64)
        ts_spread = np.max(ts, axis=1) - np.min(ts, axis=1)
        small = ts_spread <= args.max_spread_tu
        n_selected += len(ts_spread)
        n_small += int(np.count_nonzero(small))
        for pat_type, shape in enumerate(sl_pattern_shapes.SHAPES):
            spread[shape["name"]].fill(ts_spread[fits["pat_type"] == pat_type])
        for branch in SPLIT_BRANCHES:
            values = fits[branch]
            if values.ndim == 2:   # one value per hit (td): every hit of the fit
                select = {"all": np.ones(values.shape, dtype=bool), "small spread": np.repeat(small[:, None], values.shape[1], axis=1),
                          "large spread": np.repeat(~small[:, None], values.shape[1], axis=1)}
            else:
                select = {"all": np.ones(len(values), dtype=bool), "small spread": small, "large spread": ~small}
            for selection in selections:
                split[branch][selection].fill(values[select[selection]])
        log(f"[{label}] fits {start:,} - {stop - 1:,} done")
    log(f"[{label}] {n_selected:,} fits, {n_small:,} with ts spread <= {args.max_spread_tu} TU ({100 * n_small / max(n_selected, 1):.2f}%)")

    # spread per shape
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    for shape in sl_pattern_shapes.SHAPES:
        draw_step(ax, spread[shape["name"]], f"shape {shape['name']}")
    ax.set_yscale("log")
    ax.set_xlabel("ts spread = max(ts) - min(ts) of the 4 hits [TU]")
    ax.set_ylabel("fits / TU")
    ax.legend(fontsize=9)
    ax.set_title(f"{file_name}: time spread of the hits of the fits", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_ts_spread", args, subdir=SUBDIR)

    # fit results split by the spread
    for branch, (_, _, _, xlabel) in SPLIT_BRANCHES.items():
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        draw_step(ax, split[branch]["all"], "all")
        draw_step(ax, split[branch]["small spread"], f"ts spread <= {args.max_spread_tu} TU")
        draw_step(ax, split[branch]["large spread"], f"ts spread > {args.max_spread_tu} TU")
        if args.log_scale:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("entries")
        ax.legend(fontsize=9)
        ax.set_title(f"{file_name}: {branch} split by the ts spread of the 4 hits", fontsize=12)
        fig.tight_layout()
        plot_utils.save_figure(fig, f"{file_name}_split_{branch}", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
