#################################################################
### superlayer fits: the best and the second-best laterality
# For every fit with at least two lateralities within the bounds (lat_ok), the second-best one (next lowest chi2 / ndf
# of the ok ones, from lat_chi2_ndf) is fitted again (dt/sl_fit.py fit_laterality, with the drift velocity of the fit).
# A fit is "ambiguous" if delta = chi2_ndf(second best) - chi2_ndf(best) < --max_delta_chi2_ndf.
# Plots (in <store_plots>/dt_sl_fit_second_laterality/):
#   <file>_delta_chi2_ndf             delta of all fits with a second ok laterality (log scale)
#   <file>_<branch>                   td, x0, tan_alpha of: the best laterality of the unambiguous fits, the best and the
#                                     second-best laterality of the ambiguous fits
#   <file>_lateralities               ambiguous fits: which laterality is best and which second best, per shape
# The fits are read in chunks of --chunk_size rows.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.dt.drift as drift
import dtscint.dt.sl_fit as sl_fit
import dtscint.dt.sl_pattern_shapes as sl_pattern_shapes
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_fit_second_laterality"
# histogram ranges: {branch: (low, high, n_bins, x label)}
BRANCHES = {
    "td": (-20, 620, 320, "drift time td [TU]"),
    "x0": (-25, 25, 250, "x0 [mm]"),
    "tan_alpha": (-1.7, 1.7, 170, "tan_alpha"),
}
SELECTIONS = ["unambiguous: best", "ambiguous: best", "ambiguous: second best"]

### step line of a histogram into ax
def draw_step(ax, histogram, label):
    counts = histogram.counts
    ax.step(histogram.edges, np.concatenate((counts, [counts[-1]])), where="post", linewidth=1, label=label)

### name of a laterality, e.g. [-1, 1, -1, 1] -> "lrlr"
def laterality_name(lat):
    name = ""
    for value in lat:
        name += "r" if value > 0 else "l"
    return name

### fit of the second-best laterality: {"td" (n, 4), "x0", "tan_alpha"} for the rows of fits (nan where there is none)
def fit_second_best(fits, second, has_second):
    n = len(fits["sl"])
    result = {"td": np.full((n, sl_fit_format.N_LAYERS), np.nan), "x0": np.full(n, np.nan), "tan_alpha": np.full(n, np.nan)}
    ts = fits["ts"].astype(np.int64)
    ts_rel = (ts - ts[:, sl_fit.REFERENCE_LAYER][:, None]).astype(np.float64)
    for sl in dt_cells.superlayers():
        for pat_type, shape in enumerate(sl_pattern_shapes.SHAPES):
            x_wire, z_wire = sl_fit.shape_frame(sl, shape)
            for k, lat in enumerate(shape["lateralities"]):
                rows = np.flatnonzero(has_second & (fits["sl"] == sl) & (fits["pat_type"] == pat_type) & (second == k))
                if len(rows) == 0:
                    continue
                # the drift velocity of the fit (the same for all rows of a file); the timestamp error does not change the parameters
                v = drift.velocity_mm_per_tu(fits["vd"][rows[0]])
                fit = sl_fit.fit_laterality(ts_rel[rows], lat, x_wire, z_wire, v, 1.0)
                result["td"][rows] = ts_rel[rows] - fit["t0_rel"][:, None]
                result["x0"][rows] = fit["x0"]
                result["tan_alpha"][rows] = fit["tan_alpha"]
    return result

def main():
    parser = argparse.ArgumentParser(description="Best vs second-best laterality of the sl fits.")
    parser.add_argument("--fits_file", type=str, required=True, help="input file path: sl fits (.root)")
    parser.add_argument("--max_delta_chi2_ndf", type=float, default=1.0,
                        help="ambiguous: chi2_ndf of the second-best laterality less than this above the best one")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of fits read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl fit second laterality"
    root_load.check_input_file(args.fits_file)
    n_fits = root_load.number_of_rows(args.fits_file, sl_fit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.fits_file))[0]
    log(f"[{label}] START \"{args.fits_file}\" ({n_fits:,} fits), ambiguous: delta chi2_ndf < {args.max_delta_chi2_ndf:g}")

    delta_histogram = hist1d.Histogram(np.linspace(0, 50, 501))
    split = {}
    for branch, (low, high, n_bins, _) in BRANCHES.items():
        split[branch] = {}
        for selection in SELECTIONS:
            split[branch][selection] = hist1d.Histogram(np.linspace(low, high, n_bins + 1))
    # pairs[shape name][(best, second)]: number of ambiguous fits
    pairs = {}
    for shape in sl_pattern_shapes.SHAPES:
        pairs[shape["name"]] = {}
    n_ok = 0
    n_with_second = 0
    n_ambiguous = 0

    branches = ["fit_ok", "sl", "pat_type", "ts", "vd", "lat_chi2_ndf", "lat_ok", "td", "x0", "tan_alpha"]
    for start in range(0, n_fits, args.chunk_size):
        stop = min(start + args.chunk_size, n_fits)
        fits = root_load.read_tree(args.fits_file, sl_fit_format.TREE, branches=branches, start=start, stop=stop)
        ok = fits["fit_ok"] == 1
        for branch in fits:
            fits[branch] = fits[branch][ok]
        n_ok += len(fits["sl"])

        # best and second best of the ok lateralities
        chi2_of_ok = np.where(fits["lat_ok"] == 1, fits["lat_chi2_ndf"], np.inf)
        order = np.argsort(chi2_of_ok, axis=1, kind="stable")
        best = order[:, 0]
        second = order[:, 1]
        rows = np.arange(len(best))
        has_second = np.isfinite(chi2_of_ok[rows, second])
        delta = chi2_of_ok[rows, second] - chi2_of_ok[rows, best]
        ambiguous = has_second & (delta < args.max_delta_chi2_ndf)
        n_with_second += int(np.count_nonzero(has_second))
        n_ambiguous += int(np.count_nonzero(ambiguous))
        delta_histogram.fill(delta[has_second])

        second_fit = fit_second_best(fits, second, ambiguous)
        for branch in BRANCHES:
            split[branch]["unambiguous: best"].fill(fits[branch][~ambiguous].reshape(-1))
            split[branch]["ambiguous: best"].fill(fits[branch][ambiguous].reshape(-1))
            split[branch]["ambiguous: second best"].fill(second_fit[branch][ambiguous].reshape(-1))
        for pat_type, shape in enumerate(sl_pattern_shapes.SHAPES):
            of_shape = ambiguous & (fits["pat_type"] == pat_type)
            for b, s in zip(best[of_shape], second[of_shape]):
                key = (int(b), int(s))
                pairs[shape["name"]][key] = pairs[shape["name"]].get(key, 0) + 1
        log(f"[{label}] fits {start:,} - {stop - 1:,} done")

    log(f"[{label}] {n_ok:,} fits with fit_ok, {n_with_second:,} with a second ok laterality, {n_ambiguous:,} ambiguous "
        f"({100 * n_ambiguous / max(n_ok, 1):.1f}%)")
    for shape in sl_pattern_shapes.SHAPES:
        for (b, s), count in sorted(pairs[shape["name"]].items(), key=lambda item: -item[1]):
            log(f"[{label}]   shape {shape['name']}: best {laterality_name(shape['lateralities'][b])}, "
                f"second best {laterality_name(shape['lateralities'][s])}: {count:,}")

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    draw_step(ax, delta_histogram, "fits with a second ok laterality")
    ax.axvline(args.max_delta_chi2_ndf, color="0.5", linestyle="--", linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("chi2_ndf(second best) - chi2_ndf(best)")
    ax.set_ylabel("fits")
    ax.set_title(f"{file_name}: chi2 difference of the best two lateralities", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_delta_chi2_ndf", args, subdir=SUBDIR)

    for branch, (_, _, _, xlabel) in BRANCHES.items():
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        for selection in SELECTIONS:
            draw_step(ax, split[branch][selection], selection)
        if args.log_scale:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("entries")
        ax.legend(fontsize=9)
        ax.set_title(f"{file_name}: {branch}, best and second-best laterality (ambiguous: delta chi2_ndf < {args.max_delta_chi2_ndf:g})", fontsize=11)
        fig.tight_layout()
        plot_utils.save_figure(fig, f"{file_name}_{branch}", args, subdir=SUBDIR)

    fig, ax = plt.subplots(1, 1, figsize=(14, 7))
    names = []
    counts = []
    for shape in sl_pattern_shapes.SHAPES:
        for (b, s), count in sorted(pairs[shape["name"]].items()):
            names.append(f"{shape['name']}: {laterality_name(shape['lateralities'][b])} > {laterality_name(shape['lateralities'][s])}")
            counts.append(count)
    ax.bar(np.arange(len(counts)), counts)
    ax.set_xticks(np.arange(len(counts)))
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("ambiguous fits")
    ax.set_title(f"{file_name}: ambiguous fits by best > second-best laterality", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_lateralities", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
