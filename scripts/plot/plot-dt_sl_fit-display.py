#################################################################
### event display of superlayer fits: the superlayer view of one fit
# For every chosen fit one plot (in <store_plots>/dt_sl_fit_display/): the cells of the superlayer around the fit at
# their real position, the fitted track with the drift circles of its 4 hits (filled marker: side of the laterality,
# open marker: mirrored side), the tracks of the other lateralities within the bounds (dashed, fitted again), and with
# --dt_hit_file all other dt hits of the superlayer within --window_tu, coloured by their time relative to t0
# (dtscint/plot/dt_sl_fit.py).
# Choice of the fits:
#   --fit_idx 12 345 ...      these fits (idx of the fit, also in files after cuts)
#   otherwise --n_random fits at random (--seed) out of the fits which pass all given selections:
#   --sl, --pat_type, --chi2_ndf_min/max, --x0_min/max, --tan_alpha_min/max, --max_ts_spread
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib as mpl
import matplotlib.pyplot as plt

import dtscint.dt.sl_pattern_shapes as sl_pattern_shapes
import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.plot.dt_sl_fit as sl_fit_plot
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_sl_fit_display"
CMAP = "coolwarm"
HIT_ROWS_AROUND = 2000   # dt hit rows read around a fit (more if the time window is not covered)

### rows of the fits to draw
def choose_rows(args, n_fits):
    if args.fit_idx is not None:
        idx = root_load.read_tree(args.fits_file, sl_fit_format.TREE, branches=["idx"])["idx"].astype(np.int64)
        rows = []
        for wanted in args.fit_idx:
            found = np.flatnonzero(idx == wanted)
            if len(found) == 0:
                raise ValueError(f"No fit with idx {wanted} in {args.fits_file}")
            rows.append(int(found[0]))
        return rows
    branches = ["sl", "pat_type", "chi2_ndf", "x0", "tan_alpha", "ts"]
    fits = root_load.read_tree(args.fits_file, sl_fit_format.TREE, branches=branches)
    allowed = np.ones(n_fits, dtype=bool)
    if args.sl is not None:
        allowed &= fits["sl"] == args.sl
    if args.pat_type is not None:
        allowed &= fits["pat_type"] == args.pat_type
    for branch, low, high in (("chi2_ndf", args.chi2_ndf_min, args.chi2_ndf_max), ("x0", args.x0_min, args.x0_max),
                              ("tan_alpha", args.tan_alpha_min, args.tan_alpha_max)):
        if low is not None:
            allowed &= fits[branch] >= low
        if high is not None:
            allowed &= fits[branch] <= high
    if args.max_ts_spread is not None:
        ts = fits["ts"].astype(np.int64)
        allowed &= (np.max(ts, axis=1) - np.min(ts, axis=1)) <= args.max_ts_spread
    candidates = np.flatnonzero(allowed)
    log(f"{len(candidates):,} fits pass the selection")
    if len(candidates) == 0:
        raise RuntimeError("No fit passes the selection")
    rng = np.random.default_rng(args.seed)
    return sorted(rng.choice(candidates, size=min(args.n_random, len(candidates)), replace=False).tolist())

### the dt hits of the superlayer of the fit within window_tu around its hits (dt hit file: idx = row, sorted by time)
def hits_around(hits_file, fit, window_tu, n_hits):
    ts_low = int(np.amin(fit["ts"])) - window_tu
    ts_high = int(np.amax(fit["ts"])) + window_tu
    rows_around = HIT_ROWS_AROUND
    while True:
        start = max(int(np.amin(fit["dt_hit_idx"])) - rows_around, 0)
        stop = min(int(np.amax(fit["dt_hit_idx"])) + rows_around + 1, n_hits)
        hits = root_load.read_tree(hits_file, dt_hit_format.TREE, branches=["ts", "sl", "ly", "wi", "idx"], start=start, stop=stop)
        if (start == 0 or hits["ts"][0] < ts_low) and (stop == n_hits or hits["ts"][-1] > ts_high):
            break
        rows_around *= 4
    keep = (hits["sl"] == fit["sl"]) & (hits["ts"] >= ts_low) & (hits["ts"] <= ts_high) & ~np.isin(hits["idx"], fit["dt_hit_idx"])
    selected = {}
    for branch in hits:
        selected[branch] = hits[branch][keep]
    return selected

def main():
    parser = argparse.ArgumentParser(description="Event display of superlayer fits in their superlayer.")
    parser.add_argument("--fits_file", type=str, required=True, help="input file path: sl fits (.root)")
    parser.add_argument("--dt_hit_file", type=str, default=None, help="input file path: dt hits (.root) the fits were made of (optional)")
    parser.add_argument("--fit_idx", type=int, nargs="+", default=None, help="idx of the fits to draw")
    parser.add_argument("--n_random", type=int, default=5, help="number of fits chosen at random (without --fit_idx)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random choice")
    parser.add_argument("--sl", type=int, default=None, help="selection: superlayer")
    parser.add_argument("--pat_type", type=int, default=None,
                        help="selection: shape (" + ", ".join(f"{i} = {s['name']}" for i, s in enumerate(sl_pattern_shapes.SHAPES)) + ")")
    parser.add_argument("--chi2_ndf_min", type=float, default=None, help="selection: chi2 / ndf >= this")
    parser.add_argument("--chi2_ndf_max", type=float, default=None, help="selection: chi2 / ndf <= this")
    parser.add_argument("--x0_min", type=float, default=None, help="selection: x0 >= this (mm)")
    parser.add_argument("--x0_max", type=float, default=None, help="selection: x0 <= this (mm)")
    parser.add_argument("--tan_alpha_min", type=float, default=None, help="selection: tan_alpha >= this")
    parser.add_argument("--tan_alpha_max", type=float, default=None, help="selection: tan_alpha <= this")
    parser.add_argument("--max_ts_spread", type=int, default=None, help="selection: max(ts) - min(ts) of the 4 hits <= this (TU)")
    parser.add_argument("--window_tu", type=int, default=1000, help="other dt hits drawn: this time (TU) before the first and after the last hit of the fit")
    parser.add_argument("--n_wires_around", type=int, default=3, help="wires drawn on each side of the wire of layer 3")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "sl fit display"
    root_load.check_input_file(args.fits_file)
    n_fits = root_load.number_of_rows(args.fits_file, sl_fit_format.TREE)
    n_hits = None
    if args.dt_hit_file is not None:
        root_load.check_input_file(args.dt_hit_file)
        n_hits = root_load.number_of_rows(args.dt_hit_file, dt_hit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.fits_file))[0]
    log(f"[{label}] START \"{args.fits_file}\" ({n_fits:,} fits)")

    for row in choose_rows(args, n_fits):
        fit = sl_fit_plot.fit_of_row(root_load.read_tree(args.fits_file, sl_fit_format.TREE, start=row, stop=row + 1), 0)
        sl = fit["sl"]
        h3, _ = sl_fit_plot.reference_wire(fit)
        cell_width = dt_cells.cell_box(sl, 3, int(fit["wi"][3]))[1][dt_cells.measured_axis(sl)]
        h_low = h3 - (args.n_wires_around + 0.5) * cell_width
        h_high = h3 + (args.n_wires_around + 0.5) * cell_width
        z_low, z_high = sl_fit_plot.z_range([sl])
        t0 = float(fit["t0"])
        window_ns = args.window_tu * timestamp_format.TU_NS
        norm = mpl.colors.Normalize(vmin=-window_ns, vmax=window_ns)

        fig, ax = plt.subplots(1, 1, figsize=(15, 5.5), layout="constrained")
        sl_fit_plot.draw_cells(ax, sl, h_low, h_high)
        n_other_hits = 0
        if args.dt_hit_file is not None:
            hits = hits_around(args.dt_hit_file, fit, args.window_tu, n_hits)
            n_other_hits = len(hits["ts"])
            sl_fit_plot.draw_hits(ax, sl, hits, int(round(t0)), norm, CMAP, h_low, h_high)
            fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=ax, location="bottom", shrink=0.5, aspect=40,
                         label="other dt hits: ts - t0 of the fit [ns]")
        sl_fit_plot.draw_fit_cells(ax, fit, "black")
        sl_fit_plot.draw_other_lateralities(ax, fit, z_low - 5, z_high + 5)
        sl_fit_plot.draw_fit(ax, fit, "tab:red", z_low - 5, z_high + 5, label=sl_fit_plot.fit_label(fit))
        for ly in range(sl_fit_plot.N_LAYERS):
            h_wire, z_wire = dt_cells.wire_position(sl, ly, int(fit["wi"][ly]))
            ax.text(h_wire, z_wire + 2.0, f"td {fit['td'][ly] * timestamp_format.TU_NS:.0f} ns, res {fit['residual'][ly]:+.1f} TU",
                    ha="center", va="bottom", fontsize=6, color="tab:red", zorder=8, clip_on=True)
        ax.set_xlim(h_low, h_high)
        ax.set_ylim(z_low - 12, z_high + 8)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{'xyz'[dt_cells.measured_axis(sl)]} [mm]")
        ax.set_ylabel("z [mm]")
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
        ts = fit["ts"].astype(np.int64)
        fig.suptitle(f"{file_name}: {sl_fit_plot.fit_label(fit)}, hit group {int(fit['group_idx'])}, pattern {int(fit['dt_sl_pattern_idx'])}\n"
                     f"t0 = {t0:,.1f} TU ({t0 * timestamp_format.TU_S:.6f} s), x0 = {fit['x0']:.2f} mm, tan_alpha = {fit['tan_alpha']:.3f}, "
                     f"vd = {fit['vd']:.1f} um/ns, fit_ok = {fit['fit_ok']}, {fit['n_lat_ok']} lateralities within the bounds, "
                     f"ts spread {int(np.max(ts) - np.min(ts))} TU, {n_other_hits} other dt hits within {args.window_tu} TU", fontsize=10)
        plot_utils.save_figure(fig, f"{file_name}_fit_{fit['idx']}", args, subdir=SUBDIR)
        log(f"[{label}] {sl_fit_plot.fit_label(fit)}")

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
