#################################################################
### event display of one hit group: all dt hits and superlayer fits of a hit group
# A hit group (group_idx, root-to-dt_hit.py) is a set of dt hits of the chamber without a gap > HIT_GROUP_GAP_TU, e.g.
# one muon. For every chosen hit group one plot (in <store_plots>/dt_hit_group_display/) with two panels:
#   phi view (x-z):   the phi superlayers (SL 1, SL 3)
#   theta view (y-z): the theta superlayer (SL 2)
# showing the cells around the hits, every dt hit as a dot in its cell (coloured by its time after the first hit of the
# group), and with --fits_file every sl fit of the group: its track over the full height of the view (so the fits of
# SL 1 and SL 3 can be compared), drift circles and hit positions (dtscint/plot/dt_sl_fit.py).
# Choice of the hit groups:
#   --group_idx 12 345 ...    these hit groups
#   otherwise --n_random hit groups at random (--seed): of a random fit if --fits_file is given (only groups with at least
#   --min_fits fits), else of a random dt hit (only groups with at least --min_hits hits)
# Both files are sorted by group_idx, so the rows of a hit group are found by bisection; this is fast for large files.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib as mpl
import matplotlib.pyplot as plt

import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.dt_sl_fit as sl_fit_format
import dtscint.format.timestamp as timestamp_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.plot.dt_sl_fit as sl_fit_plot
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_hit_group_display"
CMAP = "viridis"
BLOCK_ROWS = 1000          # rows read at once when collecting the rows of a hit group
MARGIN_CELLS = 3           # cells drawn left and right of the hits and fits
MAX_TRIES_PER_GROUP = 200  # random choice: rows tried per hit group wanted
HIT_BRANCHES = ["ts", "sl", "ly", "wi", "idx", "group_idx"]

### value of a branch in one row
def value_at(path, tree, branch, row):
    return int(root_load.read_tree(path, tree, branches=[branch], start=row, stop=row + 1)[branch][0])

### all rows of a tree (sorted by group_idx) with group_idx == group, as {branch: array} (branches: None = all)
def rows_of_group(path, tree, group, branches=None):
    n_rows = root_load.number_of_rows(path, tree)
    # bisection: first row with group_idx >= group
    low, high = 0, n_rows
    while low < high:
        middle = (low + high) // 2
        if value_at(path, tree, "group_idx", middle) < group:
            low = middle + 1
        else:
            high = middle
    # read blocks from there until the group ends
    parts = []
    start = low
    while start < n_rows:
        stop = min(start + BLOCK_ROWS, n_rows)
        block = root_load.read_tree(path, tree, branches=branches, start=start, stop=stop)
        in_group = block["group_idx"].astype(np.int64) == group
        part = {}
        for branch in block:
            part[branch] = block[branch][in_group]
        parts.append(part)
        if not in_group[-1]:
            break
        start = stop
    rows = {}
    for branch in parts[0]:
        rows[branch] = np.concatenate([part[branch] for part in parts])
    return rows

### hit groups to draw
def choose_groups(args):
    if args.group_idx is not None:
        return list(args.group_idx)
    rng = np.random.default_rng(args.seed)
    if args.fits_file is not None:
        path, tree, minimum = args.fits_file, sl_fit_format.TREE, args.min_fits
    else:
        path, tree, minimum = args.dt_hit_file, dt_hit_format.TREE, args.min_hits
    n_rows = root_load.number_of_rows(path, tree)
    groups = []
    for row in rng.integers(0, n_rows, size=args.n_random * MAX_TRIES_PER_GROUP):
        group = value_at(path, tree, "group_idx", int(row))
        if group in groups:
            continue
        if minimum > 1 and len(rows_of_group(path, tree, group, branches=["group_idx"])["group_idx"]) < minimum:
            continue
        groups.append(group)
        if len(groups) == args.n_random:
            break
    if len(groups) < args.n_random:
        log(f"only {len(groups)} hit groups found which pass the selection")
    return groups

### one view (list of superlayers) into ax: cells, hits, fits; returns False if there is nothing to draw
def draw_view(ax, sls, hits, fits, ts_first, norm, view_name):
    if len(sls) == 0:
        return False
    axis = dt_cells.measured_axis(sls[0])
    # horizontal range: the cells of the hits and of the fits of these superlayers
    positions = []
    for i in range(len(hits["ts"])):
        if int(hits["sl"][i]) in sls:
            positions.append(dt_cells.wire_position(int(hits["sl"][i]), int(hits["ly"][i]), int(hits["wi"][i]))[0])
    for fit in fits:
        if fit["sl"] in sls:
            positions.append(sl_fit_plot.reference_wire(fit)[0])
    if len(positions) == 0:
        ax.set_title(f"{view_name}: no dt hits", fontsize=10)
        ax.axis("off")
        return False
    cell_width = dt_cells.cell_box(sls[0], 0, dt_cells.wires(sls[0], 0)[0])[1][axis]
    h_low = min(positions) - MARGIN_CELLS * cell_width
    h_high = max(positions) + MARGIN_CELLS * cell_width
    z_low, z_high = sl_fit_plot.z_range(sls)

    for sl in sls:
        sl_fit_plot.draw_cells(ax, sl, h_low, h_high)
        sl_fit_plot.draw_hits(ax, sl, hits, ts_first, norm, CMAP, h_low, h_high)
    k = 0
    for fit in fits:
        if fit["sl"] not in sls:
            continue
        color = sl_fit_plot.FIT_COLORS[k % len(sl_fit_plot.FIT_COLORS)]
        sl_fit_plot.draw_fit_cells(ax, fit, color, linewidth=1.2, inset=0.8 * (k % 4))
        sl_fit_plot.draw_fit(ax, fit, color, z_low - 5, z_high + 5,
                             label=f"{sl_fit_plot.fit_label(fit)}, t0 - first hit {(fit['t0'] - ts_first) * timestamp_format.TU_NS:.0f} ns")
        k += 1
    ax.set_xlim(h_low, h_high)
    ax.set_ylim(z_low - 10, z_high + 10)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{'xyz'[axis]} [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title(f"{view_name}: SL {', '.join(str(sl) for sl in sls)}, {k} sl fits", fontsize=10)
    if k > 0:
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    return True

def main():
    parser = argparse.ArgumentParser(description="Event display of one hit group: all dt hits and sl fits.")
    parser.add_argument("--dt_hit_file", type=str, required=True, help="input file path: dt hits (.root)")
    parser.add_argument("--fits_file", type=str, default=None, help="input file path: sl fits (.root) of these dt hits, e.g. after the cuts (optional)")
    parser.add_argument("--group_idx", type=int, nargs="+", default=None, help="hit groups to draw")
    parser.add_argument("--n_random", type=int, default=5, help="number of hit groups chosen at random (without --group_idx)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random choice")
    parser.add_argument("--min_fits", type=int, default=1, help="random choice with --fits_file: only hit groups with at least this many fits")
    parser.add_argument("--min_hits", type=int, default=1, help="random choice without --fits_file: only hit groups with at least this many dt hits")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "hit group display"
    root_load.check_input_file(args.dt_hit_file)
    if args.fits_file is not None:
        root_load.check_input_file(args.fits_file)
    file_name = os.path.splitext(os.path.basename(args.dt_hit_file))[0]
    log(f"[{label}] START \"{args.dt_hit_file}\"" + ("" if args.fits_file is None else f", fits \"{args.fits_file}\""))

    phi_sls = [sl for sl in dt_cells.superlayers() if dt_cells.orientation(sl) == "phi"]
    theta_sls = [sl for sl in dt_cells.superlayers() if dt_cells.orientation(sl) == "theta"]
    for group in choose_groups(args):
        hits = rows_of_group(args.dt_hit_file, dt_hit_format.TREE, group, branches=HIT_BRANCHES)
        if len(hits["ts"]) == 0:
            log(f"[{label}] WARNING: no dt hits in hit group {group:,}")
            continue
        fits = []
        if args.fits_file is not None:
            fit_rows = rows_of_group(args.fits_file, sl_fit_format.TREE, group)
            for i in range(len(fit_rows["group_idx"])):
                fits.append(sl_fit_plot.fit_of_row(fit_rows, i))
        ts_first = int(np.amin(hits["ts"]))
        duration_ns = (int(np.amax(hits["ts"])) - ts_first) * timestamp_format.TU_NS
        norm = mpl.colors.Normalize(vmin=0, vmax=max(duration_ns, 1.0))

        fig, (ax_phi, ax_theta) = plt.subplots(2, 1, figsize=(15, 11), layout="constrained", gridspec_kw={"height_ratios": [2.2, 1]})
        draw_view(ax_phi, phi_sls, hits, fits, ts_first, norm, "phi view (x-z)")
        draw_view(ax_theta, theta_sls, hits, fits, ts_first, norm, "theta view (y-z)")
        fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=[ax_phi, ax_theta], location="bottom", shrink=0.5, aspect=40,
                     label="dt hits: ts - ts of the first hit of the group [ns]")
        hits_per_sl = ", ".join(f"SL {sl}: {int(np.count_nonzero(hits['sl'] == sl))}" for sl in dt_cells.superlayers())
        fig.suptitle(f"{file_name}: hit group {group:,}, {len(hits['ts'])} dt hits ({hits_per_sl}) within {duration_ns:.0f} ns, "
                     f"{len(fits)} sl fits\nfirst hit ts = {ts_first:,} TU ({ts_first * timestamp_format.TU_S:.6f} s)", fontsize=11)
        plot_utils.save_figure(fig, f"{file_name}_group_{group}", args, subdir=SUBDIR)
        log(f"[{label}] hit group {group:,}: {len(hits['ts'])} dt hits, {len(fits)} sl fits")

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
