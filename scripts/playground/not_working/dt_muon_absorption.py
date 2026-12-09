#################################################################
### analysis of muon absorption
# Two runs: dt muons without absorber (reference) and with an absorber above the chamber.
# The tracks are projected back to the height of the absorber and counted in x-y bins.
#
# ABCD method (normalization independent of measuring time, global efficiency and dead cells):
#                          absorber region   control region
#   run with absorber           A                 B
#   run without absorber        C                 D
#   R = (A/B) / (C/D),  error: R * sqrt(1/A + 1/B + 1/C + 1/D)
#   1 - R = fraction of the muons removed by the absorber
# Control region: all bins further than --control_gap from the absorber, with at least --min_counts reference entries.
#
# Checks:
#   - control boxes: regions of the absorber size, placed on a grid over the chamber, at least --control_distance
#     away from the absorber and at least --control_edge_margin away from the chamber edge, must give R compatible with 1
#   - R against the height of the back-projection has its minimum at the absorber height
#   - with --scan_controls: the same height scan for the control boxes must be flat at 1
#     (a dip there means a difference between the runs, not the absorber)
#################################################################

import argparse
import sys
import numpy as np

from analysis_tools.utils.root_utils import log
from analysis_tools.utils import plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter

from analysis_tools.utils import data_utils, hist_utils, muon_utils, root_utils
from analysis_tools.utils import dt_chamber_utils
from analysis_tools.params import params

# ---------------------------------------------------------------

MUON_KEYS = ["x0", "y0", "z0", "theta", "phi", "ts"]

# z: height, x: along theta wires, y: along phi wires
chamber_top_left_corner = (0, 0, 273.95+53.5) # x,y,z
absorber_positions = [ # ((x0,x1),(y0,y1),(z0,z1))
    ( # ABSORBER FOR DATASET 2026-10-16_13-32-28_absorber
        (chamber_top_left_corner[0]+80, chamber_top_left_corner[0]+80 +300),
        (chamber_top_left_corner[1]+950, chamber_top_left_corner[1]+950 +200),
        (chamber_top_left_corner[2]+200, chamber_top_left_corner[2]+200 +50),
    ),
    # ( # ABSORBER FOR DATASET ...
    # ),
]

### colorbar with scientific notation for large numbers
def add_colorbar(fig, ax, im_obj, label, cmap=None):
    if cmap is not None:
        im_obj.set_cmap(cmap)
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits([-3, 3])
    cbar = fig.colorbar(im_obj, ax=ax, fraction=0.05, format=formatter)
    cbar.set_label(label)

### read dt muons, apply the cuts, keep only MUON_KEYS
def read_muons(path, cuts, label):
    keys = []
    for key in MUON_KEYS:
        keys.append(key)
    for cut in cuts:
        if cut[0] not in keys:
            keys.append(cut[0])
    log(f"###### Importing dt muons {label} from {path}...")
    dt_muons = root_utils.read_tree(path, root_utils.DEFAULT_TREE, branches=keys)
    n_all = root_utils.length(dt_muons)
    if len(cuts) > 0:
        dt_muons = data_utils.cut_data(dt_muons, cuts, silent=True)
        log(f"cuts {cuts}: {root_utils.length(dt_muons):,} / {n_all:,} muons selected")
    muon_branches = {}
    for key in MUON_KEYS:
        muon_branches[key] = dt_muons[key]
    if root_utils.length(muon_branches) == 0:
        raise RuntimeError(f"No dt muons {label}.")
    duration = plot_utils.TS_UNIT_NS * 1e-9 * float(np.amax(muon_branches["ts"]) - np.amin(muon_branches["ts"]))
    n_muons = root_utils.length(muon_branches)
    log(f"measurement duration {label} = {duration:.1f} s, dt muon count: {n_muons:,}")
    if duration > 0:
        log(f"dt muon rate {label}: {n_muons / duration:.3f} +- {np.sqrt(n_muons) / duration:.3f} Hz")
    return muon_branches, duration

### middle of the absorber in z
def absorber_center_z(absorber):
    z0, z1 = absorber[2]
    return z0 + (z1 - z0) / 2

### bin edges of the x-y maps (SL 3 area plus a margin)
def xy_edges(bin_width, margin=200):
    box = dt_chamber_utils.superlayer_box(sl=3)
    x_edges = np.arange(box["low"][dt_chamber_utils.X] - margin, box["high"][dt_chamber_utils.X] + margin + bin_width, bin_width)
    y_edges = np.arange(box["low"][dt_chamber_utils.Y] - margin, box["high"][dt_chamber_utils.Y] + margin + bin_width, bin_width)
    return x_edges, y_edges

### counts of the tracks in the x-y plane at height z (rows: y, columns: x)
def xy_counts(muons, z, x_edges, y_edges):
    muons_at_z = muon_utils.change_muon_base_point(muons=muons, z_new=z, silent=True)
    counts, _, _ = np.histogram2d(x=muons_at_z["y0"], y=muons_at_z["x0"], bins=(y_edges, x_edges))
    return counts

### masks (same shape as the counts) of the bins inside the absorber region and of the control region
# control region: all bins at least control_gap away from the absorber, with at least min_counts reference entries
def region_masks(absorber, x_edges, y_edges, counts_ref, control_gap, min_counts):
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    xx, yy = np.meshgrid(x_centers, y_centers)
    (x0, x1), (y0, y1) = absorber[0], absorber[1]
    in_absorber = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    near_absorber = (xx >= x0 - control_gap) & (xx < x1 + control_gap) & (yy >= y0 - control_gap) & (yy < y1 + control_gap)
    in_control = ~near_absorber & (counts_ref >= min_counts)
    return in_absorber, in_control

### ABCD ratio R = (A/B) / (C/D) with its statistical uncertainty
# A, B: absorber / control region with absorber; C, D: absorber / control region without absorber
def abcd_ratio(counts_abs, counts_ref, in_absorber, in_control):
    A = np.sum(counts_abs[in_absorber])
    B = np.sum(counts_abs[in_control])
    C = np.sum(counts_ref[in_absorber])
    D = np.sum(counts_ref[in_control])
    if min(A, B, C, D) == 0:
        return np.nan, np.nan, (A, B, C, D)
    R = (A / B) / (C / D)
    err_R = R * np.sqrt(1 / A + 1 / B + 1 / C + 1 / D)
    return R, err_R, (A, B, C, D)

### control boxes: shifts (dx, dy) of the absorber region, on a grid of non-overlapping boxes over the chamber
# a box is used if it is at least edge_margin inside the chamber (sl 3 area) and at least distance away from the absorber
def control_box_shifts(absorber, edge_margin, distance):
    (x0, x1), (y0, y1) = absorber[0], absorber[1]
    width, height = x1 - x0, y1 - y0
    box = dt_chamber_utils.superlayer_box(sl=3)
    x_low, x_high = box["low"][dt_chamber_utils.X] + edge_margin, box["high"][dt_chamber_utils.X] - edge_margin
    y_low, y_high = box["low"][dt_chamber_utils.Y] + edge_margin, box["high"][dt_chamber_utils.Y] - edge_margin
    # number of boxes that fit, grid centered in the allowed area
    n_x = int((x_high - x_low) // width)
    n_y = int((y_high - y_low) // height)
    x_start = x_low + (x_high - x_low - n_x * width) / 2
    y_start = y_low + (y_high - y_low - n_y * height) / 2
    shifts = []
    for i_x in range(n_x):
        for i_y in range(n_y):
            bx0 = x_start + i_x * width
            by0 = y_start + i_y * height
            # gap between the box and the absorber (0 if they overlap or touch)
            gap_x = max(x0 - (bx0 + width), bx0 - x1, 0)
            gap_y = max(y0 - (by0 + height), by0 - y1, 0)
            if max(gap_x, gap_y) >= distance:
                shifts.append((bx0 - x0, by0 - y0))
    return shifts

### absorber region moved by (dx, dy) in the x-y plane
def shifted_region(absorber, dx, dy):
    (x0, x1), (y0, y1) = absorber[0], absorber[1]
    return ((x0 + dx, x1 + dx), (y0 + dy, y1 + dy), absorber[2])

### R of a region shifted by (dx, dy): the shifted region is taken out of the control region
def shifted_ratio(absorber, dx, dy, counts_abs, counts_ref, in_control, x_edges, y_edges, args):
    in_shifted, _ = region_masks(shifted_region(absorber, dx, dy), x_edges, y_edges, counts_ref, args.control_gap, args.min_counts)
    good = counts_ref >= args.min_counts
    R, err_R, _ = abcd_ratio(counts_abs, counts_ref, in_shifted & good, in_control & ~in_shifted)
    return R, err_R

### rectangle of the absorber in the x-y plane (orient "xy") or in the x-z / y-z projection (orient "xz" / "yz")
def absorber_rectangle(absorber, orient, **kwargs):
    if orient == "xy":
        (a0, a1), (b0, b1) = absorber[0], absorber[1]
    elif orient == "xz":
        (a0, a1), (b0, b1) = absorber[0], absorber[2]
    else:
        (a0, a1), (b0, b1) = absorber[1], absorber[2]
    return patches.Rectangle((a0, b0), width=a1 - a0, height=b1 - b0, facecolor="None", **kwargs)

### x-y map of the track rate at the absorber height
def plot_xy_rate(counts, duration, n_muons, x_edges, y_edges, absorber, z, title, name, args):
    fig, ax = plt.subplots(1, 1, figsize=(10, 8.5))
    im_obj = ax.imshow(X=counts / duration, origin="lower", extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]], aspect="equal")
    ax.add_patch(absorber_rectangle(absorber, "xy", edgecolor="red", label="Absorber position"))
    ax.set_title(f"{title} at $z={z:.0f}$ mm")
    ax.set_xlabel("$x$ [mm]")
    ax.set_ylabel("$y$ [mm]")
    ax.legend(prop={"size": 12}, loc="upper left", fancybox=False, framealpha=params._legend_alpha)
    add_colorbar(fig, ax, im_obj, "Rate [Hz]")
    entries = int(np.sum(counts))
    info_str = f"entries = {entries:,}\nnot shown = {n_muons - entries:,}\ntotal = {n_muons:,}\nbin width = {args.xy_bin_width:g} mm $\\times$ {args.xy_bin_width:g} mm"
    hist_utils.add_infobox(ax=ax, info_str=info_str, info_loc="bottom left")
    fig.tight_layout()
    plot_utils.save_figure(fig, name, args)

### counts of the tracks in the x-z (slice_name "xz") or y-z ("yz") projection, summed over the other coordinate
def projection_counts(muons, slice_name, x_edges, z_edges):
    # filled one z row at a time, so that only one copy of the muons is in memory
    z_bins = (z_edges[:-1] + z_edges[1:]) / 2
    counts = np.zeros((len(z_bins), len(x_edges) - 1))
    for i in range(len(z_bins)):
        muons_moved = muon_utils.change_muon_base_point(muons=muons, z_new=z_bins[i], silent=True)
        if slice_name == "xz":
            positions = muons_moved["x0"]
        else:
            positions = muons_moved["y0"]
        counts[i], _ = np.histogram(positions, bins=x_edges)
    return counts

@mpl.rc_context({'font.family': 'sans-serif', 'font.size': 16})
def main():
    parser = argparse.ArgumentParser(description="Muon absorption: compare dt muons with and without an absorber (ABCD method).")
    parser.add_argument("--dt_muons_file", type=str, required=True, help="input file path: dt muons without absorber (.root)")
    parser.add_argument("--dt_muons_file_absorber", type=str, required=True, help="input file path: dt muons with absorber (.root)")
    parser.add_argument("--cuts", type=str, default=None, help="cuts applied before plotting, format \"key1,operator1,value1;key2,operator2,value2;...\"")
    parser.add_argument("--mark_cells", type=str, default=None,
                        help="cells to mark in the projections (e.g. dead or noisy ones) as \"sl:ly:wi,sl:ly:wi,...\", or \"none\" "
                             "(default: the cells listed in params._dt_wire_mask and params._dt_dead_wires)")
    parser.add_argument("--xy_bin_width", type=float, default=20, help="bin width of the x-y maps in mm")
    parser.add_argument("--xz_bin_width", type=float, default=20, help="bin width of the x-z and y-z projections in mm")
    parser.add_argument("--min_counts", type=int, default=10, help="bins with fewer reference entries are not used (dead cells, edges)")
    parser.add_argument("--control_gap", type=float, default=100, help="distance between absorber region and control region in mm")
    parser.add_argument("--scan_controls", action="store_true",
                        help="also do the height scan for the control boxes (they must stay flat at R = 1)")
    parser.add_argument("--control_edge_margin", type=float, default=300, help="minimum distance of the control boxes from the chamber edge in mm")
    parser.add_argument("--control_distance", type=float, default=300, help="minimum distance of the control boxes from the absorber in mm")
    parser.add_argument("--ratio_range", type=float, default=0.3, help="color range of the ratio map: 1 +- this value")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    ### cells to mark
    if args.mark_cells is None:
        marked_cells = sorted(dt_chamber_utils.excluded_cells())
    elif args.mark_cells.strip().lower() == "none":
        marked_cells = []
    else:
        marked_cells = plot_utils.parse_cells(args.mark_cells)
    for sl, ly, wi in marked_cells:
        if (sl, ly, wi) not in dt_chamber_utils.chamber_cells():
            raise ValueError(f"--mark_cells: cell sl={sl}, ly={ly}, wi={wi} does not exist in the chamber.")
    marked_cell_colors = {}
    for cell in marked_cells:
        marked_cell_colors[cell] = "tab:red"

    ### data import
    cuts = data_utils.parse_cuts(args.cuts)
    dt_muons, duration = read_muons(args.dt_muons_file, cuts, "without absorber")
    dt_muons_absorber, duration_absorber = read_muons(args.dt_muons_file_absorber, cuts, "with absorber")
    n_dt_muons = root_utils.length(dt_muons)
    n_dt_muons_absorber = root_utils.length(dt_muons_absorber)

    x_edges, y_edges = xy_edges(args.xy_bin_width)
    for i_absorber in range(len(absorber_positions)):
        absorber = absorber_positions[i_absorber]
        z_absorber = absorber_center_z(absorber)
        log(f"###### absorber {i_absorber}: x {absorber[0]}, y {absorber[1]}, z {absorber[2]} mm, tracks projected to z = {z_absorber:.2f} mm")

        ### X-Y maps: track rates at the absorber height
        counts_ref = xy_counts(dt_muons, z_absorber, x_edges, y_edges)
        counts_abs = xy_counts(dt_muons_absorber, z_absorber, x_edges, y_edges)
        plot_xy_rate(counts_ref, duration, n_dt_muons, x_edges, y_edges, absorber, z_absorber,
                     "DT tracks without absorber", f"dt_muon_absorption_xy_absorber{i_absorber}_without_absorber", args)
        plot_xy_rate(counts_abs, duration_absorber, n_dt_muons_absorber, x_edges, y_edges, absorber, z_absorber,
                     "DT tracks with absorber", f"dt_muon_absorption_xy_absorber{i_absorber}_with_absorber", args)

        ### ABCD method
        in_absorber, in_control = region_masks(absorber, x_edges, y_edges, counts_ref, args.control_gap, args.min_counts)
        if np.sum(in_control) == 0 or np.sum(counts_ref[in_absorber]) == 0:
            raise RuntimeError(f"Absorber {i_absorber}: empty absorber or control region (no bins with >= {args.min_counts} reference entries) "
                               "-- too few muons, or lower --min_counts / use larger --xy_bin_width.")
        R, err_R, (A, B, C, D) = abcd_ratio(counts_abs, counts_ref, in_absorber, in_control)
        log(f"ABCD: A = {A:,.0f} (absorber region, with absorber), B = {B:,.0f} (control region, with absorber),")
        log(f"      C = {C:,.0f} (absorber region, without absorber), D = {D:,.0f} (control region, without absorber)")
        log(f"  R = (A/B)/(C/D) = {R:.4f} +- {err_R:.4f}  ->  absorbed fraction 1 - R = {100*(1-R):.2f} +- {100*err_R:.2f} %")

        ### ratio map, normalized with the control region: ~1 everywhere, < 1 in the shadow
        # dead cells cancel, as they are the same in both runs; bins with few reference entries are left out
        norm = B / D
        good = counts_ref >= args.min_counts
        ratio = np.full(counts_ref.shape, np.nan)
        ratio[good] = counts_abs[good] / counts_ref[good] / norm
        fig, ax = plt.subplots(1, 1, figsize=(10, 8.5))
        im_obj = ax.imshow(X=ratio, origin="lower", extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]], aspect="equal",
                           vmin=1 - args.ratio_range, vmax=1 + args.ratio_range, cmap="RdBu")
        ax.add_patch(absorber_rectangle(absorber, "xy", edgecolor="black", label="Absorber position"))
        ax.set_title(f"Normalized ratio with / without absorber at $z={z_absorber:.0f}$ mm")
        ax.set_xlabel("$x$ [mm]")
        ax.set_ylabel("$y$ [mm]")
        ax.legend(prop={"size": 12}, loc="upper left", fancybox=False, framealpha=params._legend_alpha)
        add_colorbar(fig, ax, im_obj, "(with / without) / (B / D)")
        hist_utils.add_infobox(ax=ax, info_str=f"$R = {R:.3f} \\pm {err_R:.3f}$\nbins with < {args.min_counts} reference entries not shown", info_loc="bottom left")
        fig.tight_layout()
        plot_utils.save_figure(fig, f"dt_muon_absorption_ratio_absorber{i_absorber}", args)

        ### check: control boxes (absorber size, away from the absorber and the chamber edge) must give R compatible with 1
        control_shifts = control_box_shifts(absorber, args.control_edge_margin, args.control_distance)
        if len(control_shifts) == 0:
            raise RuntimeError("No control boxes fit into the chamber -- lower --control_edge_margin or --control_distance.")
        log(f"control check: {len(control_shifts)} boxes of the absorber size, >= {args.control_distance:g} mm from the absorber, "
            f">= {args.control_edge_margin:g} mm from the chamber edge (expect R compatible with 1):")
        R_controls = []
        for dx, dy in control_shifts:
            R_s, err_R_s = shifted_ratio(absorber, dx, dy, counts_abs, counts_ref, in_control, x_edges, y_edges, args)
            R_controls.append(R_s)
            log(f"  shifted by ({dx:7.1f}, {dy:7.1f}) mm: R = {R_s:.4f} +- {err_R_s:.4f}  ({(R_s - 1) / err_R_s:+.1f} sigma)")
        R_controls = np.array(R_controls)
        log(f"  control boxes: mean R = {np.nanmean(R_controls):.4f}, spread (std) = {np.nanstd(R_controls):.4f}, "
            f"typical statistical error = {err_R:.4f}")
        log(f"  absorber region: R = {R:.4f}, {(R - np.nanmean(R_controls)) / np.nanstd(R_controls):+.1f} x the spread of the control boxes from their mean")

        ### focusing: R of the absorber region against the height of the back-projection (minimum at the absorber)
        # with --scan_controls also for the control boxes: these must stay flat at 1
        z_scan = np.linspace(z_absorber - 400, z_absorber + 400, 17)
        shifts = [(0, 0)]
        if args.scan_controls:
            shifts += control_shifts
        R_scan = np.full((len(shifts), len(z_scan)), np.nan)
        err_R_scan = np.full((len(shifts), len(z_scan)), np.nan)
        for i in range(len(z_scan)):
            c_ref = xy_counts(dt_muons, z_scan[i], x_edges, y_edges)
            c_abs = xy_counts(dt_muons_absorber, z_scan[i], x_edges, y_edges)
            in_a, in_c = region_masks(absorber, x_edges, y_edges, c_ref, args.control_gap, args.min_counts)
            R_scan[0, i], err_R_scan[0, i], _ = abcd_ratio(c_abs, c_ref, in_a, in_c)
            for j in range(1, len(shifts)):
                dx, dy = shifts[j]
                R_scan[j, i], err_R_scan[j, i] = shifted_ratio(absorber, dx, dy, c_abs, c_ref, in_c, x_edges, y_edges, args)

        log("height scan: R at each z of the back-projection")
        if args.scan_controls:
            log("  z [mm]   absorber region   control boxes: mean   spread (std)   absorber - mean [x spread]")
        else:
            log("  z [mm]   absorber region")
        for i in range(len(z_scan)):
            line = f"  {z_scan[i]:6.0f}   {R_scan[0, i]:.3f} +- {err_R_scan[0, i]:.3f}"
            if args.scan_controls:
                mean_c = np.nanmean(R_scan[1:, i])
                std_c = np.nanstd(R_scan[1:, i])
                line += f"   {mean_c:.3f}                 {std_c:.3f}          {(R_scan[0, i] - mean_c) / std_c:+.1f}"
            log(line)
        i_min = np.nanargmin(R_scan[0])
        log(f"  absorber region: minimum R = {R_scan[0, i_min]:.4f} at z = {z_scan[i_min]:.0f} mm")

        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        if args.scan_controls:
            # every control box as a thin gray line, their mean and spread as a band
            for j in range(1, len(shifts)):
                if j == 1:
                    ax.plot(z_scan, R_scan[j], color="gray", linewidth=0.7, alpha=0.5, label=f"control boxes ({len(shifts) - 1})")
                else:
                    ax.plot(z_scan, R_scan[j], color="gray", linewidth=0.7, alpha=0.5)
            mean_c = np.nanmean(R_scan[1:], axis=0)
            std_c = np.nanstd(R_scan[1:], axis=0)
            ax.fill_between(z_scan, mean_c - std_c, mean_c + std_c, color="tab:blue", alpha=0.25, label="control boxes: mean $\\pm$ std")
            ax.plot(z_scan, mean_c, color="tab:blue")
        ax.errorbar(z_scan, R_scan[0], yerr=err_R_scan[0], linestyle="-", marker="o", color="black", zorder=3, label="absorber region")
        ax.axvline(z_absorber, color="tab:red", label="absorber height")
        # chamber bottom and top (outer box of the chamber)
        chamber = dt_chamber_utils.chamber_box()
        ax.axvspan(chamber["low"][dt_chamber_utils.Z], chamber["high"][dt_chamber_utils.Z], color="gray", alpha=0.15, label="chamber")
        ax.axvline(chamber["low"][dt_chamber_utils.Z], color="dimgray", linestyle=":")
        ax.axvline(chamber["high"][dt_chamber_utils.Z], color="dimgray", linestyle=":")
        ax.axhline(1, color="gray", linestyle="--")
        ax.set_xlabel("$z$ of the back-projection [mm]")
        ax.set_ylabel("$R = (A/B)\\,/\\,(C/D)$")
        ax.legend(prop={"size": 11})
        fig.tight_layout()
        plot_utils.save_figure(fig, f"dt_muon_absorption_ratio_vs_z_absorber{i_absorber}", args)

        ### map of the control boxes and the absorber (to see where they are)
        fig, ax = plt.subplots(1, 1, figsize=(10, 8.5))
        im_obj = ax.imshow(X=counts_ref / duration, origin="lower", extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]], aspect="equal")
        for k in range(len(control_shifts)):
            dx, dy = control_shifts[k]
            label = "Control boxes" if k == 0 else None
            ax.add_patch(absorber_rectangle(shifted_region(absorber, dx, dy), "xy", edgecolor="white", linewidth=0.8, label=label))
        ax.add_patch(absorber_rectangle(absorber, "xy", edgecolor="red", linewidth=1.5, label="Absorber position"))
        ax.set_title(f"Control boxes, tracks without absorber at $z={z_absorber:.0f}$ mm")
        ax.set_xlabel("$x$ [mm]")
        ax.set_ylabel("$y$ [mm]")
        ax.legend(prop={"size": 12}, loc="upper left", fancybox=False, framealpha=params._legend_alpha)
        add_colorbar(fig, ax, im_obj, "Rate [Hz]")
        fig.tight_layout()
        plot_utils.save_figure(fig, f"dt_muon_absorption_control_boxes_absorber{i_absorber}", args)

        ### X-Z and Y-Z projections of the tracks through the chamber: without, with absorber, normalized difference
        sl_z_coord = dt_chamber_utils.superlayers_range(dt_chamber_utils.Z)
        for orient, slice_name in [("phi", "xz"), ("theta", "yz")]:
            if slice_name == "xz":
                sl_x_coord = dt_chamber_utils.superlayers_range(dt_chamber_utils.X)
                other = "y"
            else:
                sl_x_coord = dt_chamber_utils.superlayers_range(dt_chamber_utils.Y)
                other = "x"
            margin_x, margin_z = 100, 400 # mm
            p_edges = np.arange(sl_x_coord[0] - margin_x, sl_x_coord[1] + margin_x + args.xz_bin_width, args.xz_bin_width)
            z_edges = np.arange(sl_z_coord[0] - margin_z, max(sl_z_coord[1], absorber[2][1]) + margin_z + args.xz_bin_width, args.xz_bin_width)
            proj_ref = projection_counts(dt_muons, slice_name, p_edges, z_edges)
            proj_abs = projection_counts(dt_muons_absorber, slice_name, p_edges, z_edges)
            # difference after normalizing the run with absorber to the reference with the control region (B/D)
            plots = [
                ("without", proj_ref / duration, "without absorber", f"Track rate per bin\n(summed over ${other}$) [Hz]", None),
                ("with", proj_abs / duration_absorber, "with absorber", f"Track rate per bin\n(summed over ${other}$) [Hz]", None),
                ("difference", (proj_ref - proj_abs / norm) / duration, "absorber difference (normalized with B/D)",
                 f"Rate without $-$ normalized rate with\nabsorber per bin (summed over ${other}$) [Hz]", "gist_earth"),
            ]
            for name, values, title, cbar_label, cmap in plots:
                fig, ax = plt.subplots(1, 1, figsize=(14, 4.5))
                im_obj = ax.imshow(X=values, origin="lower", extent=[p_edges[0], p_edges[-1], z_edges[0], z_edges[-1]], aspect="auto")
                plot_utils.draw_chamber(ax, orient, cell_colors=marked_cell_colors, wires=False, transparent=True)
                ax.add_patch(absorber_rectangle(absorber, slice_name, edgecolor="black"))
                ax.set_title(f"DT tracks {title}, ${slice_name[0]}$-$z$ projection")
                ax.set_xlabel(f"${slice_name[0]}$ [mm]")
                ax.set_ylabel("$z$ [mm]")
                add_colorbar(fig, ax, im_obj, cbar_label, cmap=cmap)
                legend_handles = [patches.Patch(edgecolor="white", facecolor="none"), patches.Patch(edgecolor="black", facecolor="none")]
                legend_labels = ["Chamber geometry", "Absorber position"]
                if len(marked_cells) > 0:
                    legend_handles.append(patches.Patch(edgecolor="tab:red", facecolor="none"))
                    legend_labels.append("Marked cells")
                ax.legend(legend_handles, legend_labels, prop={"size": 11}, loc="lower center", ncols=3, fancybox=False, framealpha=params._legend_alpha, facecolor="gray")
                fig.tight_layout()
                plot_utils.save_figure(fig, f"dt_muon_absorption_{slice_name}_absorber{i_absorber}_{name}", args)

    plot_utils.show_figures(args)

if __name__ == "__main__":
    main()
    log("###### Done.")