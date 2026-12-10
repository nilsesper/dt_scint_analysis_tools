#################################################################
### occupancy of the dt cells: hit rate of every cell (dt hits, tree "dt_hit")
# Plots (in <store_plots>/dt_occupancy/):
#   <file>_sl<n>           cells of superlayer n at their real position, coloured by the rate (or the number of hits)
#   <file>_chamber         the three superlayers one below the other, same colour scale
#   <file>_matrix          all cells as matrix: column = wire, row = 4 * (sl - 1) + ly
#   <file>_rate_per_wire   rate per wire (summed over the 4 layers) for every superlayer
# Grey: cells without readout channel (readout/dt_mapping.py); red outline: connected cells without any hit.
# The log lists the cells without hits and the cells far below / above the median of their superlayer as
# "sl:ly:wi,...", ready to be copied into a mask list.
# The dt hits are read in chunks of --chunk_size rows, so files larger than the memory work as well.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.dt.hit as dt_hit
import dtscint.dt.occupancy as occupancy
import dtscint.format.dt_hit as dt_hit_format
import dtscint.geometry.dt_cells as dt_cells
import dtscint.plot.dt_chamber as dt_chamber_plot
import dtscint.rootfile.load as root_load
import dtscint.rootfile.utils as root_utils
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_occupancy"
INPUT_BRANCHES = ["sl", "ly", "wi", "ts"]

### one plot per superlayer: the cells at their real position
def plot_superlayer(values, sl, norm, connected_cells, unusual, value_label, name, title, args):
    fig, ax = plt.subplots(1, 1, figsize=(16, 3.5))
    mappable = dt_chamber_plot.draw_cell_map(ax, sl, values, norm, connected_cells=connected_cells, unusual=unusual)
    fig.colorbar(mappable, ax=ax, label=value_label, pad=0.01)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, name, args, subdir=SUBDIR)

### all superlayers one below the other (top superlayer at the top), same colour scale
def plot_chamber(values, norm, connected_cells, unusual, value_label, name, title, args):
    sls = dt_cells.superlayers()
    fig, axes = plt.subplots(len(sls), 1, figsize=(16, 3.2 * len(sls)), layout="constrained")
    for ax, sl in zip(axes, reversed(sls)):
        mappable = dt_chamber_plot.draw_cell_map(ax, sl, values, norm, connected_cells=connected_cells, unusual=unusual)
        ax.set_title(f"SL {sl} ({dt_cells.orientation(sl)})", fontsize=11)
    fig.colorbar(mappable, ax=axes, label=value_label, pad=0.01)
    fig.suptitle(title, fontsize=12)
    plot_utils.save_figure(fig, name, args, subdir=SUBDIR)

### all cells as matrix: column = wire, row = 4 * (sl - 1) + ly; cells which do not exist or have no channel are white
def plot_matrix(values, norm, connected_cells, unusual, value_label, name, title, args):
    sls = dt_cells.superlayers()
    n_rows = 4 * len(sls)
    matrix = np.full((n_rows, dt_cells.MAX_WIRES), np.nan)
    max_wire = 0
    for sl, ly, wi in dt_cells.all_cells():
        if (sl, ly, wi) in connected_cells:
            matrix[4 * (sl - 1) + ly, wi] = values[sl, ly, wi]
        max_wire = max(max_wire, wi)
    if norm.__class__.__name__ == "LogNorm":
        matrix = np.where(matrix > 0, matrix, np.nan)
    fig, ax = plt.subplots(1, 1, figsize=(16, 5))
    image = ax.imshow(matrix[:, :max_wire + 1], origin="lower", aspect="auto", norm=norm, interpolation="nearest",
                      extent=[-0.5, max_wire + 0.5, -0.5, n_rows - 0.5])
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f"SL{sl} L{ly}" for sl in sls for ly in range(4)], fontsize=8)
    for i in range(1, len(sls)):
        ax.axhline(4 * i - 0.5, color="white", linewidth=1.5)
    ax.set_xlabel("wire")
    fig.colorbar(image, ax=ax, label=value_label, pad=0.01)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, name, args, subdir=SUBDIR)

def main():
    parser = argparse.ArgumentParser(description="Occupancy (hit rate) of every dt cell.")
    parser.add_argument("--input_file", type=str, required=True, help="input file path: dt hits (.root)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of dt hits read at once")
    parser.add_argument("--counts", action="store_true", help="show the number of hits instead of the rate in Hz")
    parser.add_argument("--log_z", action="store_true", help="logarithmic colour scale (noisy cells hide less)")
    parser.add_argument("--low_fraction", type=float, default=0.1, help="cells below this fraction of the SL median are listed as low")
    parser.add_argument("--high_factor", type=float, default=5.0, help="cells above this factor times the SL median are listed as high")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "dt occupancy"
    root_load.check_input_file(args.input_file)
    file_name = os.path.splitext(os.path.basename(args.input_file))[0]
    n_rows = root_load.number_of_rows(args.input_file, dt_hit_format.TREE)
    log(f"[{label}] START \"{args.input_file}\" ({n_rows:,} dt hits)")

    ### count the hits of every cell
    counter = occupancy.CellCounter()
    chunks = root_utils.chunk_ranges(n_rows, args.chunk_size)
    for i_chunk, (start, stop) in enumerate(chunks):
        counter.add(root_load.read_tree(args.input_file, dt_hit_format.TREE, branches=INPUT_BRANCHES, start=start, stop=stop))
        log(f"[{label}] chunk {i_chunk + 1:,} / {len(chunks):,} counted")
    duration = counter.duration_s()
    log(f"[{label}] {int(np.sum(counter.counts)):,} hits in {duration:.1f} s")

    if args.counts or duration <= 0:
        values, value_label = counter.counts, "hits"
    else:
        values, value_label = counter.rates(), "rate [Hz]"

    ### cells with a readout channel
    connected_cells = set()
    for entry in dt_hit.channel_table().values():
        connected_cells.add((entry["sl"], entry["ly"], entry["wi"]))
    n_cells = len(dt_cells.all_cells())
    log(f"[{label}] {len(connected_cells):,} of {n_cells:,} cells have a readout channel")

    ### unusual cells
    unusual = occupancy.unusual_cells(counter.counts, connected_cells, args.low_fraction, args.high_factor)
    log(f"[{label}] cells without hits ({len(unusual['no_hits'])}): {occupancy.cells_text(unusual['no_hits'])}")
    log(f"[{label}] cells below {args.low_fraction:g} x the SL median ({len(unusual['low'])}): {occupancy.cells_text(unusual['low'])}")
    log(f"[{label}] cells above {args.high_factor:g} x the SL median ({len(unusual['high'])}): {occupancy.cells_text(unusual['high'])}")

    ### plots
    norm = dt_chamber_plot.color_norm(values, sorted(connected_cells), log_scale=args.log_z)
    title = f"{file_name}: {value_label} per cell, {duration:.1f} s"
    for sl in dt_cells.superlayers():
        plot_superlayer(values, sl, norm, connected_cells, unusual, value_label, f"{file_name}_sl{sl}", f"{title}, SL {sl} ({dt_cells.orientation(sl)})", args)
    plot_chamber(values, norm, connected_cells, unusual, value_label, f"{file_name}_chamber", title, args)
    plot_matrix(values, norm, connected_cells, unusual, value_label, f"{file_name}_matrix", title, args)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
