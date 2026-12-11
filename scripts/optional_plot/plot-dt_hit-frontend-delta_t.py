#################################################################
### time differences of consecutive dt hits on the same frontend connector: search for crosstalk with a fixed delay
# A frontend connector (sl, fe_id) reads 4 wires x 4 layers (readout/mapping.py: wire = 4 * fe_id + ch_id // 4,
# layer FE_CHANNELS_LAYERS[ch_id % 4]). For every hit, the time to the previous hit on the same connector is taken, and
# the pairs are split into
#   same wire column:   both hits on the same wire (different layers) = 4 consecutive channels of the connector
#   other wire:         different wires of the same connector
# and, separately, by the channel distance |delta ch_id| = 1 (neighbouring channels) or > 1.
# Real muons give broad distributions (drift time differences); crosstalk gives a narrow peak at its delay, mainly for
# the pairs of the channel group / neighbouring channels.
# Plots (in <store_plots>/dt_hit_frontend_delta_t/), log scale, 1 TU bins up to --max_delta_tu:
#   <file>_by_wire       same wire column vs other wire
#   <file>_by_channel    neighbouring channels vs other channels
# The dt hits are read in chunks of --chunk_size rows; pairs across chunk borders are left out (negligible).
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.format.dt_hit as dt_hit_format
import dtscint.histogram.hist1d as hist1d
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_hit_frontend_delta_t"
INPUT_BRANCHES = ["ts", "sl", "ly", "wi", "fe_id", "ch_id"]

### step line of a histogram into ax
def draw_step(ax, histogram, label):
    counts = histogram.counts
    ax.step(histogram.edges, np.concatenate((counts, [counts[-1]])), where="post", linewidth=1, label=label)

def main():
    parser = argparse.ArgumentParser(description="Time differences of consecutive dt hits on the same frontend connector.")
    parser.add_argument("--dt_hit_file", type=str, required=True, help="input file path: dt hits (.root), sorted by time")
    parser.add_argument("--max_delta_tu", type=int, default=600, help="histogram range: 0 ... max_delta_tu (TU)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of dt hits read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "dt hit frontend delta t"
    root_load.check_input_file(args.dt_hit_file)
    n_hits = root_load.number_of_rows(args.dt_hit_file, dt_hit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.dt_hit_file))[0]
    log(f"[{label}] START \"{args.dt_hit_file}\" ({n_hits:,} dt hits)")

    edges = np.arange(0, args.max_delta_tu + 2, 1, dtype=np.float64) - 0.5   # bins of 1 TU, centered on whole numbers
    by_wire = {"same wire column": hist1d.Histogram(edges), "other wire": hist1d.Histogram(edges)}
    by_channel = {"neighbouring channels (|delta ch_id| = 1)": hist1d.Histogram(edges), "other channels": hist1d.Histogram(edges)}

    for start in range(0, n_hits, args.chunk_size):
        stop = min(start + args.chunk_size, n_hits)
        hits = root_load.read_tree(args.dt_hit_file, dt_hit_format.TREE, branches=INPUT_BRANCHES, start=start, stop=stop)
        # sorted by connector, and by time within a connector (the hits are sorted by time, the stable sort keeps it)
        connector = hits["sl"].astype(np.int64) * 256 + hits["fe_id"].astype(np.int64)
        order = np.argsort(connector, kind="stable")
        same_connector = connector[order][1:] == connector[order][:-1]
        delta = np.diff(hits["ts"].astype(np.int64)[order])[same_connector]
        wi = hits["wi"][order]
        ly = hits["ly"][order]
        ch_id = hits["ch_id"].astype(np.int64)[order]
        same_wire = (wi[1:] == wi[:-1])[same_connector] & (ly[1:] != ly[:-1])[same_connector]
        other_wire = (wi[1:] != wi[:-1])[same_connector]
        neighbours = (np.abs(ch_id[1:] - ch_id[:-1]) == 1)[same_connector]
        by_wire["same wire column"].fill(delta[same_wire])
        by_wire["other wire"].fill(delta[other_wire])
        by_channel["neighbouring channels (|delta ch_id| = 1)"].fill(delta[neighbours])
        by_channel["other channels"].fill(delta[~neighbours & (np.abs(ch_id[1:] - ch_id[:-1]) > 1)[same_connector]])
        log(f"[{label}] dt hits {start:,} - {stop - 1:,} done")

    for name, histograms in (("by_wire", by_wire), ("by_channel", by_channel)):
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        for selection, histogram in histograms.items():
            draw_step(ax, histogram, selection)
        ax.set_yscale("log")
        ax.set_xlabel("time to the previous hit on the same frontend connector [TU]")
        ax.set_ylabel("hit pairs / TU")
        ax.legend(fontsize=9)
        ax.set_title(f"{file_name}: consecutive hits on the same frontend connector", fontsize=12)
        fig.tight_layout()
        plot_utils.save_figure(fig, f"{file_name}_{name}", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
