#################################################################
### coincidences of dt hits: hits of the chamber within --window_tu of each other
# The dt hits (sorted by time) are cut into clusters: consecutive hits with a time difference <= --window_tu belong to
# the same cluster. A muon gives hits spread over the drift time (up to ~500 TU), so clusters of several hits within a
# few TU are mostly simultaneous noise (e.g. of one frontend board or one of its ASICs) or crosstalk.
# Every cluster with >= 2 hits is classified:
#   same wire column: all hits in the same superlayer and wire, each in a different layer (= the cells of shape +a)
#   same frontend:    all hits on the same frontend connector (sl, fe_id), but not a wire column
#   other:            the rest (different connectors or superlayers)
# The expected number of clusters from random coincidences is printed for comparison: N_hits * (rate * 2 window).
# Plots (in <store_plots>/dt_hit_coincidences/):
#   <file>_cluster_size          number of hits per cluster, one line per class (log scale)
#   <file>_column_layers         clusters in a wire column: which layers are hit (bit pattern of layers 0-3)
# The dt hits are read in chunks of --chunk_size rows; clusters across chunk borders are handled.
#################################################################

import argparse
import os
import sys
import numpy as np

import dtscint.plot.utils as plot_utils
plot_utils.setup_backend(show_plots="--show_plots" in sys.argv)
import matplotlib.pyplot as plt

import dtscint.format.dt_hit as dt_hit_format
import dtscint.format.timestamp as timestamp_format
import dtscint.rootfile.load as root_load
from dtscint.terminal.output import log

# ---------------------------------------------------------------

SUBDIR = "dt_hit_coincidences"
MAX_SIZE = 20                     # clusters with more hits are counted in the last bin
CLASSES = ["same wire column", "same frontend", "other"]
INPUT_BRANCHES = ["ts", "sl", "ly", "wi", "fe_id"]

# number of layers in a layer bit pattern (0 - 15)
N_LAYERS_OF_BITS = np.array([bin(bits).count("1") for bits in range(16)])

### count the clusters of hits (arrays sorted by time, cluster: cluster number of every hit, the hits of a cluster are
# consecutive) into counts[class][size] and column_layers[layer bits]; all clusters at once, no loop over clusters
def count_clusters(hits, cluster, counts, column_layers):
    if len(cluster) == 0:
        return
    starts = np.flatnonzero(np.concatenate(([True], cluster[1:] != cluster[:-1])))
    sizes = np.diff(np.concatenate((starts, [len(cluster)])))
    multi = sizes >= 2
    if not np.any(multi):
        return

    ### True for the clusters (with >= 2 hits) in which all hits have the same value of a branch
    def all_same(branch):
        values = hits[branch].astype(np.int64)
        return (np.minimum.reduceat(values, starts) == np.maximum.reduceat(values, starts))[multi]

    size = sizes[multi]
    same_sl = all_same("sl")
    same_wire = same_sl & all_same("wi")
    same_frontend = same_sl & all_same("fe_id")
    layer_bits = np.bitwise_or.reduceat(np.left_shift(1, hits["ly"].astype(np.int64)), starts)[multi]
    different_layers = N_LAYERS_OF_BITS[layer_bits] == size
    is_column = same_wire & different_layers
    is_frontend = ~is_column & same_frontend
    is_other = ~is_column & ~is_frontend

    size_bin = np.minimum(size, MAX_SIZE)
    counts["same wire column"] += np.bincount(size_bin[is_column], minlength=MAX_SIZE + 1)
    counts["same frontend"] += np.bincount(size_bin[is_frontend], minlength=MAX_SIZE + 1)
    counts["other"] += np.bincount(size_bin[is_other], minlength=MAX_SIZE + 1)
    column_layers += np.bincount(layer_bits[is_column], minlength=16)

def main():
    parser = argparse.ArgumentParser(description="Clusters of dt hits within a few TU: simultaneous noise / crosstalk.")
    parser.add_argument("--dt_hit_file", type=str, required=True, help="input file path: dt hits (.root), sorted by time")
    parser.add_argument("--window_tu", type=int, default=2, help="largest time difference of consecutive hits in a cluster (TU)")
    parser.add_argument("--chunk_size", type=int, default=5_000_000, help="number of dt hits read at once")
    plot_utils.add_plot_arguments(parser)
    args = parser.parse_args()
    plot_utils.check_plot_arguments(parser, args)

    label = "dt hit coincidences"
    root_load.check_input_file(args.dt_hit_file)
    n_hits = root_load.number_of_rows(args.dt_hit_file, dt_hit_format.TREE)
    file_name = os.path.splitext(os.path.basename(args.dt_hit_file))[0]
    log(f"[{label}] START \"{args.dt_hit_file}\" ({n_hits:,} dt hits), window {args.window_tu} TU")

    # counts[class][size]: clusters; column_layers[bits]: clusters in a wire column by their layers
    counts = {}
    for cluster_class in CLASSES:
        counts[cluster_class] = np.zeros(MAX_SIZE + 1, dtype=np.int64)
    column_layers = np.zeros(16, dtype=np.int64)
    ts_first = None
    ts_last = None

    open_hits = None   # hits of the last cluster of the chunks so far (it may continue in the next chunk)
    for start in range(0, n_hits, args.chunk_size):
        stop = min(start + args.chunk_size, n_hits)
        hits = root_load.read_tree(args.dt_hit_file, dt_hit_format.TREE, branches=INPUT_BRANCHES, start=start, stop=stop)
        if ts_first is None:
            ts_first = int(hits["ts"][0])
        ts_last = int(hits["ts"][-1])
        if open_hits is not None:
            for branch in hits:
                hits[branch] = np.concatenate((open_hits[branch], hits[branch]))
        ts = hits["ts"].astype(np.int64)
        # cluster number of every hit: a new cluster after a gap > window
        cluster = np.concatenate(([0], np.cumsum(np.diff(ts) > args.window_tu)))
        last_cluster = cluster[-1]
        is_open = cluster == last_cluster
        open_hits = {}
        for branch in hits:
            open_hits[branch] = hits[branch][is_open]
        # complete clusters
        complete = {}
        for branch in hits:
            complete[branch] = hits[branch][~is_open]
        count_clusters(complete, cluster[~is_open], counts, column_layers)
        log(f"[{label}] dt hits {start:,} - {stop - 1:,} done")
    # the last cluster
    if open_hits is not None:
        count_clusters(open_hits, np.zeros(len(open_hits["ts"]), dtype=np.int64), counts, column_layers)

    # summary and expectation from random coincidences
    duration_tu = max(ts_last - ts_first, 1)
    rate_per_tu = n_hits / duration_tu
    expected_pairs = n_hits * rate_per_tu * args.window_tu
    log(f"[{label}] {n_hits:,} hits in {duration_tu * timestamp_format.TU_NS * 1e-9:.1f} s ({rate_per_tu / timestamp_format.TU_NS * 1e9:.0f} Hz "
        f"in the chamber): about {expected_pairs:,.0f} random pairs within {args.window_tu} TU expected")
    for cluster_class in CLASSES:
        n_2 = int(counts[cluster_class][2])
        n_more = int(np.sum(counts[cluster_class][3:]))
        log(f"[{label}] {cluster_class}: {n_2:,} clusters of 2 hits, {n_more:,} of >= 3 hits")
    log(f"[{label}] wire columns with all 4 layers: {int(column_layers[15]):,}")

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    sizes = np.arange(MAX_SIZE + 1)
    for cluster_class in CLASSES:
        ax.step(sizes[2:], counts[cluster_class][2:], where="mid", linewidth=1.5, label=cluster_class)
    ax.set_yscale("log")
    ax.set_xlabel(f"hits per cluster (last bin: >= {MAX_SIZE})")
    ax.set_ylabel("clusters")
    ax.legend(fontsize=10)
    ax.set_title(f"{file_name}: clusters of hits within {args.window_tu} TU", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_cluster_size", args, subdir=SUBDIR)

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    labels = []
    for bits in range(16):
        layers = [str(ly) for ly in range(4) if bits & (1 << ly)]
        labels.append(",".join(layers))
    ax.bar(np.arange(16), column_layers)
    ax.set_xticks(np.arange(16))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yscale("log")
    ax.set_xlabel("layers hit in the wire column")
    ax.set_ylabel("clusters")
    ax.set_title(f"{file_name}: clusters within {args.window_tu} TU in one wire column", fontsize=12)
    fig.tight_layout()
    plot_utils.save_figure(fig, f"{file_name}_column_layers", args, subdir=SUBDIR)

    plot_utils.show_figures(args)
    log(f"[{label}] DONE.")

if __name__ == "__main__":
    main()
